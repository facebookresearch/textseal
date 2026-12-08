# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Distillation audit: ask a suspect model a prompt set and test all of its answers at once
(DistillationDetector.detect_model). The built-in prompt sets (load_prompt_set) are downloaded from the
Hugging Face hub at the revisions of distillation_prompt_sets.json (textseal.analysis.textseal2.prepare_data's
loaders) and checked against its sha256:
    math      MATH-500 (HuggingFaceH4/MATH-500, test split) with the paper's \\boxed{} instruction: 474 prompts
    code      MBPP (google-research-datasets/mbpp, full test split) with prepare_data's instruction and tests: 496
    freeform  ELI5 questions (sentence-transformers/eli5, prepare_data's rows) 200,000 to 202,999, held out from the
              TextSeal2 paper's ranges (0 to 2,999 for detection, 100,000 to 109,999 for calibration): 3,000
    aime      AIME 1983-2024 (gneubig/aime-1983-2024) with the \\boxed{} instruction, optional: 184
Prompts found in known distillation training pools are left out (the manifest's "exclusion" and "excluded" rows).

Run with:
    python -m textseal.watermarking.distillation_audit --suspect.model_name <suspect> --reference_model <reference> \
        --watermark.secret_key <key> --domains math,code,freeform --dump_dir output/audit
(the teacher's watermark: TextSeal2 with ngram 3 and the 53-bit PRF by default, as the README quick start)
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

from textseal import __version__
from textseal.analysis.textseal2 import prepare_data
from textseal.analysis.textseal2.common import AIME_SUFFIX
from textseal.utils.config import cfg_from_cli
from textseal.watermarking.config import ModelConfig, WatermarkConfig
from textseal.watermarking.detector import DistillationDetector
from textseal.watermarking.generator import WmGenerator
from textseal.watermarking.text_processing import TextProcessor

PROMPT_SETS = json.loads(Path(__file__).with_name("distillation_prompt_sets.json").read_text())  # sources, sha256


def source_prompts(domain: str, revision: str) -> list[str]:
    """Every prompt of a domain's source, in order."""
    if domain == "math":
        return [row["problem"] + AIME_SUFFIX for row in prepare_data.math500_rows(revision)]
    if domain == "code":
        return [row["question"] for row in prepare_data.mbpp_rows(revision)]
    if domain == "freeform":
        return [row["question"].strip() for row in prepare_data.eli5_rows(revision)]
    if domain == "aime":
        return [row["question"] + AIME_SUFFIX for row in prepare_data.aime_rows(revision)]
    raise ValueError(f"unknown domain {domain!r}; built-in domains: {list(PROMPT_SETS['domains'])}")


def prompts_sha256(prompts: list[str]) -> str:
    return hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_prompt_set(domains=("math", "code", "freeform")) -> dict[str, list[str]]:
    """The built-in prompts of each domain (PROMPT_SETS), {domain: prompts}, verified against their sha256."""
    out = {}
    for domain in domains:
        spec = PROMPT_SETS["domains"].get(domain) or {}
        start, stop = spec.get("rows", (0, 0))
        excluded = set(spec.get("excluded", ()))
        prompts = source_prompts(domain, spec.get("revision"))[start:stop]
        prompts = [prompt for ii, prompt in enumerate(prompts, start) if ii not in excluded]
        if prompts_sha256(prompts) != spec.get("sha256"):
            raise ValueError(f"{domain}: the prompts do not match the sha256 of PROMPT_SETS")
        out[domain] = prompts
    return out


def template_name(model, tokenizer) -> str:
    """The name TextProcessor picks its template branch from: the model's name and type, else the tokenizer's name."""
    config = getattr(model, "config", None)
    if config is None:
        return getattr(tokenizer, "name_or_path", "")
    return f"{getattr(config, '_name_or_path', '')} {getattr(config, 'model_type', '')}".strip()


def render_prompt(tokenizer, model_name: str, prompt: str, system_prompt: str = "", enable_thinking: bool = False):
    """
    TextProcessor's chat rendering of a prompt, with no system turn when system_prompt is empty (its generic branch,
    selected by an empty model name, leaves the system message out; the Llama and Gemma branches would render it).
    """
    if not system_prompt and not getattr(tokenizer, "chat_template", None):  # TextProcessor's fallback format
        return f"User: {prompt}\n\nAssistant:"
    processor = TextProcessor(tokenizer, model_name if system_prompt else "")
    return processor.get_instruction_template(system_prompt, prompt, enable_thinking)


@dataclass
class GenerationArgs:
    max_gen_len: int = 512
    temperature: float = 1.0
    top_p: float = 0.95
    seed: int = 0  # each batch is seeded from (seed, domain, first prompt index)
    batch_size: int = 16
    system_prompt: str = ""  # serve the suspect as it is deployed
    enable_thinking: bool = False  # chat templates with a thinking switch: the deployed mode


def generate_answers(model, tokenizer, prompts: dict, generation: GenerationArgs) -> dict:
    """The suspect's answers, {domain: [answer]}: seeded sampling, prompts rendered with its chat template."""
    generator = WmGenerator(model, tokenizer, WatermarkConfig(watermark_type="none"))
    name = template_name(model, tokenizer)
    answers = {}
    for domain, domain_prompts in prompts.items():
        answers[domain] = []
        for start in range(0, len(domain_prompts), generation.batch_size):
            batch = [render_prompt(tokenizer, name, p, generation.system_prompt, generation.enable_thinking)
                     for p in domain_prompts[start:start + generation.batch_size]]
            torch.manual_seed(int(hashlib.sha256(f"{generation.seed}/{domain}/{start}".encode()).hexdigest()[:8], 16))
            answers[domain] += generator.generate(batch, generation.max_gen_len, generation.temperature, generation.top_p)
    return answers


@dataclass
class AuditArgs:
    dump_dir: str = "output/audit"
    suspect: ModelConfig = field(default_factory=ModelConfig)
    suspect_name: str = ""  # label in the report (default: suspect.model_name)
    reference_model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"  # shares the teacher's tokenizer
    watermark: WatermarkConfig = field(  # the teacher's watermark
        default_factory=lambda: WatermarkConfig(watermark_type="textseal2", ngram=3, prf="hires"))
    key_id: str = ""  # label of the key in the report (the key itself is never written)
    domains: str = "math,code,freeform"  # built-in prompt sets (load_prompt_set)
    prompts_per_domain: int = -1  # -1: every prompt
    generation: GenerationArgs = field(default_factory=GenerationArgs)


def main():
    args: AuditArgs = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(AuditArgs()), cfg_from_cli()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load = lambda name: AutoModelForCausalLM.from_pretrained(  # noqa: E731
        name, dtype=torch.bfloat16, cache_dir=args.suspect.cache_dir).to(device).eval()
    suspect = load(args.suspect.model_name)
    reference = load(args.reference_model) if args.watermark.watermark_type in ("textseal", "textseal2") else None
    suspect_tokenizer = AutoTokenizer.from_pretrained(args.suspect.model_name, cache_dir=args.suspect.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.reference_model, cache_dir=args.suspect.cache_dir)
    prompts = load_prompt_set(args.domains.split(","))
    if args.prompts_per_domain >= 0:
        prompts = {domain: p[: args.prompts_per_domain] for domain, p in prompts.items()}
    detector = DistillationDetector(tokenizer, args.watermark, reference)
    result = detector.detect_model(suspect, suspect_tokenizer, prompts, args.generation)
    wm = asdict(args.watermark)
    report = {
        "suspect": args.suspect_name or args.suspect.model_name,
        "watermark": {"key_id": args.key_id, **{k: wm[k] for k in ("watermark_type", "ngram", "prf", "repeated_windows",
                                                                   "mixing_alpha")}},
        "reference_model": args.reference_model,
        "prompt_sets": {"version": PROMPT_SETS["version"], "n_prompts": {d: len(p) for d, p in prompts.items()}},
        "generation": asdict(args.generation), "textseal_version": __version__, **result,
    }
    os.makedirs(args.dump_dir, exist_ok=True)
    path = os.path.join(args.dump_dir, "audit.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ("answers", "domains")}, indent=1))
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
