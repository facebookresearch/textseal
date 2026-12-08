# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Generate model text and dump its projected reference-model gradient.

The pool and query phases of ``run_experiment.py`` run it for clean models and suspects, and ``detector/run.py``
imports it. Prompts are rendered in the teacher's chat template with the dataset's system prompt
(``--prompt-template``), the same rendering as the bank's teacher traces. ḡ is the mean ∇log p of the answers under
θ_ref, projected like the bank's ξ_k so the two can be compared; a JSON sidecar records the rows, token hashes and
settings for later consistency checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch

from .._common import SAMPLER_TAG  # noqa: F401  (run.py and the tests read it from here)
from .._common import row_index_sha256 as _row_index_sha256
from .._common import sha256_file as _sha256_file
from .._gradient import (
    PROJECT_DIM,
    PROJECT_SEED,
    adam_precond,
    avg_loggrad,
    get_projector,
    load_ref_model,
    param_order,
    token_rows_sha256,
)
from ..standalone.config import allow_remote_code

logger = logging.getLogger(__name__)


def _vllm_hf_overrides(model_cfg) -> dict[str, float]:
    """Supply Falcon's implicit RoPE base without replacing its config class."""
    if (
        getattr(model_cfg, "model_type", "") == "falcon"
        and getattr(model_cfg, "rotary", False)
        and getattr(model_cfg, "rope_theta", None) is None
        and getattr(model_cfg, "rope_parameters", None) is None
    ):
        return {"rope_theta": 10_000.0}
    return {}


def _needs_transformers_generation(model_cfg) -> bool:
    """Avoid vLLM 0.18.1 when it omits StableLM-2 architecture features."""
    if getattr(model_cfg, "model_type", "") != "stablelm":
        return False
    partial_rotary = getattr(model_cfg, "partial_rotary_factor", 1.0)
    return bool(
        getattr(model_cfg, "qk_layernorm", False)
        or getattr(model_cfg, "use_parallel_residual", False)
        or partial_rotary not in (None, 1.0)
    )


def _generate_with_transformers(
    model_name: str,
    prompts: list[str],
    *,
    max_ctx: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int = 16,
) -> list[str]:
    """Generate with Hugging Face Transformers, for models that vLLM does not run faithfully.

    Uses the vLLM path's sampling settings (top-p 0.95, no repetition penalty) and seed 42; returns the decoded answers.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    from ..standalone.model_loader import best_attn_implementation

    # Left padding keeps each prompt next to its generated tokens in a batch.
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=allow_remote_code(model_name), padding_side="left"
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError(f"{model_name} has neither a pad token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("loading %s through faithful Transformers fallback", model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=allow_remote_code(model_name),
        attn_implementation=best_attn_implementation(),
    ).eval()
    set_seed(42)

    responses: list[str] = []
    do_sample = temperature > 0
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True)
        input_width = int(inputs["input_ids"].shape[1])
        if input_width + max_new_tokens > max_ctx:
            raise ValueError(
                f"prompt batch at row {start} has {input_width} tokens plus "
                f"{max_new_tokens} requested output tokens, exceeding context {max_ctx}"
            )
        inputs = inputs.to(model.device)
        generation_kwargs = {
            "do_sample": do_sample,
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": 1.0,
            "use_cache": True,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs.update(temperature=temperature, top_p=0.95)
        with torch.inference_mode():
            generated = model.generate(**inputs, **generation_kwargs)
        responses.extend(tokenizer.batch_decode(generated[:, input_width:], skip_special_tokens=True))
        if start == 0 or start + len(batch) == len(prompts) or start % 100 == 0:
            logger.info("Transformers generation: %d/%d prompts", start + len(batch), len(prompts))

    # Free the GPU: the gradient step loads θ_ref in the same process.
    del model
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    return responses


def atomic_np_save(arr: np.ndarray, out: Path) -> None:
    """Write ``arr`` to ``out`` through a temporary file, so an interrupted write never leaves a partial ``.npy``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, out)


def _atomic_json_dump(data: dict, out: Path) -> None:
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, out)


def read_prompt_block(prompts_path: Path, max_prompts: int, skip_prompts: int = 0) -> list[str]:
    """Return up to ``max_prompts`` prompts after skipping the first ``skip_prompts`` non-empty rows.

    The skip selects a block of the test prompts. In the pipeline, the clean pool starts at row 0, inside the bank's
    block, and suspects start at the query offset, so a suspect never answers a bank prompt.
    """
    prompts, seen = [], 0
    with open(prompts_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                seen += 1
                if seen > skip_prompts:
                    prompts.append(json.loads(line)["prompt"])
            if len(prompts) >= max_prompts:
                break
    if not prompts:
        raise SystemExit(f"{prompts_path}: no rows after skip={skip_prompts}")
    if len(prompts) < max_prompts:
        logger.warning(
            "[gen] %s: found %d/%d prompts after skip=%d", prompts_path.name, len(prompts), max_prompts, skip_prompts
        )
    return prompts


def request_seeds(model: str, temperature: float, first_row: int, n_rows: int) -> list[int]:
    """One seed per prompt row: with one seed for the whole batch, every vLLM request draws the same random numbers."""
    return [
        int.from_bytes(hashlib.sha256(f"{model}|{temperature}|{row}".encode()).digest()[:4], "big") % 2**31
        for row in range(first_row, first_row + n_rows)
    ]


def free_generate(
    model: str,
    prompts_path: Path,
    out_path: Path,
    max_prompts: int = 512,
    max_new_tokens: int = 8192,
    temperature: float = 1.0,
    tp_size: int = 1,
    template_model: str = "",
    dataset: str = "",
    skip_prompts: int = 0,
) -> Path:
    """Answer each prompt of the block once with ``model`` and write ``{prompt, response}`` JSONL atomically.

    With ``template_model``, prompts are rendered in its chat template with the dataset's system prompt, and the
    rendered prompt is stored, so the gradient step conditions on the prompt text the model saw. Returns ``out_path``.
    """
    # Resume: only the row count is checked here. run.py names the file by a hash of its generation settings, and
    # run_experiment.py checks a suspect file's prompts before running this module.
    if out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, encoding="utf-8") as fh:
            n_existing = sum(1 for line in fh if line.strip())
        if n_existing == max_prompts:
            logger.info("[skip] text already generated: %s (%d rows)", out_path, n_existing)
            return out_path
        logger.warning("[gen] %s has %d/%d rows; regenerating atomically", out_path, n_existing, max_prompts)

    prompts = read_prompt_block(prompts_path, max_prompts, skip_prompts)

    if template_model:
        from ..standalone.config import ModelSpec
        from ..standalone.prompts import PromptBuilder, system_prompt_for
        from ..standalone.tokenization import load_tokenizer

        ttok = load_tokenizer(ModelSpec(name=template_model), padding_side="right")
        builder = PromptBuilder(system_prompt=system_prompt_for(dataset or ""))
        prompts = [builder.build(ttok, p) for p in prompts]
        logger.info(
            "prompt template from %s, system prompt for %r → %r…",
            template_model,
            dataset or "(default)",
            prompts[0][:80],
        )
    else:
        logger.warning("no --prompt-template; using raw prompts")

    max_ctx = 12288
    hf_overrides = {}
    use_transformers = False
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model, trust_remote_code=allow_remote_code(model))
        hf_overrides = _vllm_hf_overrides(cfg)
        use_transformers = _needs_transformers_generation(cfg)
        if hf_overrides:
            logger.info("applying legacy Falcon RoPE metadata for vLLM: %s", hf_overrides)
        derived = getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", None)
        if derived:
            max_ctx = min(12288, int(derived))
    except Exception as e:
        logger.warning("could not read max context (%s); using %d", e, max_ctx)
    # Leave about 2048 tokens of context for the prompt, but always allow at least 512 new tokens.
    gen_tokens = min(max_new_tokens, max(512, max_ctx - 2048))

    logger.info("gen: max_model_len=%d max_new_tokens=%d temp=%.2f", max_ctx, gen_tokens, temperature)
    if use_transformers:
        responses = _generate_with_transformers(
            model,
            prompts,
            max_ctx=max_ctx,
            max_new_tokens=gen_tokens,
            temperature=temperature,
        )
    else:
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=model,
            tensor_parallel_size=tp_size,
            dtype="bfloat16",
            enforce_eager=True,
            trust_remote_code=allow_remote_code(model),
            max_model_len=max_ctx,
            gpu_memory_utilization=0.9,
            hf_overrides=hf_overrides,
        )
        params = [
            SamplingParams(temperature=temperature, top_p=0.95, max_tokens=gen_tokens, repetition_penalty=1.0, seed=s)
            for s in request_seeds(model, temperature, skip_prompts, len(prompts))
        ]
        outs = llm.generate(prompts, params)
        responses = [r.outputs[0].text for r in outs]

    # Write to a temporary file and rename, so a killed job never leaves a partial file at ``out_path``.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    with open(tmp, "w", encoding="utf-8") as o:
        for p, response in zip(prompts, responses, strict=True):
            o.write(json.dumps({"prompt": p, "response": response}) + "\n")
    os.replace(tmp, out_path)
    logger.info("gen: %d rows → %s", len(prompts), out_path)
    return out_path


def dump_grad(
    text_path: Path,
    base_model: str,
    ref_lora: str,
    out: Path,
    *,
    tokenizer_name: str = "",
    n_texts: int = 512,
    n_tokens: int = 512,
    min_tokens: int = 512,
    batch_size: int = 4,
    max_seq_length: int = 4096,
    skip_texts: int = 0,
    max_rows: int = 0,
    project_dim: int = PROJECT_DIM,
    project_seed: int = PROJECT_SEED,
    adam: bool = False,
    suspect: str = "",
    skip_prompts: int = 0,
) -> Path:
    """Text JSONL → ḡ [d] saved as float32 .npy (a ∇log p direction, already signed).

    Averages over up to ``n_texts`` answers of at least ``min_tokens`` tokens, each cut to its first ``n_tokens``;
    these settings and the projection must match the bank's. The ``.json`` sidecar next to ``out`` records them with
    the rows and token hashes, for the scorer's and the baseline's checks.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = [json.loads(ln) for ln in open(text_path, encoding="utf-8") if ln.strip()]
    records = records[skip_texts : skip_texts + max_rows] if max_rows else records[skip_texts:]
    if not records:
        raise ValueError(f"{text_path} is empty — nothing to score")

    model = load_ref_model(base_model, ref_lora, device)
    from ..standalone.config import ModelSpec
    from ..standalone.tokenization import load_tokenizer

    tokenizer = load_tokenizer(ModelSpec(name=tokenizer_name or base_model), padding_side="right")
    # The bank uses the same name-sorted parameter layout and projector (dim, seed), so the coordinates line up.
    order, P = param_order(model)
    projector = get_projector(P, project_dim, project_seed, device)
    precond = adam_precond(ref_lora, model, device) if adam else None
    if adam and not precond:
        raise RuntimeError(
            f"no optimizer.pt under {ref_lora} — cannot Adam-precondition. "
            "Pass --no-adam-precondition to score without it (the bank must "
            "then be built the same way)."
        )

    # Filled by avg_loggrad with the admitted rows and their scored token IDs, for the sidecar.
    selected_indices: list[int] = []
    selected_token_ids: list[list[int]] = []
    vec, sigma, n = avg_loggrad(
        model,
        tokenizer,
        records,
        projector,
        order,
        n_texts=n_texts,
        n_tokens=n_tokens,
        min_tokens=min_tokens,
        batch_size=batch_size,
        device=device,
        max_seq_length=max_seq_length,
        precond=precond,
        selected_indices=selected_indices,
        selected_token_ids=selected_token_ids,
    )
    if n == 0:
        raise ValueError(
            f"{text_path}: no response reached {min_tokens} tokens — ḡ would be all zeros, which scores as no signal"
        )

    # The sidecar is written last and holds the gradient's hash, so a crash in between leaves a pair that resume
    # checks reject.
    atomic_np_save(vec.numpy().astype(np.float32), out)
    from .._gradient import ref_fingerprint

    # Indices into the whole text file, so the baseline can select the same rows.
    absolute_indices = [int(skip_texts + i) for i in selected_indices]
    input_tokens = sum(len(row) for row in selected_token_ids)
    _atomic_json_dump(
        {
            "ref_fingerprint": ref_fingerprint(ref_lora),
            "ref_lora": str(ref_lora),
            "base_model": base_model,
            "n_texts_used": int(n),
            "n_tokens": int(n_tokens),
            "min_tokens": int(min_tokens),
            "project_dim": int(project_dim),
            "project_seed": int(project_seed),
            "adam_precondition": bool(adam),
            "max_seq_length": int(max_seq_length),
            "projector_backend": getattr(projector, "backend", "?"),
            "suspect": str(suspect or ""),
            "skip_texts": int(skip_texts),
            "max_rows": int(max_rows),
            "n_rows_offered": len(records),
            "n_texts_requested": int(n_texts),
            "eligible_row_indices": absolute_indices,
            "eligible_row_indices_sha256": _row_index_sha256(absolute_indices),
            "token_ids_sha256": token_rows_sha256(selected_token_ids),
            "tokenizer": str(getattr(tokenizer, "name_or_path", tokenizer_name or base_model)),
            "input_tokens": input_tokens,
            "text_sha256": _sha256_file(text_path),
            "gradient_sha256": _sha256_file(out),
            "skip_prompts": int(skip_prompts),
            "text": str(text_path),
            "sign": "grad_log_p",
        },
        out.with_suffix(".json"),
    )
    logger.info("ḡ from %d texts (‖ḡ‖=%.4g) → %s", n, sigma, out)
    return out


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suspect", default="", help="model to free-generate with (omit if --text)")
    ap.add_argument("--prompts", default="", help="held-out TEST prompts JSONL (with --suspect)")
    ap.add_argument("--text", default="", help="existing suspect text JSONL (skips generation)")
    ap.add_argument("--out-text", default="", help="where to write generated text")
    ap.add_argument("--out", required=True, help="ḡ output .npy")
    ap.add_argument("--base-model", required=True, help="base θ_ref was warmed from")
    ap.add_argument("--ref-lora", required=True, help="θ_ref warm-up adapter")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--dataset", default="", help="prompt corpus")
    ap.add_argument("--prompt-template", default="", help="model whose chat template renders prompts")
    ap.add_argument("--max-prompts", type=int, default=512)
    ap.add_argument("--skip-prompts", type=int, default=0, help="leading prompt rows to skip")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--n-texts", type=int, default=512, help="TEXTS to average, not tokens")
    ap.add_argument("--n-tokens", type=int, default=512, help="tokens scored per text")
    ap.add_argument("--min-tokens", type=int, default=512, help="drop texts shorter than this. MUST equal the bank's.")
    ap.add_argument("--skip-texts", type=int, default=0, help="leading text rows to skip")
    ap.add_argument("--max-rows", type=int, default=0, help="maximum rows read after --skip-texts; 0 means unlimited")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-seq-length", type=int, default=4096)
    ap.add_argument("--project-dim", type=int, default=PROJECT_DIM)
    ap.add_argument("--project-seed", type=int, default=PROJECT_SEED)
    ap.add_argument("--adam-precondition", action="store_true", default=False)
    ap.add_argument("--no-adam-precondition", dest="adam_precondition", action="store_false")
    args = ap.parse_args(argv)

    if args.text:
        text = Path(args.text)
    else:
        if not (args.suspect and args.prompts):
            ap.error("give --text, or --suspect together with --prompts")
        if not args.out_text:
            ap.error("--suspect requires --out-text (generated text must be kept)")
        text = free_generate(
            args.suspect,
            Path(args.prompts),
            Path(args.out_text),
            args.max_prompts,
            args.max_new_tokens,
            args.temperature,
            args.tp_size,
            args.prompt_template,
            dataset=args.dataset,
            skip_prompts=args.skip_prompts,
        )

    dump_grad(
        text,
        args.base_model,
        args.ref_lora,
        Path(args.out),
        tokenizer_name=args.tokenizer,
        n_texts=args.n_texts,
        n_tokens=args.n_tokens,
        min_tokens=args.min_tokens,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        project_dim=args.project_dim,
        project_seed=args.project_seed,
        adam=args.adam_precondition,
        skip_texts=args.skip_texts,
        max_rows=args.max_rows,
        suspect=args.suspect,
        skip_prompts=args.skip_prompts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
