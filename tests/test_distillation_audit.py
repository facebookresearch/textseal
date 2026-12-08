# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Unit tests for the distillation audit (DistillationDetector.detect_model, distillation_audit.py):
the pinned prompt sets, seeded generation, the joint and per-domain tests, prompt rendering and the command line. CPU,
tiny models. Tests whose Hugging Face files are not available offline are reported SKIPPED, not passed.

Run directly:    python tests/test_distillation_audit.py
"""

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from types import SimpleNamespace

from tests.tiny import tiny_llama
from textseal.watermarking import distillation_audit
from textseal.watermarking.config import WatermarkConfig
from textseal.watermarking.detector import DistillationDetector
from textseal.watermarking.distillation_audit import (
    PROMPT_SETS,
    GenerationArgs,
    load_prompt_set,
    render_prompt,
    template_name,
)
from textseal.watermarking.text_processing import TextProcessor

CFG = WatermarkConfig(watermark_type="textseal2", secret_key=852774, ngram=3, rho=0.9, prf="hires")


class Skipped(Exception):
    pass


def _tokenizer(name="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", required=True):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception:
        if required:
            raise Skipped(f"{name} tokenizer not available offline")
        return None


def test_prompt_sets_match_their_hashes():
    missing = []
    for domain, spec in PROMPT_SETS["domains"].items():
        try:
            prompts = load_prompt_set([domain])[domain]
        except OSError:  # not downloadable here (offline)
            missing.append(domain)
            continue
        assert len(prompts) == spec["rows"][1] - spec["rows"][0] - len(spec["excluded"])
        saved = spec["sha256"]
        try:
            spec["sha256"] = "0" * 64
            load_prompt_set([domain])
            raise AssertionError("a different prompt list must fail the sha256 check")
        except ValueError:
            pass
        finally:
            spec["sha256"] = saved
    if missing:
        raise Skipped(f"{', '.join(missing)} not available offline (the other domains passed)")


def test_detect_model():
    tokenizer = _tokenizer()
    reference, suspect = tiny_llama(0, vocab_size=len(tokenizer)), tiny_llama(1, vocab_size=len(tokenizer), scale=0.02)
    prompts = {"a": [f"Question a{k}: say something." for k in range(5)], "b": [f"Question b{k}?" for k in range(3)]}
    generation = GenerationArgs(max_gen_len=24, batch_size=2, system_prompt="Be brief.")
    detector = DistillationDetector(tokenizer, CFG, reference_model=reference)
    report = detector.detect_model(suspect, tokenizer, prompts, generation)
    json.dumps(report)
    assert report["n_texts"] == 8 and [len(report["answers"][d]) for d in "ab"] == [5, 3]
    assert {d: r["n_texts"] for d, r in report["domains"].items()} == {"a": 5, "b": 3} and report["p_value"] > 1e-3
    render = TextProcessor(tokenizer, "").get_instruction_template  # the reference reads the system prompt too
    answers = report["answers"]["a"] + report["answers"]["b"]
    direct = detector.detect(answers, [render("Be brief.", p) for p in prompts["a"] + prompts["b"]])
    assert abs(direct["log10_p_value"] - report["log10_p_value"]) < 1e-12
    assert detector.detect_model(suspect, tokenizer, prompts, generation)["answers"] == report["answers"]
    other = detector.detect_model(suspect, tokenizer, prompts["a"], replace(generation, seed=1))
    assert other["answers"] != report["answers"]["a"] and "domains" not in other
    assert detector.detect_model(suspect, tokenizer, {}, generation)["n_texts"] == 0
    gumbel = DistillationDetector(tokenizer, replace(CFG, watermark_type="gumbelmax"))  # the scheme's own test
    report = gumbel.detect_model(suspect, tokenizer, prompts, generation)
    direct = gumbel.detect(report["answers"]["a"] + report["answers"]["b"],
                           [render("Be brief.", p) for p in prompts["a"] + prompts["b"]])
    assert report["n_texts"] == 8 and report["log10_p_value"] == direct["log10_p_value"] and report["p_value"] > 1e-3
    qwen = _tokenizer("Qwen/Qwen3-0.6B", required=False)  # a template with a thinking switch: both renderings read it
    if qwen is not None:
        detector = DistillationDetector(qwen, CFG, reference_model=tiny_llama(0, vocab_size=len(qwen)))
        suspect = tiny_llama(1, vocab_size=len(qwen), scale=0.02)
        render = TextProcessor(qwen, "").get_instruction_template
        answers = []
        for thinking in (False, True):
            report = detector.detect_model(suspect, qwen, prompts["a"], replace(generation, enable_thinking=thinking))
            direct = detector.detect(report["answers"], [render("Be brief.", p, thinking) for p in prompts["a"]])
            assert abs(direct["log10_p_value"] - report["log10_p_value"]) < 1e-12
            answers.append(report["answers"])
        assert answers[0] != answers[1]


def test_render_prompt_has_no_empty_system_turn():
    tokenizer = _tokenizer()  # a template that renders every turn verbatim
    tokenizer.chat_template = ("{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>"
                               "{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}")
    for name in ("meta-llama/Llama-3.2-1B-Instruct", "google/gemma-3-1b-it", ""):
        assert render_prompt(tokenizer, name, "Hi") == "<user>Hi</user><assistant>"
        with_system = TextProcessor(tokenizer, name).get_instruction_template("Be brief.", "Hi")
        assert render_prompt(tokenizer, name, "Hi", "Be brief.") == with_system
    gemma = "<user>Be brief.\n\nHi</user><assistant>"
    local_gemma = SimpleNamespace(config=SimpleNamespace(_name_or_path="/ckpt/7", model_type="gemma2"))
    assert render_prompt(tokenizer, template_name(local_gemma, None), "Hi", "Be brief.") == gemma
    tokenizer.name_or_path = "google/gemma-3-1b-it"  # no reference model: the teacher tokenizer's name
    assert render_prompt(tokenizer, template_name(None, tokenizer), "Hi", "Be brief.") == gemma
    tokenizer.chat_template = None
    assert render_prompt(tokenizer, "", "Hi") == "User: Hi\n\nAssistant:"


def test_command_line():
    tokenizer = _tokenizer()
    try:
        load_prompt_set(["code"])
    except OSError:
        raise Skipped("code prompts not available offline")
    with tempfile.TemporaryDirectory() as tmp:
        model = tiny_llama(1, vocab_size=len(tokenizer), scale=0.02)
        model.save_pretrained(tmp)
        tokenizer.save_pretrained(tmp)
        args = {"suspect.model_name": tmp, "reference_model": tmp, "watermark.watermark_type": "textseal2",
                "watermark.secret_key": "987654", "watermark.ngram": "3", "watermark.prf": "hires", "domains": "code",
                "prompts_per_domain": "2", "generation.max_gen_len": "8", "dump_dir": f"{tmp}/out", "key_id": "test"}
        run = lambda: subprocess.run(  # noqa: E731
            [sys.executable, "-m", distillation_audit.__name__] + [x for k, v in args.items() for x in (f"--{k}", v)],
            check=True, capture_output=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        run()
        text = open(os.path.join(tmp, "out", "audit.json")).read()
        report = json.loads(text)
        assert report["n_texts"] == 2 and report["domains"]["code"]["n_texts"] == 2 and "987654" not in text
        tokenizer.save_pretrained(f"{tmp}/tokenizer")  # other schemes read the reference's tokenizer, not its weights
        args.update({"reference_model": f"{tmp}/tokenizer", "watermark.watermark_type": "gumbelmax"})
        run()
        assert json.load(open(os.path.join(tmp, "out", "audit.json")))["n_texts"] == 2


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed, skipped = 0, 0
    print("Running distillation audit unit tests...")
    for t in tests:
        try:
            t()
            print(f"  ✓ {t.__name__}")
        except Skipped as e:
            skipped += 1
            print(f"  - {t.__name__}: SKIPPED ({e})")
        except AssertionError as e:
            failed += 1
            print(f"  ✗ {t.__name__}: {e}")
    print()
    if failed:
        print(f"✗ {failed}/{len(tests)} distillation audit tests failed")
        return 1
    print(f"✓ {len(tests) - skipped} distillation audit tests passed, {skipped} SKIPPED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
