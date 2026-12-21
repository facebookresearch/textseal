# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Unit tests for TextSeal2's centred test (TextSeal2Detector with a model) on tiny CPU models.

The test is checked against saved values of the reference centred code (tests/fixtures/textseal2.json), for null
calibration, on generated text and in the post-hoc evaluation.

Run directly:    python tests/test_textseal2.py
"""

import json
import math
import os
from dataclasses import replace

import numpy as np
import torch
from scipy import stats

from tests.tiny import IntTokenizer, random_text, random_topk, tiny_llama
from textseal.watermarking.config import EvaluationConfig, WatermarkConfig
from textseal.watermarking.detector import TextSeal2Detector, _next_token_topk, build_detector
from textseal.watermarking.evaluation import WatermarkEvaluator
from textseal.watermarking.generator import build_generator

TOK = IntTokenizer()
CFG = WatermarkConfig(watermark_type="textseal2", secret_key=852774, ngram=3, rho=0.9, prf="hires")
FIXTURES = json.load(open(os.path.join(os.path.dirname(__file__), "fixtures", "textseal2.json")))


def centred_inputs():
    """Texts with repeated windows and random top-k features."""
    rng = np.random.default_rng(1)
    out = []
    for i in range(8):
        ids = random_text(rng, 120, 10 if i % 2 else 64, 20 * (i % 3))
        out.append((ids, *random_topk(rng, ids, 64)))
    return out


def test_centred_test_matches_reference():
    detector = TextSeal2Detector(TOK, CFG)
    for (ids, top_ids, top_probs), ref in zip(centred_inputs(), FIXTURES["centred"]):
        for scoring_method in ("v2", "v1"):
            result = detector.centred_test(ids, top_ids, top_probs, scoring_method)
            assert math.isclose(result["z_score"], ref[scoring_method], rel_tol=1e-9, abs_tol=1e-12)


def test_centred_null_is_calibrated():
    """Random texts with repeated windows and random keys: the p-values are uniform."""
    rng = np.random.default_rng(2)
    p_values = {"v2": [], "v1": [], "none": []}
    for _ in range(300):
        detector = TextSeal2Detector(TOK, replace(CFG, secret_key=int(rng.integers(10**6))))
        ids = random_text(rng, 80, 20, 30)
        top_ids, top_probs = random_topk(rng, ids, 20)
        for scoring_method, p in p_values.items():
            p.append(detector.centred_test(ids, top_ids, top_probs, scoring_method)["p_value"])
    assert all(stats.kstest(p, "uniform").pvalue > 1e-3 for p in p_values.values())


def test_generated_text_is_detected_and_unwatermarked_text_is_not():
    model = tiny_llama(0)
    torch.manual_seed(0)
    prompts = [TOK.decode([1, 2, 3, k]) for k in range(4)]
    texts = build_generator(model, TOK, CFG).generate(prompts, max_gen_len=100, temperature=1.0, top_p=0.95)
    clean = build_generator(model, TOK, replace(CFG, rho=0.0)).generate(prompts, max_gen_len=100, temperature=1.0)
    for with_model, method in ((model, "centred"), (None, "native")):
        detector = build_detector(TOK, CFG, with_model)
        assert all(detector.detect(text)["method"] == method and detector.detect(text)["p_value"] < 1e-3 for text in texts)
        assert np.mean([detector.detect(text)["p_value"] for text in clean]) > 0.05
        assert all(detector.detect(text)["p_value"] == 1.0 for text in ("", "5", "5 6", "5 6 7"))  # nothing to score


def test_posthoc_evaluation_uses_the_centred_test():
    model = tiny_llama(0)
    torch.manual_seed(0)
    text = build_generator(model, TOK, CFG).generate([TOK.decode([1, 2, 3])], max_gen_len=80, temperature=1.0)[0]
    evaluator = WatermarkEvaluator(EvaluationConfig(enable_semantic_similarity=False, enable_rouge=False, enable_bleu=False))
    detector = build_detector(TOK, CFG, model)
    result = evaluator.evaluate_watermark(text, detector, "textseal2", scoring_method="v2")
    centred = detector.detect(text, "v2")
    assert result["method"] == "centred" and result["det"] and result["toks_scored"] == centred["n_tokens"]
    assert math.isclose(result["p_value"], centred["p_value"]) and math.isclose(result["z_score"], centred["z_score"])
    native = evaluator.evaluate_watermark(text, build_detector(TOK, CFG), "textseal2", scoring_method="v2")
    assert result["score"] == native["score"] and result["fused"] == native["fused"]  # unchanged by the centred test
    assert set(build_detector(TOK, CFG).detect(text)) == set(centred) - {"z_score"}


def test_next_token_topk_matches_a_full_forward():
    model, lengths = tiny_llama(0), []
    model.register_forward_pre_hook(lambda module, args: lengths.append(args[0].shape[1]))
    ids = random_text(np.random.default_rng(3), 100, 64)
    top_ids, top_probs = _next_token_topk(model, ids[10:], ids[:10], k=4)
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor([ids])).logits[0].double(), -1)[9:-1]
    assert lengths[0] == 99 and np.allclose(top_probs, probs.topk(4, -1).values.numpy(), atol=1e-6)
    assert np.isnan(_next_token_topk(model, ids, k=4)[1][0]).all() and not len(_next_token_topk(model, [], k=4)[0])


def test_default_prefix_ids_closes_think_for_chat_and_reasoning_tokenizers():
    from textseal.watermarking.detector import DistillationDetector, _close_unclosed_think, _default_prefix_ids

    class _ChatTok(IntTokenizer):
        chat_template = "dummy"

        def __init__(self, supports_thinking_kwarg: bool):
            super().__init__()
            self._supports = supports_thinking_kwarg
            self._vocab = {}

        def _id(self, tok: str) -> int:
            return self._vocab.setdefault(tok, 10 + len(self._vocab))

        def encode(self, text, **kwargs):
            return [int(w) if w.isdigit() else self._id(w) for w in text.split()]

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            if not self._supports and "enable_thinking" in kwargs:
                raise TypeError("unexpected keyword argument 'enable_thinking'")
            base = f"<|user|> {messages[0]['content']} <|end|>"
            if not add_generation_prompt:
                return base
            if self._supports and not kwargs.get("enable_thinking", False):
                return base + " <|assistant|> <think> </think>"
            return base + " <|assistant|> <think>"

    # 1) Qwen3/3.5-style tokenizer supporting enable_thinking=False
    qwen_tok = _ChatTok(supports_thinking_kwarg=True)
    assert _default_prefix_ids(qwen_tok) == qwen_tok.encode("<|assistant|> <think> </think>")
    assert _default_prefix_ids(qwen_tok, enable_thinking=True) == qwen_tok.encode("<|assistant|> <think>")
    assert _default_prefix_ids(qwen_tok, prompt="42") == qwen_tok.encode("<|user|> 42 <|end|> <|assistant|> <think> </think>")

    # 2) DeepSeek-R1-Distill-style tokenizer (no enable_thinking kwarg; always opens <think>)
    r1_tok = _ChatTok(supports_thinking_kwarg=False)
    assert _default_prefix_ids(r1_tok) == r1_tok.encode("<|assistant|> <think>\n</think>\n")
    assert _default_prefix_ids(r1_tok, enable_thinking=True) == r1_tok.encode("<|assistant|> <think>")
    assert _close_unclosed_think("<|assistant|><think>\n") == "<|assistant|><think>\n</think>\n"
    assert _close_unclosed_think("<|assistant|><think>\n</think>\n") == "<|assistant|><think>\n</think>\n"
    # User quoting </think> still closes trailing <think>; user mentioning <think> in non-thinking prompt is untouched
    assert _close_unclosed_think("<|user|> quote </think> <|assistant|><think>\n").endswith("</think>\n")
    assert _close_unclosed_think("<|user|> mention <think> <|assistant|>\n") == "<|user|> mention <think> <|assistant|>\n"

    # 3) TextSeal2Detector.detect & DistillationDetector.reference_features forward the prefix without polluting prompt_ids
    model = tiny_llama(0)
    seen_lens = []
    model.register_forward_pre_hook(lambda m, args: seen_lens.append(args[0].shape[1]))
    det = build_detector(qwen_tok, CFG, model)
    det.detect("1 2 3 4 5 6 7 8")
    det.detect("1 2 3 4 5 6 7 8", prompt="9 10")
    assert seen_lens[0] == len(_default_prefix_ids(qwen_tok)) + 7
    assert seen_lens[1] == len(_default_prefix_ids(qwen_tok, prompt="9 10")) + 7

    dd = DistillationDetector(r1_tok, CFG, reference_model=model)
    dd.reference_features(["1 2 3 4 5 6"])
    raw_prompt = "<|user|> 9 <|end|> <|assistant|> <think>"
    _, _, returned_pids = dd.reference_features(["1 2 3 4 5 6"], prompts=[raw_prompt])
    assert returned_pids[0] == r1_tok.encode(raw_prompt)  # synthetic </think> must not pollute prompt_ids
    assert seen_lens[2] == len(_default_prefix_ids(r1_tok)) + 5
    assert seen_lens[3] == len(r1_tok.encode(raw_prompt + "\n</think>\n")) + 5

    # 4) Entropy-weighted detectors (TextSealDetector & WmDetector base) also prepend the default prefix!
    ts1_det = build_detector(qwen_tok, WatermarkConfig(watermark_type="textseal", secret_key=852774, ngram=3), model)
    ent_single = ts1_det._compute_entropies([1, 2, 3, 4, 5, 6])
    ent_batch = ts1_det._compute_entropies_batch([[1, 2, 3, 4, 5, 6]])[0]
    assert len(ent_single) == 5 and len(ent_batch) == 5 and np.allclose(ent_single, ent_batch, atol=1e-5)
    assert seen_lens[4] == len(_default_prefix_ids(qwen_tok)) + 5
    assert seen_lens[5] == len(_default_prefix_ids(qwen_tok)) + 6
    ent_base = det.compute_token_entropies([1, 2, 3, 4, 5, 6])
    assert len(ent_base) == 5 and seen_lens[6] == len(_default_prefix_ids(qwen_tok)) + 5


def test_generator_unwatermarked_prefix_buffer():
    """First `ngram` generated tokens must be unwatermarked (key-independent), work on <ngram-token prompts, and survive in-place logit bias."""
    model = tiny_llama(0)
    prompt = [TOK.decode([1, 2, 3, 4])]
    for cfg_a, cfg_b in [
        (replace(CFG, secret_key=111, repeated_windows="skip"), replace(CFG, secret_key=999, repeated_windows="skip")),
        (replace(CFG, secret_key=111, repeated_windows="reuse"), replace(CFG, secret_key=999, repeated_windows="reuse")),
        (WatermarkConfig(watermark_type="textseal", secret_key=111, ngram=3, mixing_alpha=0.5, repeated_windows="per_key"),
         WatermarkConfig(watermark_type="textseal", secret_key=999, ngram=3, mixing_alpha=0.5, repeated_windows="per_key")),
        (WatermarkConfig(watermark_type="greenlist", secret_key=111, ngram=3, delta=10.0),
         WatermarkConfig(watermark_type="greenlist", secret_key=999, ngram=3, delta=10.0)),
    ]:
        torch.manual_seed(123)
        ids_a = build_generator(model, TOK, cfg_a).generate(prompt, max_gen_len=12, temperature=1.0, top_p=0.95, return_ids=True)[0]
        torch.manual_seed(123)
        ids_b = build_generator(model, TOK, cfg_b).generate(prompt, max_gen_len=12, temperature=1.0, top_p=0.95, return_ids=True)[0]
        assert ids_a[:3] == ids_b[:3], f"First 3 tokens differed across keys for {cfg_a.watermark_type}/{cfg_a.repeated_windows}"
    # 1-token prompt (< ngram=3) must not crash TextSeal2 hires PRF while buffered!
    torch.manual_seed(7)
    short_ids = build_generator(model, TOK, CFG).generate([TOK.decode([5])], max_gen_len=8, temperature=1.0, top_p=0.95, return_ids=True)[0]
    assert len(short_ids) == 8
    # Greedy decoding (temperature=0) must also use raw argmax during buffer (no greenlist bias)
    g_clean = build_generator(model, TOK, WatermarkConfig(watermark_type="none", ngram=3)).generate(prompt, max_gen_len=6, temperature=0.0, return_ids=True)[0]
    g_green = build_generator(model, TOK, WatermarkConfig(watermark_type="greenlist", secret_key=111, ngram=3, delta=20.0)).generate(prompt, max_gen_len=6, temperature=0.0, return_ids=True)[0]
    assert g_clean[:3] == g_green[:3]


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    print("Running TextSeal2 centred test unit tests...")
    for t in tests:
        try:
            t()
            print(f"  ✓ {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  ✗ {t.__name__}: {e}")
    print()
    if failed:
        print(f"✗ {failed}/{len(tests)} TextSeal2 tests failed")
        return 1
    print(f"✓ All {len(tests)} TextSeal2 tests passed!")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_main())
