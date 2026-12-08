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
