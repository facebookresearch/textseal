# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Unit tests for distillation detection (DistillationDetector) on synthetic answers and tiny CPU models.

TextSeal p-values are checked against saved values of the reference implementation (tests/fixtures/distillation.json),
repeated answers for exact pooling, the null over random keys for every scheme, and trigram students of tiny
watermarked teachers.

Run directly:    python tests/test_distillation.py
"""

import json
import math
import os
from dataclasses import replace

import numpy as np
import torch
from scipy import special

from tests.tiny import IntTokenizer, random_topk, tiny_llama
from textseal.watermarking.config import WatermarkConfig
from textseal.watermarking.core import keyed_uniform
from textseal.watermarking.detector import DistillationDetector, TextSealDistillationDetector, _cells, _gaussian_test
from textseal.watermarking.generator import build_generator

TOK = IntTokenizer()
V = 1000
TS2 = WatermarkConfig(watermark_type="textseal2", secret_key=852774, ngram=3, rho=0.9, prf="hires")
TS1 = WatermarkConfig(watermark_type="textseal", secret_key=852774, ngram=3, mixing_alpha=0.1)
GUMBEL = WatermarkConfig(watermark_type="gumbelmax", secret_key=852774, ngram=3)
GREEN = WatermarkConfig(watermark_type="greenlist", secret_key=852774, ngram=3, delta=4.0)
FIXTURES = json.load(open(os.path.join(os.path.dirname(__file__), "fixtures", "distillation.json")))
KEYS = [852774, 1001, 2024, 31337]


def synthetic_answers(rng, n_answers=40, length=80, shared=6):
    """Answers sharing phrases (cells repeat across answers), with reference features and overlapping prompts."""
    phrases = [rng.integers(0, V, 10).tolist() for _ in range(shared)]
    answers, features, prompts = [], [], []
    for _ in range(n_answers):
        ids = rng.integers(0, V, length).tolist()
        start = int(rng.integers(0, length - 10))
        ids[start:start + 10] = phrases[int(rng.integers(shared))]
        answers.append(ids)
        features.append(random_topk(rng, ids, V))
        prompts.append(rng.integers(0, V, 12).tolist() + ids[5:9])
    return answers, features, prompts


def planted_answers(rng, wm_config, n_answers=30, length=60, strength=0.25):
    """A crude watermarked student: at a share of positions the token is the best of 8 candidates under the keys."""
    alpha = wm_config.mixing_alpha if wm_config.watermark_type == "textseal" else 0.5
    answers = []
    for _ in range(n_answers):
        ids = rng.integers(0, V, 3).tolist()
        for _ in range(length):
            candidates = rng.integers(0, V, 8)
            if rng.random() < strength:
                w, x = torch.tensor([ids[-3:]]), torch.from_numpy(candidates)[None]
                g_a, g_b = (special.ndtri(keyed_uniform(w, x, key, wm_config.prf)[0].numpy().clip(1e-9, 1 - 1e-9))
                            for key in (wm_config.key_a, wm_config.key_b))
                ids.append(int(candidates[np.argmax(alpha * g_a + (1 - alpha) * g_b)]))
            else:
                ids.append(int(candidates[0]))
        answers.append(ids)
    return answers


def reference_inputs(seed, wm_config):
    """The answers, features and prompts of test_matches_reference."""
    rng = np.random.default_rng(seed)
    loops = [rng.integers(0, V, 21).tolist() * 3 for _ in range(4)]  # windows repeated within an answer
    answers = planted_answers(rng, wm_config) * 2 + synthetic_answers(rng, 10, 63)[0] + loops
    _, features, prompts = synthetic_answers(rng, len(answers), 63)
    return answers, features, prompts


def test_matches_reference():
    for name, cfg in (("textseal2", TS2), ("textseal2_skip", replace(TS2, repeated_windows="skip")), ("textseal", TS1)):
        inputs, ref = reference_inputs(1, cfg), FIXTURES[name]
        for key, (z_ref, log10_p_ref) in zip(KEYS, ref["keys"]):
            result = DistillationDetector(TOK, replace(cfg, secret_key=key)).detect_tokens(*inputs)
            assert result["n_tokens"] == ref["n_tokens"]
            assert math.isclose(result["z_score"], z_ref, rel_tol=1e-9, abs_tol=1e-12)
            assert math.isclose(result["log10_p_value"], log10_p_ref, rel_tol=1e-9, abs_tol=1e-12)


def test_repeated_answers_pool_exactly():
    answers, features, _ = synthetic_answers(np.random.default_rng(2), 10, 50)
    for cfg in (TS2, TS1):
        detector = DistillationDetector(TOK, cfg)
        once = detector.detect_tokens(answers, features)
        for k in (2, 5):  # the same draws with k times the weight: the same p-value
            assert math.isclose(detector.detect_tokens(answers * k, features * k)["log10_p_value"],
                                once["log10_p_value"], rel_tol=1e-9, abs_tol=1e-12)


def test_null_is_calibrated_over_random_keys():
    rng = np.random.default_rng(5)
    answers, features, _ = synthetic_answers(rng, 30, 60)
    cells = [_cells(np.asarray(ids), *f, 3, np.arange(3, len(ids))) for ids, f in zip(answers, features)]
    cells, weights = map(np.concatenate, zip(*cells))
    for cfg in (TS2, TS1):
        p = np.array([10 ** _gaussian_test(cells, weights, replace(cfg, secret_key=int(k)))[0]
                      for k in rng.integers(0, 10**9, 1000)])
        for alpha in (0.2, 0.05, 0.01):
            assert abs((p <= alpha).mean() - alpha) < 4 * math.sqrt(alpha * (1 - alpha) / len(p)) + 0.002


def test_cells_the_13bit_prf_hashes_alike_are_one_draw():
    windows = torch.tensor([[16, 0, 19], [0, 35, 0]])  # equal _weighted_sum: equal uniforms under every key
    for key in (1, 852774, 865119):
        u = keyed_uniform(windows, torch.tensor([[5], [5]]), key)
        assert u[0, 0] == u[1, 0]
    cells = np.array([[16, 0, 19, 5], [0, 35, 0, 5]])
    for key in (1, 852774):
        z_pair = _gaussian_test(cells, np.ones(2), replace(TS1, secret_key=key))[1]
        assert math.isclose(z_pair, _gaussian_test(cells[:1], np.array([2.0]), replace(TS1, secret_key=key))[1])


def test_other_schemes_null_is_calibrated_over_random_keys():
    """Answers sharing phrases: the scheme's dedup over all answers keeps its test calibrated."""
    rng = np.random.default_rng(8)
    answers, _, prompts = synthetic_answers(rng, 12, 40)
    for cfg in (GUMBEL, GREEN):
        detectors = (DistillationDetector(TOK, replace(cfg, secret_key=int(k))) for k in rng.integers(0, 10**9, 150))
        p = np.array([detector.detect_tokens(answers, None, prompts)["p_value"] for detector in detectors])
        assert (p <= 0.05).mean() < 0.05 + 4 * math.sqrt(0.05 * 0.95 / len(p)) and (p <= 0.2).mean() > 0.1


def test_checks_and_short_answers():
    assert TextSealDistillationDetector is DistillationDetector
    for cfg in (replace(TS1, secret_key_b=852774),):
        try:
            DistillationDetector(TOK, cfg)
        except ValueError:
            continue
        raise AssertionError("invalid configuration accepted")
    answers, features, _ = synthetic_answers(np.random.default_rng(7), 3, 20)
    short = [[], [5], [5, 6], [5, 6, 7]]
    padding = [(np.zeros((len(a), 16), dtype=np.int64), np.full((len(a), 16), 0.01)) for a in short]
    for cfg in (TS2, TS1):  # answers too short to score count for nothing
        full = DistillationDetector(TOK, cfg).detect_tokens(answers, features)
        mixed = DistillationDetector(TOK, cfg).detect_tokens(answers + short, features + padding)
        assert mixed["n_tokens"] == full["n_tokens"] and math.isclose(mixed["z_score"], full["z_score"])


def trigram_student(texts, rng, n_answers, length, vocab):
    """A count-based trigram model fitted on the teacher's answers, sampled without any watermark."""
    counts = {}
    for ids in texts:
        for pos in range(3, len(ids)):
            nxt = counts.setdefault(tuple(ids[pos - 3:pos]), {})
            nxt[ids[pos]] = nxt.get(ids[pos], 0) + 1
    answers = []
    for _ in range(n_answers):
        ids = list(texts[int(rng.integers(len(texts)))][:3])
        while len(ids) < length:
            nxt = counts.get(tuple(ids[-3:]))
            if nxt is None:
                ids.append(int(rng.integers(vocab)))
            else:
                tokens, c = zip(*nxt.items())
                ids.append(int(rng.choice(tokens, p=np.asarray(c) / sum(c))))
        answers.append(ids)
    return answers


def test_detects_a_distilled_student_and_not_an_innocent_one():
    teacher = tiny_llama(0)
    prompts = [TOK.decode([1, 2, 3, k]) for k in range(64)] * 6
    for cfg in (TS2, GUMBEL, GREEN):
        torch.manual_seed(0)
        watermarked, clean = (build_generator(teacher, TOK, c).generate(prompts, max_gen_len=60, temperature=1.0)
                              for c in (cfg, replace(cfg, watermark_type="none")))
        rng = np.random.default_rng(6)
        student = trigram_student([TOK.encode(t) for t in watermarked], rng, 150, 60, 64)
        innocent = trigram_student([TOK.encode(t) for t in clean], rng, 150, 60, 64)
        detector = DistillationDetector(TOK, cfg, reference_model=teacher)
        distilled = detector.detect([TOK.decode(ids) for ids in student])
        assert distilled["log10_p_value"] < -6 and distilled["n_texts"] == 150, cfg.watermark_type
        assert detector.detect([TOK.decode(ids) for ids in innocent])["p_value"] > 1e-3, cfg.watermark_type
    result = DistillationDetector(TOK, TS2).detect(["1 2 3 4 5 6", "1 2 3 4 5 6 7"], prompts=["9 9", "2 3 4"])
    assert result["n_tokens"] == 6  # the window (2, 3, 4) of the second prompt is dropped


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    print("Running distillation detection unit tests...")
    for t in tests:
        try:
            t()
            print(f"  ✓ {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  ✗ {t.__name__}: {e}")
    print()
    if failed:
        print(f"✗ {failed}/{len(tests)} distillation detection tests failed")
        return 1
    print(f"✓ All {len(tests)} distillation detection tests passed!")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_main())
