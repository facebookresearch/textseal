# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Offline calibration test for TextSealDetector's entropy-weighted global p-value.

Scores random token sequences with random per-token entropies through
``TextSealDetector._score_text`` (no model, no network), and checks that
unwatermarked text falls below a threshold no more often than the threshold says.

Run directly:    python tests/test_global_detection_calibration.py
Run via pytest:  pytest tests/test_global_detection_calibration.py
"""

import numpy as np

from textseal.watermarking.config import WatermarkConfig
from textseal.watermarking.detector import TextSealDetector


def test_entropy_weighted_p_value_keeps_the_false_positive_rate():
    detector = TextSealDetector(tokenizer=None, wm_config=WatermarkConfig(watermark_type="textseal"))
    rng = np.random.default_rng(0)
    threshold, n_texts, n_tokens = 0.05, 3000, 101
    p_values = []
    for _ in range(n_texts):
        token_ids = rng.integers(0, 100_000, n_tokens).tolist()
        entropies = rng.uniform(0.0, 5.0, n_tokens - 1).tolist()
        result = detector._score_text(token_ids, entropies)
        assert result["entropy_weighted"]
        p_values.append(result["p_value"])

    false_positive_rate = np.mean(np.array(p_values) < threshold)
    # min(p_weighted, p_unweighted) without correction flags about 7% here.
    assert false_positive_rate <= threshold + 0.006, false_positive_rate


if __name__ == "__main__":
    test_entropy_weighted_p_value_keeps_the_false_positive_rate()
    print("ok")
