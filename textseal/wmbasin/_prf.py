# Copyright (c) Meta Platforms, Inc. and affiliates.

"""TextSeal's pseudorandom function and second key, as the watermark generator and the text detectors use them.

TextSeal's generator (``standalone/generate_vllm.py``) picks each token with these values, and the text detectors
(``standalone/trace_detect.py``, ``detector/baselines.py``) recompute them for the observed tokens, so all of them must
compute the same function. They come from ``textseal.watermarking``, which generates and detects TextSeal everywhere
else, so the two cannot drift apart; ``tests/test_prf_lock.py`` pins sample outputs.
"""

from textseal.watermarking.config import DUAL_KEY_OFFSET  # TextSeal's second key is key + DUAL_KEY_OFFSET
from textseal.watermarking.core import fast_prf_dual, prf_uniform

__all__ = ["DUAL_KEY_OFFSET", "fast_prf_dual", "prf_uniform"]
