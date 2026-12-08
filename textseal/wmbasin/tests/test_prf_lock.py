# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Lock the watermark PRF used by the experiment."""

import importlib
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parents[1]
_PKG = _HERE.name
sys.path.insert(0, str(_HERE.parent))

_prf = importlib.import_module(f"{_PKG}._prf")
DUAL_KEY_OFFSET, prf_uniform = _prf.DUAL_KEY_OFFSET, _prf.prf_uniform


_CASES = [
    ([7], 3, 1001, 0.4605054259),
    ([7], 3, 1001 + DUAL_KEY_OFFSET, 0.2966670692),
    ([1, 2], 99, 1002, 0.2424612343),
    ([5000, 1], 40000, 1100, 0.1848370135),
    ([1, 2, 3], 10, 852774, 0.8617995381),
    ([31337, 2, 1], 65535, 1500, 0.5980954766),
    ([1, 2, 3, 4], 7, 2000, 0.7613233924),
    ([9, 9, 9, 9, 9], 9, 1001, 0.5772188902),
    ([0], 0, 1001, 0.3967769444),
    ([151642, 151643], 151644, 1099, 0.2952020466),
]


def test_prf_matches_frozen_experiment():
    for context, target, key, expected in _CASES:
        actual = prf_uniform(torch.tensor([context]), torch.tensor([target]), key).item()
        assert abs(actual - expected) < 1e-9
