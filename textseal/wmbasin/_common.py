# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Hashes and protocol tags shared by the pipeline steps.

It imports nothing heavy, so ``configs/experiments.py`` can read the tags without loading torch.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

# In the cached answer file names (configs/experiments.py, detector/run.py); change it when the sampling changes.
SAMPLER_TAG = "rowseed"

# Global first-seen (context, token) deduplication, the only strategy supported. A repeated pair has the same PRF
# score every time, so each distinct pair is scored once, as the analytic p-value assumes independent scores. The
# baseline records it, and run contracts refuse a result made with another rule.
DEDUP = "v2"


def sha256_file(path: str | Path) -> str:
    """sha256 of a file, read in 8 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def row_index_sha256(indices: Iterable[int]) -> str:
    """sha256 of row indices joined by commas: sidecars record it, and the steps that read them recompute it."""
    return hashlib.sha256(",".join(str(int(i)) for i in indices).encode()).hexdigest()
