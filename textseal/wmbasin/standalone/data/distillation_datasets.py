# Copyright (c) Meta Platforms, Inc. and affiliates.

"""OpenR1-Math prompts and reference answers, the corpus of the ``default`` preset.

The prompts phase cuts the warm-up, adversary, and detection slices from these rows.
"""

from __future__ import annotations

from collections.abc import Iterable

from datasets import load_dataset

from .base import DatasetExample, DatasetProvider


class OpenR1MathProvider(DatasetProvider):
    """Rows of ``open-r1/OpenR1-Math-220k``: the problem is the prompt, and the final answer is the solution."""

    name = "openr1math"

    def _iter_rows(self, split: str, limit: int | None) -> Iterable[dict]:
        """Yield raw rows: a slice with some headroom when ``limit`` is set, else the streamed split."""
        if limit is not None:
            # Headroom for rows that load() skips because their problem is empty.
            fetch = min(limit + 50, limit * 2)
            ds = load_dataset(
                "open-r1/OpenR1-Math-220k",
                split=f"{split}[:{fetch}]",
            )
            for idx in range(len(ds)):
                yield ds[int(idx)]
            return
        yield from load_dataset("open-r1/OpenR1-Math-220k", split=split, streaming=True)

    def load(self, split: str = "train", limit: int | None = None) -> Iterable[DatasetExample]:
        """Yield up to ``limit`` examples, skipping rows with an empty problem."""
        count = 0
        for row in self._iter_rows(split, limit):
            if limit is not None and count >= limit:
                break
            prompt = (row.get("problem") or "").strip()
            if not prompt:
                continue
            answer = row.get("answer")
            solution = str(answer).strip() if answer is not None else None
            yield DatasetExample(prompt=prompt, solution=solution)
            count += 1


__all__ = ["OpenR1MathProvider"]
