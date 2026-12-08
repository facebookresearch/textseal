# Copyright (c) Meta Platforms, Inc. and affiliates.

"""GSM8K prompts and reference solutions, the default corpus of ``Experiment`` and so of the ``smoke`` preset.

The prompts phase cuts the warm-up, adversary, and detection slices from these rows.
"""

from __future__ import annotations

from collections.abc import Iterable

from datasets import load_dataset

from .base import DatasetExample, DatasetProvider


class GSM8KProvider(DatasetProvider):
    """Rows of GSM8K (``main``): the question, and the worked solution that ends with ``#### <answer>``."""

    name = "gsm8k"

    def load(self, split: str, limit: int | None = None) -> Iterable[DatasetExample]:
        """Yield the first ``limit`` rows of ``split`` (all rows when ``limit`` is ``None``)."""
        dataset = load_dataset("gsm8k", "main", split=split)
        total = len(dataset)
        max_rows = min(total, limit) if limit is not None else total
        for idx in range(max_rows):
            row = dataset[int(idx)]
            yield DatasetExample(prompt=row["question"].strip(), solution=row["answer"].strip())


__all__ = ["GSM8KProvider"]
