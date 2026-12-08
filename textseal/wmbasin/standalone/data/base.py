# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Row type and provider interface of the corpus loaders.

``run_experiment.phase_prompts`` cuts the warm-up, adversary, and detection slices from a provider's rows by position.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from collections.abc import Iterable


@dataclass(slots=True)
class DatasetExample:
    """One corpus row: the question and, when known, its reference answer."""

    prompt: str
    solution: str | None = None


class DatasetProvider(Protocol):
    """Interface of a corpus loader; ``dataset_providers._get_provider`` maps corpus names to providers."""

    name: str

    def load(self, split: str, limit: int | None = None) -> Iterable[DatasetExample]:
        """Yield up to ``limit`` examples of ``split`` (all when ``None``), in a fixed order."""
        ...
