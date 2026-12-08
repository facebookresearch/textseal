# Copyright (c) Meta Platforms, Inc. and affiliates.

"""MMLU prompts for out-of-domain detection runs (``--detect-dataset benchmark:mmlu``).

Reads the local JSONL that ``fetch_benchmarks.py`` writes when it exists, else the same shuffled rows from the Hugging
Face Hub. Each prompt is the question followed by its lettered options.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from collections.abc import Iterable

from .base import DatasetExample


def _find_assets_root() -> Path:
    """Return the assets root: ``$WMBASIN_ASSETS_DIR``, else the nearest ancestor ``assets/`` that has benchmarks.

    Otherwise return ``assets/`` in the directory that contains the package. ``fetch_benchmarks.py`` calls this too,
    so by default the writer and the reader use the same directory.
    """
    env = os.environ.get("WMBASIN_ASSETS_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "assets"
        if (candidate / "benchmarks").is_dir():
            return candidate
    return here.parents[3] / "assets"


# Resolved at import, so set WMBASIN_ASSETS_DIR before this module is imported.
_ASSETS_ROOT = _find_assets_root()


def _format_choices(row: dict) -> str:
    """Return the options as indented ``(A) option`` lines after a newline; ``""`` when the row has no option list."""
    choices = row.get("choices")
    if isinstance(choices, dict):
        choices = choices.get("text")
    if not isinstance(choices, list):
        return ""
    labels = "ABCDEFGH"
    return "\n" + "\n".join(f"  ({labels[index]}) {choice}" for index, choice in enumerate(choices))


def _extract_answer(row: dict) -> str | None:
    """Return the reference answer as option text (from an option index or a string), or ``None``."""
    choices = row.get("choices")
    if isinstance(choices, dict):
        choices = choices.get("text")
    answer = row.get("answer")
    if (
        not isinstance(answer, bool)
        and isinstance(answer, int)
        and isinstance(choices, list)
        and 0 <= answer < len(choices)
    ):
        return str(choices[answer])
    if isinstance(answer, str):
        return answer.strip()
    return None


class BenchmarkJSONLProvider:
    """MMLU provider; ``dataset_providers._get_provider`` returns it for ``mmlu`` and ``benchmark:mmlu``."""

    def __init__(self, benchmark_name: str) -> None:
        if benchmark_name != "mmlu":
            raise ValueError("Only the MMLU benchmark is supported")
        self.benchmark_name = benchmark_name
        self.name = "benchmark:mmlu"

    def _jsonl_paths(self) -> list[Path]:
        """Local MMLU files: ``mmlu.jsonl`` if present, else every ``mmlu*.jsonl`` in name order."""
        directory = _ASSETS_ROOT / "benchmarks" / "mmlu"
        exact = directory / "mmlu.jsonl"
        if exact.is_file():
            return [exact]
        return sorted(directory.glob("mmlu*.jsonl"))

    def load(self, split: str = "train", limit: int | None = None) -> Iterable[DatasetExample]:
        """Yield up to ``limit`` examples from the local files, or from the Hub when there are none.

        ``split`` is ignored: the rows are those of the local files or, without them, MMLU's shuffled test split.
        """
        paths = self._jsonl_paths()
        if not paths:
            yield from self._hf_rows(limit)
            return

        count = 0
        for path in paths:
            if limit is not None and count >= limit:
                break
            for row in self._rows(path):
                if limit is not None and count >= limit:
                    break
                count += 1
                yield row

    @staticmethod
    def _to_example(row: dict) -> DatasetExample | None:
        """Build an example from a raw row: the question plus its options, and the answer.

        Returns ``None`` when the question is missing or at most 5 characters long.
        """
        question = row.get("question")
        if not isinstance(question, str) or len(question) <= 5:
            return None
        return DatasetExample(
            prompt=question.strip() + _format_choices(row),
            solution=_extract_answer(row),
        )

    def _rows(self, path: Path) -> Iterable[DatasetExample]:
        """Yield the examples of one local JSONL file, skipping unusable rows."""
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                example = self._to_example(json.loads(line))
                if example is not None:
                    yield example

    def _hf_rows(self, limit: int | None) -> Iterable[DatasetExample]:
        """Yield up to ``limit`` examples from the Hub, for when no local file exists."""
        # The rows and order that fetch_benchmarks.py writes, so the prompts do not depend on the local file.
        from .fetch_benchmarks import _rows

        count = 0
        for row in _rows("mmlu", 0, 42):
            if limit is not None and count >= limit:
                break
            example = self._to_example(row)
            if example is None:
                continue
            count += 1
            yield example


__all__ = ["BenchmarkJSONLProvider"]
