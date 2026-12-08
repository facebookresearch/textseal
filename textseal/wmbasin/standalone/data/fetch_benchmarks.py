# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build the optional local MMLU JSONL used by out-of-domain runs.

Writes the shuffled MMLU test split to ``<assets>/benchmarks/mmlu/mmlu.chunk.0.jsonl``. ``BenchmarkJSONLProvider``
reads that file when it exists; otherwise it loads the rows this script writes by default, in the same order, from the
Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .benchmark_jsonl import _find_assets_root

# Benchmark name -> (Hub repo, config, split).
SOURCES: dict[str, tuple[str, str | None, str]] = {
    "mmlu": ("cais/mmlu", "all", "test"),
}


def _rows(name: str, limit: int, seed: int) -> list[dict]:
    """Return a benchmark's rows shuffled with ``seed``, the first ``limit`` of them (all when 0).

    ``BenchmarkJSONLProvider`` reads the Hub through this function too, so both see the rows in the same order.
    """
    from datasets import load_dataset

    repo, config, split = SOURCES[name]
    ds = load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
    rows = [dict(ds[int(i)]) for i in range(len(ds))]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:limit] if limit else rows


def write_benchmark(name: str, out_root: Path, limit: int, seed: int) -> int:
    """Write a benchmark's rows to ``<out_root>/<name>/<name>.chunk.0.jsonl`` and return the row count."""
    rows = _rows(name, limit, seed)
    d = out_root / name
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.chunk.0.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"  {name:<16} {len(rows):>6} rows -> {path}")
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=None, help="assets root to write under (default: the one the reader resolves)")
    ap.add_argument(
        "--only",
        nargs="*",
        choices=sorted(SOURCES),
        default=sorted(SOURCES),
        help="dataset to fetch (the release supports mmlu)",
    )
    ap.add_argument("--limit", type=int, default=0, help="rows per benchmark; 0 = every row (default needs 7854)")
    ap.add_argument("--seed", type=int, default=42, help="shuffle seed (default: 42)")
    args = ap.parse_args(argv)

    out_root = Path(args.out_dir) if args.out_dir else _find_assets_root()
    out_root = out_root / "benchmarks"
    print(f"writing to {out_root}")
    total = 0
    for name in args.only:
        total += write_benchmark(name, out_root, args.limit, args.seed)
    print(f"done: {total} rows across {len(args.only)} benchmark(s)")
    print("use --detect-dataset benchmark:mmlu")
    return 0


if __name__ == "__main__":
    sys.exit(main())
