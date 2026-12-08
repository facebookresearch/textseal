# Copyright (c) Meta Platforms, Inc. and affiliates.

"""JSON and JSONL file helpers.

``generate_vllm`` writes the metadata of each trace file with ``write_json``; ``finetune`` reads its training traces
with ``read_jsonl_rows``.
"""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Iterator


def write_json(path: Path, payload: dict) -> None:
    """Write ``payload`` as indented JSON with sorted keys, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Yield the object on each non-blank line; a missing file raises ``FileNotFoundError`` naming the path."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def read_jsonl_rows(path: Path) -> list[dict]:
    return list(iter_jsonl(path))
