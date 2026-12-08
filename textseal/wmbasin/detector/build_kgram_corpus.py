# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build the per-key Proposition-1 context corpus used by the baseline.

φ_k is the set of n-gram contexts in key k's held-out watermarked teacher traces. The baseline scores only suspect
positions whose context is in φ_k and not in that row's prompt: φ_k stands in for the contexts of the teacher text
a student is distilled on, so the filter keeps the positions where a student could have learned key k's bias. The
baseline phase builds φ_k for every candidate key from the same number of that key's traces, so the rank test
treats all keys alike.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def kgrams(rows, tokenizer, ngram: int) -> set[tuple[int, ...]]:
    """Return pre-target contexts, preferring stored teacher token IDs.

    Stored token_ids are the tokens the teacher sampled, which its watermark saw; re-tokenizing the decoded text
    can split it differently. Rows without token_ids, and bare strings, are tokenized with tokenizer.
    """
    out: set[tuple[int, ...]] = set()
    for row in rows:
        ids = None
        if isinstance(row, dict):
            ids = row.get("token_ids") or None
            if ids is None:
                resp = row.get("response") or ""
                ids = tokenizer(resp, add_special_tokens=False)["input_ids"] if resp else []
        elif row:
            ids = tokenizer(row, add_special_tokens=False)["input_ids"]
        # The ngram tokens before each target, the same contexts detect_open_weight forms.
        for j in range(ngram, len(ids or [])):
            out.add(tuple(ids[j - ngram : j]))
    return out


def build_corpus(pool: Path, out: Path, tokenizer, ngram: int, skip: int, n: int = 5000) -> int:
    """Write φ after skipping any adversary-training prefix of the pool.

    Requires exactly n usable rows, so every key's corpus has the same budget, and records the source hash and
    budget that run_experiment checks before reusing the file. Returns the number of contexts.
    """
    responses, used = [], 0
    with open(pool, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i < skip:
                continue
            if used >= n:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("token_ids") or row.get("response"):
                responses.append(row)
                used += 1
    if not responses:
        raise SystemExit(f"{pool}: no rows after skip={skip}")
    if used != n:
        raise SystemExit(
            f"{pool}: only {used}/{n} usable rows available for phi after skip={skip}; "
            "refusing to label an underfilled corpus with the requested budget"
        )

    corpus = kgrams(responses, tokenizer, ngram)
    source_hash = hashlib.sha256()
    with open(pool, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            source_hash.update(chunk)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ngram": ngram,
        "corpus": [list(c) for c in sorted(corpus)],
        "source": str(pool),
        "source_sha256": source_hash.hexdigest(),
        "skip": int(skip),
        "n_requested": int(n),
        "n_used": int(used),
        "tokenizer": str(getattr(tokenizer, "name_or_path", "")),
    }
    # Atomic write, so an interrupted task never leaves a partial corpus.
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, out)
    logger.info("%d %d-gram contexts from %d held-out traces (skip=%d) → %s", len(corpus), ngram, used, skip, out)
    return len(corpus)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pool", required=True, type=Path, help="teacher trace JSONL")
    ap.add_argument("--skip", type=int, required=True, help="leading rows to skip")
    ap.add_argument("--n", type=int, default=5000, help="held-out rows to use")
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--tokenizer", required=True, help="the TEACHER's tokenizer")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    from ..standalone.config import ModelSpec
    from ..standalone.tokenization import load_tokenizer

    tok = load_tokenizer(ModelSpec(name=args.tokenizer), padding_side="right")
    build_corpus(args.pool, args.out, tok, args.ngram, args.skip, args.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
