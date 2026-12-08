# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Generate a watermarked teacher's distillation traces.

run_experiment.py calls it in three phases: clean (--method control: unwatermarked traces that train θ_ref),
wm_train (traces under a student's key k*, which distill_student.py trains on) and wm_bank (traces under every
candidate key on held-out prompts, which build the bank ξ_k and the baseline's φ corpora). All calls use the same
teacher and sampling settings, so ξ_k describes the kind of text the students learned from, and every decoy key is
generated exactly like k*, as the rank test requires.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Room for a complete reasoning trace: a trace cut off before </think> fails the reasoning filter.
MAX_NEW_TOKENS = 8192
# No repetition penalty; suspects and clean models are also sampled without one (detector/query_suspect.py).
REPETITION_PENALTY = 1.0


def main(argv=None) -> int:
    """Write one trace file, resuming after the last complete row of an interrupted run."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--key", type=int, required=True, help="the watermark key k*")
    ap.add_argument("--method", default="textseal", choices=["textseal", "control"])
    ap.add_argument("--ngram", type=int, default=3, help="PRF context window")
    ap.add_argument(
        "--gumbel-val", type=float, default=0.1, help="TextSeal alpha, the dual-key mixing weight. 0.1 is locked."
    )
    ap.add_argument(
        "--gamma", type=float, default=0.5, help="retained for artifact compatibility; inert for TextSeal/control"
    )
    ap.add_argument("--dataset", default="", help="prompt corpus; required with --prompts-file")
    ap.add_argument("--split", default="train")
    ap.add_argument(
        "--max-examples", type=int, default=5000, help="TRAIN prompts (idx < 5000); the detector uses idx >= 5000"
    )
    ap.add_argument("--prompts-file", default="", help="override the dataset with a JSONL")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-from", type=int, default=0)
    ap.add_argument("--expect-rows", type=int, default=0, help="required output rows; 0 accepts any non-empty file")
    args = ap.parse_args(argv)

    # The dataset selects the system prompt and is recorded in the metadata; a prompts file does not name it.
    if args.prompts_file and not args.dataset:
        raise SystemExit("--dataset is required with --prompts-file")
    if not args.dataset:
        args.dataset = "openr1math"

    if args.max_new_tokens != MAX_NEW_TOKENS:
        logger.warning("max_new_tokens=%d differs from default %d", args.max_new_tokens, MAX_NEW_TOKENS)
    # A killed or requeued job leaves a short file, possibly ending in a partial row. A complete file is kept as is;
    # otherwise the complete rows are kept and generation resumes after them.
    if args.out.exists() and args.out.stat().st_size > 0 and not args.resume_from:
        have, last = 0, b""
        with open(args.out, "rb") as fh:
            for ln in fh:
                if ln.strip():
                    have, last = have + 1, ln
        try:
            json.loads(last)
            tail_ok = True
        except ValueError:  # killed mid-write: repaired below
            tail_ok = False
        if tail_ok and (not args.expect_rows or have >= args.expect_rows):
            logger.info("[skip] traces already generated: %s (%d rows)", args.out, have)
            return 0
        good = []
        with open(args.out, "r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    json.loads(ln)
                except ValueError:
                    break  # a partial tail; everything after is suspect
                good.append(ln)
        if len(good) < have:
            logger.warning("[resume] dropping %d unparseable trailing line(s) from %s", have - len(good), args.out)
        if not good:
            logger.warning(
                "[regen] %s has %d/%d rows but none parse — starting over.", args.out, have, args.expect_rows
            )
            args.out.unlink()
        else:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write("\n".join(good) + "\n")
            args.resume_from = len(good)
            logger.warning(
                "[resume] %s has %d/%d rows; continuing at row %d", args.out, len(good), args.expect_rows, len(good)
            )

    # Imported only now, so the checks above, including the skip path, do not load vLLM or torch.
    from .._prf import DUAL_KEY_OFFSET
    from ..standalone.config import GenerationConfig, ModelSpec
    from ..standalone.generate_vllm import run_stage1_vllm

    teacher = ModelSpec(name=args.teacher)
    # TextSeal mixes two PRF keys: k* for a token with probability gumbel_val, k* + DUAL_KEY_OFFSET otherwise.
    # The detectors derive the second key the same way, so k* alone names the watermark.
    cfg = GenerationConfig(
        dataset=args.dataset,
        split=args.split,
        max_examples=args.max_examples,
        teacher=teacher,
        method=args.method,
        secret_key=args.key,
        secret_key_b=args.key + DUAL_KEY_OFFSET,  # TextSeal's second key, derived from k*
        ngram=args.ngram,
        gumbel_val=args.gumbel_val,
        gamma=args.gamma,
        temperature=args.temperature,
        # Fixed; detector/query_suspect.py samples suspects and clean models with the same top_p.
        top_p=0.95,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=REPETITION_PENALTY,
        seed=args.seed,
        prompts_file=args.prompts_file or None,
        output_jsonl=args.out,
        metadata_path=args.out.with_suffix(".metadata.json"),
    )
    out = run_stage1_vllm(cfg, tp_size=args.tp_size, resume_from=args.resume_from)
    n = sum(1 for ln in open(out, encoding="utf-8") if ln.strip())
    logger.info("key %d / %s ng%d: %d traces → %s", args.key, args.method, args.ngram, n, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
