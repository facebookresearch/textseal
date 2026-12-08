# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Filter teacher traces and distill a student at a fixed global batch size.

The distill phase runs it once per student key: it filters that key's wm_train traces (standalone/filter_traces.py)
and LoRA fine-tunes the student base on the kept traces (standalone/finetune.py). The student is a simulated
adversary, a model distilled from the watermarked teacher; the query phase later tests it as a suspect.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# The student's LoRA recipe. grad_accum is not passed on: main() derives it from GLOBAL_BATCH and WORLD_SIZE
# (2 is the value at 8 ranks).
RECIPE = {
    "rank": 512,
    "alpha": 512,
    "epochs": 3,
    "learning_rate": 2e-5,
    "batch_size": 1,
    "grad_accum": 2,
    "max_seq_length": 8192,
}
# Samples per optimizer step over all ranks; fixed, so the effective batch does not depend on the number of GPUs.
GLOBAL_BATCH = 16


def world_size() -> int:
    """Number of distributed ranks: WORLD_SIZE as set by a launcher such as torchrun, else 1."""
    return int(os.environ.get("WORLD_SIZE", "1"))


def resolve_grad_accum(global_batch: int = GLOBAL_BATCH, batch_size: int = 1, n_ranks: int | None = None) -> int:
    """Return the accumulation steps that make batch_size x ranks x steps equal global_batch; exit if none does."""
    n_ranks = world_size() if n_ranks is None else n_ranks
    per_step = batch_size * n_ranks
    if global_batch % per_step:
        raise SystemExit(
            f"global batch {global_batch} is not divisible by batch_size*world_size "
            f"= {batch_size}*{n_ranks} = {per_step}. Use a world size that divides "
            f"{global_batch}, or set --global-batch to a multiple of {per_step}."
        )
    return global_batch // per_step


def run_on_main_rank(fn):
    """Run ``fn`` on the global main rank only and return its result on every rank.

    Under torchrun every rank runs main(); if each one filtered, a rank could truncate the file another is already
    reading. The other ranks wait for the main rank's result, and a failure there stops them all. The process group is
    set up as the trainer would (NCCL on GPUs, its default ddp_timeout of 1800 s), and the trainer reuses it.
    """
    if world_size() == 1:
        return fn()
    import datetime

    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend, timeout=datetime.timedelta(seconds=1800))
    result, error = None, None
    if dist.get_rank() == 0:
        try:
            result = fn()
        except Exception as exc:
            error = exc
    box = [(result, None if error is None else f"{type(error).__name__}: {error}")]
    dist.broadcast_object_list(box, src=0)
    if error is not None:
        raise error
    result, message = box[0]
    if message is not None:
        raise SystemExit(f"rank 0 failed: {message}")
    return result


def main(argv=None) -> int:
    """Filter one key's traces and train its student; skip if the student's adapter already exists."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--traces", required=True, type=Path, help="watermarked teacher traces")
    ap.add_argument("--student-model", required=True)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--dataset-type", default="math", choices=["math", "mcq"])
    ap.add_argument("--no-filter", action="store_true", help="skip quality filtering")
    ap.add_argument(
        "--filter-level",
        default="reasoning",
        choices=["reasoning", "basic"],
        help="'reasoning' needs </think> + boxed + correct answer (R1-style "
        "teacher); 'basic' only checks repetition and length, for a "
        "teacher that is not a reasoning model",
    )
    ap.add_argument(
        "--filter-min-chars", type=int, default=0, help="reject responses shorter than this (0 = no length check)"
    )
    ap.add_argument("--train-size", type=int, default=0, help="0 = every filtered trace")
    ap.add_argument("--epochs", type=float, default=RECIPE["epochs"])
    ap.add_argument("--rank", type=int, default=RECIPE["rank"])
    ap.add_argument("--learning-rate", type=float, default=RECIPE["learning_rate"])
    ap.add_argument(
        "--grad-accum", type=int, default=None, help="override accumulation derived from global batch and WORLD_SIZE"
    )
    ap.add_argument(
        "--global-batch", type=int, default=GLOBAL_BATCH, help=f"global batch size (default: {GLOBAL_BATCH})"
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    n_ranks = world_size()
    derived = resolve_grad_accum(args.global_batch, RECIPE["batch_size"], n_ranks)
    grad_accum = args.grad_accum if args.grad_accum is not None else derived
    got = RECIPE["batch_size"] * grad_accum * n_ranks
    logger.info(
        "[batch] bs=%d x grad_accum=%d x world_size=%d = global batch %d (target %d)",
        RECIPE["batch_size"],
        grad_accum,
        n_ranks,
        got,
        args.global_batch,
    )
    if got != args.global_batch:
        logger.warning(
            "global batch %d does not match requested %d; derived grad_accum=%d", got, args.global_batch, derived
        )
    # A saved adapter means the student is finished, for example when a requeued job runs again.
    _adapter = args.output_dir / "adapter_model.safetensors"
    if _adapter.is_file() and _adapter.stat().st_size > 0:
        logger.info("[done] student already trained → %s", args.output_dir)
        return 0

    if args.no_filter:
        logger.warning("filtering SKIPPED — truncated and degenerate traces will be trained on")
        train_traces = args.traces
    else:
        from ..standalone.filter_traces import filter_traces

        train_traces = args.output_dir / "traces_filtered.jsonl"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        st = run_on_main_rank(
            lambda: filter_traces(
                args.traces,
                train_traces,
                dataset_type=args.dataset_type,
                level=args.filter_level,
                min_chars=args.filter_min_chars,
            )
        )
        if st["passed"] == 0:
            raise SystemExit(f"filter rejected all {st['total']} traces: {st['per_filter']}")
        logger.info("filter[%s]: %d/%d kept (%s)", args.filter_level, st["passed"], st["total"], st["per_filter"])

    # Fine-tune in this process with standalone/finetune.py: LoRA on the attention and MLP projections, with the
    # accumulation steps resolved above.
    argv_ft = [
        "--traces",
        str(train_traces),
        "--student-model",
        args.student_model,
        "--output-dir",
        str(args.output_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(RECIPE["batch_size"]),
        "--grad-accum",
        str(grad_accum),
        "--rank",
        str(args.rank),
        "--alpha",
        str(RECIPE["alpha"]),
        "--learning-rate",
        str(args.learning_rate),
        "--max-seq-length",
        str(RECIPE["max_seq_length"]),
        "--gradient-checkpointing",
    ]
    if args.train_size:
        argv_ft += ["--max-examples", str(args.train_size)]
    logger.info("[distill] %s", " ".join(argv_ft))
    if args.dry_run:
        return 0

    from ..standalone.finetune import main as finetune_main

    finetune_main(argv_ft)
    logger.info("[distill] suspect student → %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
