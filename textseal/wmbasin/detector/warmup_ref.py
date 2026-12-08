# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Train the clean probe used for every bank and query gradient.

The warmup phase runs this once. θ_ref is a LoRA on the reference base model, fine-tuned on unwatermarked teacher
traces; ξ_k and ḡ are both gradients at θ_ref, so it fixes the space they are compared in. It must never see
watermarked text, so that no key is special to the probe and the true key stays exchangeable with the decoys.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The fixed θ_ref recipe; only n_traces, epochs, rank, alpha and learning_rate have CLI overrides.
# The n_checkpoints intermediate checkpoints keep optimizer.pt, which the optional Adam preconditioning reads.
RECIPE = {
    "rank": 128,
    "alpha": 512,
    "dropout": 0.1,
    "epochs": 4,
    "batch_size": 1,
    "grad_accum": 1,
    "learning_rate": 2e-4,
    "max_seq_length": 4096,
    "n_traces": 477,
    "n_checkpoints": 4,
}


def main(argv=None) -> int:
    """Fine-tune θ_ref with RECIPE through standalone.finetune, unless its adapter already exists."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--clean-traces", required=True, type=Path, help="JSONL of CLEAN (unwatermarked) traces — never key-k traces"
    )
    ap.add_argument(
        "--student-model",
        required=True,
        help="base model θ_ref starts from. Need NOT match the suspect — θ_ref is a "
        "fixed probe, and ξ_k and ḡ only have to agree with each other.",
    )
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--n-traces", type=int, default=RECIPE["n_traces"])
    ap.add_argument("--epochs", type=float, default=RECIPE["epochs"])
    ap.add_argument("--rank", type=int, default=RECIPE["rank"])
    ap.add_argument("--alpha", type=int, default=RECIPE["alpha"])
    ap.add_argument("--learning-rate", type=float, default=RECIPE["learning_rate"])
    ap.add_argument("--dry-run", action="store_true", help="print the resolved recipe and stop")
    args = ap.parse_args(argv)

    if not args.clean_traces.is_file() or args.clean_traces.stat().st_size == 0:
        raise SystemExit(f"clean traces missing or empty: {args.clean_traces}")
    # Reuse a finished θ_ref: retraining changes its fingerprint, which invalidates every bank and gradient built on it.
    _adapter = args.output_dir / "adapter_model.safetensors"
    if _adapter.is_file() and _adapter.stat().st_size > 0:
        print(f"[done] θ_ref already exists → {args.output_dir}")
        return 0

    # Batch 1 without accumulation is one optimizer step per trace, so this spaces the saves evenly over training.
    save_steps = max(1, int(args.n_traces * args.epochs) // RECIPE["n_checkpoints"])
    argv_ft = [
        "--traces",
        str(args.clean_traces),
        "--student-model",
        args.student_model,
        "--output-dir",
        str(args.output_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(RECIPE["batch_size"]),
        "--grad-accum",
        str(RECIPE["grad_accum"]),
        "--rank",
        str(args.rank),
        "--alpha",
        str(args.alpha),
        "--dropout",
        str(RECIPE["dropout"]),
        "--learning-rate",
        str(args.learning_rate),
        "--max-seq-length",
        str(RECIPE["max_seq_length"]),
        "--max-examples",
        str(args.n_traces),
        "--lora-attention-only",
        "--save-n-checkpoints",
        str(RECIPE["n_checkpoints"]),
        "--save-steps",
        str(save_steps),
    ]
    print(f"[θ_ref] {args.student_model} + {args.n_traces} clean traces → {args.output_dir}")
    print(f"        {' '.join(argv_ft)}")
    if args.dry_run:
        return 0

    # Imported here so that --dry-run does not need the training dependencies.
    from ..standalone.finetune import main as finetune_main

    finetune_main(argv_ft)
    ckpts = sorted(args.output_dir.glob("checkpoint-*"))
    missing = [c.name for c in ckpts if not (c / "optimizer.pt").exists()]
    if missing:
        print(
            f"WARNING: no optimizer.pt in {missing} — LESS preconditioning will be "
            "unavailable for those checkpoints",
            file=sys.stderr,
        )
    print(f"[θ_ref] done: {len(ckpts)} checkpoints in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
