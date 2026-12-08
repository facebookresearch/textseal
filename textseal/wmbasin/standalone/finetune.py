# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Fine-tune a model on trace responses with prompt tokens masked from loss.

It trains both kinds of LoRA adapter in the pipeline: each student (attack/distill_student.py, distill phase) and the
probe θ_ref (detector/warmup_ref.py, warmup phase). Only response tokens enter the loss, so the model learns to produce
the teacher's answer to each rendered prompt.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from .config import FinetuneConfig, ModelSpec
from .env import set_global_seed
from .io import read_jsonl_rows
from .model_loader import load_causal_lm
from .tokenization import load_tokenizer


def _mask_prompt(tokenizer, prompt: str, response: str, max_length: int) -> dict[str, list[int]]:
    """Tokenize prompt and response separately, truncate to max_length, and label prompt tokens -100 (no loss)."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + response_ids)[:max_length]
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    return {"input_ids": input_ids, "labels": labels}


def _pad_batch(features: list[dict], tokenizer, max_length: int) -> dict:
    """Pad a batch to its longest example; labels equal to the pad id become -100, so padding adds no loss."""
    input_batch = tokenizer.pad(
        {"input_ids": [f["input_ids"] for f in features]},
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = tokenizer.pad(
        {"input_ids": [f["labels"] for f in features]},
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )["input_ids"]
    if tokenizer.pad_token_id is not None:
        labels = labels.masked_fill(labels == tokenizer.pad_token_id, -100)
    input_batch["labels"] = labels
    return input_batch


def _prompt_from_row(row: dict) -> str:
    prompt = row.get("prompt")
    if not prompt:
        raise ValueError("Trace row missing prompt")
    return prompt


def select_training_rows(rows: list[dict], max_examples: int | None) -> list[dict]:
    """Return the rows with a non-empty response, in file order, at most max_examples of them (None or 0: all)."""
    selected: list[dict] = []
    for row in rows:
        if not row.get("response"):
            continue
        selected.append(row)
        if max_examples is not None and max_examples > 0 and len(selected) >= max_examples:
            break
    return selected


def build_training_kwargs(cfg: FinetuneConfig) -> dict:
    """Translate a FinetuneConfig into SFTConfig keyword arguments."""
    return {
        "output_dir": str(cfg.output_dir),
        "per_device_train_batch_size": cfg.batch_size,
        "gradient_accumulation_steps": cfg.grad_accum,
        "learning_rate": cfg.learning_rate,
        "num_train_epochs": cfg.epochs,
        "max_steps": -1,
        "warmup_ratio": cfg.warmup_ratio if cfg.warmup_ratio is not None else 0.05,
        "weight_decay": 0.01 if cfg.full_sft else 0.0,
        "max_grad_norm": 1.0,
        "lr_scheduler_type": cfg.lr_scheduler,
        "adam_beta2": cfg.adam_beta2,
        "logging_steps": 10,
        "logging_first_step": True,
        # With save_n_checkpoints (θ_ref), checkpoints keep the optimizer state that the optional Adam
        # preconditioning of gradients reads; otherwise (the students) only the final model is saved.
        **(
            {
                "save_strategy": "steps",
                "save_steps": max(1, cfg.save_steps),
                "save_total_limit": cfg.save_n_checkpoints,
                "save_only_model": False,
            }
            if getattr(cfg, "save_n_checkpoints", 0) and cfg.save_n_checkpoints > 0
            else {
                "save_strategy": "no",
                "save_only_model": True,
            }
        ),
        # Rows arrive tokenized and masked by _mask_prompt: keep their columns for the collator, and do not pack them.
        "dataset_text_field": None,
        "report_to": ["tensorboard"],
        "remove_unused_columns": False,
        "packing": False,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "bf16": True,
        "ddp_find_unused_parameters": False,
        "seed": cfg.seed,
        "data_seed": cfg.seed,
    }


def run_stage3(cfg: FinetuneConfig) -> Path:
    """Train one model on cfg.traces_jsonl and save it, with its tokenizer, to cfg.output_dir.

    LoRA covers the attention and MLP projections (attention only with lora_attention_only, as for θ_ref); full_sft
    trains every weight instead.
    """
    set_global_seed(cfg.seed)
    rows = read_jsonl_rows(cfg.traces_jsonl)
    if not rows:
        raise RuntimeError("Trace file is empty")
    rows = select_training_rows(rows, cfg.max_examples)
    if not rows:
        raise RuntimeError("No response-bearing rows after subsampling")

    tokenizer = load_tokenizer(cfg.student, padding_side="left")
    model = load_causal_lm(cfg.student)
    vocab_size = len(tokenizer)
    cur_vocab = model.get_input_embeddings().weight.shape[0]
    # The tokenizer can outgrow the embedding table, for example by a pad token that load_tokenizer adds. Reseed so
    # the new rows are initialized the same way on every run.
    if cur_vocab < vocab_size:
        set_global_seed(cfg.seed)
        model.resize_token_embeddings(vocab_size)
    if hasattr(model, "config"):
        model.config.use_cache = False

    wrapped_rows = []
    for row in rows:
        response = row.get("response")
        if not response:
            continue
        prompt_text = _prompt_from_row(row)
        wrapped_rows.append(_mask_prompt(tokenizer, prompt_text, response, cfg.max_seq_length))
    train_dataset = Dataset.from_list(wrapped_rows)

    lora = (
        LoraConfig(
            r=cfg.rank,
            lora_alpha=cfg.alpha,
            lora_dropout=cfg.dropout,
            bias="none",
            task_type="CAUSAL_LM",
            use_rslora=False,
            use_dora=False,
            target_modules=(
                ["q_proj", "k_proj", "v_proj", "o_proj"]
                if cfg.lora_attention_only
                else [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ]
            ),
        )
        if not cfg.full_sft
        else None
    )

    training_args = SFTConfig(**build_training_kwargs(cfg))

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        peft_config=lora,
        data_collator=lambda batch: _pad_batch(batch, tokenizer, cfg.max_seq_length),
    )
    trainer.train()
    trainer.save_model()
    # The tokenizer is saved with the model: merging a student and loading θ_ref read it to size the embeddings.
    # Only the first local process writes it.
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        tokenizer.save_pretrained(cfg.output_dir)
    return cfg.output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Vendored student finetune")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--student-model", type=str, required=True)
    parser.add_argument("--student-dtype", type=str, default="bfloat16")
    parser.add_argument("--student-pad-token", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--rank", type=int, default=512)
    parser.add_argument("--alpha", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=None, help="Warmup ratio (default: 0.05)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Train on only the first N response-bearing rows (default: all rows).",
    )
    parser.add_argument("--full-sft", action="store_true", help="Full SFT instead of LoRA")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing")
    parser.add_argument("--lr-scheduler", type=str, default="cosine", help="LR scheduler type (default: cosine)")
    parser.add_argument("--adam-beta2", type=float, default=0.95, help="Adam beta2 (default: 0.95)")
    parser.add_argument(
        "--save-n-checkpoints",
        type=int,
        default=0,
        help="LESS: save this many intermediate checkpoints WITH optimizer.pt "
        "(Adam v). 0 = legacy final-model-only.",
    )
    parser.add_argument(
        "--save-steps", type=int, default=50, help="Steps between checkpoint saves when --save-n-checkpoints>0."
    )
    parser.add_argument(
        "--lora-attention-only", action="store_true", help="LESS: LoRA on attention (q/k/v/o) only, no MLP."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point; distill_student.py and detector/warmup_ref.py also call it in-process with an argument list."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = FinetuneConfig(
        student=ModelSpec(name=args.student_model, dtype=args.student_dtype, pad_token=args.student_pad_token),
        traces_jsonl=args.traces,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        max_seq_length=args.max_seq_length,
        full_sft=args.full_sft,
        gradient_checkpointing=args.gradient_checkpointing,
        lr_scheduler=args.lr_scheduler,
        adam_beta2=args.adam_beta2,
        max_examples=args.max_examples,
        save_n_checkpoints=args.save_n_checkpoints,
        save_steps=args.save_steps,
        lora_attention_only=args.lora_attention_only,
    )
    run_stage3(cfg)


if __name__ == "__main__":
    main()
