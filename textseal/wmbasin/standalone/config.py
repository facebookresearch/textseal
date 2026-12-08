# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Settings dataclasses for model loading, teacher trace generation, and LoRA fine-tuning.

``attack/generate_traces.py`` builds a ``GenerationConfig`` for ``generate_vllm.run_stage1_vllm`` (the clean, wm_train,
and wm_bank phases); ``finetune.main`` builds a ``FinetuneConfig`` for ``run_stage3`` (the warmup and distill phases).
Every model and tokenizer load asks ``allow_remote_code`` whether that model may run code from its Hub repo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

WatermarkMethod = Literal["textseal", "control"]  # "control" generates without a watermark (the clean phase)
DatasetName = str

# Clean models of the default preset that transformers or vLLM cannot load without code from their Hub repos: the
# InternLM2.5 architecture and tokenizer, the DeepSeek-MoE architecture and the Moonlight tokenizer. Only these run
# remote code, unless WMBASIN_TRUST_REMOTE_CODE=1 allows it for every model.
REMOTE_CODE_MODELS = frozenset(
    {
        "internlm/internlm2_5-1_8b-chat",
        "internlm/internlm2_5-7b-chat",
        "deepseek-ai/deepseek-moe-16b-base",
        "moonshotai/Moonlight-16B-A3B",
    }
)


def allow_remote_code(model_name: str) -> bool:
    """Return whether ``model_name`` may run code from its Hub repo: listed models, or all with the opt-in."""
    return model_name in REMOTE_CODE_MODELS or os.environ.get("WMBASIN_TRUST_REMOTE_CODE") == "1"


@dataclass(slots=True)
class ModelSpec:
    """A model id, the dtype to load it in, and an optional pad-token override for its tokenizer."""

    name: str
    dtype: str = "bfloat16"
    pad_token: str | None = None


@dataclass(slots=True)
class GenerationConfig:
    """Settings of one teacher generation run, built by ``attack/generate_traces.py``."""

    dataset: DatasetName  # picks the system prompt, and the corpus when prompts_file is unset
    split: str
    max_examples: int
    teacher: ModelSpec
    method: WatermarkMethod
    max_new_tokens: int = 512
    temperature: float = 0.7  # with TextSeal, the logits processor applies temperature and top_p; vLLM is greedy
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    seed: int = 42
    secret_key: int = 239  # the watermark key k
    secret_key_b: int = -1  # -1: secret_key + DUAL_KEY_OFFSET, as the detectors assume
    ngram: int = 3  # preceding tokens that seed the PRF together with the key
    gumbel_val: float = 0.0  # probability that a token uses secret_key rather than secret_key_b
    gamma: float = 0.5  # recorded in the metadata only
    prompts_file: str | None = None  # JSONL of {"prompt", "solution"} rows that replaces the corpus
    write_chunk_size: int = 256  # rows per generate-and-append chunk, so an interrupted run keeps finished chunks
    output_jsonl: Path = field(default_factory=lambda: Path("traces.jsonl"))
    metadata_path: Path = field(default_factory=lambda: Path("traces_metadata.json"))


@dataclass(slots=True)
class FinetuneConfig:
    """Settings of one fine-tuning run: θ_ref in the warmup phase, or a student in the distill phase."""

    student: ModelSpec  # the model to fine-tune (θ_ref's base in the warmup phase)
    traces_jsonl: Path  # rows with "prompt" and "response"; only response tokens enter the loss
    output_dir: Path
    epochs: int
    batch_size: int = 1
    grad_accum: int = 2
    learning_rate: float = 2e-5
    max_seq_length: int = 8192
    rank: int = 128
    alpha: int = 128
    dropout: float = 0.05
    warmup_ratio: float | None = None  # None means 0.05
    lr_scheduler: str = "cosine"
    adam_beta2: float = 0.95
    seed: int = 42
    full_sft: bool = False  # False trains a LoRA adapter
    gradient_checkpointing: bool = False
    save_n_checkpoints: int = 0  # intermediate checkpoints kept with optimizer state, for Adam preconditioning
    save_steps: int = 50
    lora_attention_only: bool = False  # LoRA on q/k/v/o only (θ_ref); the students also adapt the MLP
    max_examples: int | None = None  # train on the first N response-bearing rows only
