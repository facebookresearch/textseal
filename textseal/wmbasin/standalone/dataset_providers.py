# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Corpus registry and prompt helpers for prompt slicing and teacher generation.

``run_experiment.phase_prompts`` loads each corpus through ``_get_provider``. ``generate_vllm`` uses the other helpers
to render prompts, add the ``<think>`` opener of reasoning teachers, and extract GSM8K answers.
"""

from __future__ import annotations

import re

from .data.base import DatasetProvider
from .data.benchmark_jsonl import BenchmarkJSONLProvider
from .data.distillation_datasets import OpenR1MathProvider
from .data.gsm8k import GSM8KProvider
from .prompts import PromptBuilder

# Corpora by name, for --dataset and --detect-dataset; _get_provider also accepts MMLU.
DATASET_PROVIDERS = {
    "gsm8k": GSM8KProvider(),
    "openr1math": OpenR1MathProvider(),
}


def _get_provider(name: str) -> DatasetProvider:
    """Return the provider for a corpus name; ``mmlu`` and ``benchmark:mmlu`` both name MMLU."""
    if name in DATASET_PROVIDERS:
        return DATASET_PROVIDERS[name]
    if name in {"mmlu", "benchmark:mmlu"}:
        return BenchmarkJSONLProvider("mmlu")
    raise ValueError(f"Unsupported dataset: {name}. Use 'gsm8k', 'openr1math', or 'benchmark:mmlu'.")


def _prepare_prompt(
    builder: PromptBuilder,
    tokenizer,
    example,
) -> tuple[str, dict]:
    """Render an example's question; return the prompt and the ``{"prompt": ...}`` fields of its trace row."""
    rendered = builder.build(tokenizer, example.prompt)
    return rendered, {"prompt": rendered}


def _needs_think_prefix(model_name: str) -> bool:
    """Name check for R1-distilled Qwen models.

    For these, ``generate_vllm`` appends ``<think>`` to the rendered prompt and starts each stored reply with it. The
    default teacher's chat template (R1-Distill-Qwen-14B) already ends with ``<think>``, so its prompts carry a second
    one, the same for every key and generation phase.
    """
    lowered = model_name.lower()
    return "r1" in lowered and "qwen" in lowered


def _template_adds_think_prefix(model_name: str) -> bool:
    """Name check for models whose chat template opens ``<think>`` itself (Qwen3 thinking models, QwQ).

    ``generate_vllm`` adds nothing to their prompt but starts each stored reply with ``<think>``, as for R1 models.
    """
    lowered = model_name.lower()
    if "qwen3" in lowered and "thinking" in lowered:
        return True
    if "qwq" in lowered:
        return True
    return False


def _extract_gsm8k_solution(solution_text: str) -> str:
    """Return the number after GSM8K's ``####`` marker, without thousands separators.

    ``generate_vllm`` uses it when it reads GSM8K directly; with a prompts file, it keeps the file's solution as is.
    """
    if "####" not in solution_text:
        raise ValueError("GSM8K solution missing '####' delimiter")
    tail = solution_text.split("####")[-1]
    pattern = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")
    match = pattern.search(tail)
    if not match:
        raise ValueError("Unable to extract numeric solution from GSM8K answer")
    numeric = match.group(0).replace(",", "").strip()
    if not numeric:
        raise ValueError("Extracted GSM8K solution is empty after cleaning")
    return numeric
