# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Tokenizer loading for generation, prompt rendering, fine-tuning, gradients, and the baseline.

A non-DeepSeek Qwen2.5 model gets the DeepSeek-R1-Distill-Qwen-14B tokenizer, so a Qwen2.5 θ_ref or student tokenizes
text as the default teacher does. Every tokenizer also gets a pad token, which batching needs.
"""

from __future__ import annotations

import logging

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .config import ModelSpec, allow_remote_code

_logger = logging.getLogger(__name__)

# The default teacher; its tokenizer encodes <think> and </think> as single tokens.
_DEEPSEEK_QWEN_TEACHER = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"


def _resolve_tokenizer_name(model_name: str) -> str:
    """Return the tokenizer to load for ``model_name``; a non-DeepSeek Qwen2.5 model gets the default teacher's.

    The stock Qwen2.5 tokenizer has no ``<think>`` token, so it would split the teacher's reasoning tags into pieces.
    ``check`` in configs/experiments.py refuses a Qwen2.5 teacher or θ_ref base unless the teacher is an R1-Distill
    model.
    """
    lowered = model_name.lower()
    is_qwen25_base = "qwen2.5" in lowered and "deepseek" not in lowered
    if is_qwen25_base:
        _logger.info(
            "Redirecting tokenizer %s -> %s (for <think> token alignment)",
            model_name,
            _DEEPSEEK_QWEN_TEACHER,
        )
        return _DEEPSEEK_QWEN_TEACHER
    return model_name


def load_tokenizer(spec: ModelSpec, *, padding_side: str) -> PreTrainedTokenizerBase:
    """Load the fast tokenizer for ``spec`` (after the redirect above) and make sure it has a pad token.

    Adding ``[PAD]`` grows the vocabulary by one token; the fine-tuning and adapter-loading code resizes the model's
    embeddings to match.
    """
    tok_name = _resolve_tokenizer_name(spec.name)
    tokenizer = AutoTokenizer.from_pretrained(
        tok_name,
        padding_side=padding_side,
        use_fast=True,
        trust_remote_code=allow_remote_code(tok_name),
    )
    if spec.pad_token:
        tokenizer.pad_token = spec.pad_token
    lowered = spec.name.lower()
    if tokenizer.pad_token_id is None:
        if "llama" in lowered:
            # Llama 3 IDs: 128004 is <|finetune_right_pad_id|> (from Llama 3.1), 128001 is <|end_of_text|>.
            tokenizer.pad_token_id = tokenizer.pad_token_id or 128004
            tokenizer.eos_token_id = tokenizer.eos_token_id or 128001
        elif "qwen" in lowered:
            if tokenizer.pad_token is None:
                tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    if tokenizer.pad_token_id is None:
        raise ValueError(
            f"Tokenizer {spec.name} does not define pad_token_id and fallback failed. Pass an explicit pad token."
        )
    return tokenizer
