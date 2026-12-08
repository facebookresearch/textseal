# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Tiny CPU fixtures for the TextSeal2 and distillation tests: an integer tokenizer and random Llama models."""

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

torch.set_num_threads(min(4, torch.get_num_threads()))


class IntTokenizer:
    """Text is space-separated token ids."""

    eos_token_id = None
    bos_token_id = None

    def encode(self, text: str, **kwargs) -> list[int]:
        return [int(t) for t in text.split()]

    def decode(self, ids, **kwargs) -> str:
        return " ".join(str(int(i)) for i in ids)


def tiny_llama(seed: int, vocab_size: int = 64, scale: float = 0.5) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, initializer_range=scale,
                         bos_token_id=None, eos_token_id=None, pad_token_id=None)
    return LlamaForCausalLM(config).eval()


def random_text(rng: np.random.Generator, n: int, vocab: int, repeat_every: int = 0) -> list[int]:
    """Random tokens; with repeat_every, earlier 8-token spans are pasted so windows repeat."""
    ids = rng.integers(0, vocab, n).tolist()
    for start in range(repeat_every, n - 8, repeat_every or n):
        ids[start:start + 8] = ids[start - repeat_every:start - repeat_every + 8]
    return ids


def random_topk(rng: np.random.Generator, ids: list[int], vocab: int, k: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Random top-k next-token features (ids, decreasing probabilities); the token is the top-1 at 30% of rows."""
    top_ids = np.stack([rng.permutation(vocab)[:k] for _ in ids])
    hit = rng.random(len(ids)) < 0.3
    top_ids[hit, 0] = np.asarray(ids)[hit]
    probs = rng.random((len(ids), k)) ** 4
    probs = np.sort(probs / (probs.sum(1, keepdims=True) * rng.uniform(1.0, 1.5, (len(ids), 1))), axis=1)[:, ::-1]
    return top_ids, probs
