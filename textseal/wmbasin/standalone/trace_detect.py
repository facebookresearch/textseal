# Copyright (c) Meta Platforms, Inc. and affiliates.

"""CPU-only TextSeal p-value computation from trace token ids.

The baseline phase (detector/baselines.py) calls it on the suspect's text, on the rows and token window that
WM-Basin scored, under the true key and under every decoy key. Each key can be restricted to the contexts of its own
φ corpus.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from .._prf import DUAL_KEY_OFFSET, prf_uniform

logger = logging.getLogger(__name__)


def load_kgram_corpus(path: Path) -> tuple[set, int]:
    """Load a φ corpus written by detector/build_kgram_corpus.py: its set of n-gram contexts and its n-gram size."""
    with Path(path).open() as handle:
        data = json.load(handle)
    return {tuple(kgram) for kgram in data["corpus"]}, data["ngram"]


def detect_open_weight(
    records: list[dict],
    method: str,
    prf_params: dict,
    dedup: str = "v2",
    corpus: set | None = None,
) -> dict:
    """Score TextSeal after global first-seen ``(context, target)`` deduplication.

    Token i of ``student_argmax_ids`` is scored under the ``ngram`` tokens before it in ``response_ids``; the baseline
    passes the same tokens for both. With ``corpus``, only contexts in it and not in the row's prompt are scored.
    """
    if method != "textseal":
        raise ValueError(f"unsupported method {method!r}; only 'textseal' is available")
    if dedup != "v2":
        raise ValueError(f"unsupported dedup {dedup!r}; only 'v2' is available")

    import torch
    from scipy.special import gammaincc

    ngram = int(prf_params.get("ngram", 3))
    key_a = int(prf_params["secret_key"])
    # The second key defaults to secret_key + DUAL_KEY_OFFSET, as at generation.
    key_b = int(prf_params.get("secret_key_b", key_a + DUAL_KEY_OFFSET))
    if key_b < 0:
        key_b = key_a + DUAL_KEY_OFFSET
    alpha = float(prf_params.get("gumbel_val", 0.0))

    contexts: list[list[int]] = []
    targets: list[int] = []
    n_traces = 0
    n_raw = 0
    n_corpus_miss = 0
    for record in records:
        context_ids = record.get("response_ids")
        target_ids = record.get("student_argmax_ids")
        if not context_ids or not target_ids:
            continue
        n_tokens = min(len(context_ids), len(target_ids))
        if n_tokens < ngram + 1:
            continue
        n_traces += 1
        prompt_kgrams = set()
        if corpus is not None:
            prompt_ids = record.get("prompt_ids") or []
            # Every n-gram of the prompt, the last one included.
            prompt_kgrams = {tuple(prompt_ids[i - ngram : i]) for i in range(ngram, len(prompt_ids) + 1)}
        for i in range(ngram, n_tokens):
            n_raw += 1
            context = context_ids[i - ngram : i]
            if corpus is not None:
                context_key = tuple(context)
                if context_key not in corpus or context_key in prompt_kgrams:
                    n_corpus_miss += 1
                    continue
            contexts.append(context)
            targets.append(target_ids[i])

    # Repeated pairs have identical PRF values: count each once, so the scores stay independent under the null.
    n_before_dedup = len(contexts)
    seen = set()
    unique_contexts: list[list[int]] = []
    unique_targets: list[int] = []
    for context, target in zip(contexts, targets, strict=True):
        pair = tuple(context) + (target,)
        if pair in seen:
            continue
        seen.add(pair)
        unique_contexts.append(context)
        unique_targets.append(target)

    n_scored = len(unique_contexts)
    if not n_scored:
        return {
            "p_value": 1.0,
            "log10_pvalue": 0.0,
            "z_score": 0.0,
            "z_per_token": 0.0,
            "n_scored": 0,
            "n_traces": 0,
            "n_raw": n_raw,
            "n_after_intratrace_dedup": n_before_dedup,
            "n_entries_before_dedup": n_before_dedup,
            "n_entries_after_dedup": 0,
            "n_corpus_miss": n_corpus_miss,
            "dedup_strategy": "v2",
            "context_source": "response_ids",
            "detail": {},
        }

    logger.info(
        "TextSeal v2: %d raw positions, %d after corpus filtering, %d unique pairs",
        n_raw,
        n_before_dedup,
        n_scored,
    )
    contexts_tensor = torch.tensor(unique_contexts, dtype=torch.long)
    targets_tensor = torch.tensor(unique_targets, dtype=torch.long)
    # Clamp so the logarithms below stay finite.
    r_a = prf_uniform(contexts_tensor, targets_tensor, key_a).clamp(min=1e-10, max=1.0 - 1e-6)
    r_b = prf_uniform(contexts_tensor, targets_tensor, key_b).clamp(min=1e-10, max=1.0 - 1e-6)
    scores_a = -torch.log(1.0 - r_a)
    scores_b = -torch.log(1.0 - r_b)
    scores = (alpha * scores_a + (1.0 - alpha) * scores_b).tolist()
    # Without the watermark each -log(1 - r) is taken as Exp(1): the sum over n pairs has mean n and variance
    # n * (alpha^2 + (1 - alpha)^2). The p-value is the upper tail of the Gamma law with these moments (exact for
    # alpha 0 or 1), floored at 1e-300.
    score_sum = sum(scores)
    variance = alpha**2 + (1.0 - alpha) ** 2
    p_value = max(float(gammaincc(n_scored / variance, score_sum / variance)), 1e-300)
    z_score = (score_sum - n_scored) / math.sqrt(n_scored * variance)
    detail = {
        "n_scored": n_scored,
        "p_value": p_value,
        "log10_pvalue": math.log10(p_value),
        "score_sum": score_sum,
        "mean_score": score_sum / n_scored,
        "acceptance_alpha": alpha,
        "base_variance": variance,
        "z_score": z_score,
        "z_per_token": z_score / math.sqrt(n_scored),
    }
    return {
        "p_value": p_value,
        "log10_pvalue": detail["log10_pvalue"],
        "z_score": z_score,
        "z_per_token": detail["z_per_token"],
        "n_scored": n_scored,
        "n_traces": n_traces,
        "n_raw": n_raw,
        "n_after_intratrace_dedup": n_before_dedup,
        "n_entries_before_dedup": n_before_dedup,
        "n_entries_after_dedup": n_scored,
        "n_corpus_miss": n_corpus_miss,
        "dedup_rate": 1.0 - n_scored / n_raw if n_raw else 0.0,
        "dedup_strategy": "v2",
        "context_source": "response_ids",
        "detail": detail,
    }
