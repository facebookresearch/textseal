# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Quality filters for teacher traces used in distillation.

attack/distill_student.py runs filter_traces on each key's wm_train traces before training the student, so the
simulated adversary trains on usable answers rather than looping, unfinished, too short or wrong ones (which checks
apply depends on the level). The bank, φ and θ_ref traces do not go through these filters.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# math_verify is optional; without it, answers are not checked.
try:
    from math_verify import parse as _mv_parse, verify as _mv_verify

    HAS_MATH_VERIFY = True
except ImportError:
    HAS_MATH_VERIFY = False

THINK_CLOSE_TAG = "</think>"
BOXED_PATTERN = re.compile(r"\\boxed\s*\{")
# check_repetition: a response loops if one 100-character window recurs 3 times.
REPETITION_WINDOW = 100
REPETITION_THRESHOLD = 3


def check_think_closure(response: str) -> bool:
    """True if the reasoning is closed; a trace cut off by the token limit has no </think>."""
    return THINK_CLOSE_TAG in response


def check_boxed_presence(response: str) -> bool:
    """True if the response contains a boxed final answer, the format the system prompt asks for."""
    return BOXED_PATTERN.search(response) is not None


def check_repetition(response: str, window: int = REPETITION_WINDOW, threshold: int = REPETITION_THRESHOLD) -> bool:
    """False if the response loops: a substring of window characters recurs threshold times.

    Windows start at an even stride (fewer than 400 per response); responses up to 2 * window characters pass.
    """
    if len(response) <= window * 2:
        return True
    step = max(1, (len(response) - window) // 200)
    seen: dict[str, int] = {}
    for start in range(0, len(response) - window, step):
        substr = response[start : start + window]
        seen[substr] = seen.get(substr, 0) + 1
        if seen[substr] >= threshold:
            return False
    return True


def check_answer(response: str, gold_answer: str) -> bool:
    """True if math_verify judges the response's answer equal to gold_answer.

    Also True when math_verify is missing or raises, so a verifier problem never rejects a trace.
    """
    if not HAS_MATH_VERIFY:
        return True
    try:
        return bool(_mv_verify(_mv_parse(f"\\boxed{{{gold_answer}}}"), _mv_parse(response)))
    except Exception:
        return True


def filter_traces(
    input_path: str | Path,
    output_path: str | Path,
    dataset_type: str = "math",
    gold_answers: dict[str, str] | None = None,
    level: str = "reasoning",
    min_chars: int = 0,
) -> dict[str, Any]:
    """Copy the traces that pass every check to output_path and return the counts: total, passed, rejected per check.

    Every level rejects looping and (with min_chars) short traces; "reasoning" (R1-style teacher) also requires
    </think>, and for math a boxed, correct answer. A rejected trace counts only under the first check it fails.
    """
    if level not in ("reasoning", "basic"):
        raise ValueError(f"level must be 'reasoning' or 'basic', got {level!r}")
    reasoning = level == "reasoning"
    is_math = dataset_type == "math"
    if reasoning and is_math and not HAS_MATH_VERIFY:
        logger.warning("math_verify missing — answer verification will be skipped")

    per_filter = {"think_closure": 0, "boxed_presence": 0, "repetition": 0, "answer_verification": 0, "too_short": 0}
    passed: list[dict] = []
    total = 0

    with open(input_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            response = row.get("response", "")

            if reasoning and not check_think_closure(response):
                per_filter["think_closure"] += 1
                continue
            if reasoning and is_math and not check_boxed_presence(response):
                per_filter["boxed_presence"] += 1
                continue
            if not check_repetition(response):
                per_filter["repetition"] += 1
                continue
            if min_chars and len(response) < min_chars:
                per_filter["too_short"] += 1
                continue
            if reasoning and is_math:
                # The gold answer comes from gold_answers (by prompt), else the row's solution or gold_answer field;
                # without one, the answer is not checked.
                gold = (gold_answers or {}).get(row.get("prompt", ""))
                if gold is None:
                    gold = row.get("solution", "") or row.get("gold_answer", "")
                if gold and not check_answer(response, gold):
                    per_filter["answer_verification"] += 1
                    continue

            row["filter_status"] = "passed"
            passed.append(row)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for row in passed:
            fh.write(json.dumps(row) + "\n")

    verify_active = bool(HAS_MATH_VERIFY and reasoning and is_math)
    stats = {
        "total": total,
        "passed": len(passed),
        "rejected": total - len(passed),
        "per_filter": per_filter,
        "level": level,
        "answer_verification_active": verify_active,
    }
    logger.info("Filter[%s]: %d/%d passed → %s  %s", level, len(passed), total, out, per_filter)
    if reasoning and is_math and not HAS_MATH_VERIFY:
        logger.error("math_verify is unavailable; answer verification was skipped")
    if total and len(passed) == 0 and reasoning and per_filter["think_closure"] == total:
        logger.error(
            "Every trace was rejected for a missing </think>. This teacher is "
            "probably not a reasoning model — try level='basic'."
        )
    return stats
