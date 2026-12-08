# Copyright (c) Meta Platforms, Inc. and affiliates.

"""System prompts and the chat-template rendering of every prompt sent to a model.

Teacher generation and the clean-pool and suspect queries all render prompts with ``PromptBuilder``, the teacher's
tokenizer, and the corpus's system prompt. The suspect is therefore queried in the format of the bank traces, which
in-domain is also the format the students were distilled on.
"""

from __future__ import annotations

from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase

# System prompts: the math one for every corpus except MMLU, which gets the multiple-choice one.
DEFAULT_SYSTEM_PROMPT = (
    "You are a math teacher. You will be given a math problem and you will solve it step by step.\n"
    "You will output your final solution like \\boxed{ANSWER}. Be sure to include relevant units within the "
    "brackets and fully evaluate arithmetic expressions.\n"
)

MCQ_SYSTEM_PROMPT = (
    "You are answering a multiple-choice question. Reason step by step, then give your "
    "final answer as the text of the option you chose, like \\boxed{ANSWER}.\n"
)


def system_prompt_for(dataset: str) -> str:
    """Return the system prompt for a corpus name; ``mmlu`` and ``benchmark:mmlu`` get the multiple-choice one."""
    name = dataset.split(":")[-1]
    if name == "mmlu":
        return MCQ_SYSTEM_PROMPT
    return DEFAULT_SYSTEM_PROMPT


def dataset_type_for(dataset: str) -> str:
    """Return ``"mcq"`` for MMLU, else ``"math"``; the distill phase passes it to the trace filter."""
    return "mcq" if dataset.split(":")[-1] == "mmlu" else "math"


@dataclass(slots=True)
class PromptBuilder:
    """Render a question in a tokenizer's chat template, with an optional system turn, up to where the answer starts."""

    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT

    def build(self, tokenizer: PreTrainedTokenizerBase, user_prompt: str) -> str:
        """Return the prompt text; fall back to plain ``Role: content`` lines when the chat template fails."""
        # One trailing newline whatever the source's trailing whitespace, so a question always renders the same way.
        user_prompt = user_prompt.rstrip() + "\n"
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        try:
            return tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception:
            # For example, a tokenizer without a chat template.
            parts = []
            for msg in messages:
                role = msg.get("role", "").strip().title() or "User"
                parts.append(f"{role}: {msg.get('content', '').strip()}")
            parts.append("Assistant:")
            return "\n".join(parts)
