# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Post-hoc watermarking through LLM rephrasing."""

import importlib

# Loaded on first use, so that importing a light module (textseal.watermarking.core) does not load the whole
# post-hoc stack (sentence-transformers, nltk, ...).
_EXPORTS = {
    "PostHocWatermarker": "textseal.watermarking.watermarker",
    "ModelConfig": "textseal.watermarking.config",
    "ProcessingConfig": "textseal.watermarking.config",
    "EvaluationConfig": "textseal.watermarking.config",
    "PromptConfig": "textseal.watermarking.config",
    "WmDetector": "textseal.watermarking.detector",
    "WatermarkEvaluator": "textseal.watermarking.evaluation",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
