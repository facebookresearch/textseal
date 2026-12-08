# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
TextSeal: Comprehensive toolkit for LLM watermarking and contamination detection.

Basic usage:
    >>> from textseal import PostHocWatermarker, WatermarkConfig
    >>> watermarker = PostHocWatermarker()
    >>> result = watermarker.process_text("Your text here")
"""

import importlib

__version__ = "0.0.4"

# Loaded on first use, so that importing a light module (textseal.watermarking.core) does not load the whole
# post-hoc stack (sentence-transformers, nltk, ...).
_EXPORTS = {
    "PostHocWatermarker": "textseal.watermarking.watermarker",
    "WatermarkConfig": "textseal.watermarking.config",
    "ModelConfig": "textseal.watermarking.config",
    "ProcessingConfig": "textseal.watermarking.config",
    "EvaluationConfig": "textseal.watermarking.config",
    "PromptConfig": "textseal.watermarking.config",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
