# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Compatibility guards for models loaded through vLLM."""

from types import SimpleNamespace

from ..detector.query_suspect import (
    _needs_transformers_generation,
    _vllm_hf_overrides,
)


def test_legacy_rotary_falcon_gets_its_original_rope_base():
    cfg = SimpleNamespace(model_type="falcon", rotary=True)
    assert _vllm_hf_overrides(cfg) == {"rope_theta": 10_000.0}


def test_existing_rope_metadata_is_not_overridden():
    cfg = SimpleNamespace(model_type="falcon", rotary=True, rope_theta=50_000.0)
    assert _vllm_hf_overrides(cfg) == {}


def test_non_falcon_models_are_unchanged():
    cfg = SimpleNamespace(model_type="qwen2", rotary=True)
    assert _vllm_hf_overrides(cfg) == {}


def test_stablelm2_uses_faithful_transformers_backend():
    cfg = SimpleNamespace(
        model_type="stablelm",
        qk_layernorm=True,
        partial_rotary_factor=0.25,
        use_parallel_residual=True,
    )
    assert _needs_transformers_generation(cfg)


def test_ordinary_vllm_model_does_not_use_fallback():
    cfg = SimpleNamespace(
        model_type="qwen2",
        qk_layernorm=False,
        partial_rotary_factor=1.0,
        use_parallel_residual=False,
    )
    assert not _needs_transformers_generation(cfg)
