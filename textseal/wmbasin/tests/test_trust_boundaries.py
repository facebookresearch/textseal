# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Remote code runs only for listed models, and saved files load without unpickling arbitrary objects."""

from __future__ import annotations

import ast
from pathlib import Path

import torch

from .._gradient import adam_precond
from ..detector.score import load_bank
from ..standalone.config import REMOTE_CODE_MODELS, allow_remote_code

_PKG = Path(__file__).resolve().parents[1]


def test_remote_code_is_limited_to_the_listed_models(monkeypatch):
    monkeypatch.delenv("WMBASIN_TRUST_REMOTE_CODE", raising=False)
    assert all(allow_remote_code(m) for m in REMOTE_CODE_MODELS)
    assert not allow_remote_code("Qwen/Qwen2.5-3B")
    monkeypatch.setenv("WMBASIN_TRUST_REMOTE_CODE", "1")
    assert allow_remote_code("Qwen/Qwen2.5-3B")


def test_no_load_trusts_remote_code_or_unpickles_unconditionally():
    for path in sorted(_PKG.rglob("*.py")):
        if "tests" in path.relative_to(_PKG).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.keyword) and isinstance(node.value, ast.Constant)):
                continue
            unsafe = (node.arg == "trust_remote_code" and node.value.value is True) or (
                node.arg == "weights_only" and node.value.value is False
            )
            assert not unsafe, f"{path.relative_to(_PKG)}:{node.value.lineno}: {node.arg}={node.value.value}"


def test_bank_and_optimizer_state_load_with_weights_only(tmp_path):
    bank = {
        "keys": [1001, 1002],
        "xi": torch.randn(2, 8),
        "sigma": torch.ones(2),
        "method": "textseal",
        "adam_eps": None,
        "normalized": False,
    }
    torch.save(bank, tmp_path / "bank.pt")
    keys, Xi = load_bank(tmp_path / "bank.pt")
    assert keys == [1001, 1002] and Xi.shape == (2, 8)

    model = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.randn(2, 4)).sum().backward()
    opt.step()
    checkpoint = tmp_path / "theta_ref" / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    torch.save(opt.state_dict(), checkpoint / "optimizer.pt")
    assert set(adam_precond(tmp_path / "theta_ref", model, "cpu")) == {"weight", "bias"}
