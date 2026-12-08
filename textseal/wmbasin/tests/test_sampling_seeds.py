# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Every answer gets its own vLLM sampling seed, and the sampling scheme names the cached answer files."""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

from ..configs import experiments as ex
from ..detector import query_suspect as qs
from ..detector import run


def test_each_row_gets_its_own_reproducible_seed():
    seeds = qs.request_seeds("student", 1.0, 2000, 512)
    assert len(set(seeds)) == 512
    assert seeds == qs.request_seeds("student", 1.0, 2000, 512)
    assert all(0 <= s < 2**31 for s in seeds)
    # A row keeps its seed whichever block it is read in.
    assert qs.request_seeds("student", 1.0, 2100, 1) == seeds[100:101]


def test_models_and_temperatures_draw_different_streams():
    seeds = set(qs.request_seeds("student", 1.0, 0, 64))
    assert not seeds & set(qs.request_seeds("other", 1.0, 0, 64))
    assert not seeds & set(qs.request_seeds("student", 0.7, 0, 64))


def test_free_generate_sends_one_seeded_request_per_prompt(tmp_path, monkeypatch):
    import transformers

    prompts = tmp_path / "prompts_test.jsonl"
    prompts.write_text("".join(json.dumps({"prompt": f"Q{i}"}) + "\n" for i in range(8)))
    calls = []

    class FakeLLM:
        def __init__(self, **kwargs):
            pass

        def generate(self, batch, params):
            calls.append((batch, params))
            return [SimpleNamespace(outputs=[SimpleNamespace(text=f"A{i}")]) for i in range(len(batch))]

    vllm = types.ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams = FakeLLM, SimpleNamespace
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(model_type="qwen2", max_position_embeddings=4096),
    )

    out = qs.free_generate("student", prompts, tmp_path / "answers.jsonl", max_prompts=4, skip_prompts=2)

    ((batch, params),) = calls
    assert batch == ["Q2", "Q3", "Q4", "Q5"]
    assert [p.seed for p in params] == qs.request_seeds("student", 1.0, 2, 4)
    assert all(p.temperature == 1.0 and p.top_p == 0.95 and p.repetition_penalty == 1.0 for p in params)
    assert [json.loads(line)["response"] for line in out.read_text().splitlines()] == ["A0", "A1", "A2", "A3"]


def test_cached_answer_files_are_named_by_the_sampler(tmp_path):
    assert ex._SAMPLER_TAG == qs.SAMPLER_TAG
    exp = ex.load("smoke", out_root=tmp_path)
    assert exp.suspect_text(exp.student_keys[0]).name.endswith(f"_{qs.SAMPLER_TAG}.jsonl")
    assert exp.clean_text("cell").name.endswith(f"_{qs.SAMPLER_TAG}.jsonl")
    tree = ast.parse(Path(run.__file__).read_text(encoding="utf-8"))
    (contract,) = [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "generation_contract" for t in n.targets)
    ]
    fields = {k.value: v for k, v in zip(contract.keys, contract.values)}
    assert isinstance(fields.get("sampler"), ast.Name) and fields["sampler"].id == "SAMPLER_TAG"
