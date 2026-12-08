# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Cheap guards for the one-suspect standalone detector's artifact contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from .. import run_experiment
from ..detector import run


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_gradient_cache_is_bound_to_its_full_contract(tmp_path):
    grad = tmp_path / "g.npy"
    grad.write_bytes(b"complete-gradient")
    rows = [0, 2]
    contract = {
        "text_sha256": "text-a",
        "ref_fingerprint": "ref-a",
        "base_model": "probe-a",
        "n_rows_offered": 3,
        "n_texts_requested": 2,
        "n_tokens": 4,
        "min_tokens": 4,
        "project_dim": 8,
        "project_seed": 42,
        "adam_precondition": True,
        "max_seq_length": 4096,
        "suspect": "student-a",
        "skip_texts": 0,
        "max_rows": 0,
        "skip_prompts": 5,
        "text": "suspect.jsonl",
        "sign": "grad_log_p",
        "tokenizer": "teacher-tokenizer",
    }
    meta = {
        **contract,
        "n_texts_used": 2,
        "eligible_row_indices": rows,
        "eligible_row_indices_sha256": run._row_index_sha256(rows),
        "token_ids_sha256": "token-hash",
        "input_tokens": 8,
        "gradient_sha256": _sha(grad.read_bytes()),
    }
    grad.with_suffix(".json").write_text(json.dumps(meta))
    assert run._gradient_matches_contract(grad, contract)

    for field, changed in (("text_sha256", "text-b"), ("ref_fingerprint", "ref-b"), ("project_seed", 7)):
        bad = dict(contract, **{field: changed})
        assert not run._gradient_matches_contract(grad, bad), field

    corrupt = dict(meta, eligible_row_indices_sha256="wrong")
    grad.with_suffix(".json").write_text(json.dumps(corrupt))
    assert not run._gradient_matches_contract(grad, contract)


def test_bank_query_contract_rejects_crossed_vectors():
    query = {
        "ref_fingerprint": "ref-a",
        "sign": "grad_log_p",
        "base_model": "probe-a",
        "tokenizer": "teacher-tokenizer",
        "project_seed": 42,
        "project_dim": 8192,
        "projector_backend": "fast_jl",
        "n_tokens": 512,
        "min_tokens": 512,
        "max_seq_length": 4096,
        "adam_precondition": True,
    }
    bank = {**query, "method": "textseal", "ngram": 3, "normalized": False, "clean_subtracted": False}
    assert run._bank_gradient_drift(bank, query, "textseal", 3) == {}

    crossed = dict(bank, projector_backend="block", n_tokens=256)
    drift = run._bank_gradient_drift(crossed, query, "textseal", 3)
    assert set(drift) == {"projector_backend", "n_tokens"}

    legacy = dict(bank)
    legacy.pop("ref_fingerprint")
    assert "ref_fingerprint" in run._bank_gradient_drift(legacy, query, "textseal", 3)


_COORDS = {
    "ref_fingerprint": "ref-a",
    "sign": "grad_log_p",
    "base_model": "probe-a",
    "tokenizer": "teacher-tokenizer",
    "project_seed": 42,
    "project_dim": 8,
    "projector_backend": "fast_jl",
    "n_tokens": 4,
    "min_tokens": 4,
    "max_seq_length": 4096,
    "adam_precondition": False,
}


def _write_gradient(path: Path, vector, **changes) -> Path:
    """Save a gradient with a complete sidecar holding ``_COORDS`` (updated by ``changes``) and its hash."""
    import numpy as np

    np.save(path, np.asarray(vector, dtype=np.float32))
    meta = {**_COORDS, "eligible_row_indices": [0], "text_sha256": "t", "token_ids_sha256": "k"}
    meta.update(changes, gradient_sha256=_sha(path.read_bytes()))
    path.with_suffix(".json").write_text(json.dumps(meta))
    return path


def test_clean_pool_must_share_the_query_coordinates(tmp_path):
    good = [_write_gradient(tmp_path / f"clean_{i}.npy", [i] * 8) for i in range(3)]
    assert run._clean_pool_drift(good, _COORDS) == []

    seed = _write_gradient(tmp_path / "clean_seed.npy", [1] * 8, project_seed=7)
    unsigned = _write_gradient(tmp_path / "clean_unsigned.npy", [1] * 8, sign=None)
    bare = tmp_path / "clean_bare.npy"
    bare.write_bytes(good[0].read_bytes())
    edited = _write_gradient(tmp_path / "clean_edited.npy", [1] * 8)
    edited.write_bytes(good[2].read_bytes())
    bad = run._clean_pool_drift([*good, seed, unsigned, bare, edited], _COORDS)
    assert [line.split(":")[0] for line in bad] == [p.name for p in (seed, unsigned, bare, edited)]
    assert "project_seed" in bad[0] and "sign" in bad[1]
    assert "projector_backend" in run._clean_pool_drift(good[:1], dict(_COORDS, projector_backend=None))[0]

    standalone = Path(run.__file__).read_text(encoding="utf-8")
    assert standalone.index("_clean_pool_drift(pool_files, qmeta)") < standalone.index("load_pool(args.clean_pool)")


def test_score_cli_refuses_vectors_without_matching_provenance(tmp_path):
    import numpy as np
    import torch

    from ..detector import score

    rng = np.random.default_rng(0)
    bank = {"keys": list(range(1001, 1011)), "xi": torch.from_numpy(rng.standard_normal((10, 8)).astype(np.float32))}
    bank.update(_COORDS, method="textseal", ngram=3, normalized=False, clean_subtracted=False)
    torch.save(bank, tmp_path / "bank.pt")
    grad = _write_gradient(tmp_path / "suspect.npy", rng.standard_normal(8))
    for i in range(6):
        _write_gradient(tmp_path / f"clean_m{i}.npy", rng.standard_normal(8))
    argv = ["--bank", str(tmp_path / "bank.pt"), "--grad", str(grad), "--key", "1001"]
    argv += ["--clean-pool", str(tmp_path / "clean_*.npy"), "--D", "2"]
    assert score.main(argv) == 0

    _write_gradient(tmp_path / "clean_m5.npy", rng.standard_normal(8), project_seed=7)
    with pytest.raises(SystemExit, match="clean-pool provenance mismatch in 1/6"):
        score.main(argv)
    _write_gradient(tmp_path / "clean_m5.npy", rng.standard_normal(8))

    torch.save({k: v for k, v in bank.items() if k != "projector_backend"}, tmp_path / "bank.pt")
    with pytest.raises(SystemExit, match="projector_backend"):
        score.main(argv)
    torch.save(bank, tmp_path / "bank.pt")

    grad.with_suffix(".json").unlink()
    with pytest.raises(SystemExit, match="no complete sidecar"):
        score.main(argv)


def test_merged_bank_records_the_projector_and_watermark_contract():
    src = Path(run.__file__).with_name("build_bank.py")
    text = src.read_text(encoding="utf-8")
    merged = text[text.index("bank = {") : text.index("out = Path(args.out)")]
    for field in ('"projector_backend": projector_backend', '"gumbel_val": args.gumbel_val', '"gamma": args.gamma'):
        assert field in merged

    standalone = Path(run.__file__).read_text(encoding="utf-8")
    for field in ('("gumbel_val", args.gumbel_val)', '("gamma", args.gamma)'):
        assert field in standalone


def test_clean_merged_backstop_is_scoped_to_query_shard(tmp_path, monkeypatch):
    keys = [1001, 1002, 1003]
    exp = SimpleNamespace(
        name="cleanup-test",
        n_keys=3,
        n_students=3,
        n_clean_cells=3,
        ngram=3,
        D=1,
        is_ood=False,
        method="textseal",
        gumbel_val=0.1,
        teacher="teacher",
        student_base="student",
        root=tmp_path,
        student_keys=keys,
        merged_student=lambda key: tmp_path / f"merged-{key}",
        validate=lambda: None,
    )
    monkeypatch.setattr(run_experiment, "load", lambda *args, **kwargs: exp)
    monkeypatch.setattr(run_experiment, "check", lambda _exp: None)
    monkeypatch.setattr(run_experiment, "disk_estimate_gb", lambda _exp: 0.0)
    monkeypatch.setitem(run_experiment.PHASE_FN, "pool", lambda _exp, _shard: None)
    monkeypatch.setitem(
        run_experiment.PHASE_FN,
        "query",
        lambda _exp, _shard, clean_merged=False: None,
    )

    def recreate():
        for key in keys:
            exp.merged_student(key).mkdir(exist_ok=True)

    recreate()
    assert run_experiment.main(["--preset", "smoke", "--phase", "pool", "--shard", "1/3", "--clean-merged"]) == 0
    assert all(exp.merged_student(key).is_dir() for key in keys)

    assert run_experiment.main(["--preset", "smoke", "--phase", "query", "--shard", "1/3", "--clean-merged"]) == 0
    assert exp.merged_student(1001).is_dir()
    assert not exp.merged_student(1002).exists()
    assert exp.merged_student(1003).is_dir()


def test_merged_student_is_reused_only_after_both_saves(tmp_path, monkeypatch):
    import sys

    from ..standalone import model_loader

    saved = []

    class Model:
        def get_input_embeddings(self):
            return SimpleNamespace(weight=SimpleNamespace(shape=(10, 4)))

        def merge_and_unload(self):
            return self

        def save_pretrained(self, path):
            saved.append("model")
            (Path(path) / "config.json").write_text("{}")

    class Tokenizer:
        def __len__(self):
            return 10

        def save_pretrained(self, path):
            saved.append("tokenizer")

    loader = SimpleNamespace(from_pretrained=lambda *args, **kwargs: Model())
    fake = SimpleNamespace(
        AutoModelForCausalLM=loader, AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: Tokenizer())
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(model_loader, "load_peft_compat", lambda base, adapter: base)
    exp = SimpleNamespace(
        student_base="base",
        merged_student=lambda key: tmp_path / f"merged-{key}",
        student=lambda key: tmp_path / "lora",
    )
    # A save preempted after config.json: the copy is rebuilt, then reused.
    (tmp_path / "merged-1").mkdir()
    (tmp_path / "merged-1" / "config.json").write_text("{}")
    assert run_experiment._merge_student(exp, 1) == tmp_path / "merged-1"
    assert saved == ["model", "tokenizer"]
    assert (tmp_path / "merged-1" / run_experiment.MERGE_COMPLETE).is_file()
    run_experiment._merge_student(exp, 1)
    assert saved == ["model", "tokenizer"]


class _R1StyleTokenizer:
    """The R1-Distill chat template's shape: system prompt, user turn, assistant turn opened with <think>."""

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        system = "".join(m["content"] for m in messages if m["role"] == "system")
        user = "".join(m["content"] for m in messages if m["role"] == "user")
        return f"<bos>{system}<User>{user}<Assistant><think>\n"


def test_suspect_prompts_must_use_the_bank_rendering(tmp_path):
    from ..standalone.prompts import PromptBuilder, system_prompt_for

    tok = _R1StyleTokenizer()
    head, tail = run._rendering_frame(tok, "")
    questions = ["What is 2 + 2?", "Solve x^2 = 4.  "]

    def suspect_text(prompts):
        path = tmp_path / "suspect.jsonl"
        path.write_text("".join(json.dumps({"prompt": p, "response": "r"}) + "\n" for p in prompts))
        return path

    rendered = [PromptBuilder(system_prompt=system_prompt_for("")).build(tok, q) for q in questions]
    run._check_suspect_prompts(suspect_text(rendered), head, tail)

    other_system = [PromptBuilder(system_prompt=system_prompt_for("benchmark:mmlu")).build(tok, q) for q in questions]
    no_prefill = [p.removesuffix("<think>\n") for p in rendered]
    for prompts in (questions, other_system, no_prefill):
        with pytest.raises(SystemExit, match="2/2 prompts"):
            run._check_suspect_prompts(suspect_text(prompts), head, tail)


def test_from_phase_rejects_an_unknown_phase_with_a_usage_error(tmp_path):
    for phase in ("merge", "scroe"):
        with pytest.raises(SystemExit) as exc:
            run_experiment.main(["--preset", "smoke", "--out-root", str(tmp_path), "--from-phase", phase])
        assert exc.value.code == 2, phase


def test_suspect_text_needs_the_prompt_template(tmp_path):
    argv = ["--suspect-text", str(tmp_path / "suspect.jsonl"), "--key", "1001", "--bank", "bank.pt"]
    argv += ["--clean-pool", "*.npy", "--base-model", "base", "--ref-lora", "ref", "--work-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as exc:
        run.main(argv)
    assert exc.value.code == 2
