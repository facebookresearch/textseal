# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Small CPU-only contracts for configuration, scoring, resume, and launch wiring."""

from __future__ import annotations

import importlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parents[1]
_PKG = _HERE.name
sys.path.insert(0, str(_HERE.parent))

ex = importlib.import_module(f"{_PKG}.configs.experiments")
dh = importlib.import_module(f"{_PKG}.detector.dehub")
sc = importlib.import_module(f"{_PKG}.detector.score")
rx = importlib.import_module(f"{_PKG}.run_experiment")


@pytest.mark.parametrize("preset", sorted(ex.PRESETS))
def test_validate_rejects_a_mismatched_window(preset):
    current = ex.PRESETS[preset]
    bad = replace(current, bank_n_tokens=current.query_n_tokens * 2)
    with pytest.raises(SystemExit, match="token window|bank_n_tokens"):
        bad.validate()


@pytest.mark.parametrize("preset", sorted(ex.PRESETS))
def test_min_tokens_is_the_other_half_of_the_window(preset):
    current = ex.PRESETS[preset]
    assert current.bank_min_tokens == current.query_min_tokens
    bad = replace(current, query_min_tokens=current.bank_min_tokens // 2)
    with pytest.raises(SystemExit, match="min_tokens"):
        bad.validate()


@pytest.mark.parametrize("preset", sorted(ex.PRESETS))
def test_phi_skip_clears_the_training_slice(preset):
    current = ex.PRESETS[preset]
    assert current.phi_skip >= current.train_cutoff


def test_validate_rejects_D_that_annihilates_the_clean_pool():
    current = replace(ex.PRESETS["smoke"], D=10_000)
    if current.n_clean_cells:
        with pytest.raises(SystemExit, match="must be <"):
            current.validate()


def test_global_batch_is_preserved_across_world_sizes():
    distill = importlib.import_module(f"{_PKG}.attack.distill_student")
    batch_size = distill.RECIPE["batch_size"]
    for world_size in (1, 2, 4, 8, 16):
        grad_accum = distill.resolve_grad_accum(distill.GLOBAL_BATCH, batch_size, world_size)
        assert batch_size * grad_accum * world_size == distill.GLOBAL_BATCH
    assert distill.resolve_grad_accum(16, 1, 8) == distill.RECIPE["grad_accum"] == 2
    assert distill.resolve_grad_accum(16, 1, 1) == 16
    with pytest.raises(SystemExit, match="divisible"):
        distill.resolve_grad_accum(16, 1, 5)


@pytest.mark.parametrize("preset", sorted(ex.PRESETS))
def test_preset_dataset_name_resolves(preset):
    providers = importlib.import_module(f"{_PKG}.standalone.dataset_providers")
    name = ex.PRESETS[preset].dataset
    assert name in providers.DATASET_PROVIDERS


def test_release_dataset_surface_is_minimal():
    providers = importlib.import_module(f"{_PKG}.standalone.dataset_providers")
    assert providers._get_provider("mmlu").name == "benchmark:mmlu"
    assert providers._get_provider("benchmark:mmlu").name == "benchmark:mmlu"
    with pytest.raises(ValueError, match="Unsupported dataset"):
        providers._get_provider("benchmark:arc_easy")


def test_clean_pool_excludes_models_used_by_the_experiment():
    current = ex.PRESETS["default"]
    assert not [
        model
        for model in current.clean_models
        if model in {current.teacher, current.student_base, current.ref_model_base} or "R1-Distill" in model
    ]


def test_score_rejects_a_prompt_rendering_mismatch(tmp_path):
    current = ex.load("smoke", out_root=tmp_path)
    template = "<|begin_of_sentence|>You are a math teacher. Solve it.\n<|User|>"

    def rows(prefix):
        return "\n".join(json.dumps({"prompt": f"{prefix}q{i}", "response": "r"}) for i in range(4))

    current.wm_traces(current.keys[0], "bank").write_text(rows(template))
    suspect = current.suspect_text(current.student_keys[0])
    suspect.write_text(rows(""))
    with pytest.raises(SystemExit, match="prompt rendering mismatch"):
        rx._check_prompt_format(current)
    suspect.write_text(rows(template))
    rx._check_prompt_format(current)


def test_baseline_is_a_pipeline_phase_before_score():
    assert "baseline" in rx.PHASES
    assert rx.PHASES.index("query") < rx.PHASES.index("baseline")
    assert rx.PHASES.index("wm_bank") < rx.PHASES.index("baseline")
    assert rx.PHASES.index("baseline") < rx.PHASES.index("score")
    assert "baseline" in rx.PHASE_FN


def test_bank_reads_the_verifier_domain_trace_directory(tmp_path):
    current = replace(ex.load("smoke"), out_root=tmp_path, detect_dataset="benchmark:mmlu")
    common = rx._bank_common(current)
    traces_dir = Path(common[common.index("--traces-dir") + 1])
    assert traces_dir == current.wm_traces(current.keys[0], "bank").parent
    assert traces_dir == current.vdir("traces")


@pytest.mark.parametrize("preset", sorted(ex.PRESETS))
def test_phi_covers_the_scored_prompt_budget(preset):
    current = ex.PRESETS[preset]
    assert current.n_traces_phi >= current.n_traces_bank
    assert current.n_traces_bank_gen == max(current.n_traces_bank, current.n_traces_phi)
    with pytest.raises(SystemExit, match="n_traces_phi"):
        replace(current, n_traces_phi=current.n_traces_bank - 1).validate()


def test_default_uses_one_tokenizer_for_both_detectors():
    tokenization = importlib.import_module(f"{_PKG}.standalone.tokenization")
    current = ex.load("default")
    assert tokenization._resolve_tokenizer_name(current.ref_model_base) == current.teacher


def test_null_split_is_model_disjoint():
    labels = [f"m{i}" for i in range(8) for _ in range(3)]
    groups = sc._groups(labels, len(labels))
    assert len(groups) == 8
    rng = np.random.default_rng(0)
    for _ in range(50):
        fit, held_out = sc._split_groups(groups, rng)
        assert not ({labels[i] for i in fit} & {labels[i] for i in held_out})
        assert len(fit) + len(held_out) == len(labels)
    assert len(sc._groups(None, 5)) == 5


def test_pool_labels_group_temperature_variants():
    assert sc._base_label("clean_Qwen__Qwen2_5-0_5B_t1_N512x512m512.npy") == ("Qwen__Qwen2_5-0_5B")
    assert sc._base_label("clean_Qwen__Qwen2_5-0_5B_t1_3_N512x512m512.npy") == ("Qwen__Qwen2_5-0_5B")
    labels = {sc._base_label(f"clean_google__gemma-2-2b_t{temp}_N512x512m512.npy") for temp in ("0_7", "1", "1_3")}
    assert len(labels) == 1


@pytest.mark.parametrize("preset", sorted(ex.PRESETS))
def test_pool_labels_group_each_presets_own_file_names(preset, tmp_path):
    """One group per clean model, from the names the pipeline writes, so the empirical-FPR folds are model-disjoint."""
    e = replace(ex.PRESETS[preset], out_root=tmp_path)
    labels = {sc._base_label(e.clean_grad(e.cell_label(m, t)).name) for m, t in e.clean_cells}
    assert len(labels) == len(set(e.clean_models)), f"{len(labels)} label groups for {len(set(e.clean_models))} models"


def test_empirical_fpr_uses_a_single_split_transform():
    _, _, xi, clean, key_hub = dh.toy_world(seed=5, d=128, n_clean=180, K=100)
    assert dh.fit_dehub(clean, 100)[1].shape[0] == 100
    rng = np.random.default_rng(7)
    true_keys = [int(np.argmin(key_hub)), int(np.argmax(key_hub))]
    suspects = np.vstack([xi[key] + 0.3 * rng.standard_normal(xi.shape[1]) for key in true_keys])
    tpr, d_eff = sc.tpr_at_fpr_halfsplit(suspects, true_keys, clean, xi, 100, n_splits=5)
    assert d_eff <= clean.shape[0] // 2 - 1
    assert d_eff != 100
    assert all(0.0 <= value <= 100.0 for value in tpr.values())


def test_empirical_fpr_cutoff_never_exceeds_the_level_on_tied_nulls():
    """Tied rank p-values are rejected together: the realized FPR on the nulls stays at or below the level."""
    assert sc._share_detected(np.array([0.01, 0.5]), np.array([0.01, 0.01, 0.01, 0.5]), 0.01) == 0.0
    nulls = np.array([0.01] * 2 + [0.02] * 3 + [0.03] * 95)
    assert sc._share_detected(nulls, nulls, 0.01) == 0.0
    assert sc._share_detected(nulls, nulls, 0.05) == 0.05
    assert sc._share_detected(nulls, nulls, 0.10) == 0.05
    rng = np.random.default_rng(3)
    for _ in range(50):
        ties = rng.integers(1, 20, 300) / 100
        for a in sc.FPRS:
            assert sc._share_detected(ties, ties, a) <= a


def test_prop1_requires_prompt_ids():
    baselines = importlib.import_module(f"{_PKG}.detector.baselines")
    rng = np.random.default_rng(0)
    records = [{"response_ids": rng.integers(0, 5000, 400).tolist()} for _ in range(5)]
    for record in records:
        record["student_argmax_ids"] = record["response_ids"]
    prf = baselines.prf_params("textseal", 1001, 1, gumbel_val=0.1)
    corpus = {(token,) for token in range(0, 5000, 7)}
    with pytest.raises(ValueError, match="prompt_ids"):
        baselines.blackbox(records, "textseal", prf, corpus)
    for record in records:
        record["prompt_ids"] = []
    assert baselines.blackbox(records, "textseal", prf, corpus)["corpus_filter"]


def test_analytic_baseline_pvalue_has_no_rank_floor():
    strong = np.full(8, 1e-40)
    assert sc.tpr_at(strong, n_keys=100)[0.001] is None
    assert sc.tpr_at(strong)[0.001] == 100.0


def test_psi_matches_the_reference_formula():
    rng = np.random.default_rng(0)
    suspects = rng.standard_normal((5, 64))
    bank = rng.standard_normal((7, 64))
    expected = (suspects @ bank.T) / (np.linalg.norm(bank, axis=1) + 1e-12)[None, :]
    np.testing.assert_array_equal(dh.psi(suspects, bank), expected)


def test_cross_fit_is_model_disjoint():
    labels = tuple(f"m{i // 3}" for i in range(168))
    groups = sc._groups(labels, 168)
    folds = list(sc._cross_fit_folds(groups, np.random.default_rng(1), 4))
    assert len(folds) == 4
    for fit, held_out in folds:
        assert not ({labels[i] for i in fit} & {labels[i] for i in held_out})


def test_done_rejects_a_truncated_jsonl(tmp_path):
    expected = ex.load("default").n_traces_train
    path = tmp_path / "traces.jsonl"
    path.write_text('{"a": 1}\n' * 256)
    assert rx._done(path)
    assert not rx._done(path, rows=expected)
    path.write_text('{"a": 1}\n' * expected)
    assert rx._done(path, rows=expected)
    (tmp_path / "empty.jsonl").write_text("")
    assert not rx._done(tmp_path / "empty.jsonl", rows=expected)
    assert not rx._done(tmp_path / "missing.jsonl", rows=expected)


def test_bank_build_and_merge_share_shard_parameters():
    common = rx._bank_common(ex.PRESETS["smoke"])
    for flag in (
        "--ref-lora",
        "--ngram",
        "--gumbel-val",
        "--gamma",
        "--n-texts",
        "--n-tokens",
        "--min-tokens",
        "--project-dim",
        "--project-seed",
        "--out-dir",
    ):
        assert flag in common


def test_truncated_trace_file_resumes_from_complete_rows(tmp_path, monkeypatch):
    generate = importlib.import_module(f"{_PKG}.attack.generate_traces")
    vllm = importlib.import_module(f"{_PKG}.standalone.generate_vllm")
    path = tmp_path / "traces.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for i in range(300):
            handle.write(json.dumps({"prompt": f"q{i}", "response": "r"}) + "\n")
        handle.write('{"prompt": "q300", "resp')
    seen = {}

    def fake_run(config, **kwargs):
        seen["resume_from"] = kwargs.get("resume_from")
        seen["rows"] = sum(1 for _ in path.open(encoding="utf-8"))
        return path

    monkeypatch.setattr(vllm, "run_stage1_vllm", fake_run)
    generate.main(
        [
            "--teacher",
            "t",
            "--key",
            "1001",
            "--out",
            str(path),
            "--expect-rows",
            "1000",
            "--max-examples",
            "1000",
        ]
    )
    assert seen == {"resume_from": 300, "rows": 300}


def test_unparseable_trace_file_restarts(tmp_path, monkeypatch):
    generate = importlib.import_module(f"{_PKG}.attack.generate_traces")
    vllm = importlib.import_module(f"{_PKG}.standalone.generate_vllm")
    path = tmp_path / "traces.jsonl"
    path.write_text("not json at all\n")
    seen = {}

    def fake_run(config, **kwargs):
        seen["resume_from"] = kwargs.get("resume_from")
        path.write_text("")
        return path

    monkeypatch.setattr(vllm, "run_stage1_vllm", fake_run)
    generate.main(
        [
            "--teacher",
            "t",
            "--key",
            "1001",
            "--out",
            str(path),
            "--expect-rows",
            "1000",
            "--max-examples",
            "1000",
        ]
    )
    assert seen["resume_from"] in (0, None)


def test_failed_pool_cell_fails_its_phase(tmp_path, monkeypatch):
    current = replace(ex.load("smoke"), out_root=tmp_path)
    monkeypatch.setattr(rx, "_gradient_matches_exp", lambda *args, **kwargs: False)

    def fail(*args, **kwargs):
        raise RuntimeError("unavailable clean model")

    monkeypatch.setattr(rx, "_pool_one", fail)
    with pytest.raises(RuntimeError, match="unavailable clean model"):
        rx.phase_pool(current, f"0/{current.n_clean_cells}")


def test_filter_reports_when_answer_verification_is_disabled(tmp_path):
    filtering = importlib.import_module(f"{_PKG}.standalone.filter_traces")
    rows = [
        {
            "prompt": "q",
            "response": "<think>y</think> \\boxed{7}",
            "solution": "999",
        }
    ] * 3
    source = tmp_path / "in.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows))
    original = filtering.HAS_MATH_VERIFY
    try:
        filtering.HAS_MATH_VERIFY = False
        disabled = filtering.filter_traces(source, tmp_path / "off.jsonl", dataset_type="math", level="reasoning")
        filtering.HAS_MATH_VERIFY = original
        enabled = (
            filtering.filter_traces(
                source,
                tmp_path / "on.jsonl",
                dataset_type="math",
                level="reasoning",
            )
            if original
            else None
        )
    finally:
        filtering.HAS_MATH_VERIFY = original
    assert disabled["answer_verification_active"] is False
    assert disabled["per_filter"]["answer_verification"] == 0
    assert disabled["passed"] == 3
    if enabled is not None:
        assert enabled["answer_verification_active"] is True
        assert enabled["per_filter"]["answer_verification"] == 3
        assert enabled["passed"] == 0


def _slurm_submissions():
    script = (_HERE / "slurm_submit.sh").read_text(encoding="utf-8")
    return re.findall(
        r"^(\w+)=\$\(submit\s+(\w+)\s+(.*)\s+(\d+)\s+(\w+)\)",
        script,
        re.MULTILINE,
    )


def test_slurm_dag_covers_every_phase():
    submissions = _slurm_submissions()
    submitted = {line[4] for line in submissions}
    assert not [phase for phase in rx.PHASES if phase not in submitted]
    score_dependencies = next(line[2] for line in submissions if line[4] == "score")
    assert score_dependencies.count(":") == 3


def test_slurm_bank_merge_is_cpu_only():
    merge = next(line for line in _slurm_submissions() if line[4] == "merge")
    assert merge[3] == "0"
