# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Configuration tests."""

from __future__ import annotations

import ast
import importlib
import sys
from dataclasses import replace
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parents[1]
_PKG = _HERE.name
sys.path.insert(0, str(_HERE.parent))

ex = importlib.import_module(f"{_PKG}.configs.experiments")


def _cli_defaults(path: Path) -> dict[str, object]:
    """``{flag: default}`` of every ``add_argument("--flag", ...)`` call; None when no default is given."""
    out = {}
    for n in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        if (
            isinstance(n, ast.Call)
            and getattr(n.func, "attr", None) == "add_argument"
            and n.args
            and isinstance(n.args[0], ast.Constant)
        ):
            default = next((kw.value for kw in n.keywords if kw.arg == "default"), None)
            try:
                out[n.args[0].value] = None if default is None else ast.literal_eval(default)
            except ValueError:  # a name or call, e.g. default=PROJECT_DIM
                out[n.args[0].value] = ast.unparse(default)
    return out


STUDENT = {
    "distill_epochs": 3,
    "distill_rank": 512,
    "distill_lr": 2.0e-5,
    "distill_global_batch": 16,
}
STUDENT_RECIPE = {
    "rank": 512,
    "alpha": 512,
    "epochs": 3,
    "learning_rate": 2e-5,
    "batch_size": 1,
    "grad_accum": 2,
    "max_seq_length": 8192,
}

WARMUP = {"warmup_rank": 128, "warmup_epochs": 4, "warmup_lr": 2e-4}
WARMUP_RECIPE = {
    "rank": 128,
    "alpha": 512,
    "dropout": 0.1,
    "epochs": 4,
    "batch_size": 1,
    "grad_accum": 1,
    "learning_rate": 2e-4,
    "max_seq_length": 4096,
    "n_traces": 477,
    "n_checkpoints": 4,
}

PIPELINE = {
    "teacher": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "student_base": "Qwen/Qwen2.5-3B",
    "ref_base": "Qwen/Qwen2.5-3B",
    "dataset": "openr1math",
    "train_cutoff": 5000,
    "n_traces_train": 4046,
    "n_traces_phi": 5000,
    "n_clean_warmup": 477,
    "gen_max_new_tokens": 8192,
    "gen_temperature": 1.0,
    "filter_level": "reasoning",
    "bank_n_texts": 512,
    "bank_n_tokens": 512,
    "query_n_prompts": 1900,
    "query_n_texts": 1900,
    "baseline_max_texts": 0,
    "query_n_tokens": 512,
    "query_min_tokens": 512,
    "project_dim": 8192,
    "project_seed": 42,
    "D": 100,
    "ngram": 3,
    "method": "textseal",
    "gumbel_val": 0.1,
    "gamma": 0.5,
    "adam_precondition": False,
}


def test_default_preset_values():
    e = ex.load("default")
    for field, want in {**STUDENT, **WARMUP, **PIPELINE}.items():
        got = getattr(e, field)
        assert got == want, f"default.{field} = {got!r}, expected {want!r}"


def test_recipe_values():
    ds = importlib.import_module(f"{_PKG}.attack.distill_student")
    for k, want in STUDENT_RECIPE.items():
        assert ds.RECIPE[k] == want, f"distill_student RECIPE[{k}] = {ds.RECIPE[k]}, want {want}"
    wr = importlib.import_module(f"{_PKG}.detector.warmup_ref")
    for k, want in WARMUP_RECIPE.items():
        assert wr.RECIPE[k] == want, f"warmup_ref RECIPE[{k}] = {wr.RECIPE[k]}, want {want}"


def test_generation_constants_are_locked():
    gt = importlib.import_module(f"{_PKG}.attack.generate_traces")
    assert gt.MAX_NEW_TOKENS == 8192, "a lower cap truncates </think>"
    assert gt.REPETITION_PENALTY == 1.0, "anything else distorts the PRF sampling"


def test_preset_training_fields_actually_reach_the_trainer():
    """Every training field must reach its phase command."""
    src = (_HERE / "run_experiment.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    bodies = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    for field, phase in (
        ("warmup_rank", "phase_warmup"),
        ("warmup_lr", "phase_warmup"),
        ("warmup_epochs", "phase_warmup"),
        ("n_clean_warmup", "phase_warmup"),
        ("distill_rank", "phase_distill"),
        ("distill_lr", "phase_distill"),
        ("distill_epochs", "phase_distill"),
        ("distill_global_batch", "phase_distill"),
    ):
        assert f"exp.{field}" in bodies[phase], f"{phase} never passes exp.{field} — the preset value would be ignored"


OPTIMIZER = {"warmup_ratio": 0.05, "lr_scheduler": "cosine", "adam_beta2": 0.95}


def test_optimizer_settings_match_the_default_configuration():
    ft = importlib.import_module(f"{_PKG}.standalone.finetune")
    cli = _cli_defaults(ft.__file__)
    src = Path(ft.__file__).read_text(encoding="utf-8")
    defaults = {}
    for flag, key in (
        ("--warmup-ratio", "warmup_ratio"),
        ("--lr-scheduler", "lr_scheduler"),
        ("--adam-beta2", "adam_beta2"),
    ):
        assert flag in cli, f"{flag} is no longer a CLI flag of finetune.py"
        defaults[key] = cli[flag]
    if defaults["warmup_ratio"] is None:
        assert "else 0.05" in src, "warmup_ratio defaults to None and the builder no longer falls back to 0.05"
        defaults["warmup_ratio"] = 0.05
    for k, want in OPTIMIZER.items():
        assert defaults[k] == want, f"finetune {k} = {defaults[k]!r}, expected {want!r}"


def test_full_sft_is_off_so_weight_decay_stays_zero():
    ft = importlib.import_module(f"{_PKG}.standalone.finetune")
    src = Path(ft.__file__).read_text(encoding="utf-8")
    assert '"weight_decay": 0.01 if cfg.full_sft else 0.0' in src
    cfgm = importlib.import_module(f"{_PKG}.standalone.config")
    fields = getattr(cfgm, "TrainingConfig", None) or getattr(cfgm, "FinetuneConfig", None)
    if fields is not None and hasattr(fields, "model_fields"):
        fs = fields.model_fields.get("full_sft")
        if fs is not None:
            assert fs.default is False


def test_lora_scaling_and_variant_are_stated_not_inherited():
    ft = importlib.import_module(f"{_PKG}.standalone.finetune")
    src = Path(ft.__file__).read_text(encoding="utf-8")
    for kw in ("use_rslora=False", "use_dora=False"):
        assert kw in src, f"LoraConfig no longer states {kw}; it would inherit PEFT's default"

    from peft import LoraConfig
    import inspect

    params = inspect.signature(LoraConfig).parameters
    for kw in ("use_rslora", "use_dora"):
        assert kw in params, f"installed PEFT dropped {kw}; the pinned value is unenforceable"


def test_theta_ref_is_attention_only_and_the_student_is_not():
    wr = importlib.import_module(f"{_PKG}.detector.warmup_ref")
    ds = importlib.import_module(f"{_PKG}.attack.distill_student")
    warm_src = Path(wr.__file__).read_text(encoding="utf-8")
    dist_src = Path(ds.__file__).read_text(encoding="utf-8")
    assert '"--lora-attention-only"' in warm_src
    assert (
        "--lora-attention-only" not in dist_src
    ), "the student must NOT be attention-only; the pinned target_modules has 7 entries"

    ft = importlib.import_module(f"{_PKG}.standalone.finetune")
    src = Path(ft.__file__).read_text(encoding="utf-8")
    block = src.split("target_modules=(")[1].split("),")[0]
    got = {
        t.strip().strip('"').strip("'")
        for t in block.replace("[", ",").replace("]", ",").split(",")
        if t.strip().strip('"').strip("'").endswith("_proj")
    }
    assert got == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }, f"target_modules is {sorted(got)}"


def test_theta_ref_recipe_matches_the_default_configuration():
    """Pin the probe training recipe."""
    wr = importlib.import_module(f"{_PKG}.detector.warmup_ref")
    r = wr.RECIPE
    assert (r["learning_rate"], r["epochs"], r["rank"]) == (2e-4, 4, 128), r
    assert r["batch_size"] * r["grad_accum"] == 1
    assert r["n_traces"] * r["n_checkpoints"] == 1908


def test_filter_level_matches_each_preset_teacher():
    """Match reasoning filters to models that emit reasoning traces."""
    d = ex.load("default")
    assert d.filter_level == "reasoning", d.filter_level
    assert "R1" in d.teacher or "Distill" in d.teacher, (
        f"default's filter demands </think> but its teacher is {d.teacher!r}, which may "
        f"not emit one — that rejects every trace"
    )
    s = ex.load("smoke")
    assert s.filter_level == "basic"


def test_the_filter_is_corpus_shaped(tmp_path):
    """Math requires boxed answers while multiple-choice traces do not."""
    import json

    ft = importlib.import_module(f"{_PKG}.standalone.filter_traces")
    pr = importlib.import_module(f"{_PKG}.standalone.prompts")
    rows = [
        {
            "prompt": f"Q{i}",
            "response": "thinking hard about it </think> The answer is the third option, which is 24.",
        }
        for i in range(20)
    ]
    src = tmp_path / "t.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    as_math = ft.filter_traces(src, tmp_path / "m.jsonl", dataset_type="math", level="reasoning")
    as_mcq = ft.filter_traces(src, tmp_path / "q.jsonl", dataset_type="mcq", level="reasoning")
    assert as_math["passed"] == 0, f"math no longer requires \\boxed{{}}: {as_math['per_filter']}"
    assert as_math["per_filter"]["boxed_presence"] == 20, as_math["per_filter"]
    assert as_mcq["passed"] == 20, f"mcq traces rejected by the mcq filter: {as_mcq['per_filter']}"
    assert pr.dataset_type_for("openr1math") == "math"
    assert pr.dataset_type_for("mmlu") == "mcq"


def test_the_gradient_dump_block_matches_the_default_configuration():
    """Pin projection, token-window, and preconditioning settings."""
    e = ex.load("default")
    assert (e.project_dim, e.project_seed) == (8192, 42)
    assert (e.bank_n_tokens, e.bank_min_tokens) == (512, 512)
    assert (e.query_n_tokens, e.query_min_tokens) == (512, 512)
    assert e.adam_precondition is False


def test_adam_preconditioning_is_explicit(caplog):
    """Both presets disable Adam preconditioning and warn on opt-in."""
    assert ex.load("default").adam_precondition is False
    assert ex.load("smoke").adam_precondition is False

    with caplog.at_level("WARNING"):
        ex.check(replace(ex.load("smoke"), adam_precondition=True))
    assert "adam_precondition=true" in caplog.text.lower()


def test_standalone_gradient_cli_defaults_are_unpreconditioned():
    for relative in ("detector/build_bank.py", "detector/query_suspect.py", "detector/run.py"):
        src = (_HERE / relative).read_text(encoding="utf-8")
        calls = [
            n
            for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "add_argument"
            and n.args
            and isinstance(n.args[0], ast.Constant)
            and n.args[0].value == "--adam-precondition"
        ]
        assert len(calls) == 1, f"{relative} must define --adam-precondition exactly once"
        defaults = [kw.value for kw in calls[0].keywords if kw.arg == "default"]
        assert len(defaults) == 1 and isinstance(
            defaults[0], ast.Constant
        ), f"{relative} must declare the Adam default explicitly"
        assert defaults[0].value is False, f"{relative} silently enables Adam preconditioning"


def test_generation_metadata_records_the_corpus_that_was_actually_used():
    """Prompt-file generation requires an explicit dataset for metadata."""
    gt = importlib.import_module(f"{_PKG}.attack.generate_traces")
    src = Path(gt.__file__).read_text(encoding="utf-8")
    assert (
        "--dataset is required with --prompts-file" in src
    ), "the guard is gone, so the metadata can record a corpus nobody selected"
    assert (
        _cli_defaults(gt.__file__)["--dataset"] == ""
    ), "the --dataset default is a corpus name again; that is how a stale value gets recorded"


def test_the_bare_alpha_default_is_the_locked_value():
    """Every standalone TextSeal CLI defaults to alpha 0.1."""
    for rel in ("attack/generate_traces.py", "detector/baselines.py", "detector/run.py"):
        cli = _cli_defaults(_HERE / rel)
        assert "--gumbel-val" in cli, f"{rel} no longer exposes --gumbel-val"
        assert cli["--gumbel-val"] == 0.1, f"{rel} --gumbel-val default is {cli['--gumbel-val']}, not the locked 0.1"
        assert (
            cli.get("--method") == "textseal"
        ), f"{rel} --method default is {cli.get('--method')!r}; re-derive the alpha default"

    for preset in ("smoke", "default"):
        assert ex.load(preset).gumbel_val == 0.1, f"{preset} gumbel_val is not 0.1"


def test_the_tokenizer_redirect_error_names_the_setting_to_change():
    """A Qwen2.5 teacher or θ_ref base without an R1-Distill teacher points to --teacher or --ref-base."""
    smoke = ex.load("smoke")
    for field, model, flag in (
        ("teacher", "Qwen/Qwen2.5-7B-Instruct", "--teacher"),
        ("ref_base", "Qwen/Qwen2.5-0.5B", "--ref-base"),
    ):
        with pytest.raises(AssertionError, match=f"Pass {flag} "):
            ex.check(replace(smoke, **{field: model}))
