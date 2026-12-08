# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Behavioral guards for the exact row/token-matched comparison."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from .._gradient import token_rows_sha256
from .. import _gradient
from ..configs.experiments import load
from ..detector import baselines
from .. import run_experiment


class _IntegerTokenizer:
    name_or_path = "teacher-tokenizer"

    def encode(self, text, add_special_tokens=False):
        return [int(x) for x in text.split()]

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self.encode(text) for text in texts]}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row_sha(rows):
    return hashlib.sha256(",".join(map(str, rows)).encode()).hexdigest()


def _write_sidecar(path, text, rows, token_rows, *, n_tokens=3, min_tokens=3):
    path.write_text(
        json.dumps(
            {
                "text_sha256": _sha(text),
                "n_rows_offered": sum(1 for line in text.read_text().splitlines() if line.strip()),
                "n_tokens": n_tokens,
                "min_tokens": min_tokens,
                "eligible_row_indices": rows,
                "eligible_row_indices_sha256": _row_sha(rows),
                "input_tokens": sum(map(len, token_rows)),
                "token_ids_sha256": token_rows_sha256(token_rows),
            }
        )
    )


def _run_baseline(text, side, out, monkeypatch, *, max_texts=3):
    import importlib

    tokenization = importlib.import_module(f"{baselines.__package__.rsplit('.', 1)[0]}.standalone.tokenization")
    monkeypatch.setattr(tokenization, "load_tokenizer", lambda *a, **k: _IntegerTokenizer())
    return baselines.main(
        [
            "--text",
            str(text),
            "--tokenizer",
            "teacher",
            "--method",
            "textseal",
            "--key",
            "1001",
            "--ngram",
            "1",
            "--n-tokens",
            "3",
            "--min-tokens",
            "3",
            "--max-texts",
            str(max_texts),
            "--eligibility-sidecar",
            str(side),
            "--out",
            str(out),
        ]
    )


def test_default_budget_means_all_survivors_of_1900_offered_rows():
    exp = load("default")
    assert (exp.query_n_prompts, exp.query_n_texts) == (1900, 1900)
    assert (exp.query_min_tokens, exp.query_n_tokens) == (512, 512)
    assert exp.baseline_max_texts == 0


def test_gradient_reader_filters_full_lengths_then_keeps_the_first_window():
    records = [
        {"response": "0 1"},
        {"response": "1 2 3 4"},
        {"response": "5 6 7 8"},
    ]
    got = _gradient._tokenize_indexed(_IntegerTokenizer(), records, n_tokens=3, min_tokens=3, max_seq_length=32)
    assert [(source_row, response_ids) for source_row, _, response_ids in got] == [
        (1, [1, 2, 3]),
        (2, [5, 6, 7]),
    ]


def test_baseline_rejects_same_rows_and_count_with_different_token_ids(tmp_path, monkeypatch):
    text = tmp_path / "suspect.jsonl"
    text.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "", "response": "1 2 3 4"}),
                json.dumps({"prompt": "", "response": "5 6 7 8"}),
            ]
        )
        + "\n"
    )
    side = tmp_path / "g.json"
    rows = [0, 1]
    meta = {
        "text_sha256": _sha(text),
        "n_rows_offered": 2,
        "n_tokens": 3,
        "min_tokens": 3,
        "eligible_row_indices": rows,
        "eligible_row_indices_sha256": _row_sha(rows),
        "input_tokens": 6,
        "token_ids_sha256": token_rows_sha256([[9, 9, 9], [8, 8, 8]]),
    }
    side.write_text(json.dumps(meta))

    import importlib

    tokenization = importlib.import_module(f"{baselines.__package__.rsplit('.', 1)[0]}.standalone.tokenization")
    monkeypatch.setattr(tokenization, "load_tokenizer", lambda *a, **k: _IntegerTokenizer())
    with pytest.raises(SystemExit, match="token_ids_sha256 mismatch"):
        baselines.main(
            [
                "--text",
                str(text),
                "--tokenizer",
                "teacher",
                "--method",
                "textseal",
                "--key",
                "1001",
                "--ngram",
                "1",
                "--n-tokens",
                "3",
                "--min-tokens",
                "3",
                "--max-texts",
                "2",
                "--eligibility-sidecar",
                str(side),
            ]
        )


def test_baseline_accepts_the_exact_filter_then_truncate_sidecar(tmp_path, monkeypatch):
    text = tmp_path / "suspect.jsonl"
    text.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "", "response": "0 1"}),
                json.dumps({"prompt": "", "response": "1 2 3 4"}),
                json.dumps({"prompt": "", "response": "5 6 7 8"}),
            ]
        )
        + "\n"
    )
    side, out = tmp_path / "g.json", tmp_path / "baseline.json"
    rows, token_rows = [1, 2], [[1, 2, 3], [5, 6, 7]]
    _write_sidecar(side, text, rows, token_rows)

    assert _run_baseline(text, side, out, monkeypatch) == 0
    result = json.loads(out.read_text())
    budget = result["budget"]
    assert result["n_texts"] == 2
    assert budget["input_tokens"] == 6
    assert budget["source_row_indices_sha256"] == _row_sha(rows)
    assert budget["token_ids_sha256"] == token_rows_sha256(token_rows)
    assert budget["row_match_asserted"] is True
    assert budget["eligibility_recomputed_asserted"] is True
    assert budget["token_ids_match_asserted"] is True


def test_baseline_rejects_a_sidecar_that_omits_an_eligible_row(tmp_path, monkeypatch):
    text = tmp_path / "suspect.jsonl"
    text.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "", "response": "0 1"}),
                json.dumps({"prompt": "", "response": "1 2 3 4"}),
                json.dumps({"prompt": "", "response": "5 6 7 8"}),
            ]
        )
        + "\n"
    )
    side = tmp_path / "g.json"
    _write_sidecar(side, text, [1], [[1, 2, 3]])

    with pytest.raises(RuntimeError, match="filter-then-cap survivor"):
        _run_baseline(text, side, tmp_path / "baseline.json", monkeypatch)


def test_query_cache_is_bound_to_current_text_and_probe(tmp_path):
    exp = replace(
        load("smoke"), out_root=tmp_path, query_n_prompts=2, query_n_texts=2, query_n_tokens=3, query_min_tokens=3
    )
    text = exp.suspect_text(exp.key_lo)
    grad = exp.suspect_grad(exp.key_lo)
    text.parent.mkdir(parents=True, exist_ok=True)
    grad.parent.mkdir(parents=True, exist_ok=True)
    text.write_text("{}\n{}\n")
    with open(grad, "wb") as fh:
        np.save(fh, np.zeros(4, dtype=np.float32))
    token_hash = token_rows_sha256([[1, 2, 3], [4, 5, 6]])
    rows = [0, 1]
    grad.with_suffix(".json").write_text(
        json.dumps(
            {
                "n_texts_used": 2,
                "n_texts_requested": 2,
                "n_rows_offered": 2,
                "n_tokens": 3,
                "min_tokens": 3,
                "input_tokens": 6,
                "eligible_row_indices": rows,
                "eligible_row_indices_sha256": _row_sha(rows),
                "token_ids_sha256": token_hash,
                "tokenizer": exp.ref_model_base,
                "text_sha256": _sha(text),
                "gradient_sha256": _sha(grad),
                "project_dim": exp.project_dim,
                "project_seed": exp.project_seed,
                "adam_precondition": exp.adam_precondition,
                "ref_fingerprint": "noref",
                "base_model": exp.ref_model_base,
                "skip_prompts": exp.query_prompt_offset,
                "skip_texts": 0,
                "max_rows": 0,
                "max_seq_length": 4096,
                "sign": "grad_log_p",
                "text": str(text),
                "suspect": str(exp.merged_student(exp.key_lo)),
            }
        )
    )
    assert run_experiment._query_gradient_done(exp, exp.key_lo)
    text.write_text('{}\n{"changed": true}\n')
    assert not run_experiment._query_gradient_done(exp, exp.key_lo)
    text.write_text("{}\n{}\n")
    assert run_experiment._query_gradient_done(exp, exp.key_lo)
    probe = exp.theta_ref / "adapter_model.safetensors"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_bytes(b"changed probe")
    assert not run_experiment._query_gradient_done(exp, exp.key_lo)


def test_ref_fingerprint_changes_on_adapter_and_selected_optimizer_replacement(tmp_path):
    ref = tmp_path / "theta_ref"
    ref.mkdir()
    adapter = ref / "adapter_model.safetensors"
    adapter.write_bytes(b"adapter A")
    checkpoint = ref / "checkpoint-10"
    checkpoint.mkdir()
    optimizer = checkpoint / "optimizer.pt"
    optimizer.write_bytes(b"optimizer A")

    first = _gradient.ref_fingerprint(ref)
    replacement = ref / "replacement.safetensors"
    replacement.write_bytes(b"adapter B")
    replacement.replace(adapter)
    second = _gradient.ref_fingerprint(ref)
    assert second != first

    replacement = checkpoint / "replacement.pt"
    replacement.write_bytes(b"optimizer B")
    replacement.replace(optimizer)
    third = _gradient.ref_fingerprint(ref)
    assert third != second


def test_baseline_cache_rejects_a_different_tokenizer(tmp_path):
    exp = replace(
        load("smoke"),
        out_root=tmp_path,
        n_keys=1,
        n_students=1,
        query_n_prompts=2,
        query_n_texts=2,
        query_n_tokens=3,
        query_min_tokens=3,
    )
    key = exp.key_lo
    text, grad = exp.suspect_text(key), exp.suspect_grad(key)
    text.parent.mkdir(parents=True, exist_ok=True)
    grad.parent.mkdir(parents=True, exist_ok=True)
    text.write_text("{}\n{}\n")
    with open(grad, "wb") as fh:
        np.save(fh, np.zeros(4, dtype=np.float32))
    rows, token_rows = [0, 1], [[1, 2, 3], [4, 5, 6]]
    token_hash = token_rows_sha256(token_rows)
    grad.with_suffix(".json").write_text(
        json.dumps(
            {
                "n_texts_used": 2,
                "n_texts_requested": 2,
                "n_rows_offered": 2,
                "n_tokens": 3,
                "min_tokens": 3,
                "input_tokens": 6,
                "eligible_row_indices": rows,
                "eligible_row_indices_sha256": _row_sha(rows),
                "token_ids_sha256": token_hash,
                "tokenizer": exp.ref_model_base,
                "text_sha256": _sha(text),
                "gradient_sha256": _sha(grad),
                "project_dim": exp.project_dim,
                "project_seed": exp.project_seed,
                "adam_precondition": exp.adam_precondition,
                "ref_fingerprint": "noref",
                "base_model": exp.ref_model_base,
                "skip_prompts": exp.query_prompt_offset,
                "skip_texts": 0,
                "max_rows": 0,
                "max_seq_length": 4096,
                "sign": "grad_log_p",
                "text": str(text),
                "suspect": str(exp.merged_student(key)),
            }
        )
    )
    phi = exp.phi_corpus(key)
    phi.parent.mkdir(parents=True, exist_ok=True)
    phi.write_text("{}")
    out = exp.baseline_result(key)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "method": exp.method,
        "key": key,
        "ngram": exp.ngram,
        "gumbel_val": exp.gumbel_val,
        "gamma": exp.gamma,
        "dedup": "v2",
        "corpus": str(phi),
        "corpus_dir": str(exp.phi_dir),
        "n_texts": 2,
        "budget": {
            "max_texts": 2,
            "n_rows_offered": 2,
            "n_tokens_per_response": 3,
            "min_tokens": 3,
            "input_tokens": 6,
            "row_match_asserted": True,
            "eligibility_recomputed_asserted": True,
            "source_row_indices_sha256": _row_sha(rows),
            "token_ids_sha256": token_hash,
            "token_ids_match_asserted": True,
            "text_sha256": _sha(text),
            "tokenizer": exp.ref_model_base,
        },
        "blackbox_rank": {
            "n_keys": 1,
            "candidate_keys": [key],
            "analytic_p_by_key": {str(key): 0.5},
        },
    }
    out.write_text(json.dumps(result))
    assert run_experiment._baseline_done(exp, key)

    result["budget"]["tokenizer"] = "a-different-tokenizer"
    out.write_text(json.dumps(result))
    assert not run_experiment._baseline_done(exp, key)
