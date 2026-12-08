# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Black-box baseline tests."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE.parent))
_PKG = _HERE.name


def _tree(module) -> ast.Module:
    return ast.parse(Path(module.__file__).read_text(encoding="utf-8"))


def _str_keys(node: ast.Dict) -> set[str]:
    return {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}


baselines = importlib.import_module(f"{_PKG}.detector.baselines")
DEDUP = baselines.DEDUP
blackbox = baselines.blackbox
dedup_pairs = baselines.dedup_pairs
prf_params = baselines.prf_params

PRF = prf_params("textseal", 1001, 1, gumbel_val=0.1)


def _bb_records(n: int = 12, length: int = 400, seed: int = 0):
    """Black-box style: the suspect's own tokens are BOTH context and target."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ids = rng.integers(0, 50000, length).tolist()
        out.append({"response_ids": ids, "student_argmax_ids": ids})
    return out


def test_blackbox_uses_v2():
    assert DEDUP == "v2"
    assert blackbox(_bb_records(), "textseal", PRF)["dedup"] == "v2"
    with pytest.raises(ValueError, match="only 'textseal'"):
        prf_params("other", 1001, 1)


def test_corpus_filter_drops_positions_for_blackbox():
    """The φ filter must actually restrict scoring, not silently no-op."""
    recs = [{**r, "prompt_ids": []} for r in _bb_records()]
    plain = blackbox(recs, "textseal", PRF, None)
    corpus = {tuple(c) for c in dedup_pairs(recs, 1, DEDUP)[0][:100]}
    filtered = blackbox(recs, "textseal", PRF, corpus)
    assert filtered["corpus_filter"] is True
    assert filtered["n_scored"] < plain["n_scored"], (filtered["n_scored"], plain["n_scored"])


def test_empty_and_malformed_records_raise():
    with pytest.raises(ValueError, match="no detection records"):
        blackbox([], "textseal", PRF)
    with pytest.raises(ValueError, match="response_ids"):
        blackbox([{"response_ids": [], "student_argmax_ids": []}], "textseal", PRF)


def test_clean_text_is_not_flagged():
    """Random tokens carry no watermark, so p must not be small."""
    p = blackbox(_bb_records(n=20, length=600), "textseal", PRF)["p"]
    assert 0.01 < p < 0.99, p


def test_batched_key_rank_matches_the_single_key_score():
    records = _bb_records(n=6, length=200, seed=4)
    single = blackbox(records, "textseal", PRF)
    keys = list(range(1001, 1021))
    z_by_key, n_by_key = baselines.batched_key_z(records, "textseal", PRF, keys)
    assert set(n_by_key.values()) == {single["n_scored"]}
    assert z_by_key[1001] == pytest.approx(single["z"], abs=1e-6)
    rank = baselines.key_rank(z_by_key, 1001, keys[1:])
    assert rank["n_keys"] == len(keys)
    assert rank["p"] == rank["rank"] / len(keys)


def test_bank_shard_name_includes_ngram_and_window():
    bb = importlib.import_module(f"{_PKG}.detector.build_bank")
    d = Path("/tmp")
    ng1 = bb.shard_path(d, 1001, 256, 8192, 1, 256)
    ng3 = bb.shard_path(d, 1001, 256, 8192, 3, 256)
    assert ng1 != ng3, f"ngram 1 and 3 shards collide at {ng1}"
    assert "ng1" in ng1.name and "ng3" in ng3.name
    wide = bb.shard_path(d, 1001, 256, 8192, 3, 1000)
    assert wide != ng3, f"256- and 1000-token shards collide at {ng3}"
    a = bb.shard_path(d, 1001, 256, 8192, 3, 1000, "aaaa1111")
    b = bb.shard_path(d, 1001, 256, 8192, 3, 1000, "bbbb2222")
    assert a != b, f"shards from two different θ_ref collide at {a}"
    assert "aaaa1111" in a.name


def test_bank_shard_name_includes_the_projector_seed_and_min_tokens():
    bb = importlib.import_module(f"{_PKG}.detector.build_bank")
    d = Path("/tmp")
    base = dict(out_dir=d, key=1001, n=256, d=8192, ngram=3, n_tokens=512, ref_fp="aaaa1111", skip=0)
    s42 = bb.shard_path(**base, min_tokens=512, project_seed=42)
    s7 = bb.shard_path(**base, min_tokens=512, project_seed=7)
    assert s42 != s7, f"two projector seeds collide at {s42}"
    m128 = bb.shard_path(**base, min_tokens=128, project_seed=42)
    assert m128 != s42, f"two min_tokens collide at {s42}"
    assert bb.shard_path(**base) != s42


def test_bank_filename_includes_window():
    """Same for the merged bank: a 256x1000 build must not overwrite 256x256."""
    ex = importlib.import_module(f"{_PKG}.configs.experiments")
    e = ex.load("default")
    other = ex.replace(e, bank_n_tokens=e.bank_n_tokens // 2)
    assert e.bank != other.bank, f"bank path ignores the token window: {e.bank.name}"
    assert str(e.bank_n_tokens) in e.bank.name


def test_gbar_filenames_include_the_token_window():
    ex = importlib.import_module(f"{_PKG}.configs.experiments")
    e = ex.load("default")
    for field in ("query_n_tokens", "query_min_tokens", "query_n_texts"):
        other = ex.replace(e, **{field: getattr(e, field) // 2})
        assert e.suspect_grad(1001) != other.suspect_grad(
            1001
        ), f"suspect ḡ path ignores {field}: {e.suspect_grad(1001).name}"
        assert e.clean_grad("m_t1") != other.clean_grad(
            "m_t1"
        ), f"clean ḡ path ignores {field}: {e.clean_grad('m_t1').name}"
        assert (
            e.clean_grad_glob != other.clean_grad_glob
        ), f"the pool GLOB ignores {field}, so two windows stack into one H0"


def test_gbar_is_written_to_the_exact_path_it_was_asked_for(tmp_path):
    import numpy as np

    qs = importlib.import_module(f"{_PKG}.detector.query_suspect")
    out = tmp_path / "grads" / "stu_key1001_ng1_N64x128m64.npy"
    arr = np.arange(64, dtype=np.float32)
    qs.atomic_np_save(arr, out)
    assert out.is_file(), f"wrote {[p.name for p in out.parent.iterdir()]} instead"
    assert np.array_equal(np.load(out), arr)
    assert not list(out.parent.glob("*.tmp*")), "staging file left behind"


GOLDEN_V2 = {
    "v2_ng2_phi0": (718, 0.8879674423569944, 0.18660549295220233, 0),
    "v2_ng2_phi1": (569, 1.4150720711588942, 0.0802938776683316, 202),
    "v2_ng3_phi0": (910, 0.5833643805695204, 0.2776002427366465, 0),
    "v2_ng3_phi1": (307, -1.4434533462190762, 0.9283561870181912, 619),
}

_GOLDEN_SHAPE = (8, 120, 12, 8)


def _golden_records(n: int, L: int, seed: int, vocab: int = 32000, prompt_len: int = 24) -> list[dict]:
    """Deterministic synthetic records. numpy's Generator is stable across versions for a
    fixed seed and dtype, which is what makes the frozen values reproducible."""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ids = r.integers(0, vocab, size=L).tolist()
        out.append(
            {
                "response_ids": ids,
                "student_argmax_ids": ids,
                "prompt_ids": r.integers(0, vocab, size=prompt_len).tolist(),
            }
        )
    return out


@pytest.mark.parametrize("case", sorted(GOLDEN_V2))
def test_final_v2_dedup_is_frozen(case):
    """Pin the final baseline's count, z and p on a collision-heavy fixture."""
    import logging as _lg

    _, tag, phitag = case.split("_")
    ng, phi_on = int(tag[2:]), phitag == "phi1"
    n_tr, length, vocab, plen = _GOLDEN_SHAPE
    records = _golden_records(n_tr, length, seed=11, vocab=vocab, prompt_len=plen)
    prf = prf_params("textseal", 1001, ng, gumbel_val=0.1)
    corpus = {tuple(r["response_ids"][i - ng : i]) for r in records[:4] for i in range(ng, 60)} if phi_on else None
    trace_detect = importlib.import_module(f"{_PKG}.standalone.trace_detect")
    _lg.disable(_lg.CRITICAL)
    try:
        got = trace_detect.detect_open_weight(records, "textseal", prf, corpus=corpus)
    finally:
        _lg.disable(_lg.NOTSET)
    n, z, p, miss = GOLDEN_V2[case]
    assert got["n_scored"] == n
    assert got["z_score"] == pytest.approx(z, abs=1e-7)
    assert got["p_value"] == pytest.approx(p, abs=1e-7)
    assert int(got.get("n_corpus_miss", 0) or 0) == miss


def test_v2_keeps_distinct_targets_for_a_repeated_context():
    trace_detect = importlib.import_module(f"{_PKG}.standalone.trace_detect")
    recs = [{"response_ids": [1, 2, 1, 3], "student_argmax_ids": [1, 2, 1, 3]}]
    result = trace_detect.detect_open_weight(recs, "textseal", PRF)
    assert result["n_scored"] == 3
    with pytest.raises(ValueError, match="only 'v2'"):
        trace_detect.detect_open_weight(recs, "textseal", PRF, dedup="other")


def test_prop1_excludes_the_prompts_last_ngram():
    """A context equal to the prompt's final n-gram is not scored, even when it is in φ."""
    trace_detect = importlib.import_module(f"{_PKG}.standalone.trace_detect")
    corpus = {(5,), (7,), (8,), (9,)}
    recs = [{"response_ids": [7, 8, 7, 9], "student_argmax_ids": [7, 8, 7, 9], "prompt_ids": [5, 7]}]
    result = trace_detect.detect_open_weight(recs, "textseal", PRF, corpus=corpus)
    assert (result["n_scored"], result["n_corpus_miss"]) == (1, 2)
    recs[0]["prompt_ids"] = [7]
    assert trace_detect.detect_open_weight(recs, "textseal", PRF, corpus=corpus)["n_scored"] == 1


def test_analytic_p_never_serializes_as_zero(monkeypatch):
    import torch

    trace_detect = importlib.import_module(f"{_PKG}.standalone.trace_detect")
    monkeypatch.setattr(
        trace_detect,
        "prf_uniform",
        lambda contexts, targets, key: torch.full((targets.shape[0],), 1.0 - 1e-6, dtype=torch.float32),
    )
    ids = list(range(1001))
    result = trace_detect.detect_open_weight([{"response_ids": ids, "student_argmax_ids": ids}], "textseal", PRF)
    assert result["p_value"] == 1e-300
    assert result["log10_pvalue"] == -300.0


def test_response_filter_precedes_survivor_cap_and_rows_are_recorded():
    class Tok:
        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [[int(x) for x in text.split()] for text in texts]}

    rows = [{"response": "1"}, {"response": "1 2 3 4"}, {"response": "5 6 7 8"}]
    got = baselines.tokenize_responses(rows, Tok(), ngram=1, n_tokens=3, min_tokens=3, max_texts=1)
    assert len(got) == 1 and got[0]["source_row"] == 1
    assert got[0]["response_ids"] == [1, 2, 3]


def test_shard_name_separates_preconditioning_and_watermark_parameters():
    bb = importlib.import_module(f"{_PKG}.detector.build_bank")
    d = Path("/tmp")
    base = dict(
        out_dir=d,
        key=1001,
        n=512,
        d=8192,
        ngram=3,
        n_tokens=512,
        ref_fp="aaaa1111",
        skip=0,
        min_tokens=512,
        project_seed=42,
    )

    on = bb.shard_path(**base, adam=True)
    off = bb.shard_path(**base, adam=False)
    assert on != off, f"preconditioned and un-preconditioned shards collide at {on.name}"
    assert "noprecond" in off.name

    alpha0 = bb.shard_path(**base, gumbel_val=0.0)
    gamma25 = bb.shard_path(**base, gamma=0.25)
    assert alpha0 != on and gamma25 != on
    assert "a0p0" in alpha0.name and "g0p25" in gamma25.name

    assert off == bb.shard_path(**base), "the callable default must be unpreconditioned"
    assert off == bb.shard_path(**base, method="textseal")
    assert "noprecond" not in on.name


def test_shard_dict_records_every_field_the_pinned_config_lists():
    bb = importlib.import_module(f"{_PKG}.detector.build_bank")
    tree = _tree(bb)
    saved = [
        _str_keys(n.args[0])
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", None) == "_atomic_save"
        and n.args
        and isinstance(n.args[0], ast.Dict)
    ]
    shard = [keys for keys in saved if "key" in keys]
    assert len(shard) == 1, "expected exactly one _atomic_save({...}) call that writes a shard"
    got = shard[0]
    alias = {"proj": "xi", "ref_model_path": "ref_fingerprint"}
    locked = [
        "key",
        "proj",
        "sigma",
        "n_scored",
        "n_requested",
        "project_dim",
        "project_seed",
        "method",
        "adam_precondition",
        "ref_model_path",
        "normalized",
        "clean_subtracted",
    ]
    missing = [f for f in locked if alias.get(f, f) not in got]
    assert not missing, f"the shard dict is missing locked field(s) {missing}"

    merged = set().union(
        *(
            _str_keys(n.value)
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Dict)
            and any(isinstance(t, ast.Name) and t.id == "bank" for t in n.targets)
        )
    )
    assert "adam_eps" in merged, "merged_bank_fields lists adam_eps; a different eps is a different preconditioner"


def test_the_merge_refuses_shards_that_disagree_on_method_or_the_preconditioner():
    """The filename separates them; this catches a hand-copied or pre-rename shard."""
    bb = importlib.import_module(f"{_PKG}.detector.build_bank")
    checked = set()
    for n in ast.walk(_tree(bb)):
        if (
            isinstance(n, ast.For)
            and isinstance(n.target, ast.Tuple)
            and [getattr(e, "id", None) for e in n.target.elts] == ["fld", "want"]
            and isinstance(n.iter, ast.Tuple)
        ):
            checked |= {e.elts[0].value for e in n.iter.elts if isinstance(e, ast.Tuple)}
    for fld in (
        "method",
        "gumbel_val",
        "gamma",
        "adam_precondition",
        "project_seed",
        "project_dim",
        "n_tokens",
        "min_tokens",
    ):
        assert fld in checked, f"the merge does not verify {fld} across shards"
    assert "Refusing to build a mixed bank" in Path(bb.__file__).read_text(encoding="utf-8")


def test_phi_is_built_from_the_teachers_sampled_tokens_not_from_retokenized_text():
    bk = importlib.import_module(f"{_PKG}.detector.build_kgram_corpus")

    class Tok:
        def __call__(self, t, **k):
            return {"input_ids": [int(x) for x in t.split()]}

    row = {"token_ids": [9, 8, 7], "response": "1 2 3"}
    assert sorted(bk.kgrams([row], Tok(), 1)) == [
        (8,),
        (9,),
    ], "kgrams re-tokenized `response` even though token_ids was present"
    assert sorted(bk.kgrams([{"response": "1 2 3"}], Tok(), 1)) == [(1,), (2,)]
    assert sorted(bk.kgrams(["1 2 3"], Tok(), 1)) == [
        (1,),
        (2,),
    ], "bare strings must still work; clean-pool text has no token_ids"

    src = Path(bk.__file__).read_text(encoding="utf-8")
    body = src[src.index("def build_corpus") :]
    assert (
        "responses.append(row)" in body
    ), "build_corpus appends only the response string again; token_ids is lost before kgrams"
