# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Prompt partition tests."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parents[1]
_PKG = _HERE.name
sys.path.insert(0, str(_HERE.parent))

ex = importlib.import_module(f"{_PKG}.configs.experiments")
_SRC = (_HERE / "run_experiment.py").read_text(encoding="utf-8")
_TREE = ast.parse(_SRC)


def _phase_body(name: str) -> str:
    """Return a function body without its docstring."""
    for node in _TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            body = node.body[1:] if ast.get_docstring(node) else node.body
            return "\n".join(ast.unparse(s) for s in body)
    raise AssertionError(f"{name} not found in run_experiment.py")


def test_slices_are_disjoint_and_ordered():
    for name in ("default", "smoke"):
        e = ex.load(name)
        warm, cut = e.n_warmup_prompts, e.train_cutoff
        assert 0 < warm < cut, f"{name}: slices out of order (warmup {warm}, cutoff {cut})"
        assert (
            e.n_clean_warmup <= warm
        ), f"{name}: θ_ref trains on {e.n_clean_warmup} traces but only {warm} prompts are reserved for it"
        assert (
            e.n_traces_train <= cut - warm
        ), f"{name}: {e.n_traces_train} distillation traces but only {cut - warm} prompts"


def test_theta_ref_does_not_read_the_adversarys_prompts():
    body = _phase_body("phase_clean")
    assert "prompts_warmup" in body, "phase_clean must read prompts_warmup"
    assert "prompts_train" not in body, "phase_clean reads the ADVERSARY's prompts — the detector cannot know those"


def test_bank_and_queries_are_held_out():
    """Bank and every query read prompts_test, so nothing they measure was distilled."""
    for name in ("phase_wm_bank", "phase_query", "_pool_one"):
        body = _phase_body(name)
        assert "prompts_test" in body, f"{name} must read prompts_test"
        assert "prompts_train" not in body, f"{name} reads distillation prompts"
    train_body = _phase_body("phase_wm_train")
    assert "prompts_train" in train_body and "prompts_test" not in train_body


def test_writer_emits_all_three():
    body = _phase_body("phase_prompts")
    for f in ("prompts_warmup", "prompts_train", "prompts_test"):
        assert f in body, f"phase_prompts does not write {f}"


def test_theta_ref_base_is_independent_of_the_student():
    for name in ("default", "smoke"):
        assert (
            ex.load(name).ref_base or name == "smoke"
        ), f"{name}: ref_base must be set explicitly, not inherited from student_base"
    base = ex.load("default").ref_model_base
    for student in ("Qwen/Qwen3-0.6B", "google/gemma-2-2b", "meta-llama/Llama-3.1-8B"):
        e = ex.load("default", student_base=student)
        assert e.ref_model_base == base, f"θ_ref base followed the student to {student} — it must stay put"
        assert e.ref_model_base != student, f"θ_ref base equals the student ({student})"
    e = ex.load("default", ref_base="Qwen/Qwen2.5-1.5B")
    assert e.student_base == ex.load("default").student_base
    assert e.ref_model_base == "Qwen/Qwen2.5-1.5B"


class _FixtureProvider:
    """Deterministic prompts with their index in the text, so a leak is visible."""

    def __init__(self, n: int) -> None:
        self.n = n

    def load(self, split="train", limit=None):
        from types import SimpleNamespace

        n = self.n if limit is None else min(self.n, limit)
        return [SimpleNamespace(prompt=f"Q{i:06d}", solution=str(i)) for i in range(n)]


def _cut(tmp_path, n_rows=4000, **over):
    """Register the fixture provider, run the REAL phase_prompts, return the sets."""
    import json

    re_ = importlib.import_module(f"{_PKG}.run_experiment")
    dp = importlib.import_module(f"{_PKG}.standalone.dataset_providers")
    dp.DATASET_PROVIDERS["_fixture"] = _FixtureProvider(n_rows)
    e = ex.load("smoke", dataset="_fixture", out_root=tmp_path, **over)
    re_.phase_prompts(e)
    d = e.dir("traces")
    read = lambda p: {json.loads(l)["prompt"] for l in open(p, encoding="utf-8") if l.strip()}  # noqa: E731
    return (read(d / "prompts_warmup.jsonl"), read(d / "prompts_train.jsonl"), read(e.prompts_test), e)


def test_phase_prompts_really_writes_three_disjoint_files(tmp_path):
    warm, train, test, _ = _cut(tmp_path)
    assert warm and train and test, (len(warm), len(train), len(test))
    assert not (train & test), f"{len(train & test)} prompts in BOTH train and test"
    assert not (warm & train), f"{len(warm & train)} prompts in BOTH warmup and train"
    assert not (warm & test), f"{len(warm & test)} prompts in BOTH warmup and test"


def test_the_pca_pool_and_every_verifier_role_read_the_held_out_file(tmp_path):
    """The de-hub fit pool is role 3 and must never see the adversary's prompts."""
    _, train, test, e = _cut(tmp_path)
    import json

    pool_prompts = {json.loads(l)["prompt"] for l in open(e.prompts_test, encoding="utf-8") if l.strip()}
    assert pool_prompts == test and not (pool_prompts & train)


def test_a_changed_slice_boundary_refuses_instead_of_recutting(tmp_path):
    """The resume leak: re-cutting in place moves the boundaries under live traces."""
    import pytest

    _cut(tmp_path)
    with pytest.raises(SystemExit, match="configuration mismatch"):
        _cut(tmp_path, n_clean_warmup=700)


class _DomainProvider(_FixtureProvider):
    """A corpus whose prompts are tagged with the domain, so a leak is visible."""

    def __init__(self, n: int, tag: str) -> None:
        super().__init__(n)
        self.tag = tag

    def load(self, split="train", limit=None):
        from types import SimpleNamespace

        n = self.n if limit is None else min(self.n, limit)
        return [SimpleNamespace(prompt=f"{self.tag} item {i:06d} solve this", solution=str(i)) for i in range(n)]


def _cut_ood(tmp_path, **over):
    import json

    re_ = importlib.import_module(f"{_PKG}.run_experiment")
    dp = importlib.import_module(f"{_PKG}.standalone.dataset_providers")
    dp.DATASET_PROVIDERS["_domA"] = _DomainProvider(4000, "DOMAIN_A")
    dp.DATASET_PROVIDERS["_domB"] = _DomainProvider(4000, "DOMAIN_B")
    e = ex.load("smoke", dataset="_domA", detect_dataset="_domB", out_root=tmp_path, **over)
    re_.phase_prompts(e)
    read = lambda p: {json.loads(l)["prompt"] for l in open(p, encoding="utf-8") if l.strip()}  # noqa: E731
    return read(e.prompts_warmup), read(e.prompts_train), read(e.prompts_test), e


def test_ood_puts_every_verifier_role_in_the_target_domain(tmp_path):
    warm, train, test, e = _cut_ood(tmp_path)
    assert e.is_ood and e.detect_domain == "_domB"
    assert all(p.startswith("DOMAIN_A") for p in train), "the adversary must be on A"
    assert all(p.startswith("DOMAIN_B") for p in warm), "θ_ref must be on B"
    assert all(p.startswith("DOMAIN_B") for p in test), "bank/PCA/query must be on B"
    assert not (warm | test) & train, "a verifier role reached the adversary's prompts"
    assert not warm & test, "θ_ref would be judging prompts it trained on"


def test_ood_shares_the_adversary_and_separates_the_verifier(tmp_path):
    """Both arms must score the IDENTICAL suspect, or the comparison means nothing."""
    a = ex.load("smoke", dataset="_domA", out_root=tmp_path)
    b = ex.load("smoke", dataset="_domA", detect_dataset="_domB", out_root=tmp_path)
    assert a.prompts_train == b.prompts_train
    assert a.wm_traces(1001, "train") == b.wm_traces(1001, "train")
    assert a.student(1001) == b.student(1001)
    for name in (
        "prompts_warmup",
        "prompts_test",
        "clean_traces",
        "theta_ref",
        "bank",
        "clean_grad_glob",
        "results",
        "phi_dir",
    ):
        assert str(getattr(a, name)) != str(getattr(b, name)), f"{name} collides"
    assert a.suspect_grad(1001) != b.suspect_grad(1001)
    assert a.wm_traces(1001, "bank") != b.wm_traces(1001, "bank")
    assert a.domain_tag == "" and a.vroot == a.root and not a.is_ood


def test_ood_refuses_a_circular_warmup(tmp_path):
    import pytest

    re_ = importlib.import_module(f"{_PKG}.run_experiment")
    dp = importlib.import_module(f"{_PKG}.standalone.dataset_providers")
    dp.DATASET_PROVIDERS["_domA"] = _DomainProvider(4000, "DOMAIN_A")
    dp.DATASET_PROVIDERS["_domB"] = _DomainProvider(4000, "DOMAIN_B")
    e = ex.load("smoke", dataset="_domA", detect_dataset="_domB", out_root=tmp_path)
    assert e.is_ood
    sets = {
        e.prompts_warmup: {"shared Q1", "shared Q2", "warm only"},
        e.prompts_train: {"adversary only"},
        e.prompts_test: {"shared Q1", "shared Q2", "test only"},
    }
    with pytest.raises(SystemExit, match="overlap between warmup and detection"):
        re_._check_splits(e, sets, e.prompts_warmup, e.prompts_train)


def test_mcq_corpora_get_an_mcq_system_prompt_and_filter(tmp_path):
    """An MMLU arm must not be asked as a math problem, or filtered as one."""
    pr = importlib.import_module(f"{_PKG}.standalone.prompts")
    assert "math teacher" in pr.system_prompt_for("openr1math")
    assert "math teacher" not in pr.system_prompt_for("benchmark:mmlu")
    assert "multiple-choice" in pr.system_prompt_for("mmlu")
    assert pr.dataset_type_for("openr1math") == "math"
    assert pr.dataset_type_for("benchmark:mmlu") == "mcq"
    assert "boxed" in pr.system_prompt_for("mmlu")


def test_the_warmup_slice_is_also_asserted_against_the_adversary(tmp_path):
    import pytest

    re_ = importlib.import_module(f"{_PKG}.run_experiment")
    e = ex.load("smoke", dataset="openr1math", out_root=tmp_path)
    for leaky in (e.prompts_warmup, e.prompts_test):
        sets = {e.prompts_warmup: {"warm only"}, e.prompts_train: {"distilled Q"}, e.prompts_test: {"test only"}}
        sets[leaky] = sets[leaky] | {"distilled Q"}
        with pytest.raises(SystemExit, match="prompts_train"):
            re_._check_splits(e, sets, e.prompts_warmup, e.prompts_train)
    clean = {e.prompts_warmup: {"a"}, e.prompts_train: {"b"}, e.prompts_test: {"c"}}
    assert re_._check_splits(e, clean, e.prompts_warmup, e.prompts_train) == 0


def test_duplicate_questions_across_the_cutoff_never_reach_the_slices(tmp_path):
    import json

    class _Dup(_FixtureProvider):
        def load(self, split="train", limit=None):
            rows = super().load(split, limit)
            for i, r in enumerate(rows):
                r.prompt = f"Q{i % 500:06d}"
            return rows

    re_ = importlib.import_module(f"{_PKG}.run_experiment")
    dp = importlib.import_module(f"{_PKG}.standalone.dataset_providers")
    dp.DATASET_PROVIDERS["_dup"] = _Dup(40000)
    e = ex.load(
        "smoke",
        dataset="_dup",
        out_root=tmp_path,
        n_clean_warmup=100,
        train_cutoff=300,
        bank_n_texts=64,
        query_n_texts=64,
        n_traces_train=200,
    )
    try:
        re_.phase_prompts(e)
    except SystemExit:
        return
    sets = [
        {json.loads(ln)["prompt"] for ln in open(p, encoding="utf-8") if ln.strip()}
        for p in (e.prompts_warmup, e.prompts_train, e.prompts_test)
    ]
    warm, train, test = sets
    assert not (warm | test) & train, "DETECTION ∩ DISTILLED leaked past dedup"
    assert not warm & test, "warm-up ∩ detection leaked past dedup"
    assert len(warm) == e.n_warmup_prompts, (len(warm), e.n_warmup_prompts)
    assert len(train) == e.train_cutoff - e.n_warmup_prompts, len(train)


def test_load_deduplicates_and_still_fills_the_requested_count(tmp_path):
    import json

    re_ = importlib.import_module(f"{_PKG}.run_experiment")
    dp = importlib.import_module(f"{_PKG}.standalone.dataset_providers")

    class _Half(_FixtureProvider):
        """Every question appears exactly twice."""

        def load(self, split="train", limit=None):
            rows = super().load(split, limit)
            for i, r in enumerate(rows):
                r.prompt = f"Q{i // 2:06d}"
            return rows

    dp.DATASET_PROVIDERS["_half"] = _Half(40000)
    e = ex.load("smoke", dataset="_half", out_root=tmp_path)
    re_.phase_prompts(e)
    n = {
        p.name: len([1 for ln in open(p, encoding="utf-8") if ln.strip()])
        for p in (e.prompts_warmup, e.prompts_train, e.prompts_test)
    }
    assert n[e.prompts_warmup.name] == e.n_warmup_prompts, n
    assert n[e.prompts_train.name] == e.train_cutoff - e.n_warmup_prompts, n
    assert n[e.prompts_test.name] >= e.n_test_prompts, n
    man = json.loads((e.vdir("traces") / "prompt_provenance.json").read_text())
    assert man["detection_x_distilled"] == 0 and man["warmup_x_detection"] == 0, man
    assert man["bank_x_query"] == 0 and man["query_prompt_offset"] == e.query_prompt_offset


def test_every_generation_site_states_the_domain_it_is_generating_in():
    import ast

    src = (_HERE / "run_experiment.py").read_text(encoding="utf-8")
    want = {"phase_clean": "exp.detect_domain", "phase_wm_train": "exp.dataset", "phase_wm_bank": "exp.detect_domain"}
    seen = {}
    for node in ast.parse(src).body:
        if not (isinstance(node, ast.FunctionDef) and node.name in want):
            continue
        body = ast.unparse(node)
        assert "generate_traces" in body, f"{node.name} no longer generates traces"
        assert "'--dataset'" in body, (
            f"{node.name} passes --prompts-file without --dataset, so generation falls "
            f"back to the openr1math system prompt whatever the domain"
        )
        after = body[body.index("'--dataset'") :]
        seen[node.name] = after.split(",")[1].strip()
    assert seen == want, f"wrong domain handed to generation: {seen}, want {want}"


def test_generate_traces_refuses_a_prompts_file_with_no_domain():
    """The guard behind the test above, at the callee."""
    import pytest

    gt = importlib.import_module(f"{_PKG}.attack.generate_traces")
    with pytest.raises(SystemExit, match="--dataset is required with --prompts-file"):
        gt.main(["--teacher", "t", "--key", "0", "--prompts-file", "p.jsonl", "--out", "o.jsonl"])


def test_the_prompt_format_guard_catches_a_math_vs_mcq_crossing(tmp_path):
    import json

    re_ = importlib.import_module(f"{_PKG}.run_experiment")
    pr = importlib.import_module(f"{_PKG}.standalone.prompts")

    def write(p, system, n=8):
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            for i in range(n):
                fh.write(json.dumps({"prompt": f"System: {system}\n\nQ{i}", "response": "r"}) + "\n")
        return p

    math_p = write(tmp_path / "math.jsonl", pr.system_prompt_for("openr1math"))
    mcq_p = write(tmp_path / "mcq.jsonl", pr.system_prompt_for("mmlu"))
    gsm_p = write(tmp_path / "gsm.jsonl", pr.system_prompt_for("gsm8k"))

    h_math = re_._prompt_head(math_p)
    assert len(h_math) >= 16, "the guard would early-return on this fixture"
    assert not re_._prompt_head(mcq_p).startswith(
        h_math[:64]
    ), "math vs MCQ shares a 64-char prefix — the guard cannot see the crossing"
    assert re_._prompt_head(gsm_p).startswith(
        h_math[:64]
    ), "gsm8k and openr1math no longer share a system prompt; update the comment"


def test_theta_refs_own_traces_are_in_the_prompt_format_guard():
    body = _phase_body("_check_prompt_format")
    assert "clean_traces" in body, "_check_prompt_format does not check θ_ref's own warm-up traces"
    for role in ("suspect_text", "clean_text"):
        assert role in body, f"_check_prompt_format stopped checking {role}"


def test_the_suspect_is_scored_on_its_own_block_of_prompts_test(tmp_path):
    import pytest

    for fn in ("phase_wm_bank", "phase_query", "_pool_one"):
        body = _phase_body(fn)
        assert "prompts_test" in body, f"{fn} no longer reads prompts_test"
    assert "'--skip-prompts'" in _phase_body("phase_query"), (
        "phase_query dropped --skip-prompts, so the suspect is generated on the bank's "
        "and the pool's own prompts again"
    )
    assert "query_prompt_offset" in _phase_body(
        "phase_query"
    ), "phase_query passes some other offset than exp.query_prompt_offset"
    for fn in ("phase_wm_bank", "_pool_one"):
        assert "skip-prompts" not in _phase_body(
            fn
        ), f"{fn} skips prompts — the bank and the de-hub pool belong in block one"

    e = ex.load("smoke", out_root=tmp_path)
    assert e.query_prompt_offset == e.n_traces_bank_gen
    assert e.n_test_prompts == e.query_prompt_offset + e.query_n_prompts
    for name in ("default", "smoke"):
        p = ex.load(name)
        assert p.query_prompt_offset >= p.query_n_prompts, (
            f"{name}: the de-hub pool reads [0,{p.query_n_prompts}) but the suspect's "
            f"block starts at {p.query_prompt_offset} — H0 is on the suspect's prompts"
        )
        p.validate()
    with pytest.raises(SystemExit, match="query_prompt_offset"):
        ex.load(
            "smoke",
            query_n_prompts=ex.load("smoke").n_traces_bank_gen + 1,
            query_n_texts=ex.load("smoke").n_traces_bank_gen + 1,
        ).validate()


def test_read_prompt_block_returns_the_block_it_was_asked_for(tmp_path):
    import json

    import pytest

    qs = importlib.import_module(f"{_PKG}.detector.query_suspect")
    p = tmp_path / "prompts_test.jsonl"
    p.write_text("".join(json.dumps({"prompt": f"Q{i:04d}"}) + "\n" for i in range(192)))

    bank, query = qs.read_prompt_block(p, 128, 0), qs.read_prompt_block(p, 64, 128)
    assert bank[0] == "Q0000" and bank[-1] == "Q0127" and len(bank) == 128
    assert query[0] == "Q0128" and query[-1] == "Q0191" and len(query) == 64
    assert not set(bank) & set(query)
    with pytest.raises(SystemExit, match="no rows"):
        qs.read_prompt_block(p, 64, 192)


def test_phase_prompts_writes_two_disjoint_blocks_into_prompts_test(tmp_path):
    import json

    import pytest

    *_, e = _cut(tmp_path)
    test = [json.loads(l)["prompt"] for l in open(e.prompts_test, encoding="utf-8") if l.strip()]
    off, n_q = e.query_prompt_offset, e.query_n_prompts
    assert len(test) >= off + n_q, f"prompts_test has {len(test)} rows, needs {off + n_q} for the two blocks"
    bank_block, query_block = set(test[:off]), set(test[off : off + n_q])
    assert (
        len(bank_block & query_block) == 0
    ), f"{len(bank_block & query_block)} prompts in BOTH the bank block and the suspect's"
    assert len(bank_block) == off and len(query_block) == n_q, "duplicate rows in a block"

    re_ = importlib.import_module(f"{_PKG}.run_experiment")
    with pytest.raises(SystemExit, match="need"):
        re_._check_test_blocks(e, test[: off + n_q - 1])
    with pytest.raises(SystemExit, match="duplicate prompt"):
        re_._check_test_blocks(e, ["dup"] * (off + n_q))


def test_a_pre_split_suspect_text_is_refused_instead_of_reused(tmp_path):
    import json

    import pytest

    *_, e = _cut(tmp_path)
    re_ = importlib.import_module(f"{_PKG}.run_experiment")
    test = [json.loads(l)["prompt"] for l in open(e.prompts_test, encoding="utf-8") if l.strip()]
    key = e.student_keys[0]
    out = e.suspect_text(key)
    out.parent.mkdir(parents=True, exist_ok=True)

    def write(first_prompt, rendered=False):
        body = f"<|im_start|>user\n{first_prompt}<|im_end|>" if rendered else first_prompt
        out.write_text(json.dumps({"prompt": body, "response": "x"}) + "\n")

    assert not out.exists()
    re_._assert_suspect_text_is_on_the_query_block(e, key)

    write(test[0])
    with pytest.raises(SystemExit, match="prompt block mismatch"):
        re_._assert_suspect_text_is_on_the_query_block(e, key)

    write(test[e.query_prompt_offset])
    re_._assert_suspect_text_is_on_the_query_block(e, key)
    write(test[e.query_prompt_offset], rendered=True)
    re_._assert_suspect_text_is_on_the_query_block(e, key)
