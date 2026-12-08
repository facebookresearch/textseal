# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Run the complete detection pipeline under ``exp.root``.

WM-Basin tests whether a suspect model was distilled from a teacher whose outputs carry a TextSeal watermark,
and under which key. This module runs the whole experiment: it simulates adversaries (students distilled from
the watermarked teacher), then runs the detector and a TextSeal text-detector baseline on them. Each phase is a
function ``phase_<name>(exp, shard)``; most launch the package's module CLIs as child processes:

    prompts   split the prompt corpora into value-disjoint slices, one per role
    clean     unwatermarked teacher traces on the warm-up prompts
    warmup    θ_ref: a LoRA probe trained on the clean traces; every gradient is taken at θ_ref
    wm_train  watermarked teacher traces on the adversary's prompts, one set per student key
    distill   one LoRA student per student key (the first ``n_students`` keys): the simulated adversaries
    wm_bank   watermarked teacher traces on held-out bank prompts, one set per candidate key
    bank      ξ_k: mean projected gradient of log p(text | θ_ref) over key k's bank traces
    pool      clean (model, temperature) cells answer held-out prompts; their gradients fit de-hub
              and serve as negatives
    query     each suspect answers its own held-out prompt block in the teacher's chat template and
              system prompt; ḡ is the mean projected gradient of its answers
    baseline  the TextSeal text detector on the same suspect rows and token windows
    score     de-hub, ψ_k = ⟨ḡ, ξ_k⟩ / ‖ξ_k‖, p = rank(k*) / K over the true key and the decoys,
              and TPR at fixed false-positive rates

Run all phases in order with one command from the package's parent directory, for example
``python -m wmbasin.run_experiment --preset smoke``. ``--phase`` runs one phase and ``--from-phase`` runs from a
phase to the end. ``slurm_submit.sh`` runs the same phases as a Slurm job DAG: ``--shard i/n`` splits keys,
students or clean cells across array tasks, and the extra ``merge`` phase stacks the bank shards.

Phases skip work whose outputs are already complete, so a rerun or a Slurm requeue resumes where it stopped.
Gradients, φ corpora and baseline results are also checked against the current settings, and the score phase
refuses mismatched inputs. File names do not encode every setting, so reuse an output root only for the same
configuration.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from ._common import DEDUP as BASELINE_DEDUP
from ._common import row_index_sha256 as _row_index_sha256
from ._common import sha256_file as _file_sha256
from .configs.experiments import Experiment, check, load
from .standalone.config import allow_remote_code
from .standalone.prompts import dataset_type_for

logger = logging.getLogger(__name__)

# Standard phases, in an order that respects their dependencies; --from-phase runs a suffix of this list.
PHASES = ["prompts", "clean", "warmup", "wm_train", "distill", "wm_bank", "bank", "pool", "query", "baseline", "score"]

# Run only by name. The unsharded bank phase merges its own shards; the Slurm DAG merges in a separate CPU job.
EXTRA_PHASES = ["merge"]

# Child steps run as python -m <PKG>.<module>, under the name this package was imported with.
PKG = __package__ or "wmbasin"
# Written into a merged student's folder once its model and tokenizer are both saved.
MERGE_COMPLETE = "merge_complete.json"


def _done(p: Path, rows: int | None = None) -> bool:
    """Accept a non-empty artifact, optionally requiring complete JSONL rows.

    Phases use this to skip finished work. With ``rows``, a file cut short by a requeue (too few rows, or a
    partial last row) counts as not done, so the step runs again.
    """
    if not p.exists():
        return False
    if p.is_dir():
        return any(p.iterdir())
    if p.stat().st_size == 0:
        return False
    if rows is None:
        return True
    n, last = 0, b""
    with open(p, "rb") as fh:
        for ln in fh:
            if ln.strip():
                n, last = n + 1, ln
    if n < rows:
        logger.warning(
            "[resume] %s has %d/%d rows — treating as INCOMPLETE and "
            "regenerating (a requeue mid-write leaves a valid short file)",
            p.name,
            n,
            rows,
        )
        return False
    try:
        json.loads(last)
    except ValueError:
        logger.warning("[resume] %s ends in a partial row — treating as INCOMPLETE", p.name)
        return False
    return True


def _gradient_done(p: Path) -> bool:
    """A gradient is complete only together with parseable row provenance.

    The ``.json`` sidecar must hold every required field, and the ``.npy`` must hash to its ``gradient_sha256``,
    so a vector that was rewritten or cut short without its sidecar is not reused.
    """
    if not _done(p):
        return False
    side = p.with_suffix(".json")
    if not _done(side):
        return False
    try:
        meta = json.loads(side.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    required = {
        "n_texts_used",
        "n_tokens",
        "min_tokens",
        "text_sha256",
        "gradient_sha256",
        "eligible_row_indices",
        "eligible_row_indices_sha256",
        "token_ids_sha256",
        "tokenizer",
    }
    if not required <= set(meta):
        return False
    return _file_sha256(p) == meta["gradient_sha256"]


def _phi_done(
    path: Path, source: Path, ngram: int, n_requested: int, tokenizer: str = "", verify_source_hash: bool = True
) -> bool:
    """Validate a cached Proposition-1 corpus against the trace file that made it.

    φ for a key is the set of ``ngram``-token contexts in that key's bank traces. Its metadata must match the
    source, n-gram, row budget and tokenizer and, unless ``verify_source_hash`` is False, the source's SHA-256.
    """
    if not (_done(path) and _done(source, rows=n_requested)):
        return False
    try:
        meta = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    expected = {"ngram": ngram, "source": str(source), "skip": 0, "n_requested": n_requested, "n_used": n_requested}
    if tokenizer:
        expected["tokenizer"] = tokenizer
    if any(meta.get(k) != v for k, v in expected.items()):
        return False
    if not bool(meta.get("corpus")):
        return False
    if not verify_source_hash:
        return bool(meta.get("source_sha256"))
    return _file_sha256(source) == meta.get("source_sha256")


def _gradient_matches_exp(grad: Path, text: Path, exp: Experiment, *, suspect: str, skip_prompts: int) -> bool:
    """Validate a cached ḡ against its current text, probe and read protocol.

    The sidecar must record the settings this config would use now, and the text must be unchanged. File names
    do not encode every setting (θ_ref, for one), so each field is compared.
    """
    if not (_gradient_done(grad) and _done(text)):
        return False
    try:
        meta = json.loads(grad.with_suffix(".json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    from ._gradient import ref_fingerprint
    from .standalone.tokenization import _resolve_tokenizer_name

    rows = [int(i) for i in meta.get("eligible_row_indices", [])]
    expected = {
        "n_rows_offered": exp.query_n_prompts,
        "n_texts_requested": exp.query_n_texts,
        "n_tokens": exp.query_n_tokens,
        "min_tokens": exp.query_min_tokens,
        "project_dim": exp.project_dim,
        "project_seed": exp.project_seed,
        "adam_precondition": exp.adam_precondition,
        "ref_fingerprint": ref_fingerprint(exp.theta_ref),
        "base_model": exp.ref_model_base,
        "skip_prompts": skip_prompts,
        "skip_texts": 0,
        "max_rows": 0,
        # query_suspect's default; no phase passes --max-seq-length.
        "max_seq_length": 4096,
        "sign": "grad_log_p",
        "text": str(text),
        "suspect": suspect,
        "tokenizer": _resolve_tokenizer_name(exp.ref_model_base),
    }
    if any(meta.get(name) != value for name, value in expected.items()):
        return False
    # The text must be unchanged and hold every offered row. The selected rows must be unique, sorted, inside the
    # offered block and match their hash, and each must contribute exactly query_n_tokens tokens.
    if meta.get("text_sha256") != _file_sha256(text):
        return False
    with open(text, "rb") as fh:
        if sum(1 for line in fh if line.strip()) != exp.query_n_prompts:
            return False
    if rows != sorted(set(rows)) or any(i < 0 or i >= exp.query_n_prompts for i in rows):
        return False
    if meta.get("eligible_row_indices_sha256") != _row_index_sha256(rows):
        return False
    if int(meta.get("n_texts_used", -1)) != len(rows):
        return False
    return meta.get("input_tokens") == len(rows) * exp.query_n_tokens and bool(meta.get("token_ids_sha256"))


def _query_gradient_done(exp: Experiment, key: int) -> bool:
    """True when suspect ``key``'s cached ḡ matches its current query-block text and this config."""
    return _gradient_matches_exp(
        exp.suspect_grad(key),
        exp.suspect_text(key),
        exp,
        suspect=str(exp.merged_student(key)),
        skip_prompts=exp.query_prompt_offset,
    )


def _baseline_done(exp: Experiment, key: int) -> bool:
    """True only when the cached baseline is bound to this query and config.

    The result must be newer than its inputs and must have read the rows the suspect's ḡ selected (the first
    ``baseline_max_texts`` of them under a cap), under the current scheme, φ corpora and candidate keys.
    """
    out = exp.baseline_result(key)
    side = exp.suspect_grad(key).with_suffix(".json")
    text = exp.suspect_text(key)
    if not (_done(out) and _query_gradient_done(exp, key) and _done(text)):
        return False
    phi_paths = [exp.phi_corpus(k) for k in exp.keys]
    if any(not _done(path) for path in phi_paths):
        return False
    # A rebuilt corpus invalidates cached scores even when its path is unchanged.
    newest_input = max(
        [side.stat().st_mtime_ns, text.stat().st_mtime_ns] + [path.stat().st_mtime_ns for path in phi_paths]
    )
    if out.stat().st_mtime_ns < newest_input:
        return False
    try:
        data = json.loads(out.read_text())
        qmeta = json.loads(side.read_text())
    except (OSError, json.JSONDecodeError):
        return False

    budget = data.get("budget") or {}
    rank = data.get("blackbox_rank") or {}
    max_texts = exp.baseline_max_texts or exp.query_n_texts
    query_rows = [int(i) for i in qmeta.get("eligible_row_indices", [])]
    used_rows = query_rows[:max_texts]
    expected = {
        "method": exp.method,
        "key": key,
        "ngram": exp.ngram,
        "gumbel_val": exp.gumbel_val,
        "gamma": exp.gamma,
        "dedup": BASELINE_DEDUP,
        "corpus": str(exp.phi_corpus(key)),
        "corpus_dir": str(exp.phi_dir),
    }
    if any(data.get(name) != value for name, value in expected.items()):
        return False
    if budget.get("max_texts") != max_texts:
        return False
    if budget.get("n_rows_offered") != exp.query_n_prompts:
        return False
    if budget.get("n_tokens_per_response") != exp.query_n_tokens:
        return False
    if budget.get("min_tokens") != exp.query_min_tokens:
        return False
    if not budget.get("row_match_asserted"):
        return False
    if not budget.get("eligibility_recomputed_asserted"):
        return False
    if qmeta.get("text_sha256") != _file_sha256(text):
        return False
    if budget.get("text_sha256") != qmeta.get("text_sha256"):
        return False
    if budget.get("tokenizer") != qmeta.get("tokenizer"):
        return False
    if budget.get("source_row_indices_sha256") != _row_index_sha256(used_rows):
        return False
    # Without a cap the baseline reads every ḡ row, so its token IDs must also be identical.
    if not exp.baseline_max_texts:
        if budget.get("token_ids_sha256") != qmeta.get("token_ids_sha256"):
            return False
        if not budget.get("token_ids_match_asserted"):
            return False
    if int(data.get("n_texts", -1)) != len(used_rows):
        return False
    if budget.get("input_tokens") != len(used_rows) * exp.query_n_tokens:
        return False
    candidates = rank.get("candidate_keys") or []
    analytic_keys = (rank.get("analytic_p_by_key") or {}).keys()
    return (
        int(rank.get("n_keys", 0)) == exp.n_keys
        and sorted(int(k) for k in candidates) == sorted(exp.keys)
        and sorted(int(k) for k in analytic_keys) == sorted(exp.keys)
    )


# Environment for every child step: thread pools capped at 8, the CPUs slurm_submit.sh requests per task, and
# unbuffered output so the logs stay current.
_CHILD_ENV = {
    "OMP_NUM_THREADS": "8",
    "MKL_NUM_THREADS": "8",
    "OPENBLAS_NUM_THREADS": "8",
    "NUMEXPR_MAX_THREADS": "8",
    "NUMEXPR_NUM_THREADS": "8",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1",
    # query_suspect uses vLLM and torch in one process; spawn avoids CUDA reinit errors.
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
}

# Wall-clock limit per child step. slurm_submit.sh defaults DD_STEP_TIMEOUT_S to 90% of the job's time limit, so a
# stuck step is killed and reported before Slurm kills the job.
STEP_TIMEOUT_S = int(os.environ.get("DD_STEP_TIMEOUT_S", "21600"))


def _run(argv: list[str], what: str, timeout: int = STEP_TIMEOUT_S) -> None:
    """Run a module CLI and kill its complete vLLM process group on timeout.

    Raise ``RuntimeError`` if the step exits non-zero or times out.
    """
    import signal

    cmd = [sys.executable, "-m", *argv]
    logger.info("[%s] %s", what, " ".join(cmd[2:]))
    t0 = time.time()
    # A new session gives the child its own process group, so a timeout also kills the vLLM workers it started.
    p = subprocess.Popen(cmd, env={**os.environ, **_CHILD_ENV}, start_new_session=True)
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            p.kill()
        p.wait()
        under_slurm = bool(os.environ.get("SLURM_JOB_ID"))
        training = any(k in what for k in ("distill", "warmup"))
        remedy = (
            "raise the preset's time_limit (DD_STEP_TIMEOUT_S is already 90% of it, so "
            "raising that alone just hands the kill to SLURM)"
            if under_slurm
            else f"raise DD_STEP_TIMEOUT_S (currently {STEP_TIMEOUT_S}s)"
        )
        extra = " Training restarts from the beginning." if training else ""
        raise RuntimeError(f"{what} exceeded {timeout}s. {remedy}.{extra} Command: {' '.join(cmd[2:])}") from None
    if rc:
        raise RuntimeError(f"{what} failed (exit {rc}): {' '.join(cmd[2:])}")
    logger.info("[%s] done in %.1f min", what, (time.time() - t0) / 60)


def _shard(items: list, shard: str):
    """Return task i's share of ``items`` for ``shard="i/n"`` (every n-th item from index i); all items if empty."""
    if not shard:
        return items
    i, n = (int(x) for x in shard.split("/"))
    return items[i::n]


def phase_prompts(exp: Experiment, shard: str = "") -> None:
    """Write value-disjoint warm-up, adversary, bank/pool/φ, and query slices.

    Bank/pool/φ use test rows before ``query_prompt_offset``; suspects use rows after
    it, preventing prompt overlap from contributing to ⟨ḡ, ξ_k⟩.
    """
    warmup_p, train_p = exp.prompts_warmup, exp.prompts_train
    manifest = exp.vdir("traces") / "prompt_provenance.json"
    # The settings that decide the slices; the manifest records them and reruns compare against it.
    want = {
        "dataset": exp.dataset,
        "detect_domain": exp.detect_domain,
        "n_warmup_prompts": exp.n_warmup_prompts,
        "train_cutoff": exp.train_cutoff,
        "query_prompt_offset": exp.query_prompt_offset,
        "n_test_wanted": exp.n_test_prompts,
    }
    # When all three slice files exist they are kept. A recorded manifest must match the config; a missing one
    # is written from the files after the disjointness checks pass.
    if _done(warmup_p) and _done(train_p) and _done(exp.prompts_test):
        if manifest.exists():
            got = json.loads(manifest.read_text())
            drift = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
            if drift:
                raise SystemExit(f"[prompts] configuration mismatch: {drift}. Use a fresh out_root.")
            logger.info("[prompts] already built, provenance matches")
        else:
            rows_of = {
                p: [json.loads(ln)["prompt"] for ln in open(p, encoding="utf-8") if ln.strip()]
                for p in (warmup_p, train_p, exp.prompts_test)
            }
            sets = {p: set(v) for p, v in rows_of.items()}
            warm_leak = _check_splits(exp, sets, warmup_p, train_p)
            _check_test_blocks(exp, rows_of[exp.prompts_test])
            # The zero overlaps hold because the two checks above stop the run otherwise.
            manifest.write_text(
                json.dumps(
                    {
                        **want,
                        "n_warmup": len(sets[warmup_p]),
                        "n_train": len(sets[train_p]),
                        "n_test": len(sets[exp.prompts_test]),
                        "detection_x_distilled": 0,
                        "bank_x_query": 0,
                        "warmup_x_detection": warm_leak,
                    },
                    indent=1,
                )
            )
            logger.warning("[prompts] backfilled missing provenance manifest")
        return

    from .standalone.dataset_providers import _get_provider

    warm, cut = exp.n_warmup_prompts, exp.train_cutoff
    if warm >= cut:
        raise SystemExit(
            f"n_warmup_prompts={warm} must leave room below train_cutoff={cut} for the adversary's prompts"
        )

    def _load(name: str, need: int, role: str) -> list:
        """Return up to ``need`` rows of corpus ``name`` whose prompts are distinct after whitespace normalization.

        Dropping duplicates makes slices cut by index disjoint by value too. When duplicates leave fewer than
        ``need`` rows, read twice as many raw rows and retry, up to four reads.
        """
        got: list = []
        raw = limit = need
        for _ in range(4):
            got, seen, raw = [], set(), 0
            for ex in _get_provider(name).load("train", limit):
                raw += 1
                key = " ".join(ex.prompt.split())
                if key in seen:
                    continue
                seen.add(key)
                got.append(ex)
                if len(got) >= need:
                    break
            if len(got) >= need or raw < limit:
                break
            limit *= 2
        if raw > len(got):
            logger.info("[prompts] %s: dropped %d duplicate prompt(s) for %s", name, raw - len(got), role)
        if len(got) < need:
            logger.warning("[prompts] %s gave %d/%d distinct rows for %s", name, len(got), need, role)
        return got

    # Out of domain, the verifier's warm-up and test slices come from the detection corpus. In both modes the
    # adversary's slice is rows [warm, cut) of dataset; its prompts, traces and students live outside the
    # per-domain folder and are shared by in-domain and OOD runs.
    need_b = warm + exp.n_test_prompts
    if exp.is_ood:
        rows = _load(exp.dataset, cut, "the adversary's slice")
        if len(rows) <= warm:
            raise SystemExit(
                f"{exp.dataset} gave {len(rows)} usable rows but the adversary's slice "
                f"starts at {warm} — nothing left to distil on."
            )
        rows_b = _load(exp.detect_domain, need_b, "the detection slices")
        if len(rows_b) <= warm:
            raise SystemExit(
                f"detect_dataset={exp.detect_domain} gave {len(rows_b)} usable rows but "
                f"the warm-up alone needs {warm} and the bank+query want "
                f"{need_b - warm} more. An OOD corpus must supply >= {need_b} usable "
                f"rows; lower n_clean_warmup / n_traces_phi, or use a bigger split."
            )
        chunks = {warmup_p: rows_b[:warm], train_p: rows[warm:cut], exp.prompts_test: rows_b[warm:]}
    else:
        rows = _load(exp.dataset, cut + exp.n_test_prompts, "all three slices")
        if len(rows) <= cut:
            raise SystemExit(
                f"{exp.dataset} gave {len(rows)} usable rows but "
                f"train_cutoff={cut} — no prompts left for detection."
            )
        chunks = {warmup_p: rows[:warm], train_p: rows[warm:cut], exp.prompts_test: rows[cut:]}
    sets = {p: {r.prompt for r in chunk} for p, chunk in chunks.items()}
    warm_leak = _check_splits(exp, sets, warmup_p, train_p)
    _check_test_blocks(exp, [r.prompt for r in chunks[exp.prompts_test]])
    for path, chunk in chunks.items():
        with open(path, "w", encoding="utf-8") as fh:
            for r in chunk:
                fh.write(json.dumps({"prompt": r.prompt, "solution": r.solution}) + "\n")
    manifest.write_text(
        json.dumps(
            {
                **want,
                "n_rows_loaded": len(rows),
                "n_warmup": len(sets[warmup_p]),
                "n_train": len(sets[train_p]),
                "n_test": len(sets[exp.prompts_test]),
                "detection_x_distilled": 0,
                "bank_x_query": 0,
                "warmup_x_detection": warm_leak,
            },
            indent=1,
        )
    )
    logger.info(
        "[prompts] warmup=%d train=%d test=%d bank=[0,%d) query=[%d,%d) -> %s",
        len(sets[warmup_p]),
        len(sets[train_p]),
        len(sets[exp.prompts_test]),
        exp.query_prompt_offset,
        exp.query_prompt_offset,
        exp.query_prompt_offset + exp.query_n_prompts,
        exp.dir("traces"),
    )


def _check_test_blocks(exp: Experiment, test_rows: list) -> None:
    """Require complete, value-disjoint bank/pool/φ and suspect prompt blocks.

    ``prompts_test`` holds the bank block (rows before ``query_prompt_offset``, also read by the pool and φ),
    then the suspects' block of ``query_n_prompts`` rows.
    """
    off, n_q = exp.query_prompt_offset, exp.query_n_prompts
    if len(test_rows) < off + n_q:
        raise SystemExit(
            f"[prompts] {exp.prompts_test.name} has {len(test_rows)} rows; need {off + n_q}. Use a fresh out_root."
        )
    leak = set(test_rows[:off]) & set(test_rows[off : off + n_q])
    if leak:
        raise SystemExit(f"[prompts] {len(leak)} duplicate prompt(s) cross the bank/query boundary: {sorted(leak)[:2]}")


def _check_splits(exp: Experiment, sets: dict, warmup_p, train_p) -> int:
    """Assert verifier/adversary disjointness; return the size of the warm-up/detection overlap.

    A real verifier cannot know the adversary's prompts, and detection must use prompts no student trained on.
    Warm-up/detection overlap stops an out-of-domain run and only warns in domain.
    """
    for role, path in (("θ_ref warm-up", warmup_p), ("detection (bank/PCA/query)", exp.prompts_test)):
        leak = sets[path] & sets[train_p]
        if leak:
            raise SystemExit(
                f"[prompts] {len(leak)} prompt(s) overlap between {role} and prompts_train: {sorted(leak)[:2]}"
            )

    warm_leak = sets[warmup_p] & sets[exp.prompts_test]
    if warm_leak and exp.is_ood:
        raise SystemExit(
            f"[prompts] {len(warm_leak)} prompt(s) overlap between warmup and detection: {sorted(warm_leak)[:2]}"
        )
    if warm_leak:
        logger.warning("[prompts] %d prompt(s) overlap between warmup and test", len(warm_leak))
    return len(warm_leak)


def phase_clean(exp: Experiment, shard: str = "") -> None:
    """Generate unwatermarked verifier-domain warm-up traces for θ_ref.

    θ_ref is trained on text with no watermark, so it is not tuned toward any candidate key.
    """
    # A partial trace file must never train θ_ref.
    if _done(exp.clean_traces, rows=exp.n_clean_warmup):
        logger.info("[clean] already generated")
        return
    _run(
        [
            f"{PKG}.attack.generate_traces",
            "--teacher",
            exp.teacher,
            # The control method samples without a watermark, so the key value has no effect.
            "--key",
            "0",
            "--method",
            "control",
            "--ngram",
            str(exp.ngram),
            "--gamma",
            str(exp.gamma),
            "--prompts-file",
            str(exp.prompts_warmup),
            "--dataset",
            exp.detect_domain,
            "--max-examples",
            str(exp.n_clean_warmup),
            "--expect-rows",
            str(exp.n_clean_warmup),
            "--max-new-tokens",
            str(exp.gen_max_new_tokens),
            "--temperature",
            str(exp.gen_temperature),
            "--tp-size",
            str(exp.gen_tp_size),
            "--out",
            str(exp.clean_traces),
        ],
        "clean",
    )


def phase_warmup(exp: Experiment, shard: str = "") -> None:
    """Train θ_ref, the LoRA probe at which every bank, pool and query gradient is taken, on the clean traces.

    An existing adapter is reused; with ``--ref-lora`` that is the adapter given.
    """
    if _done(exp.theta_ref / "adapter_model.safetensors"):
        logger.info("[warmup] θ_ref already trained")
        return
    _run(
        [
            f"{PKG}.detector.warmup_ref",
            "--clean-traces",
            str(exp.clean_traces),
            "--student-model",
            exp.ref_model_base,
            "--output-dir",
            str(exp.theta_ref),
            "--n-traces",
            str(exp.n_clean_warmup),
            "--epochs",
            str(exp.warmup_epochs),
            "--rank",
            str(exp.warmup_rank),
            "--learning-rate",
            str(exp.warmup_lr),
        ],
        "warmup",
    )


def phase_wm_train(exp: Experiment, shard: str = "") -> None:
    """Generate the adversary's distillation data: watermarked teacher traces, one file per student key.

    Student keys are the first ``n_students`` candidate keys; for each suspect, every other key is a decoy.
    """
    for key in _shard(exp.student_keys, shard):
        out = exp.wm_traces(key, "train")
        # rows=, not bare _done: a requeue mid-write leaves a short but valid file.
        if _done(out, rows=exp.n_traces_train):
            logger.info("[wm_train] key %d already generated", key)
            continue
        _run(
            [
                f"{PKG}.attack.generate_traces",
                "--teacher",
                exp.teacher,
                "--key",
                str(key),
                "--method",
                exp.method,
                "--ngram",
                str(exp.ngram),
                "--gumbel-val",
                str(exp.gumbel_val),
                "--gamma",
                str(exp.gamma),
                "--prompts-file",
                str(exp.prompts_train),
                "--dataset",
                exp.dataset,
                "--max-examples",
                str(exp.n_traces_train),
                "--expect-rows",
                str(exp.n_traces_train),
                "--max-new-tokens",
                str(exp.gen_max_new_tokens),
                "--temperature",
                str(exp.gen_temperature),
                "--tp-size",
                str(exp.gen_tp_size),
                "--out",
                str(out),
            ],
            f"wm_train k{key}",
        )


def phase_distill(exp: Experiment, shard: str = "") -> None:
    """Distill one LoRA student per student key from its watermarked traces: the simulated adversaries.

    ``distill_student`` filters the traces for quality first. Students with a saved adapter are skipped.
    """
    for key in _shard(exp.student_keys, shard):
        out = exp.student(key)
        if _done(out / "adapter_model.safetensors"):
            logger.info("[distill] key %d already distilled", key)
            continue
        _run(
            [
                f"{PKG}.attack.distill_student",
                "--traces",
                str(exp.wm_traces(key, "train")),
                "--student-model",
                exp.student_base,
                "--output-dir",
                str(out),
                "--rank",
                str(exp.distill_rank),
                "--epochs",
                str(exp.distill_epochs),
                "--learning-rate",
                str(exp.distill_lr),
                "--global-batch",
                str(exp.distill_global_batch),
                "--filter-level",
                exp.filter_level,
                "--dataset-type",
                dataset_type_for(exp.dataset),
                "--filter-min-chars",
                str(exp.filter_min_chars),
            ],
            f"distill k{key}",
        )


def phase_wm_bank(exp: Experiment, shard: str = "") -> None:
    """Give every candidate key equal held-out prompts and budget for rank/K.

    The teacher, watermarked under each key, answers the bank block of ``prompts_test``. Equal inputs keep the
    true key and the decoys exchangeable. ξ_k (bank phase) and φ_k (baseline phase) come from these traces.
    """
    for key in _shard(exp.keys, shard):
        out = exp.wm_traces(key, "bank")
        if _done(out, rows=exp.n_traces_bank_gen):
            logger.info("[wm_bank] key %d already generated", key)
            continue
        _run(
            [
                f"{PKG}.attack.generate_traces",
                "--teacher",
                exp.teacher,
                "--key",
                str(key),
                "--method",
                exp.method,
                "--ngram",
                str(exp.ngram),
                "--gumbel-val",
                str(exp.gumbel_val),
                "--gamma",
                str(exp.gamma),
                "--prompts-file",
                str(exp.prompts_test),
                "--dataset",
                exp.detect_domain,
                "--max-examples",
                str(exp.n_traces_bank_gen),
                "--expect-rows",
                str(exp.n_traces_bank_gen),
                "--max-new-tokens",
                str(exp.gen_max_new_tokens),
                "--temperature",
                str(exp.gen_temperature),
                "--tp-size",
                str(exp.gen_tp_size),
                "--out",
                str(out),
            ],
            f"wm_bank k{key}",
        )


def _bank_common(exp: Experiment) -> list[str]:
    """Return the bank arguments and θ_ref provenance shared by the bank and merge phases."""
    common = [
        "--traces-dir",
        str(exp.vdir("traces")),
        # Must name the files Experiment.wm_traces(key, "bank") writes; build_bank fills in {key} and {ngram}.
        "--trace-template",
        f"wm_{exp.scheme_tag}_key{{key}}_ng{{ngram}}_bank.jsonl",
        "--method",
        exp.method,
        "--ngram",
        str(exp.ngram),
        "--gumbel-val",
        str(exp.gumbel_val),
        "--gamma",
        str(exp.gamma),
        "--project-dim",
        str(exp.project_dim),
        "--project-seed",
        str(exp.project_seed),
        "--n-texts",
        str(exp.bank_n_texts),
        "--n-tokens",
        str(exp.bank_n_tokens),
        "--min-tokens",
        str(exp.bank_min_tokens),
        "--batch-size",
        str(exp.grad_batch_size),
        "--out-dir",
        str(exp.bank_shards),
        "--base-model",
        exp.ref_model_base,
        "--ref-lora",
        str(exp.theta_ref),
    ]
    common.append("--adam-precondition" if exp.adam_precondition else "--no-adam-precondition")
    return common


def phase_bank(exp: Experiment, shard: str = "") -> None:
    """Build ξ_k for this shard's keys from their bank traces; unsharded, also merge all keys into the bank.

    build_bank skips keys whose shard file exists. Under Slurm the merge runs as the separate ``merge`` phase.
    """
    keys = _shard(exp.keys, shard)
    common = _bank_common(exp)
    _run([f"{PKG}.detector.build_bank", "--keys", ",".join(map(str, keys)), *common], "bank build")

    if shard:
        return
    _run(
        [
            f"{PKG}.detector.build_bank",
            "--keys",
            ",".join(map(str, exp.keys)),
            "--merge",
            "--out",
            str(exp.bank),
            *common,
        ],
        "bank merge",
    )


def phase_merge(exp: Experiment, shard: str = "") -> None:
    """Stack every key's ξ shard into the bank file; the Slurm DAG runs this as a CPU-only job after the bank tasks."""
    if shard:
        raise ValueError("merge is a single CPU phase and cannot be sharded")
    common = _bank_common(exp)
    _run(
        [
            f"{PKG}.detector.build_bank",
            "--keys",
            ",".join(map(str, exp.keys)),
            "--merge",
            "--out",
            str(exp.bank),
            *common,
        ],
        "bank merge",
    )


def phase_pool(exp: Experiment, shard: str = "") -> None:
    """Generate clean (model, temperature) gradients for model-disjoint de-hub folds.

    The score phase fits de-hub on them and uses held-out cells as negatives. A failing cell fails a sharded
    task; unsharded, it is skipped here, although the score phase requires every configured cell.
    """
    import glob as _glob

    failed = []
    for model, temp in _shard(exp.clean_cells, shard):
        lab = exp.cell_label(model, temp)
        if _gradient_matches_exp(exp.clean_grad(lab), exp.clean_text(lab), exp, suspect=model, skip_prompts=0):
            logger.info("[pool] %s already dumped", lab)
            continue
        try:
            _pool_one(exp, model, lab, temp)
        except RuntimeError as e:
            if shard:
                raise
            failed.append(lab)
            logger.error("[pool] %s unavailable, skipping — %s", lab, str(e)[:200])

    if failed:
        logger.warning("[pool] %d of %d cells unavailable: %s", len(failed), exp.n_clean_cells, failed[:10])
    if not shard:
        have = len(_glob.glob(exp.clean_grad_glob))
        if have <= exp.D:
            raise RuntimeError(
                f"de-hub needs more than D={exp.D} clean cells to fit, but only {have} "
                f"produced a ḡ. Either lower D or add models/temperatures your HF cache "
                f"actually has (a cached repo without a snapshot ref will not load)."
            )
        logger.info("[pool] %d clean cells in the fit pool (D=%d)", have, exp.D)


def _pool_one(exp: Experiment, model: str, lab: str, temp: float) -> None:
    """Have one clean cell answer the first ``query_n_prompts`` rows of the bank block and dump its ḡ.

    Prompts are rendered as for the suspects (teacher's chat template, detection corpus's system prompt), with
    the suspects' generation and gradient budget; only the temperature is the cell's own.
    """
    _run(
        [
            f"{PKG}.detector.query_suspect",
            "--suspect",
            model,
            "--prompts",
            str(exp.prompts_test),
            "--out-text",
            str(exp.clean_text(lab)),
            "--out",
            str(exp.clean_grad(lab)),
            "--prompt-template",
            exp.teacher,
            "--dataset",
            exp.detect_domain,
            "--base-model",
            exp.ref_model_base,
            "--ref-lora",
            str(exp.theta_ref),
            "--max-prompts",
            str(exp.query_n_prompts),
            "--max-new-tokens",
            str(exp.gen_max_new_tokens),
            "--temperature",
            str(temp),
            "--n-texts",
            str(exp.query_n_texts),
            "--n-tokens",
            str(exp.query_n_tokens),
            "--min-tokens",
            str(exp.query_min_tokens),
            "--batch-size",
            str(exp.grad_batch_size),
            "--project-dim",
            str(exp.project_dim),
            "--project-seed",
            str(exp.project_seed),
            # Bank, pool, and query must share the preconditioning setting.
            *(["--adam-precondition"] if exp.adam_precondition else ["--no-adam-precondition"]),
        ],
        f"pool {lab}",
    )


def _merge_student(exp: Experiment, key: int) -> Path:
    """Return suspect ``key`` as a full model: its LoRA adapter merged into the student base.

    query_suspect generates from a full checkpoint. An existing copy is reused only with its completion marker, written
    after both the model and the tokenizer are saved; ``config.json`` alone can survive a preemption mid-save.
    """
    # Keep merged copies scheme-tagged to prevent cross-configuration reuse.
    merged = exp.merged_student(key)
    marker = merged / MERGE_COMPLETE
    if _done(marker):
        return merged
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .standalone.model_loader import load_peft_compat

    base = AutoModelForCausalLM.from_pretrained(
        exp.student_base, torch_dtype=torch.bfloat16, trust_remote_code=allow_remote_code(exp.student_base)
    )
    adapter = exp.student(key)
    tok = AutoTokenizer.from_pretrained(adapter, trust_remote_code=allow_remote_code(exp.student_base))
    # Training may have grown the embeddings to fit its tokenizer (saved with the adapter); do the same here.
    if base.get_input_embeddings().weight.shape[0] < len(tok):
        base.resize_token_embeddings(len(tok))
    model = load_peft_compat(base, str(adapter)).merge_and_unload()
    merged.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(merged)
    tok.save_pretrained(merged)
    marker.write_text(json.dumps({"student_base": exp.student_base, "adapter": str(adapter)}) + "\n")
    del model, base
    logger.info("[query] merged suspect key %d → %s", key, merged)
    return merged


def _assert_suspect_text_is_on_the_query_block(exp: Experiment, key: int) -> None:
    """Match raw query questions by containment against ordered rendered prompts.

    query_suspect reuses any text file with the expected row count, so refuse one made on other prompts. The
    check uses containment because the stored prompts are wrapped in the chat template.
    """
    text = exp.suspect_text(key)
    if not _done(text):
        return
    from .detector.query_suspect import read_prompt_block

    want = read_prompt_block(exp.prompts_test, exp.query_n_prompts, exp.query_prompt_offset)
    with open(text, encoding="utf-8") as fh:
        got = [json.loads(line)["prompt"] for line in fh if line.strip()]
    if len(got) > len(want) or any(q not in rendered for q, rendered in zip(want, got, strict=False)):
        raise SystemExit(f"[query] prompt block mismatch: {text.name}")
    if len(got) != len(want):
        logger.warning(
            "[query] %s is a matching but partial query file (%d/%d rows); "
            "free generation will replace it atomically",
            text,
            len(got),
            len(want),
        )


def phase_query(exp: Experiment, shard: str = "", clean_merged: bool = False) -> None:
    """Evaluate each suspect on prompts disjoint from teacher and clean-pool prompts.

    Each merged student answers the query block in the teacher's chat template, the format it was distilled on,
    with the detection corpus's system prompt. query_suspect saves the answers and ḡ, their mean projected gradient.
    """
    for key in _shard(exp.student_keys, shard):
        if _query_gradient_done(exp, key):
            logger.info("[query] key %d already dumped", key)
            continue
        _assert_suspect_text_is_on_the_query_block(exp, key)
        merged = _merge_student(exp, key)
        # Match the rendered prompt distribution used for distillation.
        _run(
            [
                f"{PKG}.detector.query_suspect",
                "--suspect",
                str(merged),
                "--prompts",
                str(exp.prompts_test),
                "--prompt-template",
                exp.teacher,
                "--dataset",
                exp.detect_domain,
                "--out-text",
                str(exp.suspect_text(key)),
                "--out",
                str(exp.suspect_grad(key)),
                "--base-model",
                exp.ref_model_base,
                "--ref-lora",
                str(exp.theta_ref),
                "--skip-prompts",
                str(exp.query_prompt_offset),
                "--max-prompts",
                str(exp.query_n_prompts),
                "--max-new-tokens",
                str(exp.gen_max_new_tokens),
                "--temperature",
                str(exp.gen_temperature),
                "--n-texts",
                str(exp.query_n_texts),
                "--n-tokens",
                str(exp.query_n_tokens),
                "--min-tokens",
                str(exp.query_min_tokens),
                "--batch-size",
                str(exp.grad_batch_size),
                "--project-dim",
                str(exp.project_dim),
                "--project-seed",
                str(exp.project_seed),
                *(["--adam-precondition"] if exp.adam_precondition else ["--no-adam-precondition"]),
            ],
            f"query k{key}",
        )
        if clean_merged:
            import shutil

            shutil.rmtree(merged, ignore_errors=True)
            logger.info("[query] removed %s (recomputable from base + adapter)", merged)


def _check_bank_ref(exp: Experiment) -> None:
    """Require bank/gradient coordinate provenance, including the same θ_ref.

    ψ_k compares ḡ and ξ_k coordinate by coordinate, so the bank and every gradient sidecar must agree on θ_ref,
    projection, token window and sign. Any mismatch stops the score phase.
    """
    import torch

    from ._gradient import ref_fingerprint
    from .standalone.tokenization import _resolve_tokenizer_name

    b = torch.load(exp.bank, map_location="cpu", weights_only=True)
    expected_bank = {
        "project_dim": exp.project_dim,
        "project_seed": exp.project_seed,
        "n_texts": exp.bank_n_texts,
        "n_tokens": exp.bank_n_tokens,
        "min_tokens": exp.bank_min_tokens,
        "ngram": exp.ngram,
        "method": exp.method,
        "gumbel_val": exp.gumbel_val,
        "gamma": exp.gamma,
        "base_model": exp.ref_model_base,
        "tokenizer": _resolve_tokenizer_name(exp.ref_model_base),
        "adam_precondition": exp.adam_precondition,
    }
    bank_drift = {name: (b.get(name), want) for name, want in expected_bank.items() if b.get(name) != want}
    if bank_drift:
        raise SystemExit(f"[score] bank configuration mismatch: {bank_drift}")
    recorded = b.get("ref_fingerprint")
    current = ref_fingerprint(str(exp.theta_ref))
    if recorded != current:
        raise SystemExit(f"[score] bank/reference fingerprint mismatch: {recorded!r} != {current!r}")
    logger.info("[score] bank and θ_ref agree (fingerprint %s)", current)

    # Bank and ḡ must share every coordinate-system, token-window, and sign convention.
    FIELDS = [
        ("ref_fingerprint", current or None),
        ("sign", b.get("sign")),
        ("base_model", b.get("base_model")),
        ("tokenizer", b.get("tokenizer")),
        ("project_seed", b.get("project_seed")),
        ("project_dim", b.get("project_dim")),
        ("n_tokens", b.get("n_tokens")),
        ("min_tokens", b.get("min_tokens")),
        ("max_seq_length", b.get("max_seq_length")),
        ("projector_backend", b.get("projector_backend")),
        ("adam_precondition", b.get("adam_precondition")),
    ]
    import glob as _g

    bad = []
    for f in _g.glob(exp.clean_grad_glob) + [str(exp.suspect_grad(k)) for k in exp.student_keys]:
        side = Path(f).with_suffix(".json")
        # A gradient without a sidecar fails the completeness checks in phase_score instead.
        if not side.exists():
            continue
        meta = json.loads(side.read_text())
        for fld, want in FIELDS:
            if want is None:
                continue
            got = meta.get(fld)
            if got != want:
                bad.append((Path(f).name, fld, got, want))
    if bad:
        lines = "\n".join(f"    {n}: {fld}={got!r}, bank has {want!r}" for n, fld, got, want in bad[:6])
        raise SystemExit(f"[score] {len(bad)} gradient/bank mismatch(es):\n{lines}")


def _prompt_head(path: Path, n: int = 8) -> str:
    """Return the common prefix of the first ``n`` prompts in a JSONL file ("" if there are fewer than two).

    For rendered prompts this prefix covers the chat-template header and the system prompt.
    """
    ps = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                ps.append(json.loads(ln).get("prompt", "") or "")
            if len(ps) >= n:
                break
    return os.path.commonprefix(ps) if len(ps) >= 2 else ""


def _check_prompt_format(exp: Experiment) -> None:
    """Require one prompt rendering across bank, suspect, and clean-pool text.

    Each file's prompt prefix, θ_ref's warm-up traces included, must start with the first 64 characters of the
    bank's: ξ_k and ḡ are compared directly, so their text must share one chat template and system prompt.
    """
    bank_txt = exp.wm_traces(exp.keys[0], "bank")
    if not _done(bank_txt):
        return
    head = _prompt_head(bank_txt)
    # Too short to identify a template (raw prompts, for example), so there is nothing to compare.
    if len(head) < 16:
        return
    # Prefixes catch rendering drift; provenance handles same-template corpus crossings.
    roles = (
        [("θ_ref warm-up", exp.clean_traces)]
        + [("suspect", exp.suspect_text(k)) for k in exp.student_keys]
        + [("clean pool", exp.clean_text(exp.cell_label(m, t))) for m, t in exp.clean_cells]
    )
    n_checked = 0
    for role, p in roles:
        if not _done(p):
            continue
        n_checked += 1
        if not _prompt_head(p).startswith(head[:64]):
            raise SystemExit(f"[score] prompt rendering mismatch: {p.name} ({role})")
    logger.info("[score] prompt rendering checked for %d/%d files", n_checked, len(roles))


def phase_baseline(exp: Experiment, shard: str = "") -> None:
    """Score per-key Proposition-1 corpora on disjoint, exchangeable traces.

    Build φ_k from each key's bank traces. Then run the TextSeal text detector on the rows and token windows of
    each suspect's ḡ, scoring every key only on contexts in its own φ_k, and rank the true key against the decoys.
    """
    from .detector.build_kgram_corpus import build_corpus
    from .standalone.config import ModelSpec
    from .standalone.tokenization import _resolve_tokenizer_name, load_tokenizer

    # φ holds teacher token IDs, so its metadata must name the teacher's tokenizer.
    phi_tokenizer = _resolve_tokenizer_name(exp.teacher)

    todo = [
        k
        for k in _shard(exp.keys, shard)
        if not _phi_done(exp.phi_corpus(k), exp.wm_traces(k, "bank"), exp.ngram, exp.n_traces_phi, phi_tokenizer)
    ]
    if todo:
        logger.info("[baseline] building φ for %d of %d keys → %s", len(todo), exp.n_keys, exp.phi_dir)
        tok = load_tokenizer(ModelSpec(name=exp.teacher), padding_side="right")
        for i, key in enumerate(todo, 1):
            pool = exp.wm_traces(key, "bank")
            if not _done(pool):
                raise RuntimeError(
                    f"[baseline] no bank traces for key {key} ({pool}). Run the wm_bank "
                    "phase first — φ for a candidate key comes from that key's own "
                    "held-out teacher traces."
                )
            n_ctx = build_corpus(pool, exp.phi_corpus(key), tok, exp.ngram, skip=0, n=exp.n_traces_phi)
            if i % 25 == 0 or i == len(todo):
                logger.info("[baseline] φ %d/%d (last key %d: %d contexts)", i, len(todo), key, n_ctx)
    else:
        logger.info("[baseline] all %d φ corpora already built", exp.n_keys)

    # The rank test needs every key's φ. Under Slurm, each phi array task builds its own keys and returns here
    # until all are built. This shard's φ were checked against their sources above; for the rest a recorded
    # source hash is enough.
    missing = [
        k
        for k in exp.keys
        if not _phi_done(
            exp.phi_corpus(k),
            exp.wm_traces(k, "bank"),
            exp.ngram,
            exp.n_traces_phi,
            phi_tokenizer,
            verify_source_hash=False,
        )
    ]
    if missing:
        logger.info("[baseline] %d of %d φ not built yet — scoring waits for them", len(missing), exp.n_keys)
        return

    # The whole key range; baselines drops the true key from it.
    decoys = f"{exp.key_lo}-{exp.key_lo + exp.n_keys - 1}"
    for key in _shard(exp.student_keys, shard):
        out = exp.baseline_result(key)
        if _baseline_done(exp, key):
            logger.info("[baseline] key %d already scored", key)
            continue
        if _done(out):
            logger.warning("[baseline] %s is stale or lacks matched-row provenance; recomputing it", out)
        if not _done(exp.suspect_text(key)):
            logger.warning("[baseline] no suspect text for key %d — skipping", key)
            continue
        eligibility = exp.suspect_grad(key).with_suffix(".json")
        if not _done(eligibility):
            # The baseline reuses the rows our arm selected, so it waits for the query phase. Skipping is
            # safe: a Slurm phi task can get here before the query finishes, and phase_score refuses a
            # missing baseline.
            logger.warning("[baseline] no query-gradient sidecar for key %d yet (%s) — skipping", key, eligibility)
            continue
        _run(
            [
                f"{PKG}.detector.baselines",
                "--text",
                str(exp.suspect_text(key)),
                "--tokenizer",
                exp.teacher,
                "--method",
                exp.method,
                "--key",
                str(key),
                "--ngram",
                str(exp.ngram),
                "--gumbel-val",
                str(exp.gumbel_val),
                "--gamma",
                str(exp.gamma),
                "--eligibility-sidecar",
                str(eligibility),
                "--corpus",
                str(exp.phi_corpus(key)),
                "--corpus-dir",
                str(exp.phi_dir),
                "--n-tokens",
                str(exp.query_n_tokens),
                "--min-tokens",
                str(exp.query_min_tokens),
                "--max-texts",
                str(exp.baseline_max_texts or exp.query_n_texts),
                "--decoys",
                decoys,
                "--out",
                str(out),
            ],
            f"baseline k{key}",
        )


def phase_score(exp: Experiment, shard: str = "") -> None:
    """Score TP diagonal and FP off-diagonal cells, with models as evaluation units.

    TP: each suspect against its own key, p = rank(k*) / K after de-hub. FP: held-out clean models against the
    suspects' keys. Every input is checked against this config; the baseline's TPR is reported alongside.
    """
    import glob as _glob

    import numpy as np

    from .detector.dehub import fit_dehub
    from .detector.score import load_bank, load_grad, load_pool_labeled, score

    keys, Xi = load_bank(exp.bank, exp.keys)
    _check_bank_ref(exp)
    _check_prompt_format(exp)
    # H0, the de-hub pool, must be exactly the configured clean cells, each matching this config.
    expected_clean = {
        exp.clean_grad(exp.cell_label(model, temp)): (model, exp.clean_text(exp.cell_label(model, temp)))
        for model, temp in exp.clean_cells
    }
    actual_clean = {Path(p) for p in _glob.glob(exp.clean_grad_glob)}
    missing_clean = [p for p in expected_clean if p not in actual_clean]
    extra_clean = [p for p in actual_clean if p not in expected_clean]
    stale_clean = [
        p
        for p, (model, text_path) in expected_clean.items()
        if p in actual_clean and not _gradient_matches_exp(p, text_path, exp, suspect=model, skip_prompts=0)
    ]
    if missing_clean or extra_clean or stale_clean:
        raise RuntimeError(
            f"[score] clean-pool mismatch: missing={len(missing_clean)}, "
            f"extra={len(extra_clean)}, stale={len(stale_clean)}"
        )
    H0, labels = load_pool_labeled(exp.clean_grad_glob)
    if H0.shape[0] <= exp.D:
        raise RuntimeError(f"de-hub needs more than D={exp.D} clean cells; found {H0.shape[0]}")
    # load_pool_labeled drops non-finite rows, so H0 can be smaller than the validated set.
    if H0.shape[0] != exp.n_clean_cells:
        raise RuntimeError(
            f"[score] loaded {H0.shape[0]} clean cells after validating exactly "
            f"{exp.n_clean_cells}; refusing an internally inconsistent H0"
        )
    # fit_dehub caps D at the rank of the centered pool.
    d_eff_full = int(fit_dehub(H0, exp.D)[1].shape[0])
    if d_eff_full != exp.D:
        logger.warning(
            "[score] D=%d requested but only %d directions exist in a %d-cell pool — running at D_eff=%d",
            exp.D,
            d_eff_full,
            H0.shape[0],
            d_eff_full,
        )
    logger.info(
        "[score] bank %s, de-hub pool %d clean models, D=%d (D_eff=%d)", tuple(Xi.shape), H0.shape[0], exp.D, d_eff_full
    )

    out: dict = {
        "preset": exp.name,
        "dataset": exp.dataset,
        "gumbel_val": exp.gumbel_val,
        # With alpha = 0, TextSeal samples and scores with its second key (k + DUAL_KEY_OFFSET) only.
        "effective_scheme": ("single_key_on_key_b" if exp.method == "textseal" and exp.gumbel_val == 0 else exp.method),
        "detect_domain": exp.detect_domain,
        "is_ood": exp.is_ood,
        "n_keys": len(keys),
        "n_clean_fit": int(H0.shape[0]),
        "D": exp.D,
        "D_eff": d_eff_full,
        "null_folds": exp.null_folds,
        "ngram": exp.ngram,
        "method": exp.method,
        "teacher": exp.teacher,
        "student_base": exp.student_base,
        "query_budget": {
            "responses_offered": exp.query_n_prompts,
            "eligible_response_cap": exp.query_n_texts,
            "tokens_per_response": exp.query_n_tokens,
            "min_tokens": exp.query_min_tokens,
        },
        "suspects": {},
    }
    rows = []
    for key in exp.student_keys:
        gp = exp.suspect_grad(key)
        if not _query_gradient_done(exp, key):
            raise RuntimeError(
                f"[score] missing/incomplete ḡ or sidecar for configured suspect key "
                f"{key}: {gp}. A formal TPR cannot silently shrink its cohort."
            )
        qmeta = json.loads(gp.with_suffix(".json").read_text())
        g = load_grad(gp)
        deh = score(g, Xi, keys, key, H0, exp.D)
        out["suspects"][str(key)] = {
            "dehub": deh,
            "query_evidence": {
                "n_rows_offered": int(qmeta["n_rows_offered"]),
                "n_texts_used": int(qmeta["n_texts_used"]),
                "input_tokens": int(qmeta["input_tokens"]),
                "row_indices_sha256": qmeta["eligible_row_indices_sha256"],
                "text_sha256": qmeta["text_sha256"],
            },
        }
        rows.append((key, deh))
        logger.info(
            "[score] key %d: de-hub p=%.4g z=%.2f rank=%d/%d (psi_true %.4g vs decoy mean %.4g)",
            key,
            deh["p"],
            deh["z"],
            deh["rank"],
            len(keys),
            deh["psi_true"],
            deh["psi_decoy_mean"],
        )

    # The length filter can admit fewer than query_n_texts responses; record what the suspects actually used.
    qcounts = [v["query_evidence"]["n_texts_used"] for v in out["suspects"].values()]
    qtokens = [v["query_evidence"]["input_tokens"] for v in out["suspects"].values()]
    out["query_budget"]["realized_n_texts"] = {
        "min": min(qcounts),
        "max": max(qcounts),
        "mean": round(sum(qcounts) / len(qcounts), 1),
    }
    out["query_budget"]["realized_input_tokens"] = {
        "min": min(qtokens),
        "max": max(qtokens),
        "mean": round(sum(qtokens) / len(qtokens), 1),
    }

    from .detector.score import tpr_at, tpr_at_fpr_halfsplit

    # Nominal TPR: share of suspects with p <= alpha. Empirical-FPR TPR: refit de-hub on some clean models and
    # set the threshold from the held-out ones scored against the suspects' keys; labels keep each model's
    # temperature cells in one fold.
    p_deh = np.array([d["p"] for _, d in rows])
    G = np.vstack([load_grad(exp.suspect_grad(k)) for k, _ in rows])
    ti = [keys.index(k) for k, _ in rows]
    tpr_fpr_deh, d_eff_paired = tpr_at_fpr_halfsplit(G, ti, H0, Xi, exp.D, labels=labels, n_folds=exp.null_folds)
    out["tpr"] = {
        "nominal": tpr_at(p_deh, n_keys=len(keys)),
        "at_empirical_fpr": tpr_fpr_deh,
        "D_eff_empirical_fpr": d_eff_paired,
    }

    # Re-check each baseline result: the same dedup rule, budget, text, tokenizer and rows as the suspect's ḡ,
    # the same scheme, φ corpora and keys, and a valid score. Any gap or mismatch stops the run.
    bb = {}
    for key, *_ in rows:
        bp = exp.baseline_result(key)
        if not _done(bp):
            raise RuntimeError(
                f"[score] missing baseline result for configured suspect key {key}: "
                f"{bp}. A head-to-head cannot silently shrink its cohort."
            )
        try:
            d = json.loads(bp.read_text())
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"{bp} is not valid JSON — a baseline task was killed "
                f"mid-write. Delete it and re-run the baseline phase."
            ) from exc
        if "blackbox" not in d:
            raise RuntimeError(
                f"{bp} has no 'blackbox' block; it was written by an older or partial run. Delete it and re-run."
            )
        budget = d.get("budget") or {}
        expected_max = exp.baseline_max_texts or exp.query_n_texts
        expected = {
            "dedup": BASELINE_DEDUP,
            "max_texts": expected_max,
            "n_tokens_per_response": exp.query_n_tokens,
            "min_tokens": exp.query_min_tokens,
            "n_rows_offered": exp.query_n_prompts,
        }
        got = {
            "dedup": d.get("dedup") or d["blackbox"].get("dedup"),
            "max_texts": budget.get("max_texts"),
            "n_tokens_per_response": budget.get("n_tokens_per_response"),
            "min_tokens": budget.get("min_tokens"),
            "n_rows_offered": budget.get("n_rows_offered"),
        }
        drift = {name: (got[name], want) for name, want in expected.items() if got[name] != want}
        if drift or not budget.get("row_match_asserted") or not budget.get("eligibility_recomputed_asserted"):
            raise RuntimeError(f"{bp}: baseline provenance mismatch: {drift}")
        qside = exp.suspect_grad(key).with_suffix(".json")
        if not _done(qside):
            raise RuntimeError(f"{qside}: missing query provenance for baseline comparison")
        qmeta = json.loads(qside.read_text())
        current_text_hash = _file_sha256(exp.suspect_text(key))
        if qmeta.get("text_sha256") != current_text_hash:
            raise RuntimeError(
                f"{qside}: query-gradient text hash differs from the current suspect "
                "text; re-dump the gradient before scoring"
            )
        if budget.get("text_sha256") != qmeta.get("text_sha256"):
            raise RuntimeError(
                f"{bp}: baseline text hash differs from the query-gradient sidecar; "
                "the files have the same shape but are not the same evidence"
            )
        if budget.get("tokenizer") != qmeta.get("tokenizer"):
            raise RuntimeError(
                f"{bp}: baseline tokenizer {budget.get('tokenizer')!r} differs from "
                f"the query-gradient tokenizer {qmeta.get('tokenizer')!r}; response "
                "token counts alone cannot validate Proposition-1 prompt exclusions"
            )
        expected_n = min(expected_max, int(qmeta.get("n_texts_used", 0)))
        if int(d.get("n_texts", -1)) != expected_n:
            raise RuntimeError(
                f"{bp}: baseline used {d.get('n_texts')} rows but the query-selected matched budget is {expected_n}"
            )
        # Without a cap the baseline reads every ḡ row, so row hashes, token totals and token IDs must all agree.
        if not exp.baseline_max_texts:
            if budget.get("source_row_indices_sha256") != qmeta.get("eligible_row_indices_sha256"):
                raise RuntimeError(
                    f"{bp}: baseline and query row hashes differ; equal counts are not an equal-evidence comparison"
                )
            if budget.get("input_tokens") != qmeta.get("input_tokens"):
                raise RuntimeError(
                    f"{bp}: baseline/query token totals differ: "
                    f"{budget.get('input_tokens')} vs {qmeta.get('input_tokens')}"
                )
            if not budget.get("token_ids_match_asserted") or budget.get("token_ids_sha256") != qmeta.get(
                "token_ids_sha256"
            ):
                raise RuntimeError(
                    f"{bp}: equal row and token counts do not resolve to the same "
                    "token-ID sequences as the query gradient; this is not an exact "
                    "token-matched comparison"
                )
        rank = d.get("blackbox_rank") or {}
        scheme_expected = {
            "method": exp.method,
            "key": key,
            "ngram": exp.ngram,
            "gumbel_val": exp.gumbel_val,
            "gamma": exp.gamma,
            "corpus": str(exp.phi_corpus(key)),
            "corpus_dir": str(exp.phi_dir),
        }
        scheme_drift = {name: (d.get(name), want) for name, want in scheme_expected.items() if d.get(name) != want}
        candidate_keys = rank.get("candidate_keys") or []
        analytic_by_key = rank.get("analytic_p_by_key") or {}
        if (
            scheme_drift
            or int(rank.get("n_keys", 0)) != len(keys)
            or sorted(int(k) for k in candidate_keys) != sorted(keys)
            or sorted(int(k) for k in analytic_by_key) != sorted(keys)
        ):
            raise RuntimeError(
                f"{bp}: baseline key/scheme provenance mismatch: {scheme_drift}; "
                f"rank n_keys={rank.get('n_keys')}, expected {len(keys)}. Re-run rather "
                "than mixing a stale K/method/phi artifact into this score."
            )
        # A valid score: some tokens scored, a positive rank, finite p-values in [0, 1], and the φ filter applied.
        nsc = int(d["blackbox"].get("n_scored", 0) or 0)
        rank_p = rank.get("p")
        analytic_p = d["blackbox"].get("p")
        if (
            nsc <= 0
            or rank_p is None
            or int(rank.get("rank", 0)) <= 0
            or analytic_p is None
            or not np.isfinite([rank_p, analytic_p]).all()
            or not (0 <= float(rank_p) <= 1 and 0 <= float(analytic_p) <= 1)
            or not rank.get("prop1_filtered")
        ):
            raise RuntimeError(f"{bp}: invalid baseline score")
        bb[key] = {"rank_p": float(rank_p), "analytic_p": float(analytic_p)}

    shared = [k for k, _ in rows]
    out["blackbox"] = {
        "n_models": len(shared),
        "tpr_blackbox_analytic": tpr_at([bb[k]["analytic_p"] for k in shared]),
        "tpr_blackbox_rank": tpr_at([bb[k]["rank_p"] for k in shared], n_keys=len(keys)),
    }

    # The file name encodes the settings that tell apart runs writing to the same results directory.
    a = str(exp.gumbel_val).replace(".", "p")
    gam = str(exp.gamma).replace(".", "p")
    res = (
        exp.results / f"results_ng{exp.ngram}_{exp.method}_a{a}_g{gam}_"
        f"K{exp.n_keys}lo{exp.key_lo}_"
        f"D{exp.D}_{exp._grad_tag}_"
        f"bb{BASELINE_DEDUP}_M{exp.baseline_max_texts or exp.query_n_texts}_"
        f"phi{exp.n_traces_phi}.json"
    )
    if exp.null_folds:
        res = res.with_name(f"{res.stem}_f{exp.null_folds}{res.suffix}")
    res.write_text(json.dumps(out, indent=1, default=str))

    print(res)


# Phase name -> function. Every phase takes (exp, shard); query also takes clean_merged.
PHASE_FN = {n: globals()[f"phase_{n}"] for n in PHASES + EXTRA_PHASES}


def disk_estimate_gb(exp: Experiment) -> float:
    """Roughly estimate the disk space (GB) this run will write; main prints it before any phase runs."""
    # Rough sizes per text row, gradient, merged student, adapter and φ corpus; the estimate never stops a run.
    kb_per_trace = 9.0
    n_rows = (
        exp.n_clean_warmup
        + exp.n_traces_train * exp.n_students
        + exp.n_traces_bank_gen * exp.n_keys
        + exp.query_n_prompts * (exp.n_clean_cells + exp.n_students)
    )
    text = n_rows * kb_per_trace / 1e6
    tensors = (exp.n_keys + exp.n_clean_cells + exp.n_students) * exp.project_dim * 4 / 1e9
    gb_per_param = 2 / 1e9
    # 3.09e9 is Qwen2.5-3B, the default student base, used when the model config cannot be read.
    n_params = _param_count(exp.student_base) or 3.09e9
    merged = exp.n_students * n_params * gb_per_param
    hid, lay = _dims(exp.ref_model_base)
    lora_gb = lambda r, h, l: 8 * r * h * l * 10 / 1e9  # noqa: E731
    theta_ref = exp.warmup_epochs * lora_gb(exp.warmup_rank, hid, lay) if hid else 0.7 * 4
    shid, slay = _dims(exp.student_base)
    adapters = exp.n_students * lora_gb(exp.distill_rank, shid, slay) if shid else exp.n_students * 1.9
    phi = exp.n_keys * 0.07 * (exp.n_traces_phi / 512)
    return round(text + tensors + theta_ref + merged + adapters + phi, 2)


def _dims(model_id: str) -> tuple[int, int]:
    """Return the model's (hidden_size, num_hidden_layers), or (0, 0) if its config cannot be read."""
    try:
        from transformers import AutoConfig

        c = AutoConfig.from_pretrained(model_id, trust_remote_code=allow_remote_code(model_id))
        return (int(getattr(c, "hidden_size", 0) or 0), int(getattr(c, "num_hidden_layers", 0) or 0))
    except Exception:  # noqa: BLE001 — a rough estimate, never fatal
        return (0, 0)


def _param_count(model_id: str) -> float:
    """Approximate the parameter count from the model config (embeddings, attention, MLP); 0.0 if unreadable."""
    try:
        from transformers import AutoConfig

        c = AutoConfig.from_pretrained(model_id, trust_remote_code=allow_remote_code(model_id))
        h = int(getattr(c, "hidden_size", 0) or 0)
        n = int(getattr(c, "num_hidden_layers", 0) or 0)
        v = int(getattr(c, "vocab_size", 0) or 0)
        i = int(getattr(c, "intermediate_size", 0) or 4 * h)
        if not (h and n and v):
            return 0.0
        return float(2 * v * h + n * (4 * h * h + 3 * h * i))
    except Exception:  # noqa: BLE001 — a rough estimate, never fatal
        return 0.0


def main(argv=None) -> int:
    """Parse the CLI, build and validate the config, print the plan, then run the selected phases in order."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", default="default", help="default | smoke")
    ap.add_argument("--teacher", default="", help="HF id of the watermarked teacher")
    ap.add_argument("--student-base", default="", help="HF id of the base the suspect is distilled from")
    ap.add_argument("--ref-base", default="", help="base model used to train θ_ref")
    ap.add_argument("--ref-lora", default="", help="reuse an existing θ_ref adapter")
    ap.add_argument("--out-root", default="", help="override where everything is written")
    ap.add_argument("--phase", default="", help=f"one of {PHASES + EXTRA_PHASES}; default: all standard phases")
    ap.add_argument("--from-phase", default="", help="start here and run to the end")
    ap.add_argument("--shard", default="", help="'i/n' for the parallel phases")
    ap.add_argument("--ngram", type=int, default=0, help="override the preset's n-gram")
    ap.add_argument("--gumbel-val", type=float, default=-1.0, help="TextSeal mixing weight; -1 uses the preset")
    ap.add_argument("--baseline-max-texts", type=int, default=0, help="black-box text cap; 0 matches the gradient arm")
    ap.add_argument(
        "--query-n-prompts", type=int, default=0, help="raw suspect responses to generate/offer before length filtering"
    )
    ap.add_argument("--query-n-texts", type=int, default=0, help="eligible-response cap after the length filter")
    ap.add_argument("--D", type=int, default=0, help="de-hub directions; 0 uses the preset")
    ap.add_argument(
        "--null-folds", type=int, default=0, help="model-disjoint folds for the empirical-FPR TPR; 0 uses the preset"
    )
    ap.add_argument("--n-keys", type=int, default=0, help="number of candidate keys; 0 uses the preset")
    ap.add_argument("--n-traces-train", type=int, default=0, help="teacher traces per student; 0 uses the preset")
    ap.add_argument("--dataset", default="", help="the corpus the ADVERSARY distils on")
    ap.add_argument("--detect-dataset", default="", help="optional verifier-side dataset")
    ap.add_argument("--n-traces-phi", type=int, default=0, help="teacher traces per baseline corpus; 0 uses the preset")
    ap.add_argument("--n-students", type=int, default=0, help="number of suspect students; 0 uses the preset")
    ap.add_argument(
        "--clean-merged", action="store_true", help="delete merged student copies after gradient extraction"
    )
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = ap.parse_args(argv)

    # Only flags that were set override the preset; 0, "" and -1 mean "use the preset value".
    over = {}
    if args.out_root:
        over["out_root"] = Path(args.out_root)
    if args.teacher:
        over["teacher"] = args.teacher
    if args.student_base:
        over["student_base"] = args.student_base
    if args.ref_base:
        over["ref_base"] = args.ref_base
    if args.ref_lora:
        over["ref_lora"] = args.ref_lora
    if args.ngram:
        over["ngram"] = args.ngram
    if args.gumbel_val >= 0:
        over["gumbel_val"] = args.gumbel_val
    if args.baseline_max_texts:
        over["baseline_max_texts"] = args.baseline_max_texts
    if args.query_n_prompts:
        over["query_n_prompts"] = args.query_n_prompts
    if args.query_n_texts:
        over["query_n_texts"] = args.query_n_texts
    if args.D:
        over["D"] = args.D
    if args.null_folds:
        over["null_folds"] = args.null_folds
    if args.n_keys:
        over["n_keys"] = args.n_keys
    if args.n_students:
        over["n_students"] = args.n_students
    if args.n_traces_train:
        over["n_traces_train"] = args.n_traces_train
    if args.n_traces_phi:
        over["n_traces_phi"] = args.n_traces_phi
    if args.dataset:
        over["dataset"] = args.dataset
    if args.detect_dataset:
        over["detect_dataset"] = args.detect_dataset
    exp = load(args.preset, **over)
    # Stop on an inconsistent config before any work is done.
    exp.validate()
    check(exp)

    if args.phase:
        todo = [args.phase]
    elif args.from_phase:
        if args.from_phase not in PHASES:
            ap.error(f"--from-phase must be one of {PHASES}, got {args.from_phase!r}")
        todo = PHASES[PHASES.index(args.from_phase) :]
    else:
        todo = PHASES
    bad = [p for p in todo if p not in PHASE_FN]
    if bad:
        ap.error(f"unknown phase(s) {bad}; have {PHASES} plus {EXTRA_PHASES}")

    print(
        f"=== {exp.name}: {exp.n_keys} keys, {exp.n_students} suspect(s), "
        f"{exp.n_clean_cells} clean cells, ng{exp.ngram}, D={exp.D} ==="
    )
    if exp.is_ood:
        print(f"    domain   train={exp.dataset} detect={exp.detect_domain}")
    print(f"    wm       {exp.method} ng{exp.ngram} alpha={exp.gumbel_val:g}")
    print(f"    teacher  {exp.teacher}")
    print(f"    student  {exp.student_base}")
    print(f"    out      {exp.root}")
    print(f"    phases   {' -> '.join(todo)}{f'  shard {args.shard}' if args.shard else ''}")
    print(f"    EXPECTED DISK GROWTH ~{disk_estimate_gb(exp)} GB")
    if args.dry_run:
        # slurm_submit.sh runs this dry run before submitting, so an unreadable corpus fails before any job is queued.
        if "prompts" in todo:
            from .standalone.dataset_providers import _get_provider

            probes = [("dataset", exp.dataset)]
            if exp.is_ood:
                probes.append(("detect_dataset", exp.detect_domain))
            for role, name in probes:
                try:
                    row = next(iter(_get_provider(name).load("train", 1)), None)
                    if row is None:
                        raise RuntimeError("provider returned no rows")
                except Exception as exc:  # noqa: BLE001 — any failure is fatal
                    raise SystemExit(f"[preflight] {role}={name!r}: {type(exc).__name__}: {exc}") from exc
                print(f"    corpus   {name}: readable")
        return 0

    exp.root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name in todo:
        logger.info("===== phase %s =====", name)
        if name == "query":
            PHASE_FN[name](exp, args.shard, clean_merged=args.clean_merged)
        else:
            PHASE_FN[name](exp, args.shard)

    # Backstop for --clean-merged: phase_query deletes only the copies it used, so also remove copies left for keys
    # whose query was already done. Only this shard's keys, so other array tasks keep theirs.
    if args.clean_merged and "query" in todo:
        import shutil

        for key in _shard(exp.student_keys, args.shard):
            m = exp.merged_student(key)
            if m.exists():
                shutil.rmtree(m)
                logger.info("[cleanup] removed %s (recomputable from base + adapter)", m)
    logger.info("ALL DONE in %.1f min → %s", (time.time() - t0) / 60, exp.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
