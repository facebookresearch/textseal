# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Run gradient attribution and the matched baseline for one suspect.

A standalone CLI that tests a new suspect against the θ_ref, bank and clean pool of a finished run, outside
``run_experiment.py``. It has the suspect answer in the teacher's chat template and system prompt (or checks given
text against that format), dumps ḡ, refuses a bank built differently, runs the de-hubbed rank test, and with
``--baselines`` runs the TextSeal text detector on exactly the same rows and tokens.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
from pathlib import Path

from .._common import DEDUP as BASELINE_DEDUP
from .._common import row_index_sha256 as _row_index_sha256
from .._common import sha256_file as _sha256_file

logger = logging.getLogger(__name__)

# Sidecar fields that fix a gradient's coordinates and token window: ḡ, the bank and every clean gradient must agree.
_COORDINATES = (
    "ref_fingerprint",
    "sign",
    "base_model",
    "tokenizer",
    "project_seed",
    "project_dim",
    "projector_backend",
    "n_tokens",
    "min_tokens",
    "max_seq_length",
    "adam_precondition",
)


def _gradient_done(path: Path) -> bool:
    """True when ``path`` and its sidecar exist, the sidecar has provenance, and ``path`` matches its recorded hash."""
    side = path.with_suffix(".json")
    if not (path.is_file() and path.stat().st_size and side.is_file() and side.stat().st_size):
        return False
    try:
        meta = json.loads(side.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if not {"eligible_row_indices", "text_sha256", "gradient_sha256", "token_ids_sha256"} <= set(meta):
        return False
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    return h == meta["gradient_sha256"]


def _gradient_matches_contract(path: Path, contract: dict) -> bool:
    """A cached query is reusable only when it was made by this exact contract.

    The row record must also be consistent: sorted, unique, in-range indices, one per admitted text, each contributing
    exactly ``n_tokens`` tokens.
    """
    if not _gradient_done(path):
        return False
    try:
        meta = json.loads(path.with_suffix(".json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if any(meta.get(name) != value for name, value in contract.items()):
        return False
    rows = [int(i) for i in meta.get("eligible_row_indices", [])]
    if rows != sorted(set(rows)):
        return False
    if any(i < 0 or i >= int(contract["n_rows_offered"]) for i in rows):
        return False
    if int(meta.get("n_texts_used", -1)) != len(rows):
        return False
    if meta.get("eligible_row_indices_sha256") != _row_index_sha256(rows):
        return False
    return meta.get("input_tokens") == len(rows) * int(contract["n_tokens"]) and bool(meta.get("token_ids_sha256"))


def _bank_gradient_drift(bank: dict, query: dict, method: str, ngram: int) -> dict:
    """Fields that make ``<gbar, xi>`` invalid when the two sides disagree.

    Returns ``{field: (bank value, expected)}``; a field missing from the query sidecar counts as drift. The bank must
    hold raw means, like ḡ and the clean pool, because de-hub subtracts the clean mean from both sides.
    """
    expected = {
        "method": method,
        "ngram": ngram,
        "normalized": False,
        "clean_subtracted": False,
        **{name: query.get(name) for name in _COORDINATES},
    }
    return {name: (bank.get(name), want) for name, want in expected.items() if want is None or bank.get(name) != want}


def _clean_pool_drift(files, query: dict) -> list[str]:
    """One message per clean gradient that cannot share the query's coordinates.

    De-hub is fitted on the pool and applied to ḡ and every ξ_k, so each clean gradient needs a complete sidecar that
    matches its ``gradient_sha256`` and the query sidecar on every coordinate field; equal dimensions do not prove it.
    A field missing from either sidecar counts as drift.
    """
    bad = []
    for path in map(Path, files):
        if not _gradient_done(path):
            bad.append(f"{path.name}: no complete sidecar matching its gradient_sha256")
            continue
        meta = json.loads(path.with_suffix(".json").read_text())
        drift = {
            name: (meta.get(name), query.get(name))
            for name in _COORDINATES
            if query.get(name) is None or meta.get(name) != query.get(name)
        }
        if drift:
            bad.append(f"{path.name}: {drift}")
    return bad


def _rendering_frame(tokenizer, dataset: str) -> tuple[str, str]:
    """Return the text before and after the question in the bank's prompt rendering.

    It renders a marker question with the teacher's chat template and the dataset's system prompt.
    """
    from ..standalone.prompts import PromptBuilder, system_prompt_for

    marker = "@@QUESTION@@"
    rendered = PromptBuilder(system_prompt=system_prompt_for(dataset)).build(tokenizer, marker)
    head, found, tail = rendered.partition(marker)
    if not found:
        raise SystemExit("--prompt-template drops the question; cannot check the suspect's prompts")
    return head, tail


def _check_suspect_prompts(text: Path, head: str, tail: str) -> None:
    """Refuse suspect prompts outside the bank's rendering: ḡ and ξ_k must see one format."""
    n = bad = 0
    first = ""
    with open(text, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            n += 1
            prompt = json.loads(line).get("prompt") or ""
            if not (prompt.startswith(head) and prompt.endswith(tail)):
                bad += 1
                first = first or prompt[:80]
    if bad:
        raise SystemExit(
            f"{text.name}: {bad}/{n} prompts are not in the bank's rendering (--prompt-template, --dataset); "
            f"first: {first!r}"
        )


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suspect", default="", help="suspect model (omit if --suspect-text)")
    ap.add_argument("--suspect-text", default="", help="suspect text already generated")
    ap.add_argument("--prompts", default="", help="held-out TEST prompts (with --suspect)")
    ap.add_argument("--key", type=int, required=True, help="the true key k*")
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--method", choices=("textseal",), default="textseal")
    ap.add_argument("--gumbel-val", type=float, default=0.1, help="TextSeal mixing weight")
    ap.add_argument("--gamma", type=float, default=0.5, help="retained in bank provenance; TextSeal does not use it")
    ap.add_argument("--bank", required=True, help="bank.pt from build_bank --merge")
    ap.add_argument("--clean-pool", required=True, help="glob of clean ḡ .npy (the de-hub fit set)")
    ap.add_argument("--D", type=int, default=100, help="principal directions to remove")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--ref-lora", required=True, help="θ_ref")
    ap.add_argument(
        "--tokenizer", default="", help="theta_ref/base tokenizer used for the gradient; default base model"
    )
    ap.add_argument(
        "--baseline-tokenizer", default="", help="teacher tokenizer used for PRF scoring; defaults to --tokenizer/base"
    )
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--baselines", action="store_true", help="also run the black-box baseline on the same suspect text")
    ap.add_argument(
        "--corpus",
        default="",
        help="ONE teacher k-gram corpus JSON (Proposition 1). Analytic black-box column only.",
    )
    ap.add_argument("--corpus-dir", default="", help="directory of per-key corpora")
    ap.add_argument(
        "--prompt-template", default=None, help="model whose chat template rendered the bank's prompts (the teacher)"
    )
    ap.add_argument("--n-texts", type=int, default=1900, help="eligible-response cap after length filtering")
    ap.add_argument("--n-tokens", type=int, default=512)
    ap.add_argument("--min-tokens", type=int, default=512, help="drop texts shorter than this. MUST equal the bank's.")
    ap.add_argument(
        "--adam-precondition",
        action="store_true",
        default=False,
        help="enable LESS Adam preconditioning (canonical default: off)",
    )
    ap.add_argument("--no-adam-precondition", dest="adam_precondition", action="store_false")
    ap.add_argument(
        "--max-prompts", type=int, default=1900, help="raw responses generated/offered before length filtering"
    )
    ap.add_argument(
        "--skip-prompts", type=int, default=0, help="query-block offset inside --prompts; must skip the bank block"
    )
    ap.add_argument("--dataset", default="", help="the bank's prompt corpus, for the system prompt (benchmark:mmlu)")
    args = ap.parse_args(argv)
    # Every admitted answer must fill the n_tokens window, so both arms see exactly rows x n_tokens tokens.
    if args.min_tokens < args.n_tokens:
        ap.error("--min-tokens must be >= --n-tokens for an exact matched budget")
    if args.suspect and not args.suspect_text and args.prompt_template is None:
        ap.error("--suspect requires --prompt-template")
    if args.suspect_text and args.prompt_template is None:
        ap.error("--suspect-text requires --prompt-template, to check its prompts against the bank's rendering")
    if args.suspect and not args.suspect_text and args.skip_prompts == 0:
        logger.warning("--skip-prompts is 0: with a pipeline prompts_test.jsonl the suspect answers the bank's prompts")

    from .._gradient import PROJECT_DIM, PROJECT_SEED, ref_fingerprint
    from ..standalone.config import ModelSpec
    from ..standalone.tokenization import _resolve_tokenizer_name, load_tokenizer
    from .query_suspect import SAMPLER_TAG, dump_grad, free_generate
    from .score import load_bank, load_grad, load_pool, score

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    tag = f"key{args.key}_ng{args.ngram}"

    if args.suspect_text:
        text = Path(args.suspect_text)
    else:
        if not (args.suspect and args.prompts):
            ap.error("give --suspect-text, or --suspect together with --prompts")
        # Separate cached generations with incompatible provenance.
        generation_contract = {
            "suspect": args.suspect,
            "prompts": str(Path(args.prompts)),
            "prompts_sha256": _sha256_file(Path(args.prompts)),
            "prompt_template": args.prompt_template or "",
            "max_prompts": args.max_prompts,
            "skip_prompts": args.skip_prompts,
            "dataset": args.dataset,
            # free_generate's defaults; this CLI does not expose them.
            "max_new_tokens": 8192,
            "temperature": 1.0,
            "tp_size": 1,
            "sampler": SAMPLER_TAG,
        }
        generation_hash = hashlib.sha256(json.dumps(generation_contract, sort_keys=True).encode()).hexdigest()[:12]
        text = free_generate(
            args.suspect,
            Path(args.prompts),
            work / f"suspect_{tag}_R{args.max_prompts}O{args.skip_prompts}_c{generation_hash}.jsonl",
            max_prompts=args.max_prompts,
            template_model=args.prompt_template or "",
            dataset=args.dataset,
            skip_prompts=args.skip_prompts,
        )

    if not text.is_file():
        raise SystemExit(f"suspect text does not exist: {text}")
    if args.prompt_template:
        ttok = load_tokenizer(ModelSpec(name=args.prompt_template), padding_side="right")
        _check_suspect_prompts(text, *_rendering_frame(ttok, args.dataset))
    text_hash = _sha256_file(text)
    with open(text, "rb") as fh:
        n_rows_offered = sum(1 for line in fh if line.strip())
    # The settings ḡ is built with, plus the identity of the text. A cached ḡ is reused only if its sidecar matches
    # all of it, and the hash names the file. The fixed values are dump_grad's defaults.
    query_contract = {
        "ref_fingerprint": ref_fingerprint(args.ref_lora),
        "base_model": args.base_model,
        "n_texts_requested": args.n_texts,
        "n_tokens": args.n_tokens,
        "min_tokens": args.min_tokens,
        "project_dim": PROJECT_DIM,
        "project_seed": PROJECT_SEED,
        "adam_precondition": args.adam_precondition,
        "max_seq_length": 4096,
        "suspect": args.suspect or "",
        "skip_texts": 0,
        "max_rows": 0,
        "skip_prompts": args.skip_prompts,
        "text": str(text),
        "text_sha256": text_hash,
        "sign": "grad_log_p",
        "tokenizer": _resolve_tokenizer_name(args.tokenizer or args.base_model),
        "n_rows_offered": n_rows_offered,
    }
    query_hash = hashlib.sha256(json.dumps(query_contract, sort_keys=True).encode()).hexdigest()[:12]
    g_path = (
        work / f"g_{tag}_R{args.max_prompts}O{args.skip_prompts}N{args.n_texts}x"
        f"{args.n_tokens}m{args.min_tokens}_c{query_hash}.npy"
    )
    if _gradient_matches_contract(g_path, query_contract):
        logger.info("[skip] ḡ already dumped: %s", g_path)
    else:
        dump_grad(
            text,
            args.base_model,
            args.ref_lora,
            g_path,
            tokenizer_name=args.tokenizer,
            n_texts=args.n_texts,
            n_tokens=args.n_tokens,
            min_tokens=args.min_tokens,
            adam=args.adam_precondition,
            suspect=args.suspect or "",
            skip_prompts=args.skip_prompts,
        )

    qmeta = json.loads(g_path.with_suffix(".json").read_text())
    # A fresh dump must satisfy the contract too.
    if not _gradient_matches_contract(g_path, query_contract):
        raise RuntimeError(f"query gradient does not match its requested contract: {g_path}")

    import torch

    bank_meta = torch.load(str(args.bank), map_location="cpu", weights_only=True)
    drift = _bank_gradient_drift(bank_meta, qmeta, args.method, args.ngram)
    # The bank must also record this watermark's parameters.
    for name, want in (("gumbel_val", args.gumbel_val), ("gamma", args.gamma)):
        if bank_meta.get(name) != want:
            drift[name] = (bank_meta.get(name), want)
    if drift:
        raise SystemExit(
            f"bank/query provenance mismatch: {drift}. The vectors must use the same "
            "probe, tokenizer, projector, sign and token window."
        )
    pool_files = sorted(glob.glob(args.clean_pool))
    pool_drift = _clean_pool_drift(pool_files, qmeta)
    if pool_drift:
        raise SystemExit(
            f"clean-pool provenance mismatch in {len(pool_drift)}/{len(pool_files)} gradients: {pool_drift[:3]}"
        )
    keys, Xi = load_bank(args.bank)
    g = load_grad(g_path)
    H0 = load_pool(args.clean_pool)
    # A centered n-row pool has rank at most n-1; require D <= n-2.
    if H0.shape[0] <= args.D + 1:
        raise SystemExit(f"--D must be <= {max(0, H0.shape[0] - 2)}")
    logger.info("de-hub fit pool: %d clean models, D=%d requested", H0.shape[0], args.D)

    out = {
        "suspect": args.suspect or str(text),
        "text": str(text),
        "grad": str(g_path),
        "bank": args.bank,
        "ngram": args.ngram,
        "method": args.method,
        "n_clean_fit": int(H0.shape[0]),
        "dehub": score(g, Xi, keys, args.key, H0, args.D),
    }

    if args.baselines:
        from .._gradient import token_rows_sha256
        from ..standalone.config import ModelSpec
        from ..standalone.tokenization import load_tokenizer
        from .baselines import batched_key_z, blackbox, key_rank, per_key_corpus_z, prf_params, tokenize_responses
        from ..standalone.trace_detect import load_kgram_corpus

        tok = load_tokenizer(
            ModelSpec(name=args.baseline_tokenizer or args.tokenizer or args.base_model), padding_side="right"
        )
        resolved_baseline_tokenizer = str(
            getattr(tok, "name_or_path", args.baseline_tokenizer or args.tokenizer or args.base_model)
        )
        # The PRF works on token IDs, and the matched-budget checks below compare token IDs, so both arms must
        # tokenize the text the same way.
        if resolved_baseline_tokenizer != qmeta.get("tokenizer"):
            raise SystemExit(
                f"baseline tokenizer {resolved_baseline_tokenizer!r} differs from the "
                f"query-gradient tokenizer {qmeta.get('tokenizer')!r}; equal response "
                "token counts would not validate Proposition-1 prompt exclusions"
            )
        rows = [json.loads(ln) for ln in open(text, encoding="utf-8") if ln.strip()]
        prf = prf_params(args.method, args.key, args.ngram, gamma=args.gamma, gumbel_val=args.gumbel_val)
        corpus = None
        if args.corpus:
            corpus, k = load_kgram_corpus(Path(args.corpus))
            if k != args.ngram:
                raise SystemExit(f"corpus is {k}-gram but --ngram is {args.ngram}")
        # The baseline must score the very text that ḡ was computed from.
        if qmeta.get("text_sha256") != _sha256_file(text):
            raise SystemExit("query-gradient text hash mismatch")
        # Proposition 1 also excludes each row's prompt contexts. Its corpus filter scores only positions whose
        # context k-gram occurs in the teacher corpus φ and not in the row's own prompt, so it needs the prompt IDs.
        recs = tokenize_responses(
            rows,
            tok,
            args.ngram,
            keep_prompt=bool(args.corpus or args.corpus_dir),
            n_tokens=args.n_tokens,
            min_tokens=args.min_tokens,
            max_texts=args.n_texts,
            eligible_row_indices=qmeta["eligible_row_indices"],
        )
        used_rows = [int(r["source_row"]) for r in recs]
        if used_rows != [int(i) for i in qmeta["eligible_row_indices"]]:
            raise SystemExit("baseline did not preserve the query gradient's row set")
        # Recompute the filter-then-cap selection from the text alone; a sidecar that lists other rows is rejected.
        recomputed = tokenize_responses(
            rows,
            tok,
            args.ngram,
            keep_prompt=False,
            n_tokens=args.n_tokens,
            min_tokens=args.min_tokens,
            max_texts=args.n_texts,
        )
        if [int(r["source_row"]) for r in recomputed] != used_rows:
            raise SystemExit(
                "query sidecar omitted or reordered a response that independently "
                "passes the baseline's filter-then-cap selection"
            )
        token_hash = token_rows_sha256([r["response_ids"] for r in recs])
        if token_hash != qmeta.get("token_ids_sha256"):
            raise SystemExit(
                "baseline and gradient have equal-looking budgets but different token "
                "IDs; use the same resolved teacher tokenizer on both arms"
            )
        if sum(len(r["response_ids"]) for r in recs) != qmeta.get("input_tokens"):
            raise SystemExit("baseline and gradient token totals differ")
        out["blackbox"] = blackbox(recs, args.method, prf, corpus)
        # Rank the true key's z among the decoys' with score.py's p convention. With --corpus-dir, each key is
        # scored with its own φ, which keeps the keys exchangeable.
        decoys = [k for k in keys if k != args.key]
        if args.corpus_dir:
            zmap, nmap = per_key_corpus_z(
                recs, args.method, prf, [args.key, *decoys], Path(args.corpus_dir), args.ngram
            )
        else:
            logger.warning("no --corpus-dir: the black-box RANK column runs without φ, which understates the baseline")
            zmap, nmap = batched_key_z(recs, args.method, prf, [args.key, *decoys])
        dn = [nmap[k] for k in decoys if k in nmap]
        out["blackbox_rank"] = {
            **key_rank(zmap, args.key, decoys),
            "n_scored": int(nmap.get(args.key, 0)),
            "n_scored_decoy_mean": round(sum(dn) / len(dn), 1) if dn else None,
            "prop1_filtered": bool(args.corpus_dir),
        }

    # Everything that determines this result; its hash names the metrics file, so other settings never overwrite it.
    metrics_contract = {
        "query_contract_sha256": query_hash,
        "bank": str(Path(args.bank)),
        "bank_sha256": _sha256_file(Path(args.bank)),
        "clean_pool": args.clean_pool,
        "method": args.method,
        "ngram": args.ngram,
        "gumbel_val": args.gumbel_val,
        "gamma": args.gamma,
        "D": args.D,
        "baselines": args.baselines,
        "baseline_dedup": BASELINE_DEDUP if args.baselines else None,
        "baseline_tokenizer": args.baseline_tokenizer if args.baselines else None,
        "corpus": args.corpus if args.baselines else None,
        "corpus_dir": args.corpus_dir if args.baselines else None,
    }
    metrics_hash = hashlib.sha256(json.dumps(metrics_contract, sort_keys=True).encode()).hexdigest()[:12]
    out["run_contract"] = metrics_contract
    safe_method = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.method)
    alpha = str(args.gumbel_val).replace(".", "p")
    metrics = work / f"metrics_{tag}_{safe_method}_a{alpha}_D{args.D}_c{metrics_hash}.json"
    tmp = metrics.with_suffix(metrics.suffix + ".part")
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, metrics)
    d = out["dehub"]
    line = f"key {args.key} ng{args.ngram}: de-hub p={d['p']:.4g} z={d['z']:.2f} rank={d['rank']}/{d['n_keys']}"
    if "blackbox_rank" in out:
        line += f"  bb p={out['blackbox_rank']['p']:.4g}"
    print(line)
    print(f"-> {metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
