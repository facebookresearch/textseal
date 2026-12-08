# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Score the row- and token-matched black-box TextSeal baseline.

The baseline phase runs this for each suspect, and detector/run.py --baselines calls the same functions. It asks
whether the suspect's own text carries key k*'s TextSeal watermark: the analytic TextSeal p-value, and the rank of
k* among the same candidate keys that WM-Basin ranks. It scores the response rows and first n_tokens tokens that
the suspect's ḡ used, read from the query sidecar and checked by hash, so both detectors see the same evidence.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
from collections.abc import Sequence

import torch
from .._common import DEDUP
from .._common import row_index_sha256 as _row_index_sha256
from .._common import sha256_file as _sha256_file
from .._prf import DUAL_KEY_OFFSET, prf_uniform

from .._gradient import token_rows_sha256
from ..standalone.trace_detect import detect_open_weight, load_kgram_corpus

logger = logging.getLogger(__name__)


def prf_params(method: str, key: int, ngram: int, gamma: float = 0.5, gumbel_val: float = 0.1) -> dict:
    """Return the TextSeal detector settings for one key; the second key is key + DUAL_KEY_OFFSET, as at generation."""
    if method != "textseal":
        raise ValueError(f"unsupported method {method!r}; only 'textseal' is available")
    return {
        "secret_key": int(key),
        "secret_key_b": int(key) + DUAL_KEY_OFFSET,
        "ngram": int(ngram),
        "gamma": gamma,
        "gumbel_val": gumbel_val,
    }


def tokenize_responses(
    records: list[dict],
    tokenizer,
    ngram: int,
    keep_prompt: bool = False,
    n_tokens: int = 0,
    min_tokens: int = 0,
    max_texts: int = 0,
    eligible_row_indices: Sequence[int] | None = None,
) -> list[dict]:
    """Tokenize the exact response rows and window used by the gradient detector.

    With eligible_row_indices (the query sidecar's rows), a row that fails a filter raises instead of being dropped,
    because the two detectors would then not see the same tokens. Each record keeps its source_row.
    """
    indexed = [(i, r) for i, r in enumerate(records) if (r.get("response") or r.get("gen_text") or r.get("text", ""))]
    exact_rows = eligible_row_indices is not None
    if exact_rows:
        wanted = [int(i) for i in eligible_row_indices]
        if wanted != sorted(set(wanted)):
            raise ValueError("eligible row indices must be unique and in source order")
        if wanted and (wanted[0] < 0 or wanted[-1] >= len(records)):
            raise ValueError(f"eligible row index outside [0,{len(records)}): {wanted[0]}..{wanted[-1]}")
        if max_texts:
            wanted = wanted[:max_texts]
        indexed = [(i, records[i]) for i in wanted]
    rows = [r for _, r in indexed]
    texts = [r.get("response") or r.get("gen_text") or r.get("text", "") for r in rows]
    encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
    prompts = (
        tokenizer([r.get("prompt", "") for r in rows], add_special_tokens=False)["input_ids"]
        if keep_prompt
        else [None] * len(rows)
    )
    out = []
    for (source_row, _), ids, pid in zip(indexed, encoded, prompts, strict=True):
        # Match the gradient arm: filter full responses, then truncate.
        if min_tokens and len(ids) < min_tokens:
            if exact_rows:
                raise ValueError(
                    f"gradient-selected source row {source_row} has only {len(ids)} "
                    f"tokens under the baseline tokenizer (< {min_tokens})"
                )
            continue
        if n_tokens:
            ids = ids[:n_tokens]
        if len(ids) < ngram + 1:
            if exact_rows:
                raise ValueError(
                    f"gradient-selected source row {source_row} is too short for "
                    f"ngram={ngram} under the baseline tokenizer"
                )
            continue
        # Black-box self-scoring: the suspect's own tokens are both the PRF context and the scored token.
        rec = {"response_ids": ids, "student_argmax_ids": ids, "source_row": source_row}
        if keep_prompt:
            rec["prompt_ids"] = pid
        out.append(rec)
        if max_texts and len(out) >= max_texts:
            break
    return out


def blackbox(records: list[dict], method: str, prf: dict, corpus: set | None = None, dedup: str = DEDUP) -> dict:
    """Score suspect tokens, optionally restricted to held-out corpus contexts.

    Returns the TextSeal z and analytic p-value for the key in prf; with a corpus, also the share of raw positions
    the filter kept.
    """
    _check_records(records)
    _require_prompt_ids(records, corpus)
    r = detect_open_weight(records, method, prf, dedup=dedup, corpus=corpus)
    miss = int(r.get("n_corpus_miss", 0) or 0)
    n = int(r["n_scored"])
    out = {
        "z": float(r["z_score"]),
        "log10p": float(r["log10_pvalue"]),
        "p": float(r["p_value"]),
        "n_scored": n,
        "dedup": dedup,
        "corpus_filter": corpus is not None,
    }
    # Coverage uses positions before pair dedup.
    if corpus is not None:
        out["n_corpus_miss"] = miss
        raw = int(r.get("n_raw", 0) or 0)
        coverage = round((raw - miss) / max(raw, 1), 4)
        out["coverage_of_raw_positions"] = coverage
        out["coverage_of_scored"] = coverage
        out["coverage_denominator"] = "raw_positions_before_dedup"
    return out


def _require_prompt_ids(records: list[dict], corpus) -> None:
    """With a corpus filter, require prompt_ids; without them the prompt-context exclusion would silently be skipped."""
    if corpus is None:
        return
    missing = [i for i, record in enumerate(records) if "prompt_ids" not in record]
    if missing:
        raise ValueError(f"records lack prompt_ids: {missing[:5]}")


def _check_records(records: list[dict]) -> None:
    """Reject empty or malformed records; warn on records whose targets differ from their contexts (not self-scored)."""
    if not records:
        raise ValueError("blackbox: no detection records")
    missing = [i for i, r in enumerate(records[:50]) if not r.get("response_ids") or not r.get("student_argmax_ids")]
    if missing:
        raise ValueError(f"blackbox: records {missing[:5]} lack response_ids/student_argmax_ids")
    same = sum(r["response_ids"] == r["student_argmax_ids"] for r in records)
    if same != len(records):
        logger.warning(
            "blackbox: %d/%d records have context != target — black-box "
            "self-scoring sets them equal; where did these come from?",
            len(records) - same,
            len(records),
        )


def dedup_pairs(records: list[dict], ngram: int, dedup: str = DEDUP):
    """Return the contexts and targets of all scorable positions, each (context, target) pair once, first seen first.

    These are the positions detect_open_weight scores without a corpus; batched_key_z scores them under every key.
    """
    if dedup != DEDUP:
        raise ValueError(f"unsupported dedup {dedup!r}; only {DEDUP!r} is available")
    all_ctx, all_tgt = [], []
    for rec in records:
        ctx_ids, tgt_ids = rec.get("response_ids"), rec.get("student_argmax_ids")
        if not ctx_ids or not tgt_ids:
            continue
        n = min(len(ctx_ids), len(tgt_ids))
        if n < ngram + 1:
            continue
        for i in range(ngram, n):
            ctx = tuple(ctx_ids[i - ngram : i])
            all_ctx.append(list(ctx))
            all_tgt.append(tgt_ids[i])
    seen_pair, uc, ut = set(), [], []
    for c, t in zip(all_ctx, all_tgt, strict=True):
        k = tuple(c) + (t,)
        if k not in seen_pair:
            seen_pair.add(k)
            uc.append(c)
            ut.append(t)
    return uc, ut


def _prf_by_key(contexts: torch.Tensor, targets: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Return the PRF value of every position under every key, shape [n_positions, n_keys]."""
    n_keys = keys.numel()
    target_grid = targets.unsqueeze(1).expand(-1, n_keys)
    key_grid = keys.unsqueeze(0).expand(targets.numel(), -1)
    return prf_uniform(contexts.unsqueeze(1), target_grid, key_grid)


def per_key_corpus_z(
    records: list[dict],
    method: str,
    prf: dict,
    keys: Sequence[int],
    corpus_dir: Path,
    ngram: int,
    dedup: str = DEDUP,
    analytic_p_out: dict[int, float] | None = None,
) -> tuple[dict[int, float], dict[int, int]]:
    """Score each key with its own corpus to preserve rank exchangeability.

    Every key is filtered by its own φ, built the same way, so without distillation the true key is exchangeable
    with the decoys. Returns z and scored pairs per key; analytic_p_out, if given, receives each key's p-value.
    """
    if method != "textseal":
        raise ValueError(f"unsupported method {method!r}; only 'textseal' is available")
    if dedup != DEDUP:
        raise ValueError(f"unsupported dedup {dedup!r}; only {DEDUP!r} is available")

    keys = [int(k) for k in keys]
    missing = [k for k in keys if not (corpus_dir / f"phi_key{k}_ng{ngram}.json").exists()]
    if missing:
        raise SystemExit(f"{corpus_dir}: missing corpora for keys {missing[:5]}")

    zmap, nmap = {}, {}
    for k in keys:
        phi, kk = load_kgram_corpus(corpus_dir / f"phi_key{k}_ng{ngram}.json")
        if kk != ngram:
            raise SystemExit(f"φ for key {k} is {kk}-gram but --ngram is {ngram}")
        p = dict(prf, secret_key=k, secret_key_b=k + DUAL_KEY_OFFSET)
        _require_prompt_ids(records, phi)
        res = detect_open_weight(records, method, p, dedup=dedup, corpus=phi)
        zmap[k] = float(res["z_score"])
        nmap[k] = int(res["n_entries_after_dedup"])
        if analytic_p_out is not None:
            analytic_p_out[k] = float(res["p_value"])
    return zmap, nmap


def batched_key_z(
    records: list[dict], method: str, prf: dict, keys: Sequence[int], dedup: str = DEDUP
) -> tuple[dict[int, float], dict[int, int]]:
    """Deduplicate once and score the same unfiltered positions under every key.

    Gives the z that detect_open_weight gives without a corpus, for all keys in one pass.
    """
    if method != "textseal":
        raise ValueError(f"unsupported method {method!r}; only 'textseal' is available")
    if dedup != DEDUP:
        raise ValueError(f"unsupported dedup {dedup!r}; only {DEDUP!r} is available")

    ngram = int(prf.get("ngram", 1))
    keys = [int(k) for k in keys]
    uc, ut = dedup_pairs(records, ngram, dedup)
    n = len(uc)
    if n == 0:
        return {k: 0.0 for k in keys}, {k: 0 for k in keys}

    contexts = torch.tensor(uc, dtype=torch.long)
    x = torch.tensor(ut, dtype=torch.long)
    sk = torch.tensor(keys, dtype=torch.long)

    alpha = float(prf.get("gumbel_val", 0.0))
    # The same clamp as detect_open_weight, so both paths give the same z.
    r_a = _prf_by_key(contexts, x, sk).clamp(min=1e-10, max=1.0 - 1e-6)
    r_b = _prf_by_key(contexts, x, sk + DUAL_KEY_OFFSET).clamp(min=1e-10, max=1.0 - 1e-6)
    fused = alpha * (-torch.log(1.0 - r_a)) + (1.0 - alpha) * (-torch.log(1.0 - r_b))
    # Without the watermark each -log(1 - r) is Exp(1), so a fused score has mean 1 and variance
    # alpha**2 + (1 - alpha)**2; z standardizes the sum over the n scored pairs.
    z = (fused.double().sum(dim=0) - n) / math.sqrt(n * (alpha**2 + (1.0 - alpha) ** 2))

    return ({int(k): float(v) for k, v in zip(keys, z.tolist(), strict=True)}, {int(k): n for k in keys})


def key_rank(zmap: dict[int, float], true_key: int, decoys: Sequence[int]) -> dict:
    """Rank the true key's z against the decoys' → the same p convention as score.py.

    p = (1 + number of decoys with z >= z_true) / (number of decoys + 1), so its floor is 1/K. Decoys whose z is
    missing or NaN are left out.
    """
    import numpy as np

    t = float(zmap.get(int(true_key), float("nan")))
    d = np.array([zmap[int(k)] for k in decoys if not math.isnan(zmap.get(int(k), math.nan))])
    if d.size == 0 or math.isnan(t):
        return {"p": float("nan"), "z": float("nan"), "rank": -1, "n_keys": 0}
    sd = float(d.std(ddof=1)) if d.size > 1 else 0.0
    rank = int((d >= t).sum())
    return {
        "p": max((1 + rank) / (d.size + 1), 1e-300),
        "z": (t - float(d.mean())) / sd if sd > 1e-30 else float("nan"),
        "rank": rank + 1,
        "n_keys": int(d.size) + 1,
        "z_true": t,
    }


def parse_keys(spec: str) -> list[int]:
    """Parse a key list with the same syntax as build_bank's --keys."""
    from .build_bank import parse_keys as _pk

    return _pk(spec)


def main(argv=None) -> int:
    """Score one suspect text under its key and, with --decoys, rank that key among all candidate keys."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--text", required=True, help="suspect text JSONL")
    ap.add_argument("--tokenizer", required=True, help="the TEACHER's tokenizer")
    ap.add_argument("--method", choices=("textseal",), default="textseal")
    ap.add_argument("--key", type=int, required=True)
    ap.add_argument(
        "--ngram",
        type=int,
        default=3,
        help="PRF context width. MUST match the bank and the phi corpus; a mismatch is not detectable downstream.",
    )
    ap.add_argument("--gumbel-val", type=float, default=0.1, help="TextSeal mixing weight")
    ap.add_argument("--gamma", type=float, default=0.5, help="retained in artifact metadata; TextSeal does not use it")
    ap.add_argument("--decoys", default="", help="'1002-2000' — enables the key-rank column")
    ap.add_argument("--corpus", default="", help="teacher k-gram corpus for analytic scoring")
    ap.add_argument("--corpus-dir", default="", help="directory of per-key corpora")
    ap.add_argument("--max-texts", type=int, default=0, help="0 = all")
    ap.add_argument(
        "--eligibility-sidecar",
        default="",
        help="query-gradient .json sidecar. When supplied, score the exact "
        "source rows selected by our arm and verify the text hash.",
    )
    ap.add_argument(
        "--n-tokens",
        type=int,
        default=0,
        help="score only the first N tokens of each response. MUST match "
        "the value our own arm uses, or the comparison is on different "
        "amounts of text.",
    )
    ap.add_argument("--min-tokens", type=int, default=0, help="drop responses shorter than this, BEFORE truncating")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    # min_tokens >= n_tokens gives every admitted response exactly n_tokens tokens.
    if args.n_tokens and args.min_tokens < args.n_tokens:
        ap.error("--min-tokens must be >= --n-tokens for an exact M x token-window budget")

    # A filtered analytic p needs a filtered rank as well, and that takes every key's own corpus (--corpus-dir).
    if args.corpus and args.decoys and not args.corpus_dir:
        ap.error("--decoys with --corpus requires --corpus-dir")
    prf = prf_params(args.method, args.key, args.ngram, gamma=args.gamma, gumbel_val=args.gumbel_val)
    out = {
        "mode": "blackbox",
        "method": args.method,
        "key": args.key,
        "ngram": args.ngram,
        "gumbel_val": args.gumbel_val,
        "gamma": args.gamma,
        "dedup": DEDUP,
    }

    from ..standalone.config import ModelSpec
    from ..standalone.tokenization import load_tokenizer

    # The watermark hashes teacher token IDs, so the suspect's text is re-tokenized with the teacher's tokenizer.
    tok = load_tokenizer(ModelSpec(name=args.tokenizer), padding_side="right")
    text_path = Path(args.text)
    rows = [json.loads(ln) for ln in open(text_path, encoding="utf-8") if ln.strip()]
    eligible_indices = None
    eligibility = None
    if args.eligibility_sidecar:
        eligibility_path = Path(args.eligibility_sidecar)
        eligibility = json.loads(eligibility_path.read_text())
        # The sidecar's row list applies only to this exact text file and token window.
        got_hash = _sha256_file(text_path)
        if eligibility.get("text_sha256") != got_hash:
            raise SystemExit(f"{eligibility_path}: text_sha256 mismatch")
        if int(eligibility.get("n_rows_offered", -1)) != len(rows):
            raise SystemExit(
                f"{eligibility_path}: records {eligibility.get('n_rows_offered')} offered "
                f"rows but {text_path} now has {len(rows)}"
            )
        for field, want in (("n_tokens", args.n_tokens), ("min_tokens", args.min_tokens)):
            if int(eligibility.get(field, -1)) != int(want):
                raise SystemExit(
                    f"{eligibility_path}: {field}={eligibility.get(field)} but the baseline requested {want}"
                )
        eligible_indices = [int(i) for i in eligibility.get("eligible_row_indices", [])]
        if not eligible_indices:
            raise SystemExit(f"{eligibility_path}: no eligible_row_indices")
        if eligibility.get("eligible_row_indices_sha256") != _row_index_sha256(eligible_indices):
            raise SystemExit(f"{eligibility_path}: eligible-row index hash is corrupt")
    corpus = None
    if args.corpus:
        corpus, k = load_kgram_corpus(Path(args.corpus))
        if k != args.ngram:
            raise SystemExit(f"corpus is {k}-gram but --ngram is {args.ngram}")
        logger.info("Proposition 1 filter ON: %d %d-grams + per-prompt drop", len(corpus), k)
        out["corpus"] = args.corpus
    # Proposition 1 also excludes each row's prompt contexts.
    recs = tokenize_responses(
        rows,
        tok,
        args.ngram,
        keep_prompt=bool(args.corpus or args.corpus_dir),
        n_tokens=args.n_tokens,
        min_tokens=args.min_tokens,
        max_texts=args.max_texts,
        eligible_row_indices=eligible_indices,
    )
    logger.info("blackbox: %d texts → %d detection records", len(rows), len(recs))
    used_rows = [int(r["source_row"]) for r in recs]
    if eligible_indices is not None:
        expected_rows = eligible_indices[: args.max_texts or None]
        if used_rows != expected_rows:
            raise RuntimeError("baseline did not preserve the gradient-selected source-row set and order")
        # Recompute selection independently before accepting the sidecar.
        recomputed = tokenize_responses(
            rows,
            tok,
            args.ngram,
            keep_prompt=False,
            n_tokens=args.n_tokens,
            min_tokens=args.min_tokens,
            max_texts=args.max_texts,
        )
        recomputed_rows = [int(r["source_row"]) for r in recomputed]
        if recomputed_rows != used_rows:
            raise RuntimeError(
                "query sidecar does not contain exactly the filter-then-cap survivor "
                "rows recomputed from the current text and tokenizer"
            )
    input_tokens = sum(len(r["response_ids"]) for r in recs)
    token_hash = token_rows_sha256([r["response_ids"] for r in recs])
    if args.n_tokens and input_tokens != len(recs) * args.n_tokens:
        raise RuntimeError(
            f"baseline input has {input_tokens} tokens, expected "
            f"{len(recs)} x {args.n_tokens} = {len(recs) * args.n_tokens}"
        )
    # With --max-texts below the sidecar's row count the baseline scores a prefix of those rows, so token totals
    # and hashes are compared only when it uses them all.
    if (
        eligibility is not None
        and len(used_rows) == len(eligible_indices)
        and eligibility.get("input_tokens") is not None
        and int(eligibility["input_tokens"]) != input_tokens
    ):
        raise RuntimeError(
            f"gradient side used {eligibility['input_tokens']} input tokens but the "
            f"baseline selected {input_tokens}"
        )
    if eligibility is not None:
        expected_token_hash = eligibility.get("token_ids_sha256")
        if not expected_token_hash:
            raise SystemExit(f"{eligibility_path}: missing token_ids_sha256")
        if len(used_rows) == len(eligible_indices) and token_hash != expected_token_hash:
            raise SystemExit("baseline/query token_ids_sha256 mismatch")
    out["text"], out["n_texts"] = args.text, len(recs)
    # run_experiment reads this block to confirm that a cached result matches the current query and settings.
    out["budget"] = {
        "n_rows_offered": len(rows),
        "max_texts": int(args.max_texts),
        "n_tokens_per_response": int(args.n_tokens),
        "min_tokens": int(args.min_tokens),
        "input_tokens": int(input_tokens),
        "filter_before_survivor_cap": True,
        "source_row_indices_sha256": _row_index_sha256(used_rows),
        "token_ids_sha256": token_hash,
        "text_sha256": _sha256_file(text_path),
        "row_match_asserted": eligibility is not None,
        "eligibility_recomputed_asserted": eligibility is not None,
        "token_ids_match_asserted": bool(
            eligibility is not None
            and len(used_rows) == len(eligible_indices)
            and token_hash == eligibility.get("token_ids_sha256")
        ),
        "tokenizer": str(getattr(tok, "name_or_path", args.tokenizer)),
    }
    out["blackbox"] = blackbox(recs, args.method, prf, corpus)

    if args.decoys:
        # The decoy range may contain the true key; it enters the rank once, as a candidate.
        decoys = [k for k in parse_keys(args.decoys) if k != args.key]
        candidate_keys = [args.key, *decoys]
        if args.corpus_dir:
            analytic_p_by_key: dict[int, float] = {}
            zmap, nmap = per_key_corpus_z(
                recs,
                args.method,
                prf,
                [args.key, *decoys],
                Path(args.corpus_dir),
                args.ngram,
                analytic_p_out=analytic_p_by_key,
            )
            out["corpus_dir"] = args.corpus_dir
        else:
            zmap, nmap = batched_key_z(recs, args.method, prf, [args.key, *decoys])
        dn = [nmap[k] for k in decoys if k in nmap]
        out["blackbox_rank"] = {
            **key_rank(zmap, args.key, decoys),
            "candidate_keys": candidate_keys,
            "candidate_keys_sha256": _row_index_sha256(sorted(candidate_keys)),
            "analytic_p_by_key": ({str(k): analytic_p_by_key[k] for k in candidate_keys} if args.corpus_dir else None),
            "n_scored": int(nmap.get(args.key, 0)),
            "n_scored_decoy_mean": round(sum(dn) / len(dn), 1) if dn else None,
            "n_scored_decoy_min": min(dn) if dn else None,
            "n_scored_decoy_max": max(dn) if dn else None,
            "prop1_filtered": bool(args.corpus_dir),
        }

    print(json.dumps(out, indent=1))
    if args.out:
        dst = Path(args.out)
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write, so a killed task never leaves a partial result file.
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_text(json.dumps(out, indent=1))
        os.replace(tmp, dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
