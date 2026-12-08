# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build and merge projected gradient directions for candidate keys.

The bank phase writes one shard per key, ξ_k = the mean projected gradient of log p(text | θ_ref) over key k's
watermarked bank traces; the merge phase stacks the shards into the bank that every suspect's ḡ is scored
against. Each file records the settings that define its coordinates: a vector built under other settings has the
same shape but is not comparable, so the merge and the score phase refuse mixtures.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from .._gradient import (
    ADAM_EPS,
    PROJECT_DIM,
    PROJECT_SEED,
    adam_precond,
    avg_loggrad,
    get_projector,
    load_ref_model,
    param_order,
    ref_fingerprint,
)
from .._prf import DUAL_KEY_OFFSET

logger = logging.getLogger(__name__)


def parse_keys(spec: str) -> list[int]:
    """Parse '1001-1100', '1001,1005' or a mix (ranges inclusive) into sorted unique keys."""
    keys: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            lo, hi = part.split("-", 1)
            keys.update(range(int(lo), int(hi) + 1))
        else:
            keys.add(int(part))
    return sorted(keys)


def shard_path(
    out_dir: Path,
    key: int,
    n: int,
    d: int,
    ngram: int,
    n_tokens: int,
    ref_fp: str = "",
    skip: int = 0,
    min_tokens: int = 0,
    project_seed: int | None = None,
    method: str = "textseal",
    adam: bool = False,
    gumbel_val: float = 0.1,
    gamma: float = 0.5,
) -> Path:
    """Return the cache path of one key's ξ_k; the name encodes most settings that change ξ_k.

    The others (base model, tokenizer, projector backend, max_seq_length) are stored in the shard and checked by
    do_merge.
    """
    ref = f"_{ref_fp}" if ref_fp else ""
    sk = f"_s{skip}" if skip else ""
    mt = f"m{min_tokens}" if min_tokens else ""
    ps = f"_p{project_seed}" if project_seed is not None else ""
    me = f"_{method}" if method and method != "textseal" else ""
    ad = "" if adam else "_noprecond"
    # Preserve default names while separating non-default watermark settings.
    gv = "" if gumbel_val == 0.1 else f"_a{str(gumbel_val).replace('.', 'p')}"
    ga = "" if gamma == 0.5 else f"_g{str(gamma).replace('.', 'p')}"
    return out_dir / f"xi_key{key}_ng{ngram}_N{n}x{n_tokens}{mt}{sk}{ref}{ps}{me}{gv}{ga}{ad}_d{d}.pt"


def _atomic_save(obj, path: Path) -> None:
    """Save atomically so interrupted writes cannot satisfy completion checks."""
    import os

    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def read_jsonl(path: Path, max_rows: int = 0) -> list[dict]:
    """Read up to max_rows non-empty JSONL rows; 0 reads them all."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if max_rows and len(rows) >= max_rows:
                    break
    return rows


def do_merge(args, keys) -> int:
    """Stack every key's shard into one bank, refusing shards built under different settings.

    Keys without a shard are skipped with a warning. Returns a process exit code.
    """
    out_dir = Path(args.out_dir)
    ref_fp = ref_fingerprint(args.ref_lora) if args.ref_lora else ""
    from ..standalone.tokenization import _resolve_tokenizer_name

    # Resolve the name as load_tokenizer does, to match what do_build recorded.
    expected_tokenizer = _resolve_tokenizer_name(args.tokenizer or args.base_model)
    xi, sigma, n_scored, kept = [], [], [], []
    projector_backend = None
    for k in keys:
        sp = shard_path(
            out_dir,
            k,
            args.n_texts,
            args.project_dim,
            args.ngram,
            args.n_tokens,
            ref_fp,
            args.skip_texts,
            args.min_tokens,
            args.project_seed,
            args.method,
            args.adam_precondition,
            args.gumbel_val,
            args.gamma,
        )
        if not sp.exists() or sp.stat().st_size == 0:
            logger.warning("merge: no shard for key %d (%s) → skip", k, sp)
            continue
        try:
            d = torch.load(sp, map_location="cpu", weights_only=True)
        except Exception as e:
            raise RuntimeError(f"{sp} is unreadable: {type(e).__name__}: {e}") from None
        if int(d.get("ngram", args.ngram)) != args.ngram:
            raise ValueError(
                f"{sp}: shard is ngram {d['ngram']} but merging ngram {args.ngram}. Refusing to build a mixed bank."
            )
        # Shapes alone cannot detect copied or renamed incompatible shards.
        if d.get("ref_fingerprint") != ref_fp:
            raise ValueError(
                f"{sp}: shard was built at θ_ref {d.get('ref_fingerprint')!r} but this merge "
                f"is at {ref_fp}. ξ_k and ḡ are only comparable at the SAME θ_ref. "
                "Refusing to build a mixed bank."
            )
        for fld, want in (
            ("project_seed", args.project_seed),
            ("project_dim", args.project_dim),
            ("n_tokens", args.n_tokens),
            ("min_tokens", args.min_tokens),
            ("method", args.method),
            ("gumbel_val", args.gumbel_val),
            ("gamma", args.gamma),
            ("adam_precondition", bool(args.adam_precondition)),
            ("tokenizer", expected_tokenizer),
            ("base_model", args.base_model),
            ("max_seq_length", args.max_seq_length),
            ("sign", "grad_log_p"),
        ):
            # Missing provenance is not evidence of equality.
            got = d.get(fld)
            if got != want:
                raise ValueError(
                    f"{sp}: shard has {fld}={got} but this merge is at {want}. "
                    f"ξ_k built under different projections or token windows are not "
                    f"comparable. Refusing to build a mixed bank."
                )
        got_backend = d.get("projector_backend")
        if not got_backend:
            raise ValueError(f"{sp}: shard has no projector_backend provenance")
        if projector_backend is None:
            projector_backend = got_backend
        elif got_backend != projector_backend:
            raise ValueError(
                f"{sp}: shard has projector_backend={got_backend!r}, but other shards "
                f"use {projector_backend!r}. Refusing to build a mixed bank."
            )
        xi.append(d["xi"])
        sigma.append(float(d["sigma"]))
        n_scored.append(int(d["n_scored"]))
        kept.append(int(d["key"]))
    if not kept:
        logger.error("merge: found no shards under %s", out_dir)
        return 1
    if len(kept) < len(keys):
        # A partial bank raises the rank-p floor to 1/len(kept).
        logger.warning("merge: %d of %d keys present — the rank-p floor is now 1/%d", len(kept), len(keys), len(kept))

    ns = sorted(n_scored)
    med = ns[len(ns) // 2]
    if med < args.n_texts:
        logger.warning("merge: n_scored median=%d nominal=%d min=%d max=%d", med, args.n_texts, ns[0], ns[-1])
    # The merged bank keeps this provenance; the score phase and detector/run.py check it against the sidecars of
    # the ḡ vectors they score.
    bank = {
        "keys": kept,
        "xi": torch.stack(xi, dim=0),
        "sigma": torch.tensor(sigma),
        "n_scored": n_scored,
        "project_dim": args.project_dim,
        "project_seed": args.project_seed,
        "projector_backend": projector_backend,
        "n_texts": args.n_texts,
        "n_tokens": args.n_tokens,
        "min_tokens": args.min_tokens,
        "ngram": args.ngram,
        "method": args.method,
        "gumbel_val": args.gumbel_val,
        "gamma": args.gamma,
        "ref_lora": args.ref_lora,
        "ref_fingerprint": ref_fp,
        "base_model": args.base_model,
        "tokenizer": expected_tokenizer,
        "adam_precondition": bool(args.adam_precondition),
        # Preconditioned directions depend on epsilon.
        "adam_eps": ADAM_EPS if args.adam_precondition else None,
        "max_seq_length": int(args.max_seq_length),
        "sign": "grad_log_p",
        # Raw ξ_k: psi divides by the norm, and de-hub runs at scoring time.
        "normalized": False,
        "clean_subtracted": False,
    }
    out = Path(args.out)
    _atomic_save(bank, out)
    logger.info("Merged %d keys → %s (%.1f KB)", len(kept), out, out.stat().st_size / 1024)
    return 0


def do_build(args, keys) -> int:
    """Write ξ_k for each key whose shard is missing, loading θ_ref and the projector once.

    Returns a process exit code.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_fp = ref_fingerprint(args.ref_lora) if args.ref_lora else ""

    def _shard(k):
        return shard_path(
            out_dir,
            k,
            args.n_texts,
            args.project_dim,
            args.ngram,
            args.n_tokens,
            ref_fp,
            args.skip_texts,
            args.min_tokens,
            args.project_seed,
            args.method,
            args.adam_precondition,
            args.gumbel_val,
            args.gamma,
        )

    # Finished shards are reused, so a requeued task builds only the missing keys.
    todo = [k for k in keys if not _shard(k).exists() or _shard(k).stat().st_size == 0]
    if not todo:
        logger.info("All %d assigned keys already built.", len(keys))
        return 0

    model = load_ref_model(args.base_model, args.ref_lora, device)
    from ..standalone.config import ModelSpec
    from ..standalone.tokenization import load_tokenizer

    tokenizer = load_tokenizer(ModelSpec(name=args.tokenizer or args.base_model), padding_side="right")
    # The same layout and projector (dim, seed) as query_suspect, so ξ_k and ḡ share coordinates.
    order, P = param_order(model)
    projector = get_projector(P, args.project_dim, args.project_seed, device)
    precond = adam_precond(args.ref_lora, model, device) if args.adam_precondition else None
    # An empty preconditioner would build unscaled ξ_k labelled as preconditioned.
    if args.adam_precondition and not precond:
        logger.error("--adam-precondition set but no optimizer.pt under %s", args.ref_lora)
        return 1
    logger.info(
        "Ready: P=%d, d=%d, backend=%s, %d keys to build",
        P,
        args.project_dim,
        getattr(projector, "backend", "?"),
        len(todo),
    )

    for k in todo:
        # kb is TextSeal's second key, for trace names that use it.
        trace = Path(args.traces_dir) / args.trace_template.format(
            method=args.method, key=k, kb=k + DUAL_KEY_OFFSET, ngram=args.ngram
        )
        if not trace.exists():
            logger.warning("key %d: trace missing (%s) → skip", k, trace)
            continue
        # Over-read after the disjoint offset to allow length filtering.
        records = read_jsonl(trace, max_rows=args.skip_texts + args.n_texts * 4)[args.skip_texts :]
        vec, sigma, n = avg_loggrad(
            model,
            tokenizer,
            records,
            projector,
            order,
            n_texts=args.n_texts,
            n_tokens=args.n_tokens,
            min_tokens=args.min_tokens,
            batch_size=args.batch_size,
            device=device,
            max_seq_length=args.max_seq_length,
            precond=precond,
        )
        if n == 0:
            logger.warning("key %d: 0 texts passed the %d-token filter → skip", k, args.min_tokens)
            continue
        if n < args.n_texts:
            logger.warning("key %d: only %d/%d texts — this ξ is noisier than the rest", k, n, args.n_texts)
        # Cache provenance for merge validation.
        _atomic_save(
            {
                "key": int(k),
                "xi": vec,
                "sigma": sigma,
                "n_scored": n,
                "n_requested": int(args.n_texts),
                "ngram": args.ngram,
                "method": args.method,
                "gumbel_val": args.gumbel_val,
                "gamma": args.gamma,
                "project_dim": args.project_dim,
                "project_seed": args.project_seed,
                "n_tokens": args.n_tokens,
                "min_tokens": args.min_tokens,
                "adam_precondition": bool(args.adam_precondition),
                "adam_eps": ADAM_EPS if args.adam_precondition else None,
                "normalized": False,
                "clean_subtracted": False,
                "projector_backend": getattr(projector, "backend", "?"),
                "tokenizer": str(getattr(tokenizer, "name_or_path", args.tokenizer or args.base_model)),
                "base_model": args.base_model,
                "max_seq_length": int(args.max_seq_length),
                "ref_fingerprint": ref_fp,
                "sign": "grad_log_p",
            },
            _shard(k),
        )
        logger.info("key %d: ξ built from %d texts (‖ξ‖=%.4g)", k, n, sigma)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--keys", required=True, help="'1001-2000' or '1001,1002'")
    ap.add_argument("--merge", action="store_true", help="stack shards into one bank")
    ap.add_argument("--out-dir", required=True, help="per-key shard directory")
    ap.add_argument("--out", default="", help="merged bank path (merge mode)")
    ap.add_argument("--traces-dir", default="", help="dir of per-key teacher traces")
    ap.add_argument("--trace-template", default="wm_{method}_key{key}_ngram{ngram}_seed42_filtered_first1900.jsonl")
    ap.add_argument("--base-model", default="")
    ap.add_argument("--tokenizer", default="", help="default: --base-model")
    ap.add_argument("--ref-lora", default="", help="θ_ref warm-up adapter")
    ap.add_argument("--method", default="textseal")
    ap.add_argument("--gumbel-val", type=float, default=0.1, help="TextSeal mixture alpha; must match trace generation")
    ap.add_argument("--gamma", type=float, default=0.5, help="green-set fraction; must match trace generation")
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--project-dim", type=int, default=PROJECT_DIM)
    ap.add_argument("--project-seed", type=int, default=PROJECT_SEED)
    ap.add_argument(
        "--adam-precondition",
        action="store_true",
        default=False,
        help="LESS 1/(√v+ε) from θ_ref's optimizer.pt (off by default)",
    )
    ap.add_argument("--no-adam-precondition", dest="adam_precondition", action="store_false")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-texts", type=int, default=512, help="TEXTS per key, not tokens")
    ap.add_argument("--skip-texts", type=int, default=0, help="leading trace rows to skip")
    ap.add_argument("--n-tokens", type=int, default=512)
    ap.add_argument(
        "--min-tokens", type=int, default=512, help="drop traces shorter than this. MUST equal query_suspect's."
    )
    ap.add_argument("--max-seq-length", type=int, default=4096)
    return ap


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = build_parser()
    args = ap.parse_args(argv)
    keys = parse_keys(args.keys)
    if args.merge:
        if not args.out:
            ap.error("--merge requires --out")
        return do_merge(args, keys)
    if not args.base_model or not args.traces_dir or not args.ref_lora:
        ap.error("build mode requires --base-model, --traces-dir and --ref-lora")
    return do_build(args, keys)


if __name__ == "__main__":
    raise SystemExit(main())
