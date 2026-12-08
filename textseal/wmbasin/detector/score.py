# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Rank the true key against the bank.

The score phase of ``run_experiment.py`` and ``detector/run.py`` turn a suspect's ḡ into a p-value here: after
de-hub, ``psi_k = <g, xi_k>/||xi_k||`` for each of the ``K`` bank keys, and ``p = rank(k*)/K``. The module also
estimates TPR at fixed false-positive rates against held-out clean models, and runs as a CLI for one suspect.
"""

from __future__ import annotations

import argparse
import glob
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .dehub import apply_dehub, fit_dehub, psi

DEFAULT_D = 100  # de-hub directions when the caller gives none
ALPHAS = (0.001, 0.01, 0.05)  # nominal levels: TPR = share of suspects with p <= alpha
FPRS = (0.10, 0.05, 0.01)  # false-positive rates, calibrated on held-out clean models


def load_bank(path: str | Path, keys: list[int] | None = None):
    """Return ``(keys, Xi)`` from a merged bank, one ξ_k per row of ``Xi`` (float64).

    With ``keys``, return exactly those rows in that order and raise if any is missing: a smaller bank would change
    ``K`` and the floor ``1/K`` of the p-value.
    """
    import torch

    b = torch.load(str(path), map_location="cpu", weights_only=True)
    bank_keys = [int(k) for k in b["keys"]]
    Xi = (b["xi"] if "xi" in b else b["proj"]).float().numpy().astype(np.float64)
    if keys is None:
        return bank_keys, Xi
    pos = {k: i for i, k in enumerate(bank_keys)}
    missing = [k for k in keys if k not in pos]
    if missing:
        raise KeyError(f"{path}: bank is missing {len(missing)} requested keys, e.g. {missing[:5]}")
    return list(keys), Xi[[pos[k] for k in keys]]


def load_grad(path: str | Path) -> np.ndarray:
    """Load a ∇log p vector; scoring therefore uses a positive inner product.

    The files hold ∇log p, not the loss gradient (``"sign": "grad_log_p"`` in the sidecars), so a match with ξ_k
    gives a large positive ψ_k; a flipped sign would push the true key to the bottom of the ranking.
    """
    return np.load(str(path)).astype(np.float64)


def _base_label(path: str) -> str:
    """Group the temperature cells of one base model: ``clean_<model>_t<temp>_<tag>.npy`` -> ``<model>``.

    The empirical-FPR folds keep all cells with one label on the same side.
    """
    import re

    stem = Path(path).stem
    stem = stem[len("clean_") :] if stem.startswith("clean_") else stem
    stem = re.sub(r"_R\d+O\d+N\d+x\d+m\d+_d\d+s\d+(?:np)?$", "", stem)  # Experiment._grad_tag
    stem = re.sub(r"_N\d+x\d+m\d+$", "", stem)  # older window-only tag
    return re.sub(r"_t[\d_]+$", "", stem)


@lru_cache(maxsize=4)
def load_pool_labeled(pattern: str) -> tuple[np.ndarray, tuple[str, ...]]:
    """Load finite clean gradients and aligned base-model labels.

    Non-finite rows are dropped with a warning. The result is cached per pattern, so callers must not modify the
    returned array in place.
    """
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no clean-pool gradients matched {pattern!r}")
    H0 = np.stack([load_grad(f) for f in files])
    # Drop non-finite rows and their labels together.
    good = np.isfinite(H0).all(axis=1)
    if not good.all():
        import logging

        dropped = [Path(f).name for f, ok in zip(files, good, strict=True) if not ok]
        logging.getLogger(__name__).warning(
            "dropping %d of %d clean-pool gradients for NaN/Inf: %s", len(dropped), len(files), dropped
        )
        H0 = H0[good]
    if H0.shape[0] == 0:
        raise ValueError(f"every gradient matching {pattern!r} was non-finite")
    labels = tuple(_base_label(f) for f, ok in zip(files, good, strict=True) if ok)
    return H0, labels


def load_pool(pattern: str) -> np.ndarray:
    return load_pool_labeled(pattern)[0]


def rank_p_matrix(P: np.ndarray) -> np.ndarray:
    """Return ``out[m,k] = #{j: P[m,j] >= P[m,k]}/K`` for every key.

    The count includes key ``k``, so ``p`` lies in ``[1/K, 1]``, and keys tied with ``k`` count against it. The test
    relies on the true key's score being exchangeable with the decoys' when the suspect was not distilled under it;
    then ``P(p <= a) <= a``, and counting ties as losses keeps this bound when scores tie (equal scores give p = 1).
    """
    P = np.atleast_2d(np.asarray(P, dtype=np.float64))
    K = P.shape[1]
    out = np.empty_like(P)
    for m in range(P.shape[0]):
        row = P[m]
        # side="left" counts the scores strictly below row[k]; all the others, ties included, are >= it.
        out[m] = (K - np.searchsorted(np.sort(row), row, side="left")) / K
    return out


def rank_p_rows(P: np.ndarray, true_idx) -> np.ndarray:
    """Return each row's rank p at its true key: ``rank_p_matrix(P)[m, true_idx[m]]``."""
    ps = rank_p_matrix(P)
    return ps[np.arange(ps.shape[0]), np.asarray(true_idx)]


def score(
    g: np.ndarray,
    Xi: np.ndarray,
    keys: list[int],
    true_key: int,
    H0: np.ndarray | None = None,
    D: int = DEFAULT_D,
) -> dict:
    """Score one suspect; omitting ``H0`` or setting ``D=0`` disables de-hubbing.

    ``p`` is the true key's rank among the ``K`` bank keys divided by ``K``, with ties counted against it as in
    ``rank_p_matrix``. ``z`` compares ψ_true with the decoys' mean and spread; it is only reported, and TPRs use ``p``.
    """
    if true_key not in keys:
        raise KeyError(f"true key {true_key} is not in the bank ({len(keys)} keys)")
    if H0 is not None and D > 0:
        mu, Vr = fit_dehub(H0, D)
        # The same transform on both sides: ḡ and every ξ_k are centered on the clean mean, then lose their
        # components along the top-D clean directions.
        s = psi(apply_dehub(g, mu, Vr), apply_dehub(Xi, mu, Vr))[0]
        d_eff = int(Vr.shape[0])
    else:
        s = psi(g, Xi)[0]
        d_eff = 0
    # A NaN ψ compares False with every score, so the true key would rank first and get p = 0.
    if not np.isfinite(s).all():
        raise ValueError("ψ has non-finite values: check the suspect's ḡ and the bank")

    i = keys.index(true_key)
    K = len(keys)
    decoys = np.delete(s, i)
    sd = float(decoys.std(ddof=1))
    return {
        "key": int(true_key),
        "p": float((s >= s[i]).sum() / K),
        "rank": int((s >= s[i]).sum()),  # 1 = top of the bank
        "z": float((s[i] - decoys.mean()) / sd) if sd > 1e-30 else float("nan"),
        "n_keys": K,
        "D_eff": d_eff,
        "psi_true": float(s[i]),
        "psi_decoy_mean": float(decoys.mean()),
        "psi_decoy_std": sd,
    }


def tpr_at(pvals, alphas=ALPHAS, n_keys: int | None = None) -> dict:
    """Return model-level TPR (%); alphas below the ``1/K`` floor map to ``None``.

    TPR is the share of suspect models whose p is at or below ``alpha``. A rank p is never below ``1/K``, so ``None``
    marks an unreachable level instead of a 0. Analytic p-values (the baseline's) have no floor: omit ``n_keys``.
    """
    p = np.asarray(pvals)
    floor = 1.0 / n_keys if n_keys else 0.0
    return {a: (None if a < floor else round(100 * float((p <= a).mean()), 1)) for a in alphas}


def tpr_at_fpr_halfsplit(
    G: np.ndarray,
    true_idx,
    H0: np.ndarray,
    Xi: np.ndarray,
    D: int,
    fprs=FPRS,
    n_splits: int = 20,
    seed: int = 0,
    labels=None,
    n_folds: int = 0,
):
    """Estimate TPR (%) against held-out own-key nulls under identical transforms.

    ``labels`` prevents related cells from crossing folds; pooling all key columns
    would be uniform by construction. Returns the TPR dict and the ``D_eff`` of the last fit.
    """
    G = np.atleast_2d(np.asarray(G, dtype=np.float64))
    H0 = np.asarray(H0, dtype=np.float64)
    true_idx = np.asarray(true_idx)
    n = H0.shape[0]
    if n < 4:
        raise ValueError(f"need >= 4 clean cells for a half/half split, got {n}")
    own = np.unique(np.asarray(true_idx))
    rng = np.random.default_rng(seed)
    groups = _groups(labels, n)
    acc = {a: [] for a in fprs}
    d_eff = 0
    # Cross-fitting fits on all folds but one instead of half the groups, so less of D is lost to the rank cap.
    pairs = (
        list(_cross_fit_folds(groups, rng, n_folds))
        if n_folds
        else [_split_groups(groups, rng) for _ in range(n_splits)]
    )
    for fit, test in pairs:
        # Nulls must be held out: de-hub removes the fit models' own directions (all of them when D_eff is one less
        # than the number of fit rows), so their scores would not behave like an unseen model's. Suspects and nulls
        # share this split's transform.
        mu, Vr = fit_dehub(H0[fit], D)
        d_eff = int(Vr.shape[0])
        Xi_d = apply_dehub(Xi, mu, Vr)
        p_pos = rank_p_rows(psi(apply_dehub(G, mu, Vr), Xi_d), true_idx)
        # A held-out clean model's rank p at each suspect's true key is one false-positive draw. Over all K columns,
        # a row's p-values would be 1/K, ..., 1 (without ties), uniform whatever the data.
        p_null = rank_p_matrix(psi(apply_dehub(H0[test], mu, Vr), Xi_d))[:, own].ravel()
        for a in fprs:
            acc[a].append(_share_detected(p_pos, p_null, a))
    return {a: round(100 * float(np.mean(v)), 1) for a, v in acc.items()}, d_eff


def _share_detected(p_pos, p_null, fpr: float) -> float:
    """Share of ``p_pos`` at or below the largest cutoff that rejects at most a share ``fpr`` of ``p_null``.

    At most ``floor(fpr * n)`` of the ``n`` nulls may be rejected, so a suspect counts only if its p is below the next
    null: tied nulls are rejected together or not at all, and if even the smallest null value is over the budget, only
    suspects below every null count. Rank p-values tie often, so the ``fpr``-quantile of the nulls could reject more
    than that share.
    """
    nulls = np.sort(np.asarray(p_null, dtype=np.float64).ravel())
    allowed = int(np.floor(fpr * nulls.size + 1e-9))
    if allowed >= nulls.size:
        return 1.0
    return float((np.asarray(p_pos) < nulls[allowed]).mean())


def _groups(labels, n: int) -> list[np.ndarray]:
    """Return the row indices of each label (one base model's cells); without labels, each row is its own group.

    A model's cells differ only in sampling temperature, so splitting them would put that model's own directions in
    the fit while its other cells serve as nulls.
    """
    if labels is None:
        return [np.array([i]) for i in range(n)]
    if len(labels) != n:
        raise ValueError(f"labels has {len(labels)} entries for {n} rows")
    by: dict = {}
    for i, lab in enumerate(labels):
        by.setdefault(lab, []).append(i)
    return [np.array(v) for v in by.values()]


def _split_groups(groups: list[np.ndarray], rng) -> tuple[np.ndarray, np.ndarray]:
    """Half the GROUPS to fit, the rest to test. Groups never straddle the split."""
    order = rng.permutation(len(groups))
    half = len(groups) // 2
    fit = np.concatenate([groups[i] for i in order[:half]])
    test = np.concatenate([groups[i] for i in order[half:]])
    return fit, test


def _cross_fit_folds(groups: list[np.ndarray], rng, k: int = 4):
    """Yield ``(fit, held_out)`` row indices for ``k`` model-disjoint folds; each group is held out once.

    Empty folds (fewer groups than ``k``) are skipped.
    """
    order = rng.permutation(len(groups))
    folds = [order[i::k] for i in range(k)]
    for i in range(k):
        held = folds[i]
        rest = np.concatenate([folds[j] for j in range(k) if j != i])
        if len(held) == 0 or len(rest) == 0:
            continue
        yield (np.concatenate([groups[g] for g in rest]), np.concatenate([groups[g] for g in held]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score one suspect ḡ against a key bank.")
    ap.add_argument("--bank", required=True, help="bank .pt with {keys, xi|proj}")
    ap.add_argument("--grad", required=True, help="suspect ḡ .npy [d]")
    ap.add_argument("--key", type=int, required=True, help="the true key k*")
    ap.add_argument("--clean-pool", required=True, help="glob of clean-model ḡ .npy — the de-hub fit set")
    ap.add_argument("--D", type=int, default=DEFAULT_D, help="principal directions to remove")
    ap.add_argument("--out", default="", help="write metrics.json here")
    args = ap.parse_args(argv)

    import torch

    from .run import _bank_gradient_drift, _clean_pool_drift, _gradient_done

    # Equal dimensions do not prove equal coordinates: the bank, ḡ and every clean gradient must share their provenance.
    if not _gradient_done(Path(args.grad)):
        raise SystemExit(f"{args.grad}: no complete sidecar matching its gradient_sha256")
    qmeta = json.loads(Path(args.grad).with_suffix(".json").read_text())
    bank_meta = torch.load(str(args.bank), map_location="cpu", weights_only=True)
    drift = _bank_gradient_drift(bank_meta, qmeta, bank_meta.get("method"), bank_meta.get("ngram"))
    if drift:
        raise SystemExit(f"bank/gradient provenance mismatch: {drift}")
    pool_files = sorted(glob.glob(args.clean_pool))
    pool_drift = _clean_pool_drift(pool_files, qmeta)
    if pool_drift:
        raise SystemExit(
            f"clean-pool provenance mismatch in {len(pool_drift)}/{len(pool_files)} gradients: {pool_drift[:3]}"
        )

    keys, Xi = load_bank(args.bank)
    g = load_grad(args.grad)
    H0 = load_pool(args.clean_pool)
    if g.shape[0] != Xi.shape[1]:
        raise ValueError(
            f"ḡ is d={g.shape[0]} but the bank is d={Xi.shape[1]} — different projector or a different θ_ref space"
        )

    m = score(g, Xi, keys, args.key, H0, args.D)
    m["bank"], m["grad"] = str(args.bank), str(args.grad)
    m["n_clean_fit"] = int(H0.shape[0])
    print(json.dumps(m, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(m, indent=1))
        print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
