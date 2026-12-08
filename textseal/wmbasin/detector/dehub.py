# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Remove clean principal directions from both sides before one-sided key scoring.

A key whose ξ_k points further along directions that clean models' gradients share (a "hub") would rank high for any
suspect that shares them, watermarked or not. ``fit_dehub`` estimates the mean and the top-``D`` directions from clean
models alone, which were never trained on the teacher's watermarked text, and never from the bank or the suspect.
``score.py`` removes them from the suspect's ḡ and from every ξ_k, so all keys pass through the same fixed transform.
"""

from __future__ import annotations

import logging

import numpy as np


def fit_dehub(H0: np.ndarray, D: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit top principal axes in float64, capped by the centered-pool rank.

    Returns the clean mean ``mu`` and up to ``D`` orthonormal directions ``Vr`` (one per row). A centered ``n``-row
    pool spans at most ``n - 1`` directions, so ``D`` is capped at its numerical rank; the warning reports ``D_eff``.
    """
    if D < 0:
        raise ValueError(f"D must be >= 0, got {D}")
    H0 = np.asarray(H0, dtype=np.float64)
    if H0.ndim != 2:
        raise ValueError(f"H0 must be [n_clean, d], got shape {H0.shape}")
    # One non-finite row would poison the mean and the SVD, and with them every score.
    bad = ~np.isfinite(H0).all(axis=1)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} of {H0.shape[0]} clean-pool gradients contain NaN/Inf "
            f"(rows {np.flatnonzero(bad).tolist()[:10]}). A projector overflow is the "
            "usual cause — drop those ḡ files and re-dump them."
        )
    mu = H0.mean(axis=0)
    # With no directions, ``apply_dehub`` returns its input unchanged, without centering: D=0 means no de-hub at all.
    if D == 0:
        return mu, np.zeros((0, H0.shape[1]))
    S, Vt = np.linalg.svd(H0 - mu, full_matrices=False)[1:]
    # Do not project arbitrary zero-singular directions beyond the centered rank.
    rank = int((S > S[0] * 1e-10).sum()) if S.size and S[0] > 0 else 0
    eff = min(D, rank)
    if eff < D:
        logging.getLogger(__name__).warning(
            "fit_dehub: D=%d requested but the centered pool spans only %d directions "
            "(%d cells) -- running at D_eff=%d. Report D_eff, not D.",
            D,
            rank,
            H0.shape[0],
            eff,
        )
    return mu, Vt[:eff]


def apply_dehub(X: np.ndarray, mu: np.ndarray, Vr: np.ndarray) -> np.ndarray:
    """Center ``X`` on the clean mean and remove its components along the rows of ``Vr``.

    ``X`` is one vector or a matrix of row vectors. With no directions, ``X`` is returned unchanged, without centering.
    """
    if Vr.shape[0] == 0:
        return X
    single = X.ndim == 1
    Xc = np.asarray(X, dtype=np.float64)
    Xc = (Xc[None, :] if single else Xc) - mu
    Q = Vr.T
    # The rows of Vr are orthonormal, so this projects onto their orthogonal complement.
    out = Xc - (Xc @ Q) @ Q.T
    return out[0] if single else out


def psi(G: np.ndarray, Xi: np.ndarray) -> np.ndarray:
    """Return ``<g_i, xi_k>/||xi_k||``; ``||g_i||`` cannot change within-row rank.

    Dividing by ``||xi_k||`` stops a key from winning on the length of its bank vector alone. Both sides hold
    ∇log p, so a suspect aligned with key ``k`` gets a large positive score. The ``1e-12`` guards a zero ``xi_k``.
    """
    G = np.asarray(G, dtype=np.float64)
    Xi = np.asarray(Xi, dtype=np.float64)
    G = G[None, :] if G.ndim == 1 else G
    sigma = np.linalg.norm(Xi, axis=1) + 1e-12
    return (G @ Xi.T) / sigma[None, :]


def toy_world(seed: int = 0, d: int = 64, n_clean: int = 200, K: int = 100, hub_scale: float = 8.0):
    """Build a synthetic bank and clean pool that share one hub direction ``h``, for the tests.

    Each ``Xi[k]`` is ``key_hub[k] * h`` plus a unit direction ``W[k]`` orthogonal to ``h``; clean rows are random
    multiples of ``h`` plus noise. A suspect with a large ``h`` component favors high-``key_hub`` keys unless de-hub
    removes ``h``. Returns ``(h, W, Xi, H0, key_hub)``.
    """
    rng = np.random.default_rng(seed)
    h = rng.standard_normal(d)
    h /= np.linalg.norm(h)
    W = rng.standard_normal((K, d))
    W -= (W @ h)[:, None] * h[None, :]
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    key_hub = rng.uniform(1.0, hub_scale, size=K)
    Xi = key_hub[:, None] * h[None, :] + W
    H0 = rng.uniform(1.0, hub_scale, size=n_clean)[:, None] * h[None, :] + 0.3 * rng.standard_normal((n_clean, d))
    return h, W, Xi, H0, key_hub
