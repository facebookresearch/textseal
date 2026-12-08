# Copyright (c) Meta Platforms, Inc. and affiliates.

"""CPU tests for de-hubbing and rank-p statistics."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parents[1]
_PKG = _HERE.name
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

from detector import dehub, score  # noqa: E402
from detector.dehub import apply_dehub, fit_dehub, psi, toy_world  # noqa: E402


def test_d_clipped_to_rank():
    """A centered n-row pool spans at most n-1 directions."""
    H0 = np.random.default_rng(0).standard_normal((5, 32))
    mu, Vr = fit_dehub(H0, 100)
    assert Vr.shape == (4, 32), Vr.shape
    np.testing.assert_allclose(Vr @ Vr.T, np.eye(Vr.shape[0]), atol=1e-8)


def test_single_vector_matches_batch_row():
    """A suspect scored alone must equal its row when scored with the pool."""
    _, _, Xi, H0, _ = toy_world()
    mu, Vr = fit_dehub(H0, 4)
    batch = apply_dehub(Xi, mu, Vr)
    for i in (0, 17, 51):
        np.testing.assert_allclose(apply_dehub(Xi[i], mu, Vr), batch[i], atol=1e-10)


def test_psi_is_invariant_to_bank_scale():
    """psi normalizes by ||xi_k||, so rescaling a key must not change its rank."""
    _, _, Xi, _, _ = toy_world()
    g = Xi[3] + 0.1
    Xi2 = Xi.copy()
    Xi2[7] *= 100.0
    np.testing.assert_allclose(psi(g, Xi)[0], psi(g, Xi2)[0], atol=1e-8)


def test_rank_p_is_uniform_under_h0():
    """Rank-p of a random key on random scores is approximately uniform."""
    rng = np.random.default_rng(1)
    P = rng.standard_normal((4000, 50))
    p = score.rank_p_rows(P, rng.integers(0, 50, 4000))
    assert abs(p.mean() - 0.5) < 0.02, p.mean()
    for a in (0.1, 0.5):
        assert abs((p <= a).mean() - a) < 0.02, (a, (p <= a).mean())


def test_wrong_sign_is_not_silent_to_the_test_suite():
    """Negating the query flips a top-ranked key to the bottom."""
    h, W, Xi, H0, key_hub = toy_world(seed=1)
    keys = list(range(1001, 1001 + Xi.shape[0]))
    kstar = int(np.argmin(key_hub))
    g = 5.0 * h + W[kstar] + 0.3 * np.random.default_rng(2).standard_normal(Xi.shape[1])
    good = score.score(g, Xi, keys, keys[kstar], H0, D=1)
    flipped = score.score(-g, Xi, keys, keys[kstar], H0, D=1)
    assert good["p"] <= 0.01 and flipped["p"] >= 0.99, (good["p"], flipped["p"])


def test_score_refuses_a_non_finite_psi():
    """A NaN in ḡ or in one ξ_k fails instead of ranking the true key first with p = 0."""
    h, W, Xi, H0, _ = toy_world(seed=1)
    keys = list(range(1001, 1001 + Xi.shape[0]))
    g = 5.0 * h + W[0]
    bad_g, bad_xi = g.copy(), Xi.copy()
    bad_g[0], bad_xi[0, 0] = np.nan, np.nan
    for query, bank in ((bad_g, Xi), (g, bad_xi)):
        for pool in (None, H0):
            with pytest.raises(ValueError, match="non-finite"):
                score.score(query, bank, keys, keys[0], pool, D=1)


def test_D_is_clipped_to_the_centered_rank_not_the_svd_row_count():
    """`fit_dehub` keeps n-1 directions for an n-row centered pool."""
    rng = np.random.default_rng(0)
    for n, d in ((6, 40), (12, 64), (84, 200)):
        H0 = rng.normal(size=(n, d))
        mu, Vr = dehub.fit_dehub(H0, n + 5)
        assert Vr.shape[0] == n - 1, (
            f"n={n} pool gave D_eff={Vr.shape[0]}, expected {n - 1}. "
            f"min(D, Vt.shape[0]) would give {min(n + 5, min(n, d))}."
        )
        assert np.allclose(Vr @ Vr.T, np.eye(n - 1), atol=1e-8), "Vr rows not orthonormal"
        assert (
            np.abs(dehub.apply_dehub(H0, mu, Vr)).max() < 1e-8
        ), "removing n-1 directions did not annihilate the centered pool"


def test_the_extra_null_space_direction_is_numerically_arbitrary():
    """The n-th singular direction is unstable for an n-row centered pool."""
    rng = np.random.default_rng(1)
    n, d = 8, 50
    H0 = rng.normal(size=(n, d))
    H1 = H0 + rng.normal(size=(n, d)) * 1e-11

    _, V0 = dehub.fit_dehub(H0, n - 1)
    _, V1 = dehub.fit_dehub(H1, n - 1)
    assert (
        np.abs(V0.T @ V0 - V1.T @ V1).max() < 1e-6
    ), "the n-1 kept directions are not stable, which undermines the whole fit"

    def nth(H):
        Vt = np.linalg.svd(H - H.mean(axis=0), full_matrices=False)[2]
        return Vt[n - 1]

    a, b = nth(H0), nth(H1)
    assert (
        abs(abs(float(a @ b)) - 1.0) > 1e-3
    ), "the n-th singular vector was stable here, so this test no longer demonstrates that it is arbitrary"


def test_projection_scaling_is_mathematically_free():
    """Projection is linear: project(g / s) * s == project(g)."""
    import torch

    get_projector = importlib.import_module(f"{_PKG}._gradient").get_projector

    torch.manual_seed(0)
    for scale_in in (1.0, 3.7e6, 1e-4):
        g = torch.randn(4096, dtype=torch.float32) * scale_in
        P = get_projector(g.numel(), 256, 42, torch.device("cpu"))
        direct = P.project(g)
        s = float(g.abs().max())
        scaled = P.project(g / s) * s
        rel = float((direct - scaled).abs().max() / direct.abs().max())
        assert rel < 1e-5, f"scaling changed the projection by {rel:.2e} at scale {scale_in:g}"


def test_the_fp16_hazard_the_scaling_exists_for_is_real():
    """Large preconditioned values overflow an fp16 projection."""
    import torch

    assert torch.finfo(torch.float16).max == 65504.0
    assert not torch.isfinite(
        torch.tensor(1e5, dtype=torch.float16)
    ), "fp16 no longer overflows at 1e5; re-check whether the scaling is still needed"
    a = torch.tensor([1e7, 1e7], dtype=torch.float16)
    assert torch.isnan(a[0] - a[1]), "the inf-inf -> nan path this guards is gone"
