"""Tail-Wasserstein spillover statistics and circular-shift permutation inference.

The statistic
-------------
For a source A and a target B, compare the distribution of B's next-day
outcome ``Y_B,t+1`` on days after A suffered a tail event with its
unconditional distribution. Restricting the 1-Wasserstein distance to the
lower tail ``u in (0, u0]`` and keeping its sign gives

    S_{A->B} = (1/u0) * integral_0^{u0} [ Q_B(u) - Q_{B|A crash}(u) ] du,

the average amount (in standard deviations) by which B's worst outcomes get
worse after A crashes. ``S > 0`` means spillover; ``S`` is exactly computable
from empirical quantiles, needs no smoothing, and is insensitive to what
happens in the centre or the right tail of B's distribution, which is where
mean-based (linear Granger) tests look.

Inference
---------
Days after A's crashes are not exchangeable with other days: crashes cluster
in time and outcomes are serially dependent. A circular-shift permutation
moves the whole event series by a random lag (at least ``min_shift`` days),
which keeps the clustering of events and the dependence of the outcome
series intact while breaking only their alignment. The same lag is applied
to every source, so the cross-sectional structure of events is preserved
too.

Two p-values are returned. The raw permutation p-value
``(1 + #{S* >= S}) / (1 + P)`` cannot go below ``1 / (1 + P)``, but
Benjamini-Hochberg over ``N(N-1)`` edges needs p-values near ``alpha /
N(N-1)`` (0.0004 for 12 industries). The *permutation-calibrated z*
``z = (S - mean(S*)) / sd(S*)`` with a one-sided normal p-value is smooth
and resolves small p-values from a few hundred shifts; it is the default
for edge selection, and the simulation study checks that it controls the
FDR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = ["quantile_grid", "spillover_matrix", "permutation_test", "calibrate", "SpilloverResult", "STATISTICS"]


@dataclass
class SpilloverResult:
    S: np.ndarray       # observed statistic, sources x targets
    z: np.ndarray       # permutation-calibrated z-score
    p: np.ndarray       # pooled-null p-value of z (used for edge selection)
    p_perm: np.ndarray  # raw one-sided permutation p-value
    p_normal: np.ndarray  # one-sided normal p-value of z (anti-conservative with few events)

STATISTICS = ("tail_w1", "full_w1", "mean_shift")


def quantile_grid(u0: float = 0.2, m: int = 20, lo: float = 0.01) -> np.ndarray:
    return np.linspace(lo, u0, m)


def _stat_rows(E: np.ndarray, Y1: np.ndarray, ref: np.ndarray, grid: np.ndarray, kind: str) -> np.ndarray:
    """S[A, :] for every source A. ``E`` events at t (T-1 rows), ``Y1`` outcomes at t+1."""
    N = E.shape[1]
    S = np.full((N, Y1.shape[1]), np.nan)
    for a in range(N):
        sel = Y1[E[:, a]]
        if sel.shape[0] < 5:
            continue
        if kind == "mean_shift":
            S[a] = ref - sel.mean(0)
        else:
            S[a] = (ref - np.quantile(sel, grid, axis=0)).mean(0)
    return S


def _reference(Y1: np.ndarray, grid: np.ndarray, kind: str) -> np.ndarray:
    return Y1.mean(0) if kind == "mean_shift" else np.quantile(Y1, grid, axis=0)


def spillover_matrix(
    events: np.ndarray, outcomes: np.ndarray, kind: str = "tail_w1", u0: float = 0.2
) -> np.ndarray:
    """Directed spillover statistics S[A, B] from events at t to outcomes at t+1.

    ``events``: (T, N_src) bool; ``outcomes``: (T, N_tgt) float, same rows.
    ``kind``: ``tail_w1`` (lower-tail Wasserstein, default), ``full_w1``
    (signed area between the whole quantile functions) or ``mean_shift``.
    """
    E = np.asarray(events, dtype=bool)[:-1]
    Y1 = np.asarray(outcomes, dtype=float)[1:]
    ok = np.isfinite(Y1).all(1)
    E, Y1 = E[ok], Y1[ok]
    grid = quantile_grid(1.0 - 0.01, 99) if kind == "full_w1" else quantile_grid(u0)
    return _stat_rows(E, Y1, _reference(Y1, grid, kind), grid, kind)


def permutation_test(
    events: np.ndarray,
    outcomes: np.ndarray,
    kind: str = "tail_w1",
    n_perm: int = 999,
    min_shift: int = 250,
    scheme: str = "circular",
    u0: float = 0.2,
    rng: np.random.Generator | None = None,
) -> "SpilloverResult":
    """Observed statistics, permutation-calibrated z-scores and p-values.

    ``scheme="circular"`` (default) rolls the event series by a random lag;
    ``scheme="iid"`` permutes event days at random (destroys clustering and is
    included only to show why it is invalid).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    E_all = np.asarray(events, dtype=bool)
    Y_all = np.asarray(outcomes, dtype=float)
    ok = np.isfinite(Y_all).all(1)
    E_all, Y_all = E_all[ok], Y_all[ok]
    T = E_all.shape[0]
    E, Y1 = E_all[:-1], Y_all[1:]
    grid = quantile_grid(1.0 - 0.01, 99) if kind == "full_w1" else quantile_grid(u0)
    ref = _reference(Y1, grid, kind)
    S = _stat_rows(E, Y1, ref, grid, kind)
    draws = np.empty((n_perm,) + S.shape)
    for k in range(n_perm):
        if scheme == "circular":
            s = int(rng.integers(min_shift, T - 1 - min_shift))
            Ep = np.roll(E, s, axis=0)
        elif scheme == "iid":
            Ep = E[rng.permutation(E.shape[0])]
        else:
            raise ValueError(scheme)
        draws[k] = _stat_rows(Ep, Y1, ref, grid, kind)
    return calibrate(S, draws)


def calibrate(S: np.ndarray, draws: np.ndarray) -> "SpilloverResult":
    """Turn observed statistics and permutation draws into z-scores and p-values.

    ``p`` uses a *pooled* null: every edge's permutation draws are
    standardised by that edge's own null mean and SD, and the standardised
    draws of all edges are pooled into one empirical null for z. With
    N(N-1) edges and P shifts this gives N(N-1)*P null draws, enough to
    resolve the tiny p-values Benjamini-Hochberg needs, without assuming the
    null is normal. (The normal approximation is kept as ``p_normal``; in
    simulation its tails are too light when events are few.)
    """
    mu = np.nanmean(draws, axis=0)
    sd = np.nanstd(draws, axis=0)
    sd = np.where(sd > 0, sd, np.nan)
    z = (S - mu) / sd
    zs = ((draws - mu) / sd)
    pool = np.sort(zs[np.isfinite(zs)].ravel())
    p_pool = np.full(S.shape, np.nan)
    fin = np.isfinite(z)
    p_pool[fin] = (1.0 + pool.size - np.searchsorted(pool, z[fin], side="left")) / (1.0 + pool.size)
    p_perm = (1.0 + np.sum(draws >= S, axis=0)) / (1.0 + draws.shape[0])
    return SpilloverResult(S=S, z=z, p=p_pool, p_perm=p_perm, p_normal=stats.norm.sf(z))
