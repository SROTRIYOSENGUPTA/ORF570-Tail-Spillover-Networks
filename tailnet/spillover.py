"""Event-conditional tail-spillover statistics and permutation inference.

The statistic
-------------
For a source A and a target B, compare B's next-day outcome ``Y_B,t+1`` on
days after A suffered an idiosyncratic tail event with its distribution on
all days. The default statistic is the change in B's Expected Shortfall at
level ``u0`` (the mean of B's worst ``u0`` share of outcomes):

    dES_{A->B} = ES_u0(Y_B) - ES_u0(Y_B | A crashed yesterday),

with ``ES_u0(Y) = E[Y | Y <= Q_Y(u0)]`` (signed, so ``dES > 0`` means B's
bad days get worse). Equivalently it is the average gap between the two
quantile functions over ``(0, u0]``, so it is the event-conditional analogue
of CoES (Adrian & Brunnermeier, 2016). It sees variance-type spillovers that
move both tails outward, which mean-based tests average away.

Two alternatives use exactly the same inference, so comparisons isolate the
statistic:

* ``exceed`` -- the increase in the probability that B breaches its own 5%
  quantile the day after A's event; this is the statistic behind Hong, Liu &
  Wang's (2009) Granger causality in risk.
* ``mean_shift`` -- the drop in B's mean next-day outcome.

Inference
---------
Days after A's crashes are not exchangeable with other days: crashes cluster
in time and outcomes are serially dependent. A circular-shift permutation
rolls the whole event panel by a random lag (at least ``min_shift`` days),
keeping the clustering of events, the dependence of outcomes and the
cross-sectional pattern of events, and breaking only their alignment.

Benjamini-Hochberg over ``N(N-1)`` edges needs p-values near
``alpha / N(N-1)``, far below what a few hundred permutations resolve. Each
edge's draws are therefore standardised by its own null mean and SD and the
standardised draws of all edges are pooled into one empirical null for the
z-scores -- the pooled permutation null of Tusher, Tibshirani & Chu (2001),
in the spirit of Efron's (2004) empirical null. The per-edge normal
approximation is kept as ``p_normal`` for comparison; its tails are too light.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = ["spillover_matrix", "permutation_test", "calibrate", "SpilloverResult", "STATISTICS", "expected_shortfall"]

STATISTICS = ("delta_es", "exceed", "mean_shift")
EXCEED_Q = 0.05


@dataclass
class SpilloverResult:
    S: np.ndarray         # observed statistic, sources x targets
    z: np.ndarray         # permutation-calibrated z-score
    p: np.ndarray         # pooled-null p-value of z (used for edge selection)
    p_perm: np.ndarray    # raw one-sided permutation p-value
    p_normal: np.ndarray  # one-sided normal p-value of z (anti-conservative)


def expected_shortfall(Y: np.ndarray, u0: float = 0.2) -> np.ndarray:
    """Column-wise lower-tail Expected Shortfall: mean of values <= the u0-quantile."""
    Y = np.asarray(Y, dtype=float)
    q = np.quantile(Y, u0, axis=0)
    mask = Y <= q
    return (Y * mask).sum(0) / np.maximum(mask.sum(0), 1)


def _reference(Y1: np.ndarray, kind: str, u0: float = 0.2):
    if kind == "delta_es":
        return expected_shortfall(Y1, u0)
    if kind == "mean_shift":
        return Y1.mean(0)
    if kind == "exceed":
        thr = np.quantile(Y1, EXCEED_Q, axis=0)
        hits = Y1 <= thr
        return hits, hits.mean(0)
    raise ValueError(f"unknown statistic {kind!r}")


def _stat_rows(E: np.ndarray, Y1: np.ndarray, ref, kind: str, u0: float = 0.2) -> np.ndarray:
    """S[A, :] for every source A. ``E`` events at t (T-1 rows), ``Y1`` outcomes at t+1."""
    N = E.shape[1]
    S = np.full((N, Y1.shape[1]), np.nan)
    for a in range(N):
        rows = E[:, a]
        if rows.sum() < 5:
            continue
        if kind == "delta_es":
            S[a] = ref - expected_shortfall(Y1[rows], u0)
        elif kind == "mean_shift":
            S[a] = ref - Y1[rows].mean(0)
        else:  # exceed
            hits, base = ref
            S[a] = hits[rows].mean(0) - base
    return S


def _clean(events, outcomes):
    E_all = np.asarray(events, dtype=bool)
    Y_all = np.asarray(outcomes, dtype=float)
    ok = np.isfinite(Y_all).all(1)
    E_all, Y_all = E_all[ok], Y_all[ok]
    return E_all[:-1], Y_all[1:]


def spillover_matrix(events: np.ndarray, outcomes: np.ndarray, kind: str = "delta_es", u0: float = 0.2) -> np.ndarray:
    """Directed statistics S[A, B] from events at t to outcomes at t+1."""
    E, Y1 = _clean(events, outcomes)
    return _stat_rows(E, Y1, _reference(Y1, kind, u0), kind, u0)


def permutation_test(
    events: np.ndarray,
    outcomes: np.ndarray,
    kind: str = "delta_es",
    n_perm: int = 999,
    min_shift: int = 250,
    scheme: str = "circular",
    u0: float = 0.2,
    rng: np.random.Generator | None = None,
) -> "SpilloverResult":
    """Observed statistics, permutation-calibrated z-scores and p-values.

    ``scheme="circular"`` (default) rolls the event series by a random lag;
    ``scheme="iid"`` permutes event days at random (ignores clustering).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    E, Y1 = _clean(events, outcomes)
    T = E.shape[0] + 1
    ref = _reference(Y1, kind, u0)
    S = _stat_rows(E, Y1, ref, kind, u0)
    draws = np.empty((n_perm,) + S.shape)
    for k in range(n_perm):
        if scheme == "circular":
            Ep = np.roll(E, int(rng.integers(min_shift, T - 1 - min_shift)), axis=0)
        elif scheme == "iid":
            Ep = E[rng.permutation(E.shape[0])]
        else:
            raise ValueError(scheme)
        draws[k] = _stat_rows(Ep, Y1, ref, kind, u0)
    return calibrate(S, draws)


def calibrate(S: np.ndarray, draws: np.ndarray) -> "SpilloverResult":
    """z-scores and p-values from observed statistics and permutation draws.

    ``p`` uses the pooled null: each edge's draws are standardised by that
    edge's own null mean and SD, and all standardised draws form one
    empirical null for z (``N(N-1) * P`` draws).
    """
    n = draws.shape[0]
    mu = np.nanmean(draws, axis=0)
    sd = np.nanstd(draws, axis=0)
    sd = np.where(sd > 0, sd, np.nan)
    z = (S - mu) / sd
    # Leave-one-out standardisation of the null draws: draw k is standardised
    # by the mean and SD of the *other* draws, exactly as the observed S is
    # standardised by draws that exclude it. Standardising a draw by moments
    # that include itself shrinks the pooled tails (|z*| <= sqrt(n - 1)) and,
    # at network scale (hundreds of thousands of edges), lets false edges
    # through. Computed from running sums, so it costs no extra passes.
    s1 = np.nansum(draws, axis=0, dtype=np.float64)
    s2 = np.nansum(np.square(draws, dtype=np.float64), axis=0)
    mu_loo = (s1 - draws) / (n - 1)
    var_loo = (s2 - np.square(draws, dtype=np.float64)) / (n - 1) - mu_loo**2
    zs = (draws - mu_loo) / np.sqrt(np.where(var_loo > 0, var_loo, np.nan))
    del mu_loo, var_loo
    pool = np.sort(zs[np.isfinite(zs)].ravel())
    p_pool = np.full(S.shape, np.nan)
    fin = np.isfinite(z)
    p_pool[fin] = (1.0 + pool.size - np.searchsorted(pool, z[fin], side="left")) / (1.0 + pool.size)
    p_perm = (1.0 + np.sum(draws >= S, axis=0)) / (1.0 + draws.shape[0])
    return SpilloverResult(S=S, z=z, p=p_pool, p_perm=p_perm, p_normal=stats.norm.sf(z))
