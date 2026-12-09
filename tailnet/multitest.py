"""Edge selection across all directed pairs with Benjamini-Hochberg."""

from __future__ import annotations

import numpy as np

__all__ = ["bh_edges", "edge_metrics"]


def bh_edges(P: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Boolean adjacency from a p-value matrix; the diagonal is never an edge."""
    P = np.array(P, dtype=float)
    np.fill_diagonal(P, np.nan)
    mask = np.isfinite(P)
    p = P[mask]
    m = p.size
    order = np.argsort(p)
    passed = p[order] <= alpha * np.arange(1, m + 1) / m
    rej = np.zeros(m, dtype=bool)
    if passed.any():
        rej[order[: np.max(np.nonzero(passed)[0]) + 1]] = True
    out = np.zeros_like(P, dtype=bool)
    out[mask] = rej
    return out


def edge_metrics(est: np.ndarray, truth: np.ndarray) -> dict:
    est = np.asarray(est, dtype=bool).copy()
    truth = np.asarray(truth, dtype=bool).copy()
    np.fill_diagonal(est, False)
    np.fill_diagonal(truth, False)
    R = est.sum()
    V = (est & ~truth).sum()
    n_true = truth.sum()
    return dict(
        n_edges=int(R),
        fdp=float(V / max(R, 1)),
        power=float((est & truth).sum() / n_true) if n_true else np.nan,
    )
