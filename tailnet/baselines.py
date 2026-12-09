"""Benchmark spillover measures.

* ``linear_granger`` -- pairwise mean Granger causality: regress
  ``Y_B,t+1`` on ``(1, Y_B,t, x_m,t, X_A,t)`` and t-test A's coefficient
  (heteroskedasticity-robust, HC1). Linear and mean-only.
* ``granger_in_risk`` -- Hong, Liu & Wang (2009) style: lag-1 cross
  correlation between A's and B's left-tail exceedance indicators,
  ``sqrt(T) * rho``, one-sided normal p-value. Tail-aware but binary: it
  sees *whether* B breaches its threshold, not *how far*.
* ``diebold_yilmaz`` -- generalised forecast-error variance decomposition
  (Pesaran & Shin, 1998) of a VAR(p) at horizon H; directional spillover
  ``theta[B, A]`` from A to B (Diebold & Yilmaz, 2012). Variance-based, no
  p-values; it is the most widely used connectedness network.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["linear_granger", "granger_in_risk", "diebold_yilmaz", "total_connectedness"]


def linear_granger(
    X_src: np.ndarray, Y: np.ndarray, x_m: np.ndarray, skip_diagonal: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """HC1 t-statistics of A's lagged value in B's equation, and two-sided p-values."""
    X_src, Y, x_m = (np.asarray(a, dtype=float) for a in (X_src, Y, x_m))
    ok = np.isfinite(X_src).all(1) & np.isfinite(Y).all(1) & np.isfinite(x_m)
    X_src, Y, x_m = X_src[ok], Y[ok], x_m[ok]
    N, M = X_src.shape[1], Y.shape[1]
    T = np.full((N, M), np.nan)
    for b in range(M):
        y = Y[1:, b]
        for a in range(N):
            if a == b and skip_diagonal:
                continue
            D = np.column_stack([np.ones(len(y)), Y[:-1, b], x_m[:-1], X_src[:-1, a]])
            beta, *_ = np.linalg.lstsq(D, y, rcond=None)
            e = y - D @ beta
            XtX_inv = np.linalg.inv(D.T @ D)
            meat = (D * e[:, None] ** 2).T @ D
            cov = XtX_inv @ meat @ XtX_inv * len(y) / (len(y) - D.shape[1])
            T[a, b] = beta[-1] / np.sqrt(cov[-1, -1])
    return T, 2 * stats.norm.sf(np.abs(T))


def granger_in_risk(events_src: np.ndarray, events_tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lag-1 correlation of exceedance indicators, sqrt(T)-scaled; one-sided p-values."""
    A = np.asarray(events_src, dtype=float)[:-1]
    B = np.asarray(events_tgt, dtype=float)[1:]
    A = (A - A.mean(0)) / A.std(0)
    B = (B - B.mean(0)) / B.std(0)
    rho = A.T @ B / A.shape[0]
    Q = np.sqrt(A.shape[0]) * rho
    return Q, stats.norm.sf(Q)


def _var_ols(Y: np.ndarray, p: int):
    T, N = Y.shape
    X = np.column_stack([np.ones(T - p)] + [Y[p - k - 1 : T - k - 1] for k in range(p)])
    B, *_ = np.linalg.lstsq(X, Y[p:], rcond=None)
    E = Y[p:] - X @ B
    Sigma = E.T @ E / (T - p - X.shape[1])
    A = [B[1 + k * N : 1 + (k + 1) * N].T for k in range(p)]
    return A, Sigma


def diebold_yilmaz(Y: np.ndarray, p: int = 1, H: int = 10) -> np.ndarray:
    """Row-normalised generalised FEVD; entry [i, j] = share of i's H-step error variance due to j."""
    Y = np.asarray(Y, dtype=float)
    Y = Y[np.isfinite(Y).all(1)]
    A, Sigma = _var_ols(Y, p)
    N = Y.shape[1]
    # MA coefficients
    Psi = [np.eye(N)]
    for h in range(1, H):
        Ph = np.zeros((N, N))
        for k in range(1, min(h, p) + 1):
            Ph += A[k - 1] @ Psi[h - k]
        Psi.append(Ph)
    num = np.zeros((N, N))
    den = np.zeros(N)
    sjj = np.diag(Sigma)
    for Ph in Psi:
        PS = Ph @ Sigma
        num += PS**2 / sjj[None, :]
        den += np.diag(PS @ Ph.T)
    theta = num / den[:, None]
    return theta / theta.sum(1, keepdims=True)


def total_connectedness(theta: np.ndarray) -> float:
    """Diebold-Yilmaz total connectedness index (%): off-diagonal share."""
    N = theta.shape[0]
    return 100.0 * (theta.sum() - np.trace(theta)) / N
