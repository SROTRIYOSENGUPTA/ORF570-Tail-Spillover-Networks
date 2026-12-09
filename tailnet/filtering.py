"""Pre-filtering: remove predictable volatility and the common market move.

A tail-spillover test on raw returns is confounded twice:

* **Volatility clustering.** Industries share volatility regimes. In a
  turbulent month every industry has worse tails, so "A crashed today"
  predicts "B has a bad tail tomorrow" even with no transmission at all.
  We divide each return by its EWMA volatility forecast made *before* the
  day (RiskMetrics, lambda = 0.94), so standardised returns ``z`` are
  approximately unit-variance given the past.
* **The market.** If A's crash is a market crash, every B is hit through
  the market. Events are therefore defined on A's *idiosyncratic*
  (market-residual) standardised return, and the spillover outcome is
  either B's total standardised return (the *total* network, which includes
  transmission through tomorrow's market move) or B's idiosyncratic
  standardised return (the *direct* network).
"""

from __future__ import annotations

import numpy as np

__all__ = ["ewma_standardise", "market_residuals", "remove_pc_factors", "common_vol_scale", "two_way_standardise", "tail_events"]


def ewma_standardise(R: np.ndarray, lam: float = 0.94, burn: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Return ``z_t = r_t / sigma_{t|t-1}`` and the forecasts ``sigma_{t|t-1}``.

    ``sigma^2_{t|t-1} = lam * sigma^2_{t-1|t-2} + (1 - lam) * r_{t-1}^2``,
    initialised by the variance of the first ``burn`` observations. Rows
    before ``burn`` are set to NaN so the start-up period is not used.
    """
    R = np.asarray(R, dtype=float)
    squeeze = R.ndim == 1
    if squeeze:
        R = R[:, None]
    T = R.shape[0]
    var = np.empty_like(R)
    v = R[:burn].var(0)
    for t in range(T):
        var[t] = v
        v = lam * v + (1 - lam) * R[t] ** 2
    sig = np.sqrt(var)
    # safeguard: a long run of identical (stale) prices drives the forecast to
    # ~0 and the next real move to an absurd z; floor each series' forecast at
    # 5% of its median forecast
    floor = 0.05 * np.nanmedian(sig[burn:], axis=0)
    sig = np.maximum(sig, floor)
    Z = R / sig
    Z[:burn] = np.nan
    sig[:burn] = np.nan
    if squeeze:
        return Z[:, 0], sig[:, 0]
    return Z, sig


def market_residuals(Z: np.ndarray, zm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS residuals of each standardised industry return on the standardised market."""
    Z = np.asarray(Z, dtype=float)
    zm = np.asarray(zm, dtype=float)
    X = np.column_stack([np.ones_like(zm), zm])
    coef = np.linalg.lstsq(X, Z, rcond=None)[0]
    return Z - X @ coef, coef[1]


def remove_pc_factors(E: np.ndarray, k: int, loadings: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Project out the first ``k`` principal components of the residual panel.

    A robustness step: shared sector factors beyond the market (e.g. a
    metals or a financials factor) move several industries on the *same*
    day. Removing them from both events and outcomes asks whether a
    spillover survives once contemporaneous latent co-movement is gone.
    Pass ``loadings`` from a training sample to apply them out of sample.
    """
    E = np.asarray(E, dtype=float)
    if k <= 0:
        return E, np.zeros((E.shape[1], 0))
    if loadings is None:
        Ec = E - E.mean(0)
        _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
        loadings = Vt[:k].T  # (N, k) orthonormal
    F = E @ loadings
    return E - F @ loadings.T, loadings


def common_vol_scale(E: np.ndarray) -> np.ndarray:
    """Robust cross-sectional scale of each day's residuals.

    ``s_t = sqrt(median_i(e_it^2) / 0.4549)`` (0.4549 is the median of a
    chi-square(1), so ``s_t = 1`` when residuals are unit normal). The median
    ignores the few industries hit by a crash or by a genuine spillover.
    """
    E = np.asarray(E, dtype=float)
    return np.sqrt(np.median(E**2, axis=1) / 0.4549)


def two_way_standardise(E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Divide each day's residuals by the common volatility surprise ``s_t``.

    EWMA standardisation removes each industry's *predictable* volatility,
    but when market-wide volatility jumps every forecast lags, and all
    industries' standardised residuals are too large together for several
    days. A crash in A then coincides with a bad next day in B with no
    transmission at all. In simulation this common-surprise confounder
    produces dozens of false edges; dividing by the cross-sectional scale
    removes it.
    """
    s = common_vol_scale(E)
    return E / s[:, None], s


def tail_events(E: np.ndarray, q: float = 0.05, thresholds: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Indicator of a left-tail event: ``E_t <= q``-quantile (column-wise).

    Pass ``thresholds`` estimated on a training sample to apply them out of sample.
    """
    E = np.asarray(E, dtype=float)
    if thresholds is None:
        thresholds = np.quantile(E, q, axis=0)
    return E <= thresholds, thresholds
