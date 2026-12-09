"""Synthetic industry panels with a known directed spillover network.

Each of N industries has returns ``r_it = beta_i m_t + e_it``. The market
``m_t`` and every idiosyncratic ``e_it`` follow GARCH(1,1) with Student-t(5)
innovations, and all idiosyncratic variances share a common volatility
factor, so calm and turbulent periods are synchronised across industries --
the confounder that makes naive tests find spurious spillovers.

Three kinds of directed edge A -> B can be planted; each is triggered when A
has an idiosyncratic left-tail day (below its 5% quantile):

* ``tail``  -- B's next-day idiosyncratic innovation is scaled up by
  ``kappa`` (a symmetric variance shock: the *mean* is unchanged, so linear
  Granger tests are blind to it, but B's left tail gets worse);
* ``mean``  -- B's next-day idiosyncratic return shifts down by ``delta``
  standard deviations (a classical linear spillover);
* ``market`` -- tomorrow's *market* return shifts down. B is hit only
  through the market, so the edge belongs to the total network but not the
  direct one.

Optionally, ``n_sectors`` latent sector factors (GARCH, with their own
volatility clustering) load on disjoint groups of industries. They create
only *same-day* co-movement, but because a sector's volatility persists, a
crash in one member predicts bigger moves in the others tomorrow, which
looks like spillover unless the sector factor is removed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimPanel:
    R: np.ndarray          # (T, N) industry returns
    m: np.ndarray          # (T,) market return
    tail_edges: np.ndarray  # (N, N) bool, planted tail (variance) spillovers
    mean_edges: np.ndarray  # (N, N) bool, planted mean spillovers
    market_sources: np.ndarray  # (N,) bool, sources whose crashes move tomorrow's market


def _garch_path(rng, T, omega=0.05, alpha=0.08, beta=0.90, nu=5.0, common=None):
    z = rng.standard_t(nu, T) / np.sqrt(nu / (nu - 2))
    h = np.empty(T)
    x = np.empty(T)
    hv = omega / (1 - alpha - beta)
    for t in range(T):
        h[t] = hv
        scale = np.sqrt(hv) * (1.0 if common is None else np.sqrt(common[t]))
        x[t] = scale * z[t]
        hv = omega + alpha * (x[t] / (1.0 if common is None else np.sqrt(common[t]))) ** 2 + beta * hv
    return x


def simulate_panel(
    T: int = 6000,
    N: int = 12,
    n_tail: int = 8,
    n_mean: int = 8,
    n_market: int = 2,
    kappa: float = 2.5,
    delta: float = 0.6,
    market_shift: float = 1.0,
    common_vol: bool = True,
    n_sectors: int = 0,
    sector_size: int = 4,
    sector_load: float = 0.8,
    rng: np.random.Generator | None = None,
) -> SimPanel:
    rng = np.random.default_rng() if rng is None else rng
    # common volatility factor (persistent, mean one)
    if common_vol:
        lc = np.empty(T)
        v = 0.0
        for t in range(T):
            v = 0.995 * v + 0.07 * rng.standard_normal()
            lc[t] = v
        common = np.exp(lc - lc.var() / 2)
    else:
        common = None
    m = _garch_path(rng, T)
    E = np.column_stack([_garch_path(rng, T, common=common) for _ in range(N)])
    # latent sector factors with their own volatility clustering (same-day co-movement only)
    perm = rng.permutation(N)
    for k in range(n_sectors):
        members = perm[k * sector_size:(k + 1) * sector_size]
        f = _garch_path(rng, T, omega=0.02, alpha=0.10, beta=0.89)
        E[:, members] += sector_load * f[:, None]
    beta = rng.uniform(0.6, 1.4, N)

    pairs = [(a, b) for a in range(N) for b in range(N) if a != b]
    chosen = rng.choice(len(pairs), n_tail + n_mean, replace=False)
    tail_edges = np.zeros((N, N), bool)
    mean_edges = np.zeros((N, N), bool)
    for k, idx in enumerate(chosen):
        a, b = pairs[idx]
        (tail_edges if k < n_tail else mean_edges)[a, b] = True
    market_sources = np.zeros(N, bool)
    market_sources[rng.choice(N, n_market, replace=False)] = True

    # sequentially apply triggered spillovers (thresholds from the clean draw)
    sd_e = E.std(0)
    thr = np.quantile(E / sd_e, 0.05, axis=0)
    sd_m = m.std()
    for t in range(T - 1):
        crashed = (E[t] / sd_e) <= thr
        if not crashed.any():
            continue
        tgt_tail = tail_edges[crashed].any(0)
        E[t + 1, tgt_tail] *= kappa
        tgt_mean = mean_edges[crashed].any(0)
        E[t + 1, tgt_mean] -= delta * sd_e[tgt_mean]
        if (crashed & market_sources).any():
            m[t + 1] -= market_shift * sd_m
    R = m[:, None] * beta + E
    return SimPanel(R=R, m=m, tail_edges=tail_edges, mean_edges=mean_edges, market_sources=market_sources)
