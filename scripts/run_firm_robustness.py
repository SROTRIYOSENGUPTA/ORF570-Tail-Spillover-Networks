"""Robustness of the firm-level supply-chain contrasts, with many permutations.

The grouped contrasts need only a few numbers per circular shift, so this
script evaluates them on the fly (no N x N x P draw array) and can afford
1,999 shifts (999 for the sensitivity variants) -- enough to resolve p-values well below the 1/200 floor of the
main run. For every variant it recomputes the spillover matrix and reports
the upstream, downstream and common-ownership contrasts, plus the upstream
contrast with each of the 10 most-connected customers dropped in turn.

Variants: crash cutoff q in {2.5%, 5%, 10%}, Expected Shortfall level u0 in
{10%, 20%, 30%}, and 0 or 5 latent (principal-component) factors removed.

Usage: ``uv run python scripts/run_firm_robustness.py --perms 1999``
(needs the Bloomberg workbook, like ``run_firm_level.py``)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tailnet.data import market_returns  # noqa: E402
from tailnet.filtering import ewma_standardise, remove_pc_factors, tail_events  # noqa: E402
from tailnet.firms import daily_returns, holder_sets, load_link_table, load_prices, supply_chain_edges  # noqa: E402
from tailnet.spillover import _reference, _stat_rows  # noqa: E402

OUT = ROOT / "results" / "firm_level"
VARIANTS = [
    dict(variant="baseline (q=5%, ES 20%)", pca=0, q=0.05, u0=0.2, perms=1999),
    dict(variant="5 latent factors removed", pca=5, q=0.05, u0=0.2, perms=1999),
    dict(variant="crash cutoff q=2.5%", pca=0, q=0.025, u0=0.2, perms=999),
    dict(variant="crash cutoff q=10%", pca=0, q=0.10, u0=0.2, perms=999),
    dict(variant="ES level 10%", pca=0, q=0.05, u0=0.1, perms=999),
    dict(variant="ES level 30%", pca=0, q=0.05, u0=0.3, perms=999),
]
N_DROP = 10

_G: dict = {}


def prepare(pca_k: int, q: float):
    px = load_prices()
    mkt = market_returns()
    R = daily_returns(px, mkt.index)
    m = mkt.reindex(R.index)
    Z, _ = ewma_standardise(R.to_numpy())
    zm, _ = ewma_standardise(m.to_numpy())
    ok = np.isfinite(zm) & np.isfinite(Z).all(1)
    Z, zm = Z[ok], zm[ok]
    X = np.column_stack([np.ones_like(zm), zm])
    E1 = Z - X @ np.linalg.lstsq(X, Z, rcond=None)[0]
    E1, _ = remove_pc_factors(E1, pca_k)
    s = np.sqrt(np.median(E1**2, axis=1) / 0.4549)
    E = E1 / s[:, None]
    events, _ = tail_events(E, q)
    return list(R.columns), E, events


def contrast_specs(names, E):
    """Flat-index specs: (name, linked_idx, [(control_idx_in_decile, weight), ...])."""
    N = len(names)
    pos = {t: i for i, t in enumerate(names)}
    L = load_link_table()
    down = np.zeros((N, N), bool)
    for s_, c_ in supply_chain_edges(L, names):
        down[pos[s_], pos[c_]] = True
    up = down.T.copy()
    off = ~np.eye(N, dtype=bool)
    unlinked = off & ~down & ~up
    C = np.corrcoef(E, rowvar=False)
    cuts = np.quantile(C[off], np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(cuts, C, side="right") - 1, 0, 9)
    H = holder_sets(L, names)
    J = np.zeros((N, N))
    for i, a_ in enumerate(names):
        for j, b_ in enumerate(names):
            if i != j and H[a_] and H[b_]:
                J[i, j] = len(H[a_] & H[b_]) / len(H[a_] | H[b_])
    jq = np.quantile(J[unlinked], [0.2, 0.8])
    hi_own, lo_own = unlinked & (J >= jq[1]), unlinked & (J <= jq[0])

    def spec(name, linked, pool):
        d = dec[linked]
        parts = []
        for k in range(10):
            w = float(np.mean(d == k))
            if w > 0:
                parts.append((np.flatnonzero(pool & (dec == k)), w))
        return (name, np.flatnonzero(linked), parts)

    specs = [spec("upstream (customer->supplier)", up, unlinked),
             spec("downstream (supplier->customer)", down, unlinked),
             spec("common ownership (top vs bottom quintile)", hi_own, lo_own)]
    # drop-one: the customers with the most upstream pairs (source = customer)
    out_deg = up.sum(1)
    top = np.argsort(out_deg)[::-1][:N_DROP]
    for c in top:
        m = up.copy()
        m[c, :] = False
        specs.append(spec(f"upstream without {names[c]} ({int(out_deg[c])} pairs)", m, unlinked))
    return specs, int(up.sum())


def _init(E1, Y1, ref, u0, specs):
    _G.update(E1=E1, Y1=Y1, ref=ref, u0=u0, specs=specs)


def _evaluate(S):
    flat = S.ravel()
    out = []
    for _, linked, parts in _G["specs"]:
        ctrl = sum(w * np.nanmean(flat[idx]) for idx, w in parts)
        out.append(np.nanmean(flat[linked]) - ctrl)
    return out


def _batch(shifts):
    res = []
    for s in shifts:
        Ep = np.roll(_G["E1"], s, axis=0) if s else _G["E1"]
        res.append(_evaluate(_stat_rows(Ep, _G["Y1"], _G["ref"], "delta_es", _G["u0"])))
    return res


def run_variant(v, perms, workers, seed):
    perms = v.get("perms", perms) if perms is None else perms
    names, E, events = prepare(v["pca"], v["q"])
    specs, n_up = contrast_specs(names, E)
    E1, Y1 = events[:-1], E[1:]
    ref = _reference(Y1, "delta_es", v["u0"])
    T = E1.shape[0]
    rng = np.random.default_rng(seed)
    shifts = [0] + [int(rng.integers(250, T - 250)) for _ in range(perms)]
    batches = [shifts[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(E1, Y1, ref, v["u0"], specs)) as ex:
        chunks = list(ex.map(_batch, batches))
    vals = np.full((len(shifts), len(specs)), np.nan)
    for i, chunk in enumerate(chunks):
        for j, row in enumerate(chunk):
            vals[i + j * workers] = row
    obs, null = vals[0], vals[1:]
    rows = []
    for k, (name, linked, _) in enumerate(specs):
        nv = null[:, k]
        rows.append(dict(variant=v["variant"], contrast=name, pairs=int(linked.size), estimate=float(obs[k]),
                         null_mean=float(nv.mean()), null_sd=float(nv.std()),
                         z=float((obs[k] - nv.mean()) / nv.std()),
                         p_one_sided=float((1 + np.sum(nv >= obs[k])) / (1 + perms)),
                         p_floor=1.0 / (1 + perms), firms=len(names), events_per_firm=float(events.sum(0).mean())))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perms", type=int, default=None, help="override every variant's permutation count")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--only", type=int, help="run only variant number k (0-based)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    variants = VARIANTS if a.only is None else [VARIANTS[a.only]]
    rows = []
    for k, v in enumerate(variants):
        rows += run_variant(v, a.perms, a.workers, seed=570 + k)
        print(f"[{time.time() - t0:.0f}s] {v['variant']} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "robustness.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(df[["variant", "contrast", "pairs", "estimate", "null_sd", "z", "p_one_sided"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
