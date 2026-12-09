"""Do tail shocks travel along supply chains? Firm-level S&P 500 test, 2015-2024.

For every ordered pair of firms (A, B) compute the tail-Wasserstein
spillover statistic S[A, B] on two-way standardised idiosyncratic returns
(direct) and on two-way standardised total returns (total). Then compare:

* downstream pairs (A supplies B) and upstream pairs (A is B's customer)
  with *unlinked* pairs in the same same-day co-movement decile, and
* pairs with high vs low overlap of top-20 institutional holders,
  again within co-movement deciles.

Inference: circular-shift permutations of the event panel (same shift for
every firm), giving null distributions for every contrast at once. Also:
BH edge discovery over all ~190k pairs and the enrichment of supply-chain
links among discovered edges.

Usage: ``uv run python scripts/run_firm_level.py --perms 199``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tailnet.data import market_returns  # noqa: E402
from tailnet.filtering import ewma_standardise, remove_pc_factors, tail_events  # noqa: E402
from tailnet.firms import daily_returns, holder_sets, load_link_table, load_prices, supply_chain_edges  # noqa: E402
from tailnet.multitest import bh_edges  # noqa: E402
from tailnet.spillover import _reference, _stat_rows, calibrate  # noqa: E402

OUT = ROOT / "results" / "firm_level"
KIND = "delta_es"

_G = {}


def _init(E, Y_direct, Y_total):
    _G["E"], _G["Yd"], _G["Yt"] = E, Y_direct, Y_total
    _G["refd"] = _reference(Y_direct, KIND)
    _G["reft"] = _reference(Y_total, KIND)


def _perm_batch(shifts):
    out = []
    for s in shifts:
        Ep = np.roll(_G["E"], s, axis=0) if s else _G["E"]
        out.append((_stat_rows(Ep, _G["Yd"], _G["refd"], KIND),
                    _stat_rows(Ep, _G["Yt"], _G["reft"], KIND)))
    return out


def prepare(pca_k: int = 0):
    px = load_prices()
    mkt = market_returns()
    R = daily_returns(px, mkt.index)
    m = mkt.reindex(R.index)
    Z, sig = ewma_standardise(R.to_numpy())
    zm, _ = ewma_standardise(m.to_numpy())
    ok = np.isfinite(zm) & np.isfinite(Z).all(1)
    Z, zm = Z[ok], zm[ok]
    X = np.column_stack([np.ones_like(zm), zm])
    E1 = Z - X @ np.linalg.lstsq(X, Z, rcond=None)[0]
    E1, _ = remove_pc_factors(E1, pca_k)
    s = np.sqrt(np.median(E1**2, axis=1) / 0.4549)
    E = E1 / s[:, None]
    Zt = Z / s[:, None]
    events, _ = tail_events(E, 0.05)
    return list(R.columns), R.index[ok], E, Zt, events


def contrasts(S, groups, ctrl_dec, link_dec_w):
    """Linked-minus-matched-control mean S for each linked group."""
    out = {}
    for name, (mask, weights) in groups.items():
        ctrl = sum(w * np.nanmean(S[ctrl_dec == d]) for d, w in weights.items())
        out[name] = float(np.nanmean(S[mask]) - ctrl)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perms", type=int, default=199)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--pca", type=int, default=0, help="remove this many principal-component factors first")
    a = ap.parse_args()
    global OUT
    if a.pca:
        OUT = OUT.parent / f"firm_level_pca{a.pca}"
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    names, idx, E, Zt, events = prepare(a.pca)
    N = len(names)
    pos = {t: i for i, t in enumerate(names)}
    L = load_link_table()
    down_pairs = supply_chain_edges(L, names)
    down = np.zeros((N, N), bool)
    for s_, c_ in down_pairs:
        down[pos[s_], pos[c_]] = True
    up = down.T.copy()
    off = ~np.eye(N, dtype=bool)
    unlinked = off & ~down & ~up

    # same-day co-movement deciles of idiosyncratic returns (symmetric)
    C = np.corrcoef(E, rowvar=False)
    cuts = np.quantile(C[off], np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(cuts, C, side="right") - 1, 0, 9)

    # holder overlap (Jaccard) among unlinked pairs
    H = holder_sets(L, names)
    J = np.zeros((N, N))
    for i, a_ in enumerate(names):
        for j, b_ in enumerate(names):
            if i != j and H[a_] and H[b_]:
                J[i, j] = len(H[a_] & H[b_]) / len(H[a_] | H[b_])
    jq = np.quantile(J[unlinked], [0.2, 0.8])
    hi_own = unlinked & (J >= jq[1])
    lo_own = unlinked & (J <= jq[0])

    def weights(mask):
        d = dec[mask]
        return {k: float(np.mean(d == k)) for k in range(10) if np.any(d == k)}

    groups = {"downstream (supplier->customer)": (down, weights(down)),
              "upstream (customer->supplier)": (up, weights(up))}
    ctrl_dec = np.where(unlinked, dec, -1)
    # ownership: high-overlap minus matched low-overlap
    lo_dec = np.where(lo_own, dec, -1)

    E1, Yd, Yt = events[:-1], E[1:], Zt[1:]
    T = E1.shape[0]
    rng = np.random.default_rng(570)
    shifts = [0] + [int(rng.integers(250, T - 250)) for _ in range(a.perms)]
    batches = [shifts[i::a.workers] for i in range(a.workers)]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(E1, Yd, Yt)) as ex:
        results = [r for batch in ex.map(_perm_batch, batches) for r in batch]
    # restore original order: batch i holds shifts[i::w]
    order = [k for i in range(a.workers) for k in range(i, len(shifts), a.workers)]
    res = [None] * len(shifts)
    for k, r in zip(order, results):
        res[k] = r
    Sd_obs, St_obs = res[0]

    def all_contrasts(Sd, St):
        out = {}
        for lab, S in (("direct", Sd), ("total", St)):
            for k, v in contrasts(S, groups, ctrl_dec, None).items():
                out[f"{lab}: {k}"] = v
            hi = np.nanmean(S[hi_own])
            lo_ctrl = sum(w * np.nanmean(S[lo_dec == d]) for d, w in weights(hi_own).items())
            out[f"{lab}: common ownership (top vs bottom quintile)"] = float(hi - lo_ctrl)
        return out

    obs = all_contrasts(Sd_obs, St_obs)
    null = [all_contrasts(Sd, St) for Sd, St in res[1:]]
    rows = []
    for k, v in obs.items():
        nv = np.array([n[k] for n in null])
        rows.append(dict(contrast=k, estimate=v, null_mean=float(nv.mean()), null_sd=float(nv.std()),
                         z=float((v - nv.mean()) / nv.std()),
                         p_one_sided=float((1 + np.sum(nv >= v)) / (1 + nv.size))))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "link_contrasts.csv", index=False)

    # edge discovery over all pairs (pooled permutation null), plus placebo checks:
    # treat a few permutation draws as if observed and count the edges found
    summ = {}
    for lab, k in (("direct", 0), ("total", 1)):
        Sobs = res[0][k]
        draws = np.stack([r[k] for r in res[1:]]).astype(np.float32)
        cal = calibrate(Sobs, draws)
        z, p = cal.z, cal.p
        adj = bh_edges(p, 0.05)
        placebo, placebo_normal = [], []
        for j in range(3):
            rest = np.delete(draws, j, axis=0)
            cj = calibrate(draws[j], rest)
            placebo.append(int(bh_edges(cj.p, 0.05).sum()))
            placebo_normal.append(int(bh_edges(cj.p_normal, 0.05).sum()))
        n_edges = int(adj.sum())
        a_ = int((adj & down).sum())
        b_ = int((adj & ~down & off).sum())
        c_ = int((~adj & down).sum())
        d_ = int((~adj & ~down & off).sum())
        odds, fisher_p = stats.fisher_exact([[a_, b_], [c_, d_]], alternative="greater") if n_edges else (np.nan, np.nan)
        summ[lab] = dict(edges=n_edges, density=n_edges / int(off.sum()), edges_on_supply_chain=a_,
                         share_on_supply_chain=a_ / max(n_edges, 1), base_share=float(down.sum() / off.sum()),
                         enrichment_odds_ratio=float(odds), fisher_p=float(fisher_p),
                         edges_normal_approx=int(bh_edges(cal.p_normal, 0.05).sum()),
                         placebo_edges=placebo, placebo_edges_normal_approx=placebo_normal)
        del draws
        top = np.argsort(np.where(off, z, -np.inf), axis=None)[::-1][:25]
        pd.DataFrame([dict(source=names[i // N], target=names[i % N], S=Sobs.flat[i], z=z.flat[i], p=p.flat[i],
                           edge=bool(adj.flat[i]))
                      for i in top]).to_csv(OUT / f"top_edges_{lab}.csv", index=False)
        stale_file = OUT / f"edges_{lab}.csv"
        if stale_file.exists():
            stale_file.unlink()
        if adj.any():
            ii, jj = np.nonzero(adj)
            pd.DataFrame(dict(source=[names[i] for i in ii], target=[names[j] for j in jj], S=Sobs[ii, jj],
                              z=z[ii, jj])).to_csv(OUT / f"edges_{lab}.csv", index=False)
    # per-pair statistics only (no link flags: the Bloomberg link table is not redistributed)
    pd.DataFrame({"S_direct": Sd_obs[off], "S_total": St_obs[off],
                  "corr": C[off], "jaccard": J[off]}).to_csv(OUT / "pairs.csv.gz", index=False)
    meta = dict(firms=N, days=int(len(idx)), start=str(idx[0].date()), end=str(idx[-1].date()),
                downstream_pairs=int(down.sum()), pairs=int(off.sum()), permutations=a.perms,
                edge_discovery=summ, runtime_s=round(time.time() - t0))
    with open(OUT / "summary.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    with pd.option_context("display.width", 200):
        print(json.dumps(meta, indent=1))
        print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
