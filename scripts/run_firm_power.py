"""Firm-scale power study: could the firm-level test have found spillovers?

Mirrors the S&P 500 design -- 436 firms, 2,455 days, ~123 events per firm,
common volatility -- and plants tail spillovers (B's next-day idiosyncratic
shock scaled by kappa after A's crash) on a random share ``pi`` of 820
"linked" pairs, the number of supplier->customer pairs in the real data.

For each (kappa, pi) it reports, over replications:
* the mean dES on planted pairs (to translate kappa into the units of the
  empirical contrast),
* the power of the grouped contrast "linked minus unlinked mean dES"
  (one-sided permutation p < 0.05) -- the firm study's main test,
* edge-level BH discoveries (true and false) with the pooled null.

Usage: ``uv run python scripts/run_firm_power.py --reps 6 --perms 99``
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

from tailnet.filtering import ewma_standardise, market_residuals, tail_events, two_way_standardise  # noqa: E402
from tailnet.multitest import bh_edges  # noqa: E402
from tailnet.simulate import simulate_panel  # noqa: E402
from tailnet.spillover import _reference, _stat_rows, calibrate  # noqa: E402

N, T, N_LINKED = 436, 2455, 820
DESIGN = [(1.0, 1.0), (1.25, 1.0), (1.5, 1.0), (2.0, 1.0), (2.5, 1.0), (2.5, 0.25), (2.5, 0.1)]
if os.environ.get("FIRM_POWER_NULL_ONLY"):
    DESIGN = [(1.0, 1.0)]


def one(args):
    kappa, pi, rep, n_perm, seed = args
    rng = np.random.default_rng([seed, rep, int(kappa * 100), int(pi * 100)])
    n_plant = int(round(pi * N_LINKED)) if kappa > 1 else 0
    sp = simulate_panel(T=T + 60, N=N, n_tail=n_plant, n_mean=0, n_market=0, kappa=kappa, rng=rng)
    planted = sp.tail_edges
    # the linked set: planted pairs plus random unplanted pairs up to 820
    off = ~np.eye(N, dtype=bool)
    linked = planted.copy()
    cand = np.flatnonzero(off & ~planted)
    linked.flat[rng.choice(cand, N_LINKED - int(planted.sum()), replace=False)] = True
    other = off & ~linked

    Z, _ = ewma_standardise(sp.R)
    zm, _ = ewma_standardise(sp.m)
    ok = np.isfinite(zm)
    E1, _ = market_residuals(Z[ok], zm[ok])
    E, _ = two_way_standardise(E1)
    ev, _ = tail_events(E)
    Ev, Y1 = ev[:-1], E[1:]
    ref = _reference(Y1, "delta_es")
    S = _stat_rows(Ev, Y1, ref, "delta_es")
    draws = np.empty((n_perm,) + S.shape, dtype=np.float32)
    Tn = Ev.shape[0]
    for k in range(n_perm):
        draws[k] = _stat_rows(np.roll(Ev, int(rng.integers(250, Tn - 250)), axis=0), Y1, ref, "delta_es")

    def contrast(M):
        return np.nanmean(M[linked]) - np.nanmean(M[other])

    c_obs = contrast(S)
    c_null = np.array([contrast(d) for d in draws])
    p_contrast = (1 + np.sum(c_null >= c_obs)) / (1 + n_perm)
    adj = bh_edges(calibrate(S, draws).p, 0.05)
    return dict(kappa=kappa, pi=pi, rep=rep,
                dES_planted=float(np.nanmean(S[planted])) if planted.any() else np.nan,
                contrast=float(c_obs), contrast_null_sd=float(c_null.std()),
                contrast_reject=bool(p_contrast < 0.05),
                edges=int(adj.sum()), true_edges=int((adj & planted).sum()),
                edge_power=float((adj & planted).sum() / planted.sum()) if planted.any() else np.nan,
                events_per_firm=float(ev.sum(0).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--perms", type=int, default=99)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=436)
    a = ap.parse_args()
    out = ROOT / "results" / "simulation"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(k, p, r, a.perms, a.seed) for (k, p) in DESIGN for r in range(a.reps)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(out / "firm_power_reps.csv", index=False)
    summ = df.groupby(["kappa", "pi"]).agg(
        dES_planted=("dES_planted", "mean"), contrast=("contrast", "mean"),
        contrast_null_sd=("contrast_null_sd", "mean"), contrast_power=("contrast_reject", "mean"),
        edge_power=("edge_power", "mean"), edges=("edges", "mean"), true_edges=("true_edges", "mean"),
        events_per_firm=("events_per_firm", "mean"), reps=("rep", "size")).reset_index()
    summ.to_csv(out / "firm_power_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ.round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
