"""Monte Carlo study: can each method recover a known directed spillover network?

Every replication simulates a 12-industry panel (``tailnet.simulate``) with
planted tail (variance) edges, mean edges and market-mediated sources, a
common volatility factor and GARCH-t dynamics. Methods are scored on the
*direct* network (tail + mean edges) by edge FDP and power, separately for
tail and mean edges.

Usage: ``uv run python scripts/run_simulation.py --reps 100``
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tailnet.baselines import diebold_yilmaz, granger_in_risk, linear_granger  # noqa: E402
from tailnet.filtering import ewma_standardise, market_residuals, remove_pc_factors, tail_events, two_way_standardise  # noqa: E402
from tailnet.multitest import bh_edges  # noqa: E402
from tailnet.simulate import simulate_panel  # noqa: E402
from tailnet.spillover import permutation_test  # noqa: E402

ALPHA = 0.05
N_PERM = 299
SCENARIOS = {
    # name: simulate_panel kwargs
    "baseline": dict(),
    "no common vol": dict(common_vol=False),
    "weak tail (kappa=1.8)": dict(kappa=1.8),
    "pure null": dict(n_tail=0, n_mean=0, n_market=0),
    "sector vol factors": dict(n_sectors=2),
    "sector factors, pure null": dict(n_tail=0, n_mean=0, n_market=0, n_sectors=2),
}
LENGTHS = (4000, 12000)  # ~16 and ~48 years of trading days


def score(est, truth, sp):
    est = est.copy()
    np.fill_diagonal(est, False)
    R = est.sum()
    V = (est & ~truth).sum()
    out = dict(n_edges=int(R), fdp=float(V / max(R, 1)))
    out["power_tail"] = float((est & sp.tail_edges).sum() / sp.tail_edges.sum()) if sp.tail_edges.any() else np.nan
    out["power_mean"] = float((est & sp.mean_edges).sum() / sp.mean_edges.sum()) if sp.mean_edges.any() else np.nan
    return out


def one_rep(args):
    scen, T, rep, seed = args
    rng = np.random.default_rng([seed, rep, list(SCENARIOS).index(scen), T])
    sp = simulate_panel(T=T, rng=rng, **SCENARIOS[scen])
    N = sp.R.shape[1]
    Z, _ = ewma_standardise(sp.R)
    zm, _ = ewma_standardise(sp.m)
    ok = np.isfinite(zm)
    Z, zm, Rr, mr = Z[ok], zm[ok], sp.R[ok], sp.m[ok]
    E1, _ = market_residuals(Z, zm)          # one-way (EWMA only)
    E2, _ = two_way_standardise(E1)          # two-way (EWMA + common surprise)
    Eraw, _ = market_residuals(Rr, mr)       # no volatility filtering
    ev1, _ = tail_events(E1)
    ev2, _ = tail_events(E2)
    evraw, _ = tail_events(Eraw)
    truth = sp.tail_edges | sp.mean_edges
    prng = np.random.default_rng([seed, rep, 7])

    E1k, _ = remove_pc_factors(E1, 2)        # latent-factor robustness (2 PCs)
    E3, _ = two_way_standardise(E1k)
    ev3, _ = tail_events(E3)

    methods = {}
    main = permutation_test(ev2, E2, n_perm=N_PERM, rng=prng)
    methods["dES, two-way, pooled null (proposed)"] = bh_edges(main.p, ALPHA)
    methods["dES, two-way, normal-approx p"] = bh_edges(main.p_normal, ALPHA)
    methods["dES, two-way + 2 PC factors removed"] = bh_edges(permutation_test(ev3, E3, n_perm=N_PERM, rng=prng).p, ALPHA)
    methods["dES, two-way, iid permutation"] = bh_edges(
        permutation_test(ev2, E2, n_perm=N_PERM, scheme="iid", rng=prng).p, ALPHA)
    methods["dES, EWMA only (one-way)"] = bh_edges(permutation_test(ev1, E1, n_perm=N_PERM, rng=prng).p, ALPHA)
    methods["dES, raw returns"] = bh_edges(permutation_test(evraw, Eraw, n_perm=N_PERM, rng=prng).p, ALPHA)
    methods["Exceedance (HLW statistic), same inference"] = bh_edges(
        permutation_test(ev2, E2, kind="exceed", n_perm=N_PERM, rng=prng).p, ALPHA)
    methods["Mean shift, same inference"] = bh_edges(permutation_test(ev2, E2, kind="mean_shift", n_perm=N_PERM, rng=prng).p, ALPHA)
    methods["Granger in risk (HLW), asymptotic p"] = bh_edges(granger_in_risk(ev2, ev2)[1], ALPHA)
    methods["Linear Granger, two-way"] = bh_edges(linear_granger(E2, E2, zm)[1], ALPHA)
    # Diebold-Yilmaz: no p-values; take the top-k off-diagonal entries, k = number of true edges (oracle k)
    theta = diebold_yilmaz(E2)
    k = max(int(truth.sum()), 1)
    off = theta.copy()
    np.fill_diagonal(off, -np.inf)
    # theta[i, j] = share of i's variance from j, so the edge j -> i
    flat = np.argsort(off.T, axis=None)[::-1][:k]
    dy = np.zeros((N, N), bool)
    dy.flat[flat] = True
    methods["Diebold-Yilmaz top-k (oracle k)"] = dy

    rows = []
    for name, est in methods.items():
        rows.append(dict(scenario=scen, T=T, rep=rep, method=name, **score(est, truth, sp)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=570)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "simulation")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(s, T, r, a.seed) for s in SCENARIOS for T in LENGTHS for r in range(a.reps)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(itertools.chain.from_iterable(ex.map(one_rep, jobs, chunksize=4)))
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "reps.csv.gz", index=False)
    summ = df.groupby(["scenario", "T", "method"], sort=False).agg(
        FDR=("fdp", "mean"), FDR_se=("fdp", lambda x: x.std() / np.sqrt(len(x))),
        power_tail=("power_tail", "mean"), power_mean=("power_mean", "mean"),
        edges=("n_edges", "mean"), reps=("fdp", "size")).reset_index()
    summ.to_csv(a.out / "summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(summ.round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
