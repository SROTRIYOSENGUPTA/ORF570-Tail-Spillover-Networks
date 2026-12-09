"""Empirical tail-spillover networks among U.S. industries (Fama-French daily).

Analyses, written to ``results/empirical/``:

1. ``full``     -- 12-industry direct and total networks, 1927-2026, plus a
                   49-industry direct network; benchmark networks.
2. ``oos``      -- learn networks on 1927-1999, then in 2000-2026 (a) check
                   which edges replicate and (b) test whether a network
                   improves next-day Value-at-Risk forecasts (tick loss,
                   Diebold-Mariano, Kupiec coverage).
3. ``rolling``  -- 10-year windows: network density and Diebold-Yilmaz
                   connectedness through time.

Usage: ``uv run python scripts/run_empirical.py [--only full|oos|rolling]``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tailnet.baselines import diebold_yilmaz, granger_in_risk, linear_granger, total_connectedness  # noqa: E402
from tailnet.data import industries, market_returns  # noqa: E402
from tailnet.filtering import ewma_standardise, remove_pc_factors, tail_events  # noqa: E402
from tailnet.multitest import bh_edges  # noqa: E402
from tailnet.spillover import permutation_test  # noqa: E402

OUT = ROOT / "results" / "empirical"
ALPHA = 0.05
Q_EVENT = 0.05


# ---------------------------------------------------------------- preparation

class Prepared:
    """Standardised returns, residuals and events for one sample, optionally
    reusing betas and thresholds estimated on a training sample."""

    def __init__(self, R: pd.DataFrame, m: pd.Series, betas=None, thresholds=None, pca_k: int = 0, loadings=None):
        Z, sig = ewma_standardise(R.to_numpy())
        zm, _ = ewma_standardise(m.to_numpy())
        ok = np.isfinite(zm) & np.isfinite(Z).all(1)
        self.index = R.index[ok]
        self.names = list(R.columns)
        self.R = R.to_numpy()[ok]
        self.Z, self.sig, self.zm = Z[ok], sig[ok], zm[ok]
        X = np.column_stack([np.ones_like(self.zm), self.zm])
        if betas is None:
            betas = np.linalg.lstsq(X, self.Z, rcond=None)[0]
        self.betas = betas
        E1 = self.Z - X @ betas
        E1, self.loadings = remove_pc_factors(E1, pca_k, loadings)
        self.s = np.sqrt(np.median(E1**2, axis=1) / 0.4549)
        self.E = E1 / self.s[:, None]  # two-way standardised idiosyncratic residuals
        self.Zt = self.Z / self.s[:, None]  # two-way standardised total returns
        self.events, self.thresholds = tail_events(self.E, Q_EVENT, thresholds)


def load_panel(n: int):
    R = industries(n)
    m = market_returns().reindex(R.index)
    keep = m.notna()
    R, m = R[keep], m[keep]
    R = R.loc["1927-01-01":]
    return R, m.loc[R.index]


def window(R, m, start, end):
    return R.loc[start:end], m.loc[start:end]


# ---------------------------------------------------------------- networks

def networks(prep: Prepared, n_perm: int, rng_seed: int = 0) -> dict:
    rng = np.random.default_rng(rng_seed)
    direct = permutation_test(prep.events, prep.E, n_perm=n_perm, rng=rng)
    total = permutation_test(prep.events, prep.Zt, n_perm=n_perm, rng=rng)
    exceed = permutation_test(prep.events, prep.E, kind="exceed", n_perm=n_perm, rng=rng)
    gr_t, gr_p = linear_granger(prep.E, prep.E, prep.zm)
    hlw_q, hlw_p = granger_in_risk(prep.events, prep.events)
    theta = diebold_yilmaz(prep.E)
    return dict(direct=direct, total=total, exceed=exceed, granger_p=gr_p, granger_t=gr_t, hlw_p=hlw_p, hlw_q=hlw_q, dy=theta)


def dy_topk(theta: np.ndarray, k: int) -> np.ndarray:
    off = theta.T.copy()  # off[a, b] = share of b's variance from a  -> edge a -> b
    np.fill_diagonal(off, -np.inf)
    adj = np.zeros_like(off, dtype=bool)
    if k > 0:
        adj.flat[np.argsort(off, axis=None)[::-1][:k]] = True
    return adj


def edge_table(names, net, adj_direct, adj_total) -> pd.DataFrame:
    rows = []
    N = len(names)
    for a in range(N):
        for b in range(N):
            if a == b:
                continue
            rows.append(dict(source=names[a], target=names[b],
                             S_direct=net["direct"].S[a, b], z_direct=net["direct"].z[a, b],
                             p_direct=net["direct"].p[a, b], edge_direct=bool(adj_direct[a, b]),
                             S_total=net["total"].S[a, b], z_total=net["total"].z[a, b],
                             p_total=net["total"].p[a, b], edge_total=bool(adj_total[a, b]),
                             granger_t=net["granger_t"][a, b], hlw_q=net["hlw_q"][a, b],
                             dy_share=net["dy"][b, a]))
    return pd.DataFrame(rows)


def full_sample():
    summary = {}
    for n, n_perm in ((12, 999), (49, 299)):
        R, m = load_panel(n)
        prep = Prepared(R, m)
        net = networks(prep, n_perm)
        adj_d = bh_edges(net["direct"].p, ALPHA)
        adj_t = bh_edges(net["total"].p, ALPHA)
        adj_g = bh_edges(net["granger_p"], ALPHA)
        adj_h = bh_edges(net["hlw_p"], ALPHA)
        adj_x = bh_edges(net["exceed"].p, ALPHA)
        tab = edge_table(prep.names, net, adj_d, adj_t)
        tab["edge_exceed_pooled"] = adj_x[~np.eye(len(prep.names), dtype=bool)].ravel()
        tab["edge_granger"] = adj_g[~np.eye(len(prep.names), dtype=bool)].ravel()
        tab["edge_hlw"] = adj_h[~np.eye(len(prep.names), dtype=bool)].ravel()
        tab.to_csv(OUT / f"edges_{n}ind.csv", index=False)
        N = len(prep.names)
        pairs = N * (N - 1)
        tail_only = adj_d & ~adj_g
        summary[f"{n}ind"] = dict(
            N=N, T=len(prep.index), start=str(prep.index[0].date()), end=str(prep.index[-1].date()),
            edges_direct=int(adj_d.sum()), edges_total=int(adj_t.sum()), edges_granger=int(adj_g.sum()),
            edges_hlw=int(adj_h.sum()), pairs=pairs,
            density_direct=float(adj_d.sum() / pairs), density_total=float(adj_t.sum() / pairs),
            tail_edges_missed_by_granger=int(tail_only.sum()),
            overlap_direct_hlw=int((adj_d & adj_h).sum()),
            edges_exceed_same_inference=int(adj_x.sum()),
            overlap_direct_exceed_same_inference=int((adj_d & adj_x).sum()),
            dy_total_connectedness=total_connectedness(net["dy"]),
            out_degree_direct=dict(zip(prep.names, adj_d.sum(1).tolist())),
            in_degree_direct=dict(zip(prep.names, adj_d.sum(0).tolist())),
        )
        print(n, "industries:", {k: v for k, v in summary[f"{n}ind"].items() if "degree" not in k})
    with open(OUT / "full_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)


def factor_robustness(ks=(0, 1, 2, 3, 4, 5)):
    """Direct-network edges after removing k principal-component factors (beyond the market)."""
    rows = []
    for n, n_perm in ((12, 499), (49, 299)):
        R, m = load_panel(n)
        base = None
        for k in ks:
            prep = Prepared(R, m, pca_k=k)
            res = permutation_test(prep.events, prep.E, n_perm=n_perm, rng=np.random.default_rng(k))
            adj = bh_edges(res.p, ALPHA)
            if k == 0:
                base = adj
            names = prep.names
            kept = [f"{names[i]}->{names[j]}" for i, j in zip(*np.nonzero(adj & base))]
            rows.append(dict(industries=len(names), k_factors=k, direct_edges=int(adj.sum()),
                             edges_shared_with_k0=int((adj & base).sum()), share_of_k0_kept=float((adj & base).sum() / max(base.sum(), 1)),
                             edges=";".join(f"{names[i]}->{names[j]}" for i, j in zip(*np.nonzero(adj)))))
            print(rows[-1]["industries"], k, rows[-1]["direct_edges"], rows[-1]["edges_shared_with_k0"])
    pd.DataFrame(rows).to_csv(OUT / "factor_robustness.csv", index=False)


# ---------------------------------------------------------------- out of sample

def tick_loss(y, var, a):
    """Quantile (pinball) loss of the alpha-quantile forecast -var for outcome y."""
    q = -var
    return (a - (y < q)) * (y - q)


def kupiec(hits: np.ndarray, a: float) -> float:
    n, x = hits.size, int(hits.sum())
    if n == 0:
        return np.nan
    ph = x / n
    ll0 = (n - x) * np.log(1 - a) + x * np.log(a)
    ll1 = (n - x) * np.log(max(1 - ph, 1e-12)) + (x * np.log(ph) if x > 0 else 0.0)
    return float(stats.chi2.sf(-2 * (ll0 - ll1), 1))


def dm_test(d: np.ndarray, lags: int = 5) -> tuple[float, float]:
    """Diebold-Mariano with Newey-West variance; d = loss(base) - loss(model) (>0: model better)."""
    d = d[np.isfinite(d)]
    n = d.size
    dc = d - d.mean()
    v = dc @ dc / n
    for L in range(1, lags + 1):
        v += 2 * (1 - L / (lags + 1)) * (dc[L:] @ dc[:-L]) / n
    stat = d.mean() / np.sqrt(v / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def var_forecasts(train: Prepared, test: Prepared, parents: np.ndarray, a: float):
    """Baseline filtered-HS VaR vs. network-augmented VaR, for every target, in the test sample.

    Baseline: VaR_{B,t+1} = -sigma_{B,t+1|t} * s_{t+1}-free quantile of z_B (training).
    Augmented: on days after any parent of B had a tail event, use the training
    quantile of z_B,t+1 conditional on a parent event instead.
    """
    N = len(train.names)
    Ztr, Ete = train.Z, test.events
    # sigma forecast for t+1 is the EWMA forecast stored at t+1
    sig_next = test.sig[1:]
    y_next = test.R[1:]
    base_loss, aug_loss, hits_base, hits_aug, flagged = [], [], [], [], []
    for b in range(N):
        q_unc = np.quantile(Ztr[:, b], a)
        par = parents[:, b]
        if par.any():
            ev_tr = train.events[:-1][:, par].any(1)
            q_cond = np.quantile(Ztr[1:, b][ev_tr], a) if ev_tr.sum() >= 50 else q_unc
            flag = Ete[:-1][:, par].any(1)
        else:
            q_cond = q_unc
            flag = np.zeros(len(y_next), bool)
        v_base = -sig_next[:, b] * q_unc
        v_aug = np.where(flag, -sig_next[:, b] * q_cond, v_base)
        base_loss.append(tick_loss(y_next[:, b], v_base, a))
        aug_loss.append(tick_loss(y_next[:, b], v_aug, a))
        hits_base.append(y_next[:, b] < -v_base)
        hits_aug.append(y_next[:, b] < -v_aug)
        flagged.append(flag)
    return [np.column_stack(x) for x in (base_loss, aug_loss, hits_base, hits_aug, flagged)]


def oos(n: int = 49, split_end="1999-12-31", test_start="2000-01-01"):
    # the 12-industry direct network is empty (see full_summary.json), so the
    # out-of-sample test uses the finer industry panel
    R, m = load_panel(n)
    train = Prepared(*window(R, m, None, split_end))
    test = Prepared(*window(R, m, test_start, None), betas=train.betas, thresholds=train.thresholds)
    net_tr = networks(train, 999)
    net_te = networks(test, 999, rng_seed=1)
    N = len(train.names)
    adj = {
        "dES direct (proposed)": bh_edges(net_tr["direct"].p, ALPHA),
        "dES total": bh_edges(net_tr["total"].p, ALPHA),
        "Granger-in-risk (HLW), asymptotic p": bh_edges(net_tr["hlw_p"], ALPHA),
        "Exceedance (HLW stat), same inference": bh_edges(net_tr["exceed"].p, ALPHA),
        "Linear Granger": bh_edges(net_tr["granger_p"], ALPHA),
    }
    k = int(adj["dES direct (proposed)"].sum())
    adj["Diebold-Yilmaz top-k"] = dy_topk(net_tr["dy"], k)
    adj["All pairs (no selection)"] = ~np.eye(N, dtype=bool)

    # (a) edge replication in the test period (tail-W1 direct statistic, raw one-sided p < 0.05)
    rep_te = net_te["direct"].p < 0.05
    off = ~np.eye(N, dtype=bool)
    base_rate = float(rep_te[off].mean())
    rows_rep = []
    for name, A in adj.items():
        A = A & off
        rows_rep.append(dict(network=name, edges=int(A.sum()),
                             replicate_rate_edges=float(rep_te[A].mean()) if A.any() else np.nan,
                             replicate_rate_nonedges=float(rep_te[off & ~A].mean()) if (off & ~A).any() else np.nan,
                             base_rate=base_rate))
    rep = pd.DataFrame(rows_rep)
    # Wilson 95% interval for each replication rate (few edges -> wide intervals)
    def wilson(x, n, zc=1.96):
        if n == 0:
            return (np.nan, np.nan)
        ph = x / n
        c = (ph + zc**2 / (2 * n)) / (1 + zc**2 / n)
        h = zc * np.sqrt(ph * (1 - ph) / n + zc**2 / (4 * n**2)) / (1 + zc**2 / n)
        return (c - h, c + h)
    ci = [wilson(round(r * e), e) for r, e in zip(rep.replicate_rate_edges.fillna(0), rep.edges)]
    rep["ci_lo"], rep["ci_hi"] = [c[0] for c in ci], [c[1] for c in ci]

    # 500 random networks of the proposed network's size: replication and VaR distribution
    rng = np.random.default_rng(5)
    offdiag = np.flatnonzero(off)
    rand_rows = []
    for r in range(500):
        rand = np.zeros((N, N), bool)
        rand.flat[rng.choice(offdiag, k, replace=False)] = True
        row = dict(draw=r, replicate_rate=float(rep_te[rand].mean()))
        for a in (0.01, 0.05):
            bl, al, *_ = var_forecasts(train, test, rand, a)
            row[f"loss_reduction_pct_{a}"] = float(100 * (bl.mean() - al.mean()) / bl.mean())
        rand_rows.append(row)
    rnd = pd.DataFrame(rand_rows)
    rnd.to_csv(OUT / "oos_random_networks.csv", index=False)
    rep = pd.concat([rep, pd.DataFrame([dict(network="Random networks (mean of 500)", edges=k,
                                             replicate_rate_edges=float(rnd.replicate_rate.mean()),
                                             replicate_rate_nonedges=np.nan, base_rate=base_rate,
                                             ci_lo=float(rnd.replicate_rate.quantile(0.025)),
                                             ci_hi=float(rnd.replicate_rate.quantile(0.975)))])], ignore_index=True)
    rep.to_csv(OUT / "oos_edge_replication.csv", index=False)

    # (b) VaR forecasting
    rows = []
    for a in (0.01, 0.05):
        for name, A in adj.items():
            bl, al, hb, ha, fl = var_forecasts(train, test, A & off, a)
            d = (bl - al)
            pooled = d.mean(1)
            dm, dm_p = dm_test(pooled)
            on = fl.any(1)
            rows.append(dict(alpha=a, network=name, edges=int((A & off).sum()),
                             share_days_adjusted=float(fl.mean()),
                             loss_base=float(bl.mean()), loss_aug=float(al.mean()),
                             loss_reduction_pct=float(100 * (bl.mean() - al.mean()) / bl.mean()),
                             dm_stat=dm, dm_p=dm_p,
                             hit_rate_base_on_adjusted=float(hb[fl].mean()) if fl.any() else np.nan,
                             hit_rate_aug_on_adjusted=float(ha[fl].mean()) if fl.any() else np.nan,
                             kupiec_p_base_on_adjusted=kupiec(hb[fl], a) if fl.any() else np.nan,
                             kupiec_p_aug_on_adjusted=kupiec(ha[fl], a) if fl.any() else np.nan,
                             hit_rate_aug_all=float(ha.mean()), kupiec_p_aug_all=kupiec(ha.ravel(), a),
                             hit_rate_base_all=float(hb.mean()), kupiec_p_base_all=kupiec(hb.ravel(), a),
                             adjusted_days_any=float(on.mean())))
    var_df = pd.DataFrame(rows)
    for a in (0.01, 0.05):
        col = rnd[f"loss_reduction_pct_{a}"]
        var_df = pd.concat([var_df, pd.DataFrame([dict(alpha=a, network="Random networks (mean of 500)", edges=k,
                                                       loss_reduction_pct=float(col.mean()),
                                                       random_q025=float(col.quantile(0.025)),
                                                       random_q975=float(col.quantile(0.975)))])], ignore_index=True)
    var_df.to_csv(OUT / "oos_var.csv", index=False)
    meta = dict(train=[str(train.index[0].date()), str(train.index[-1].date())],
                test=[str(test.index[0].date()), str(test.index[-1].date())],
                edges_train_direct=k, edges_test_direct=int(bh_edges(net_te["direct"].p, ALPHA).sum()),
                base_replication_rate=base_rate)
    with open(OUT / "oos_summary.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(meta)
        print(rep.round(3).to_string(index=False))
        print(var_df[["alpha", "network", "edges", "share_days_adjusted", "loss_reduction_pct", "dm_stat", "dm_p",
                      "hit_rate_base_on_adjusted", "hit_rate_aug_on_adjusted", "kupiec_p_aug_on_adjusted"]]
              .round(4).to_string(index=False))


# ---------------------------------------------------------------- rolling

def rolling(years: int = 10, step: int = 1, n_perm: int = 299):
    R, m = load_panel(12)
    rows = []
    first, last = R.index[0].year, R.index[-1].year
    for y0 in range(first, last - years + 2, step):
        Rw, mw = window(R, m, f"{y0}-01-01", f"{y0 + years - 1}-12-31")
        if len(Rw) < 200 * years:
            continue
        prep = Prepared(Rw, mw)
        d = permutation_test(prep.events, prep.E, n_perm=n_perm, rng=np.random.default_rng(y0))
        t = permutation_test(prep.events, prep.Zt, n_perm=n_perm, rng=np.random.default_rng(y0 + 1))
        adj_d, adj_t = bh_edges(d.p, ALPHA), bh_edges(t.p, ALPHA)
        N = len(prep.names)
        off = ~np.eye(N, dtype=bool)
        rows.append(dict(start=y0, end=y0 + years - 1, T=len(prep.index),
                         density_direct=float(adj_d.sum() / off.sum()),
                         density_total=float(adj_t.sum() / off.sum()),
                         mean_S_direct=float(np.nanmean(d.S[off])), mean_S_total=float(np.nanmean(t.S[off])),
                         dy_connectedness=total_connectedness(diebold_yilmaz(prep.Zt))))
        print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "rolling.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["full", "factors", "oos", "rolling"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "full"):
        full_sample()
    if a.only in (None, "factors"):
        factor_robustness()
    if a.only in (None, "oos"):
        oos()
    if a.only in (None, "rolling"):
        rolling()


if __name__ == "__main__":
    main()
