"""Render every figure in ``figures/`` from the CSV/JSON results.

Usage: ``uv run python scripts/make_figures.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
sys.path.insert(0, str(ROOT))

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

SIM_METHODS = {
    "dES, two-way, pooled null (proposed)": PALETTE[1],
    "dES, two-way + 2 PC factors removed": PALETTE[5],
    "dES, two-way, normal-approx p": PALETTE[6],
    "Exceedance (HLW statistic), same inference": PALETTE[2],
    "Granger in risk (HLW), asymptotic p": PALETTE[4],
    "Linear Granger, two-way": PALETTE[0],
    "dES, EWMA only (one-way)": PALETTE[3],
    "dES, raw returns": PALETTE[7],
}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
    })


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def sim_figure(s: pd.DataFrame):
    scen = ["baseline", "weak tail (kappa=1.8)", "sector vol factors"]
    methods = [m for m in SIM_METHODS if m in set(s.method)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    y = np.arange(len(methods))[::-1]
    for ax, metric, ref, lab in [(axes[0], "FDR", 0.05, "FDR (BH 5%)"),
                                 (axes[1], "power_tail", None, "power on tail (variance) edges"),
                                 (axes[2], "power_mean", None, "power on mean edges")]:
        for k, sc in enumerate(scen):
            for T, mk, filled in ((4000, "o", False), (12000, "D", True)):
                d = s[(s.scenario == sc) & (s["T"] == T)].set_index("method").reindex(methods)
                off = (k - 1) * 0.22
                ax.scatter(d[metric], y + off + (0.07 if T == 4000 else -0.07), marker=mk, s=26,
                           c=[SIM_METHODS[m] if filled else SURFACE for m in methods],
                           edgecolors=[SIM_METHODS[m] for m in methods], linewidths=1.5, zorder=3)
        if ref:
            ax.axvline(ref, color=INK2, ls="--", lw=1)
        ax.set_xlabel(lab)
        ax.set_xlim(-0.03, 1.03)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(methods)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=INK2, mew=1.5, label="T = 4,000 days (open)"),
                            Line2D([], [], marker="D", ls="", mfc=INK2, mec=INK2, label="T = 12,000 days (filled)")],
                   loc="lower left", bbox_to_anchor=(0, -0.3), ncol=2)
    fig.suptitle("Simulation: recovering a known 12-industry spillover network (each method: 3 scenarios, top to bottom: "
                 "sector factors, weak tail, baseline)", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, "fig1_simulation.png")


def null_figure(s: pd.DataFrame):
    d = s[s.scenario == "pure null"]
    methods = [m for m in SIM_METHODS if m in set(d.method)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(methods))[::-1]
    for T, mk, filled in ((4000, "o", False), (12000, "D", True)):
        dd = d[d["T"] == T].set_index("method").reindex(methods)
        ax.scatter(dd["edges"], y + (0.12 if T == 4000 else -0.12), marker=mk, s=34,
                   c=[SIM_METHODS[m] if filled else SURFACE for m in methods],
                   edgecolors=[SIM_METHODS[m] for m in methods], linewidths=1.5, zorder=3,
                   label=f"T = {T:,}")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("false edges found when there is no spillover at all (mean per panel, 132 possible)")
    ax.set_title("Pure-null panels with a common volatility factor: filtering decides everything")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig2_pure_null.png")


def network_plot(ax, names, adj, weights, title, color):
    N = len(names)
    ang = np.linspace(0, 2 * np.pi, N, endpoint=False) + np.pi / 2
    xy = np.column_stack([np.cos(ang), np.sin(ang)])
    for i in range(N):
        for j in range(N):
            if adj[i, j]:
                ax.annotate("", xy=xy[j] * 0.92, xytext=xy[i] * 0.92,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=0.6 + 2.0 * weights[i, j],
                                            alpha=0.85, shrinkA=4, shrinkB=4, connectionstyle="arc3,rad=0.12"))
    ax.scatter(xy[:, 0], xy[:, 1], s=60, color=SURFACE, edgecolors=INK2, zorder=3)
    for k, n in enumerate(names):
        ax.text(xy[k, 0] * 1.13, xy[k, 1] * 1.13, n, ha="center", va="center", fontsize=6.5 if N > 15 else 8,
                color=INK2)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def industry_networks():
    out = []
    for n, kind, color in ((12, "total", PALETTE[0]), (49, "direct", PALETTE[1])):
        e = pd.read_csv(RES / "empirical" / f"edges_{n}ind.csv")
        names = sorted(set(e.source) | set(e.target), key=list(pd.unique(e.source)).index)
        pos = {k: i for i, k in enumerate(names)}
        N = len(names)
        adj = np.zeros((N, N), bool)
        w = np.zeros((N, N))
        sub = e[e[f"edge_{kind}"]]
        for _, r in sub.iterrows():
            adj[pos[r.source], pos[r.target]] = True
            w[pos[r.source], pos[r.target]] = r[f"S_{kind}"]
        if w.max() > 0:
            w = w / w.max()
        out.append((names, adj, w, n, kind, color, len(sub)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (names, adj, w, n, kind, color, k) in zip(axes, out):
        lab = "12 industries, total network (incl. market-mediated)" if n == 12 else \
            f"{len(names)} industries, direct network"
        network_plot(ax, names, adj, w, f"{lab}: {k} edges, 1927-2026", color)
    fig.suptitle("Significant next-day tail-spillover edges (BH 5%, pooled permutation null); arrow width = S",
                 x=0.01, y=1.0, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig3_industry_networks.png")


def rolling_figure(r: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True)
    mid = (r.start + r.end) / 2 + 0.5
    axes[0].plot(mid, 100 * r.density_direct, color=PALETTE[1], label="direct tail network")
    axes[0].plot(mid, 100 * r.density_total, color=PALETTE[0], label="total tail network")
    axes[0].set_ylabel("edge density (%)")
    axes[0].legend(loc="upper right")
    axes[0].set_title("12 industries, rolling 10-year windows")
    axes[1].plot(mid, r.dy_connectedness, color=PALETTE[6], label="Diebold-Yilmaz total connectedness")
    axes[1].set_ylabel("DY connectedness (%)")
    axes[1].set_xlabel("window midpoint")
    axes[1].legend(loc="lower right")
    for ax in axes:
        for yr, lab in ((1929.8, "1929"), (1987.8, "1987"), (2008.7, "2008"), (2020.2, "2020")):
            ax.axvline(yr, color=GRID, lw=1, zorder=0)
    fig.tight_layout()
    save(fig, "fig4_rolling.png")


def oos_figure(rep: pd.DataFrame, var: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    order = list(rep.network)
    y = np.arange(len(order))[::-1]
    ax = axes[0]
    ax.barh(y, rep.replicate_rate_edges.fillna(0), color=PALETTE[0], height=0.6)
    err = np.vstack([rep.replicate_rate_edges - rep.ci_lo, rep.ci_hi - rep.replicate_rate_edges]).clip(min=0)
    ax.errorbar(rep.replicate_rate_edges, y, xerr=np.nan_to_num(err), fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax.axvline(rep.base_rate.iloc[0], color=INK2, ls="--", lw=1)
    ax.text(rep.base_rate.iloc[0], len(order) - 0.35, " base rate", color=INK2, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=8)
    ax.set_xlabel("share of 1927-1999 edges significant again in 2000-2026 (95% interval)")
    ax.set_title("Edge replication")
    ax = axes[1]
    v = var[var.alpha == 0.01].set_index("network").reindex(order)
    vals = v.loss_reduction_pct.to_numpy()
    cols = [PALETTE[2] if x > 0 else PALETTE[7] for x in np.nan_to_num(vals)]
    ax.barh(y, np.nan_to_num(vals), color=cols, height=0.6)
    rr = v.loc["Random networks (mean of 500)"] if "Random networks (mean of 500)" in v.index else None
    if rr is not None and np.isfinite(rr.get("random_q025", np.nan)):
        ax.axvspan(rr.random_q025, rr.random_q975, color=GRID, alpha=0.8, zorder=0,
                   label="95% range of 500 random networks")
        ax.legend(loc="lower left", fontsize=7.5)
    ax.axvline(0, color=INK2, lw=0.8)
    span = np.nanmax(np.abs(vals)) if np.isfinite(vals).any() else 1
    ax.set_xlim(-1.9 * span, 1.9 * span)
    for yy, (_, row) in zip(y, v.iterrows()):
        if np.isfinite(row.get("dm_p", np.nan)):
            x = row.loss_reduction_pct
            ax.text(x + (0.04 * span if x >= 0 else -0.04 * span), yy, f"DM p={row.dm_p:.2g}", va="center",
                    ha="left" if x >= 0 else "right", fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("1% VaR tick-loss reduction vs. filtered HS (%)")
    ax.set_title("Network-augmented 1% VaR, 2000-2026")
    fig.suptitle("Out-of-sample: networks learned on 1927-1999 (36 industries)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig5_out_of_sample.png")


def firm_power_figure(p: pd.DataFrame, emp_bound: float | None):
    full = p[p.pi == 1.0].sort_values("kappa")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    ax.plot(full.dES_planted.fillna(0), full.contrast_power, "-o", color=PALETTE[1], label="grouped contrast (all 820 linked pairs transmit)")
    ax.plot(full.dES_planted.fillna(0), full.edge_power, "-D", color=PALETTE[0], label="edge-level BH power")
    if emp_bound is not None:
        ax.axvline(emp_bound, color=INK2, ls="--", lw=1)
        ax.text(emp_bound, 0.05, " empirical 95% upper bound\n on the downstream effect", fontsize=7.5, color=INK2)
    ax.set_xlabel("true dES on transmitting pairs (SD units)")
    ax.set_ylabel("power")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=7.5, loc="center right")
    ax.set_title("Firm-scale power (simulated: 436 firms, 820 linked pairs)")
    ax = axes[1]
    part = p[p.kappa == 2.5].sort_values("pi")
    ax.plot(part.pi, part.contrast_power, "-o", color=PALETTE[1], label="grouped contrast")
    ax.plot(part.pi, part.edge_power, "-D", color=PALETTE[0], label="edge-level BH power")
    ax.set_xlabel("share of the 820 linked pairs that transmit (kappa = 2.5)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=7.5)
    ax.set_title("Diluted effects")
    fig.tight_layout()
    save(fig, "fig7_firm_power.png")


def firm_figure(tab: pd.DataFrame, summ: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    t = tab.copy()
    y = np.arange(len(t))[::-1]
    cols = [PALETTE[1] if c.startswith("direct") else PALETTE[0] for c in t.contrast]
    ax.barh(y, t.z, color=cols, height=0.6)
    for x in (-1.96, 1.96):
        ax.axvline(x, color=INK2, ls="--", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t.contrast, fontsize=8)
    ax.set_xlabel("z vs. circular-shift null (linked minus co-movement-matched unlinked pairs)")
    ax.set_title(f"Do tail shocks follow economic links? ({summ['firms']} S&P 500 firms)")
    ax = axes[1]
    labels, real_pool, real_norm, plac_pool, plac_norm = [], [], [], [], []
    for k in ("direct", "total"):
        d = summ["edge_discovery"][k]
        labels.append(k)
        real_pool.append(d["edges"])
        real_norm.append(d["edges_normal_approx"])
        plac_pool.append(np.mean(d["placebo_edges"]))
        plac_norm.append(np.mean(d["placebo_edges_normal_approx"]))
    x = np.arange(2)
    w = 0.2
    ax.bar(x - 1.5 * w, real_norm, w, color=PALETTE[7], label="normal approx., real data")
    ax.bar(x - 0.5 * w, plac_norm, w, color=PALETTE[3], label="normal approx., placebo data")
    ax.bar(x + 0.5 * w, real_pool, w, color=PALETTE[1], label="pooled null, real data")
    ax.bar(x + 1.5 * w, plac_pool, w, color=PALETTE[2], label="pooled null, placebo data")
    for xx, vals in zip(x, zip(real_norm, plac_norm, real_pool, plac_pool)):
        for k, v in enumerate(vals):
            ax.text(xx + (k - 1.5) * w, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k} network" for k in labels])
    ax.set_ylabel(f"BH-significant edges (of {summ['pairs']:,})")
    ax.set_title("Edge counts: real vs. placebo (shifted events)")
    ax.legend(fontsize=7.5)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig6_firm_level.png")


def statistic_illustration():
    rng = np.random.default_rng(3)
    u = np.linspace(0.005, 0.995, 400)
    from scipy import stats
    q_unc = stats.t.ppf(u, 5) / np.sqrt(5 / 3)
    q_cond = 1.8 * q_unc
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(u, q_unc, color=PALETTE[0], label="B's outcome, all days")
    ax.plot(u, q_cond, color=PALETTE[7], label="B's outcome, day after A crashes")
    tail = u <= 0.2
    ax.fill_between(u[tail], q_cond[tail], q_unc[tail], color=PALETTE[7], alpha=0.2, lw=0,
                    label="tail-W1 statistic S (area / 0.2)")
    ax.axvline(0.2, color=INK2, ls="--", lw=0.8)
    ax.set_xlabel("quantile level u")
    ax.set_ylabel("quantile (standardised return)")
    ax.set_title("A variance spillover: means equal, left tails differ")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "fig0_statistic.png")


def berger_gencay_figure(path="results/firm_level/berger_gencay_comparison.csv"):
    """Supplier hit rate after a customer's extreme loss: linked vs controls, raw vs filtered."""
    f = RES / "firm_level" / "berger_gencay_comparison.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    up = d[d.contrast.str.startswith("upstream") & ~d.contrast.str.contains("without")]
    order = [
        ("raw returns, exceedance (Berger-Gencay style)", "raw analogue,\nmatched"),
        ("raw returns, exceedance, unmatched controls", "raw analogue,\nunmatched"),
        ("EWMA-only, exceedance (no cross-sectional scale)", "EWMA only,\nmatched"),
        ("EWMA-only, exceedance, unmatched controls", "EWMA only,\nunmatched"),
        ("two-way filtered, exceedance", "EWMA + cross-sect.,\nmatched (ours)"),
        ("two-way filtered, exceedance, unmatched controls", "EWMA + cross-sect.,\nunmatched"),
    ]
    rows = [(lab, up[up.variant == v].iloc[0]) for v, lab in order if (up.variant == v).any()]
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    x = np.arange(len(rows))
    w = 0.36
    link = [100 * (0.05 + r.linked_mean) for _, r in rows]
    ctrl = [100 * (0.05 + r.control_mean) for _, r in rows]
    ax.bar(x - w / 2, link, w, color=PALETTE[1], label="supplier after customer extreme loss: linked pairs")
    ax.bar(x + w / 2, ctrl, w, color=GRID, edgecolor=INK2, lw=0.6, label="control: unlinked pairs")
    ax.axhline(5, color=INK2, ls="--", lw=1, label="5% base rate (unconditional)")
    for xi, (lab, r), lv, cv in zip(x, rows, link, ctrl):
        ax.text(xi - w / 2, lv + 0.15, f"{lv:.1f}%", ha="center", fontsize=8, color=INK)
        ax.text(xi + w / 2, cv + 0.15, f"{cv:.1f}%", ha="center", fontsize=8, color=INK2)
        pv = "p > 0.99" if r.p_one_sided > 0.99 else f"p = {r.p_one_sided:.3f}".replace("0.", ".", 1)
        ax.text(xi, max(lv, cv) + 0.9, f"z = {r.z:.2f}\n{pv}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for lab, _ in rows], fontsize=8.5)
    ax.set_ylabel("probability of a supplier's extreme loss next day (%)")
    ax.text(0.0, -0.22, "z and one-sided p are for the linked-minus-control contrast.", transform=ax.transAxes,
            fontsize=7.5, color=INK2)
    ax.set_ylim(0, max(max(link), max(ctrl)) + 3)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="upper right", ncol=1)
    ax.set_title("A raw-return analogue doubles for every pair; a link-specific excess appears only after filtering",
                 fontsize=9.5, loc="left")
    fig.tight_layout()
    save(fig, "fig8_berger_gencay.png")


def main():
    style()
    statistic_illustration()
    sim = RES / "simulation" / "summary.csv"
    if sim.exists():
        s = pd.read_csv(sim)
        sim_figure(s)
        null_figure(s)
    emp = RES / "empirical"
    if (emp / "edges_12ind.csv").exists() and (emp / "edges_49ind.csv").exists():
        industry_networks()
    if (emp / "rolling.csv").exists():
        rolling_figure(pd.read_csv(emp / "rolling.csv"))
    if (emp / "oos_var.csv").exists():
        oos_figure(pd.read_csv(emp / "oos_edge_replication.csv"), pd.read_csv(emp / "oos_var.csv"))
    fp = RES / "simulation" / "firm_power_summary.csv"
    if fp.exists():
        bound = None
        lc = RES / "firm_level" / "link_contrasts.csv"
        if lc.exists():
            t = pd.read_csv(lc)
            r = t[t.contrast.str.startswith("direct: downstream")].iloc[0]
            bound = float(r.estimate + 1.645 * r.null_sd)
        firm_power_figure(pd.read_csv(fp), bound)
    berger_gencay_figure()
    fl = RES / "firm_level"
    if (fl / "link_contrasts.csv").exists():
        firm_figure(pd.read_csv(fl / "link_contrasts.csv"), json.loads((fl / "summary.json").read_text()))


if __name__ == "__main__":
    main()
