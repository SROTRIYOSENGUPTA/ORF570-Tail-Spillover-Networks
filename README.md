# Do Crashes Spread? Valid Inference for Tail-Spillover Networks

**ORF 570 course project.** Author: Srotriyo Sengupta (NetID: ss0352, ss0352@princeton.edu), December 2026.

When one industry or firm suffers an idiosyncratic crash, do others'
next-day loss tails get worse? Standard contagion tools say yes almost
everywhere. This project shows that two problems, neither of them about
the test statistic, produce most of those links, fixes both, and then
looks again at a century of U.S. industries and at S&P 500 firms linked
by supply chains.

The full write-up, with every number and figure, is in
**[REPORT.md](REPORT.md)**.

## Contributions

| | |
|---|---|
| **Common-volatility confounder** | When market-wide volatility jumps, all standardised returns are too large together, and crashes look contagious. With no true spillovers, EWMA filtering alone yields 5–50 false edges out of 132, and raw returns 12–87. A robust daily **cross-sectional volatility scale** removes them. |
| **Network-scale inference** | Circular-shift permutations with a **pooled, leave-one-out standardised null**: FDR 1–3% and P(any false edge) 2–6% in simulation, and 0 false edges at 435-firm scale. The usual normal approximation reports about 1,000 firm edges. |
| **Power analysis** | At firm scale, edge-by-edge discovery is underpowered (it needs ΔES ≈ 1 SD), while grouped contrasts detect effects of a few hundredths of an SD. |
| **Validity conditions** | Two stated propositions, with conditions and proof sketches. The circular shift preserves each series' dynamics and breaks only event–outcome alignment, so the test is approximately valid for independence of filtered events and outcomes under stationarity. Pooling standardised draws is approximately valid when edges share a common null shape. Both are checked by simulation, not assumed. |
| **Berger & Gençay (2020) decomposed** | Their supplier-doubling result (extreme losses roughly double suppliers' next-day extreme-loss probability) has a raw-return analogue that doubles, but the doubling is generic: linked and unlinked pairs double alike (≈10% each). The link-specific excess appears only after volatility filtering and co-movement-matched controls: +0.25 percentage points, z = 2.6 (p = 0.005). The EWMA filter alone keeps a matched excess (z = 2.4); the cross-sectional scale barely changes it. |
| **Evidence** | Industry tail networks are sparse, vanish after removing three latent factors, and don't persist after 2000. Among firms, the known **upstream** propagation of customer distress to suppliers (Hertzel et al., 2008; Jorion & Zhang, 2009) is confirmed in daily loss tails under much stricter filtering and inference. |

The spillover statistic is the event-conditional change in Expected
Shortfall (ΔES), a CoES-type measure. It is *not* claimed as new: under
the same filtering and inference, Hong–Liu–Wang's exceedance statistic
performs alike.

## Headline results

| | |
|---|---|
| Simulation (12 industries) | proposed FDR 1–3%, tail-edge power 0.69 / 0.99 (baseline, T = 4,000 / 12,000); linear Granger and mean-shift tests ≤ 0.05 tail power; Diebold–Yilmaz top edges 44–88% false |
| 12 industries, 1927–2026 | 0 direct edges; 5 total edges, all from Business Equipment via the market |
| 36 industries, 1927–2026 | 8 direct edges, **0 after removing 3 latent factors** |
| Out of sample (1927–1999 → 2000–2026) | no replication; VaR effect inside the range of 500 random networks |
| 435 S&P 500 firms, 2015–2024 | upstream ΔES +0.033 SD (z = 2.50, p = 0.0045 with 1,999 shifts); significant in all 66 robustness specifications (5 latent factors removed, crash cutoffs 2.5–10%, ES levels 10–30%, dropping each top-10 customer); downstream ≤ 0.027 SD (95% bound); 0 significant edges out of 188,790, consistent with low edge-level power |

## Layout

```
tailnet/
  data.py         Fama-French daily industry and market loader (cached in data/)
  filtering.py    EWMA standardisation, market residuals, PC-factor removal,
                  cross-sectional volatility scale, events
  spillover.py    dES / exceedance / mean-shift statistics, circular-shift
                  permutations, pooled leave-one-out null
  baselines.py    linear Granger, Granger causality in risk (HLW), Diebold-Yilmaz
  multitest.py    Benjamini-Hochberg edge selection
  simulate.py     GARCH-t panels with common volatility, sector factors, planted edges
  firms.py        Bloomberg S&P 500 workbook loader, stale-price filter, link parsing
scripts/
  run_simulation.py   12-industry Monte Carlo study
  run_firm_power.py   firm-scale (436 x 2,455) power study
  run_empirical.py    industry networks, factor robustness, out of sample, rolling
  run_firm_level.py   supply-chain and ownership contrasts, edge discovery (--pca k)
  run_firm_robustness.py  contrast-only inference with 1,999 shifts: cutoffs, ES levels, drop-one;
                      --set bg: Berger & Gençay comparison (raw vs filtered, matched vs unmatched)
  make_figures.py     all figures
results/  figures/  tests/ (16 tests)
```

## Reproducing

```bash
uv sync --dev && uv run pytest -q
uv run python scripts/run_simulation.py --reps 100
uv run python scripts/run_firm_power.py --reps 6 --perms 99
uv run python scripts/run_empirical.py
uv run python scripts/run_firm_level.py --perms 199            # Bloomberg workbook required
uv run python scripts/run_firm_level.py --perms 199 --pca 5
uv run python scripts/run_firm_robustness.py                  # Bloomberg workbook required
uv run python scripts/run_firm_robustness.py --set bg         # Berger & Gençay comparison
uv run python scripts/run_firm_power.py --null-panels 120 --perms 99
uv run python scripts/make_figures.py
```

Everything except `run_firm_level.py` and `run_firm_robustness.py`
reruns from public data. The Fama–French files download on first use.

## Data Access

The public parts of the project (simulations, industry networks, rolling
and out-of-sample analyses) use Kenneth French's data library and download
automatically.

The firm-level analysis (`run_firm_level.py`, `run_firm_robustness.py`)
requires a Bloomberg-sourced workbook (`sp500_prices 1.xlsx`) that is
**not included in this repository** because it is proprietary licensed
data through a Hedge Fund's license. Specifically:

- The file is licensed market data sourced via Bloomberg Terminal and the
  Bloomberg Data License program.
- It contains daily price/volume time series for ~500 S&P 500 constituents
  from 2015–2024, plus reference metadata (Top Suppliers, Top Customers,
  Top 20 institutional Holders) per ticker.
- Redistribution to third parties is prohibited under the Bloomberg
  terms of use.

You can potentially recreate an equivalent workbook if you have equivalent access
with two sheets containing the following columns:

| Column | Description |
| --- | --- |
| `date` | Trading day (datetime) |
| `ticker` | Bloomberg ticker (e.g. `AAPL UW`) |
| `px_last` | Daily close price |
| `px_volume` | Daily volume |
| `Ticker` | (metadata row only) Same Bloomberg ticker |
| `Top Suppliers` | Comma-separated supplier tickers (e.g. `FLEX US Equity, ...`) |
| `Top Customers` | Comma-separated customer tickers |
| `Top 20 Holders` | Comma-separated institutional holder names |

Place the file at the path expected by the scripts:

```bash
# default location (repository root)
./sp500_prices\ 1.xlsx
```

The firm-level outputs (`results/firm_level*/`) are committed so the
reported numbers can be checked without the workbook. They contain only
per-pair statistics and contrast summaries, with no supplier, customer or
holder link data.
