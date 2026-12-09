# Do Crashes Spread? Tail-Wasserstein Spillover Networks

**ORF 570 course project.** Author: Srotriyo Sengupta (NetID: ______), December 2026.

When one industry or firm crashes, does another's **next-day loss tail**
get worse? This project builds a test for directed *tail* spillovers that
standard contagion tools get wrong, then applies it to a century of U.S.
industry returns and to S&P 500 firms linked by supply chains and common
owners.

The full write-up, with every number and figure, is in
**[REPORT.md](REPORT.md)**.

## What's new

| | |
|---|---|
| **Tail-Wasserstein spillover statistic** | The signed lower-tail 1-Wasserstein distance between B's next-day distribution after A's idiosyncratic crashes and its unconditional distribution. Exact from empirical quantiles, and it sees variance-type spillovers that mean and Granger tests miss. |
| **Two-way standardisation** | An EWMA volatility filter plus a robust daily cross-sectional common-volatility scale. Without the second step, simulated panels with *no* spillovers produce 9–60 false edges out of 132 pairs. |
| **Network-scale inference** | Circular-shift permutations with a pooled, edge-standardised null and Benjamini–Hochberg. The pure-null false-network rate is 3–6%, and real-data placebos give 0 edges. The usual normal approximation gives 167–336 placebo edges. |
| **Out-of-sample validation** | Edge replication and VaR backtests: networks learned on 1927–1999, tested on 2000–2026. |
| **Supply-chain and ownership tests** | Firm-level contrasts against co-movement-matched unlinked pairs. |

## Headline results

| | |
|---|---|
| Simulation | proposed FDR 1–2% with tail-edge power 0.78–1.00; linear Granger, mean-shift and full-distribution tests ≤ 0.06 tail power; Diebold–Yilmaz top edges 43–61% false |
| 12 industries, 1927–2026 | **0** direct tail edges; all 8 total-network edges run through the market |
| 36 industries, 1927–2026 | 16 direct edges, mostly along supply chains (Steel ⇄ Mines, Steel → Machinery, Textiles → Clothing, Beer → Food) and within finance |
| Out of sample | 0 of 13 pre-2000 edges replicate after 2000; network-augmented 1% VaR is slightly *worse* (DM p = 0.016) |
| 436 S&P 500 firms, 2015–2024 | no supply-chain tail transmission in either direction (z = −0.02 and −0.38); common ownership borderline (z = 1.52, p = 0.055); 1 significant edge of 189,660 |

The takeaway: with common volatility and multiplicity handled correctly,
directed next-day crash transmission is rare and unstable. This is
"no contagion, only interdependence" for tails, at network scale.

## Layout

```
tailnet/
  data.py         Fama-French daily industry and market loader (cached in data/)
  filtering.py    EWMA standardisation, market residuals, common-volatility scale, events
  spillover.py    tail-W1 statistic, circular-shift permutations, pooled-null calibration
  baselines.py    linear Granger, Granger causality in risk (HLW), Diebold-Yilmaz
  multitest.py    Benjamini-Hochberg edge selection
  simulate.py     GARCH-t panels with common volatility and planted tail/mean/market edges
  firms.py        Bloomberg S&P 500 workbook loader and link parsing (data not included)
scripts/
  run_simulation.py   Monte Carlo study
  run_empirical.py    industry networks, out-of-sample tests, rolling windows
  run_firm_level.py   supply-chain and ownership tests, edge discovery, placebos
  make_figures.py     all figures
results/  figures/  tests/ (13 tests)
```

## Reproducing

```bash
uv sync --dev && uv run pytest -q
uv run python scripts/run_simulation.py --reps 100
uv run python scripts/run_empirical.py
uv run python scripts/run_firm_level.py --perms 199
uv run python scripts/make_figures.py
```

The Fama–French data download automatically. The firm-level script needs
the Bloomberg workbook at `~/Documents/GraphNeuralNetworks/sp500_prices 1.xlsx`
(the path is set in `tailnet/firms.py`).

## Data notice

Bloomberg prices and supplier, customer and holder links are proprietary
and are **not** included. Committed firm-level outputs contain only
per-pair statistics and ticker-level edge lists, with no link flags.
