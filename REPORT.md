# Do Crashes Spread? Tail-Wasserstein Spillover Networks Among U.S. Industries and Firms

*ORF 570 course project.* Author: Srotriyo Sengupta (NetID: ______). December 2026.

## Abstract

When one industry crashes, does another industry's *next-day loss tail*
get worse? Standard "contagion network" tools answer yes almost
everywhere. We show that most of those links are artefacts and propose a
test that is not fooled by them. The **tail-Wasserstein spillover
statistic** measures how far B's worst next-day outcomes shift after A's
idiosyncratic crashes. It is computed exactly from empirical quantiles,
sees variance-type spillovers that mean-based tests miss, and is paired
with three safeguards that each turned out to be necessary:
1. **two-way standardisation** (EWMA volatility plus a daily
   cross-sectional common-volatility scale);
2. **circular-shift permutations**;
3. a **pooled permutation null** for false-discovery control over many
   edges.

**Simulation** (100 panels per cell, known network):
- The proposed test holds the FDR at 1–2% and recovers planted tail edges
  with power 0.78–1.00.
- Linear Granger, mean-shift and full-distribution tests have power
  ≤ 0.06 on tail edges.
- Without the cross-sectional step, a panel with *no* spillovers yields
  9–60 false edges per 132 pairs. Raw returns yield 19–101.
- Diebold–Yilmaz rankings put 43–61% of their top edges on false pairs.

**Industries, 1927–2026:**
- Among 12 broad industries there are **no** direct tail-spillover edges;
  the 8 total-network edges all run through the market.
- Among 36 finer industries we find 16 direct edges, mostly along
  recognisable supply chains (Steel ⇄ Mines, Steel → Machinery, Textiles →
  Clothing, Beer → Food) and within finance.
- Those edges **do not replicate**: none of the 13 learned on 1927–1999 is
  significant in 2000–2026, and adding them to VaR forecasts makes 1%
  tick loss slightly but significantly worse.

**Firms, 2015–2024** (436 S&P 500 firms with Bloomberg supplier, customer
and holder links):
- A crash does not worsen the next-day tails of its suppliers or
  customers beyond co-movement-matched unlinked pairs (z = −0.02 and
  −0.38).
- Common-ownership pairs show a borderline effect (z = 1.52, one-sided
  p = 0.055).
- With the pooled null, 1 of 189,660 pairs is a significant edge. The
  textbook normal approximation reports 727, and it also "finds" 167–336
  edges in *placebo* data.

The conclusion echoes Forbes & Rigobon's (2002) "no contagion, only
interdependence," now for tails, at daily frequency, and at network scale.
Next-day crash transmission is rare once common volatility and inference
are handled correctly.

![The statistic](figures/fig0_statistic.png)

---

## 1. Question and contributions

For a source A and a target B, a **tail spillover** means that the
distribution of B's next-day return shifts toward losses on days after A
suffers an idiosyncratic crash. That is a statement about B's *left tail*,
not its mean. Three questions follow:
- **RQ1 (method):** can directed tail-spillover networks be estimated
  with valid false-discovery control when returns share volatility
  regimes?
- **RQ2 (industries):** is there a stable network of tail spillovers among
  U.S. industries, and does it help forecast tail risk out of sample?
- **RQ3 (firms):** do tail shocks travel along supply chains, or between
  firms with common owners?

**Contributions.** The first three are methodological, the last two
empirical:
1. The **tail-Wasserstein spillover statistic**: the signed lower-tail
   1-Wasserstein distance between B's next-day distribution after A's
   crashes and its unconditional distribution. It is exact, needs no
   smoothing, and is blind to the centre of the distribution by design.
2. **Two-way standardisation**: an EWMA volatility filter plus a robust
   daily cross-sectional scale. The simulation shows the second step is
   indispensable: without it, panels with no spillovers produce dense
   false networks.
3. **Inference at network scale**: circular-shift permutations with a
   pooled, edge-standardised null. It is validated by simulation (pure-null
   false-network rate 3–6%) and by placebo runs on real data (0 edges),
   whereas the normal approximation produces hundreds of placebo edges.
4. A century-long industry tail network with out-of-sample replication
   and VaR backtests.
5. A firm-level test of tail transmission along supply chains and
   common-ownership links, with co-movement-matched controls.

## 2. Method

### 2.1 Statistic

Let `Y_B,t+1` be B's next-day outcome and `𝟙{A crashes at t}` A's event
indicator. With `Q_B` the quantile function of `Y_B` over all days and
`Q_{B|A}` its quantile function over days after A's crashes,

```
S_{A→B} = (1/u₀) ∫₀^{u₀} [ Q_B(u) − Q_{B|A}(u) ] du,      u₀ = 0.2,
```

evaluated on a 20-point grid. `S > 0` means B's worst 20% of outcomes are
worse after A crashes, measured in standard deviations. Two variants serve
as ablations:
- `full_w1` integrates over the whole distribution;
- `mean_shift` compares means.

A pure variance spillover moves both tails outward, so `full_w1` and
`mean_shift` cancel it while `S` sees it (Figure 0).

### 2.2 Filtering: two-way standardisation

1. **Time-series:** `z_it = r_it / σ_{i,t|t−1}`, using the RiskMetrics EWMA
   volatility forecast (λ = 0.94), which uses only past data.
2. **Market:** `e_it = z_it − a_i − b_i z_mt`. Events are A's *idiosyncratic*
   crashes, `e_A,t ≤` its 5% quantile.
3. **Cross-section:** `ẽ_it = e_it / s_t`, with
   `s_t = √(median_i e²_it / 0.4549)`.

Step 3 is the new ingredient. When market-wide volatility jumps, every
EWMA forecast lags, and all industries' standardised residuals are too
large *together* for several days. A's crash then coincides with B's bad
next day with no transmission at all. The median is untouched by the few
targets a genuine spillover hits.

Outcomes come in two versions:
- **direct network:** `ẽ_B,t+1`, B's idiosyncratic return;
- **total network:** `z_B,t+1 / s_t+1`, which also includes transmission
  through tomorrow's market move.

### 2.3 Inference

**Circular-shift permutations.** The event panel is rolled by a random lag
of at least 250 days, with the same lag for every source. This keeps the
time-clustering of crashes, the serial dependence of outcomes and the
cross-sectional pattern of events, and breaks only their alignment.

**Pooled null.** Each edge's permutation draws are standardised by that
edge's own null mean and SD, and all edges' standardised draws are pooled
into one empirical null for the z-scores, as in pooled permutation nulls
for microarray screening (Tusher, Tibshirani & Chu, 2001). Benjamini–
Hochberg at 5% then selects edges. Pooling is needed because BH over
`N(N−1)` edges requires p-values near `0.05 / N(N−1)`. That is 0.0004
for 12 industries and 2.6 × 10⁻⁷ for 436 firms, which raw permutation
p-values cannot reach. A per-edge normal approximation can reach them, but
its tails are too light (§4, §6).

### 2.4 Benchmarks

| Method | What it measures | Reference |
|---|---|---|
| Linear Granger (HC1) | mean lead-lag, controlling own lag and market | Granger (1969) |
| Granger causality in risk | lag-1 correlation of exceedance indicators | Hong, Liu & Wang (2009) |
| Diebold–Yilmaz | generalised FEVD connectedness (VAR(1), H = 10), top-k edges | Diebold & Yilmaz (2012, 2014) |
| Mean-shift / full-W1 | ablations of the proposed statistic | — |

## 3. Data

* **Industries:** daily value-weighted Fama–French 12- and 49-industry
  portfolios, plus the market (Mkt−RF + RF), March 1927 to October 2026,
  26,150 trading days, from Kenneth French's data library. Of the 49
  industries, the 36 with complete histories are used.
* **Firms:** daily closes for 500 S&P 500 constituents, 2015–2024, with
  Bloomberg "top suppliers", "top customers" and "top 20 holders". Of these
  firms, 436 have complete data; there are 820 in-sample supplier →
  customer pairs. The workbook stores calendar days with forward-filled
  weekends, so returns are computed on NYSE trading days taken from the
  French market file. **Bloomberg data are not redistributed.** The
  repository contains only code and derived statistics with no link flags.

## 4. Simulation study

**Design** (`tailnet/simulate.py`): 12 industries with market betas
`U(0.6, 1.4)`, and GARCH(1,1)-t₅ market and idiosyncratic processes that
share a persistent common volatility factor. Planted edges, each triggered
by the source's idiosyncratic 5% crash:
- 8 *tail* edges: B's next-day idiosyncratic shock is scaled by κ = 2.5
  (κ = 1.8 in the "weak tail" scenario);
- 8 *mean* edges: a 0.6 SD downward shift;
- 2 *market* sources: tomorrow's market falls one SD. These are not direct
  edges.

Panels have T = 4,000 or 12,000 days, with 100 replications per cell.
Every method is scored on the direct network. Diebold–Yilmaz has no
p-values, so it is given the *true* number of edges (oracle k).

**FDR** (`results/simulation/summary.csv`, Figure 1). Each cell shows
T = 4,000 / T = 12,000.

| method | baseline | no common vol | weak tail |
|---|---|---|---|
| **Tail-W1, two-way, circular (proposed)** | **.022 / .018** | **.019 / .010** | **.018 / .013** |
| Tail-W1, EWMA only (one-way) | .338 / .657 | .132 / .232 | .374 / .670 |
| Tail-W1, raw returns | .693 / .864 | .103 / .099 | .655 / .861 |
| Granger in risk (HLW) | .044 / .026 | .043 / .018 | .050 / .021 |
| Linear Granger | .042 / .054 | .052 / .040 | .040 / .058 |
| Diebold–Yilmaz top-k (oracle k) | .581 / .467 | .519 / .427 | .609 / .478 |

**Power on tail edges**, T = 4,000 / 12,000: proposed .78 / 1.00 (weak
tail .23 / .87); HLW .77 / .99 (.23 / .82); linear Granger .00 / .00;
mean-shift .04 / .04; full-W1 .04 / .04; Diebold–Yilmaz .17 / .15.
**Power on mean edges:** proposed .26 / .85, linear Granger .54 / .98.

**Pure null** (no spillovers, common volatility on; Figure 2). With no
true edges, the FDR equals the probability of reporting *any* edge.

| method | P(≥ 1 false edge), T = 4,000 / 12,000 | mean false edges (of 132), T = 4,000 / 12,000 |
|---|---|---|
| **proposed (pooled null)** | **0.06 / 0.03** | **0.06 / 0.03** |
| proposed, per-edge normal approximation instead | 0.19 / 0.14 | — |
| Granger in risk (HLW) | 0.18 / 0.06 | 0.23 / 0.07 |
| linear Granger | 0.05 / 0.05 | 0.05 / 0.05 |
| EWMA only (one-way) | 0.87 / 1.00 | 9.3 / 59.5 |
| raw returns | 0.83 / 1.00 | 19.1 / 100.7 |

The normal-approximation row comes from a separate 100-panel check of the
same design; the main simulation uses the pooled null.

**Readings:**
1. **The common-volatility confounder dominates everything.** Without the
   cross-sectional scale, the false-discovery rate rises with sample size,
   from 0.34 to 0.66. That is the signature of bias, not noise. This is
   the network analogue of Forbes & Rigobon's (2002) point that
   heteroskedasticity alone creates apparent contagion.
2. **Mean-based tests are blind to tail spillovers** (power ≤ 0.06), and
   variance-decomposition networks rank many wrong pairs.
3. **The proposed test trades some mean-edge power for tail-edge power.**
   Exceedance-based HLW is competitive on tail edges but over-selects
   under the pure null at T = 4,000.
4. **Circular vs iid permutations made no difference here** (FDR within
   0.002). After two-way standardisation, events in this design are nearly
   serially independent. The circular scheme is kept as the conservative
   default for real data, where crash clustering is stronger.

![Simulation](figures/fig1_simulation.png)

## 5. Industry networks, 1927–2026

### 5.1 Full sample (`results/empirical/edges_*ind.csv`, `full_summary.json`; Figure 3)

| | 12 industries | 36 industries |
|---|---|---|
| direct tail edges (proposed) | **0** / 132 | **16** / 1,260 |
| total tail edges (proposed) | 8 | 2 |
| linear Granger edges | 42 | 268 |
| Granger-in-risk edges | 1 | 52 |
| Diebold–Yilmaz connectedness of the idiosyncratic residuals | 5.4% | 10.6% |

* **Broad industries transmit crashes only through the market.** All 8
  total-network edges vanish in the direct network. Seven of them start
  at Business Equipment (tech), whose crashes are followed by worse
  next-day *market* tails.
* **The 16 direct edges among 36 industries are economically legible.**
  - Supply chains: Steel → Mines, Mines → Steel, Steel → Chemicals,
    Steel → Machinery, Chemicals → Machinery, Textiles → Clothing,
    Beer → Food.
  - Finance: Banks / Real Estate / Telecom → Insurance, Meals ⇄ Finance,
    Business Services / Meals → Real Estate.
  - Utilities: Utilities → Food, Telecom → Utilities.
  - Four of the 16 (Mines → Steel, Telecom → Insurance, Banks → Insurance,
    Real Estate → Insurance) have no linear Granger counterpart.
* **Linear Granger's 268 edges** mostly reflect mean lead-lag, a known
  effect of nonsynchronous trading in portfolio returns (Lo & MacKinlay,
  1990), not crash transmission.

### 5.2 Through time (`rolling.csv`, Figure 4)

In 91 rolling 10-year windows, the direct-network density is 0% in 80
windows and never exceeds 1.5%; the total network is empty in 86. Over the
same windows, Diebold–Yilmaz connectedness of *total* standardised returns
is 77–88%. (Section 5.1's 5–11% figures use idiosyncratic residuals, which
have the market removed.) The two answer different questions: shared
*variance* is pervasive, but directed next-day *crash* transmission is
nearly absent.

### 5.3 Out of sample (`oos_*.csv`, Figure 5)

We learn networks on 1927–1999 (36 industries) and test them on
2000–2026.
- **Replication.** None of the 13 direct edges is significant again
  (rate 0.00, against a base rate of 0.057). The test period itself has
  no direct edges. The total network (0.14) and HLW (0.15) replicate
  slightly above base.
- **VaR.** The baseline is filtered historical simulation
  (`σ_{t+1|t} ×` the training quantile of `z`). The augmentation switches
  to the training quantile *conditional on a parent's crash* on the ~2% of
  days after a parent crashed. That **raises 1% tick loss by 0.04%**
  (Diebold–Mariano p = 0.016). The total network is worse (+0.10%,
  p < 0.001). A random network of the same size changes nothing
  (p = 0.94).

The pre-2000 industry tail network is a historical feature, not a stable
forecasting input.

## 6. Firms and economic links, 2015–2024

Setup: 436 firms, 2,455 days, 189,660 directed pairs, 199 circular shifts
(`scripts/run_firm_level.py`, `results/firm_level/`, Figure 6).

**Do tail shocks follow links?** Each linked group's mean `S` is compared
with unlinked pairs in the *same decile of same-day idiosyncratic
co-movement*, because linked firms co-move more, and co-movement alone
would otherwise look like transmission.

| contrast | direct: estimate | direct: z | direct: p (one-sided) | total: z |
|---|---|---|---|---|
| downstream (supplier → customer) | −0.013 | −0.02 | 0.50 | −0.42 |
| upstream (customer → supplier) | −0.014 | −0.38 | 0.63 | 0.20 |
| common ownership (top vs bottom quintile of holder overlap) | +0.014 | 1.52 | 0.055 | 0.93 |

So there is no supply-chain tail transmission at the daily horizon in
either direction, and only a borderline common-ownership effect, which is
consistent with institutional fire sales (Antón & Polk, 2014, document
the mean-return version).

**Edge discovery and the inference trap.** With the pooled null, BH finds
**1** direct edge (Newmont → Mohawk, z = 9.1, with no evident economic
link) and **0** total edges. The per-edge normal approximation finds 727
and 350. Treating three permutation draws as placebo "observed" data
gives:

| | direct | total |
|---|---|---|
| pooled null, placebo | 0, 0, 0 | 0, 0, 0 |
| normal approx., placebo | 336, 333, 167 | 158, 202, 106 |

At network scale, light-tailed approximations manufacture hundreds of
spurious spillovers. This is the single most practical lesson of the
project.

![Firm level](figures/fig6_firm_level.png)

## 7. Discussion

Across a century of industry data and a decade of firm data the answer is
consistent. Once common volatility shocks, market moves and multiplicity
are handled properly, **directed next-day crash transmission is rare and
unstable**. The dense contagion networks produced by standard tools come
mostly from common volatility, mean lead-lag effects, or tail-inaccurate
p-values. The few industry edges that do survive line up with physical
supply chains (metals, chemicals, machinery, textiles) and with finance,
which suggests that real-economy linkages once carried tail risk at the
aggregate level. They have not done so since 2000, and firm-level
supply-chain links show none.

## 8. Limitations

* **Horizon.** Only next-day transmission is tested. Slower contagion over
  weeks, or same-day spillovers (which are not separable from common
  shocks with daily data), are outside scope.
* **Static links and survivorship.** The Bloomberg links and constituent
  list are single recent snapshots applied to 2015–2024, which gives
  look-ahead in link choice and survivorship in the universe. Both would
  bias *toward* finding link effects, which strengthens the null result.
* **Event definition.** Crashes are the bottom 5% of idiosyncratic
  returns, and spillovers are measured on the worst 20% of outcomes.
  Other choices are possible; the code exposes both parameters.
* **Power at firm level.** About 123 events per firm limits edge-level
  power; the grouped contrasts are the better-powered tests.
* **Common-volatility scale.** The cross-sectional median assumes that
  fewer than half of targets are hit by any one source's spillover on a
  given day, which holds in all our designs.

## 9. Related work and what is new

Tail and distributional Granger causality have been studied through:
- VaR-exceedance tests (Hong, Liu & Wang, 2009);
- kernel tests of causality in distribution (Candelon & Tokpavi, 2016);
- tail-event networks (Härdle, Wang & Yu, 2016; Mazzarisi et al., 2020);
- CoVaR (Adrian & Brunnermeier, 2016);
- an entropic-optimal-transport distributional Granger test (Wang,
  *J. Time Series Analysis*).

Connectedness networks follow Billio et al. (2012) and Diebold & Yilmaz
(2012, 2014); economic-link return predictability follows Cohen & Frazzini
(2008). As far as we know, the following *combination* is new:
1. an exact, signed lower-tail Wasserstein statistic for event-conditional
   spillovers;
2. cross-sectional common-volatility standardisation as a requirement for
   valid tail-network inference, shown by simulation;
3. pooled circular-shift permutation nulls for network-scale FDR, checked
   against placebos;
4. a tail test of supply-chain and common-ownership transmission with
   co-movement-matched controls.

The search behind this claim was not exhaustive.

## Figures

| | |
|---|---|
| ![](figures/fig1_simulation.png) **Fig. 1** Simulation: FDR and power | ![](figures/fig2_pure_null.png) **Fig. 2** False edges under the pure null |
| ![](figures/fig3_industry_networks.png) **Fig. 3** Industry tail networks | ![](figures/fig4_rolling.png) **Fig. 4** Rolling density vs DY connectedness |
| ![](figures/fig5_out_of_sample.png) **Fig. 5** Out-of-sample replication and VaR | ![](figures/fig6_firm_level.png) **Fig. 6** Firm-level links and placebo edge counts |

## Reproducing

```bash
uv sync --dev && uv run pytest -q
uv run python scripts/run_simulation.py --reps 100      # ~7 min on 10 cores
uv run python scripts/run_empirical.py                  # downloads French data on first run
uv run python scripts/run_firm_level.py --perms 199     # needs the Bloomberg workbook (not included)
uv run python scripts/make_figures.py
```

## References

- Adrian, T., & Brunnermeier, M. K. (2016). CoVaR. *American Economic Review*, 106(7), 1705–1741.
- Antón, M., & Polk, C. (2014). Connected stocks. *Journal of Finance*, 69(3), 1099–1127.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B*, 57(1), 289–300.
- Billio, M., Getmansky, M., Lo, A. W., & Pelizzon, L. (2012). Econometric measures of connectedness and systemic risk in the finance and insurance sectors. *Journal of Financial Economics*, 104(3), 535–559.
- Candelon, B., & Tokpavi, S. (2016). A nonparametric test for Granger causality in distribution with application to financial contagion. *Journal of Business & Economic Statistics*, 34(2), 240–253.
- Cohen, L., & Frazzini, A. (2008). Economic links and predictable returns. *Journal of Finance*, 63(4), 1977–2011.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Diebold, F. X., & Yilmaz, K. (2012). Better to give than to receive: Predictive directional measurement of volatility spillovers. *International Journal of Forecasting*, 28(1), 57–66.
- Diebold, F. X., & Yilmaz, K. (2014). On the network topology of variance decompositions: Measuring the connectedness of financial firms. *Journal of Econometrics*, 182(1), 119–134.
- Forbes, K. J., & Rigobon, R. (2002). No contagion, only interdependence: Measuring stock market comovements. *Journal of Finance*, 57(5), 2223–2261.
- French, K. R. Data Library. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. *Econometrica*, 37(3), 424–438.
- Härdle, W. K., Wang, W., & Yu, L. (2016). TENET: Tail-Event driven NETwork risk. *Journal of Econometrics*, 192(2), 499–513.
- Hong, Y., Liu, Y., & Wang, S. (2009). Granger causality in risk and detection of extreme risk spillover between financial markets. *Journal of Econometrics*, 150(2), 271–287.
- J.P. Morgan/Reuters (1996). *RiskMetrics — Technical Document*, 4th ed.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84.
- Lo, A. W., & MacKinlay, A. C. (1990). An econometric analysis of nonsynchronous trading. *Journal of Econometrics*, 45(1–2), 181–211.
- Mazzarisi, P., Zaoli, S., Campajola, C., & Lillo, F. (2020). Tail Granger causalities and where to find them: Extreme risk spillovers vs. spurious linkages. arXiv:2005.01160.
- Pesaran, H. H., & Shin, Y. (1998). Generalized impulse response analysis in linear multivariate models. *Economics Letters*, 58(1), 17–29.
- Tusher, V. G., Tibshirani, R., & Chu, G. (2001). Significance analysis of microarrays applied to the ionizing radiation response. *PNAS*, 98(9), 5116–5121.
- Wang (2025). Testing distributional Granger causality with entropic optimal transport. *Journal of Time Series Analysis*. doi:10.1111/jtsa.70057.
