# Do Crashes Spread? Valid Inference for Tail-Spillover Networks Among U.S. Industries and Firms

*ORF 570 course project.* Author: Srotriyo Sengupta (NetID: ss0352, ss0352@princeton.edu). December 2026.

## Abstract

When one industry or firm suffers an idiosyncratic crash, do others'
next-day loss tails get worse? Directed "contagion networks" estimated
with standard tools say yes almost everywhere. We show that two problems,
neither involving the choice of test statistic, produce most of those
links, and we fix both.

1. **The common-volatility confounder.** When market-wide volatility jumps,
   every volatility forecast lags, and all assets' standardised returns are
   too large together for several days. (Idiosyncratic volatilities share a
   common factor; Herskovic et al., 2016.) A crash in A then coincides with a
   bad next day in B with no transmission at all. In simulated panels with
   *no* spillovers, this yields 5–50 false edges out of 132 pairs after the
   usual EWMA filtering, and 12–87 on raw returns. Dividing each day's
   residuals by a robust **cross-sectional volatility scale** removes it.
2. **Network-scale inference.** Benjamini–Hochberg over many edges needs
   p-values far smaller than permutations resolve, and the usual per-edge
   normal approximation has tails that are too light. We use
   **circular-shift permutations with a pooled, leave-one-out standardised
   null**. In simulation this holds the FDR at 1–3% and keeps the
   probability of any false edge under the null at 2–6%. On real data the
   normal approximation reports about 1,000 firm-level edges, and 300–640
   in held-out permutation draws; the pooled null reports none.

The spillover statistic is the **event-conditional change in Expected
Shortfall** (ΔES): B's 20% Expected Shortfall the day after A crashes
minus its usual value. It is a conditional-tail measure in the CoES
family (Adrian & Brunnermeier, 2016) and is not claimed as new. Under
identical filtering and inference, the exceedance statistic behind
Hong, Liu & Wang's (2009) Granger causality in risk performs the same.

**Findings.**
- *Industries, 1927–2026:* 12 broad industries have no direct tail
  spillovers. Among 36 finer industries, 8 direct edges survive, and
  **none survives removing three latent factors**. That fits shared sector
  factors rather than transmission, but factor removal also costs power,
  so it cannot settle the question alone. No tail network learned before
  2000 helps forecast tail risk after it.
- *S&P 500 firms, 2015–2024* (435 firms with Bloomberg supplier and
  customer links): a firm-scale power simulation shows that edge-by-edge
  discovery is badly underpowered, so "no significant edges" is *not*
  evidence that contagion is absent. The grouped test is powerful, and it
  **confirms, under stricter tests, the upstream propagation documented in
  earlier studies**: a customer's idiosyncratic crash worsens its suppliers'
  next-day ES by 0.033 SD (p = 0.0045 with 1,999 shifts). The closest prior
  work, Berger & Gençay (2020), reports that suppliers' extreme-loss
  probability roughly doubles the day after a customer's extreme loss. Their
  measure, computed on raw returns, shows a comparable doubling, but it
  appears equally for supply-chain-linked and unlinked pairs. A
  link-specific excess appears only after filtering, and it is smaller
  against co-movement-matched controls (§6.4). It holds after removing 5 latent factors, at crash cutoffs of
  2.5% and 10%, at ES levels of 10% and 30%, and when any of the 10 largest
  customers is dropped (all p ≤ 0.046). There is no downstream effect (95%
  upper bound 0.027 SD).

![The statistic](figures/fig0_statistic.png)

---

## 1. Question and contributions

For a source A and target B, a *tail spillover* means that B's next-day
loss tail is worse after A's idiosyncratic crash than on other days.

- **RQ1:** Can directed tail-spillover networks be estimated with valid
  false-discovery control when assets share volatility regimes and
  sectors?
- **RQ2:** Is there a stable tail network among U.S. industries, and does
  it help forecast tail risk out of sample?
- **RQ3:** Do tail shocks travel along supply chains or between firms
  with common owners, and what effects is the firm-level test able to
  detect?

**Contributions, in order of importance:**
1. The **common-volatility confounder** and its fix, two-way standardisation
   (§2.2, §4).
2. **Network-scale inference**: circular-shift permutations with a pooled,
   *leave-one-out* standardised null, shown valid by simulation at both 12
   and 435 assets (§2.3, §4, §6.1). The leave-one-out step matters at
   scale (§2.3).
3. A **firm-scale power analysis**: edge-level discovery cannot support
   "contagion is rare", while grouped contrasts detect effects of a few
   hundredths of an SD (§6.1).
4. **Evidence:** sparse, non-persistent industry tail networks (§5), and a
   decomposition of the Berger & Gençay (2020) supplier-doubling result: it
   is generic co-movement in raw returns, and a smaller, real
   customer-to-supplier excess appears only under filtering and matched
   controls (§6.4).

What is *not* new: the ΔES statistic, which is a conditional Expected
Shortfall difference in the CoES family, and the exceedance statistic of
Hong, Liu & Wang (2009). §4 shows they perform alike once the filtering
and inference are fixed.

## 2. Method

### 2.1 Statistic

```
ΔES_{A→B} = ES_{0.2}(Y_B) − ES_{0.2}(Y_B | A crashed yesterday),
ES_{0.2}(Y) = E[ Y | Y ≤ Q_Y(0.2) ]
```

`Y_B` is B's next-day standardised outcome, and ΔES > 0 means B's worst
20% of days get worse. Because `ES_u0 = (1/u0) ∫₀^{u0} Q(u) du`, ΔES is
the average gap between the two quantile functions over the lower tail.
A pure variance spillover moves both tails outward and leaves the mean
unchanged, so mean-based tests miss it and ΔES does not (Figure 0).

Two comparison statistics share *all* other steps:
- the **exceedance** statistic, the increase in the probability that B
  breaches its own 5% quantile (the statistic in Hong, Liu & Wang, 2009);
- the **mean shift**.

### 2.2 Filtering: two-way standardisation

1. `z_it = r_it / σ_{i,t|t−1}`: an EWMA (RiskMetrics, λ = 0.94) volatility
   forecast, using past data only, floored at 5% of the series' median
   forecast.
2. `e_it = z_it − a_i − b_i z_mt`: the market residual. Events are A's
   *idiosyncratic* crashes, `e_A,t` at or below its 5% quantile.
3. `ẽ_it = e_it / s_t`, with `s_t = √(median_i e²_it / 0.4549)`, the
   robust **cross-sectional** volatility scale. The median is unaffected by
   the few targets a genuine spillover hits.
4. (Robustness only) Remove `k` principal-component factors from `e`
   before step 3.

Outcomes come in two versions: **direct**, `ẽ_B,t+1` (idiosyncratic), and
**total**, `z_B,t+1 / s_{t+1}` (which includes transmission through
tomorrow's market move).

Step 3 targets a well-documented feature of returns. Idiosyncratic
volatilities share a strong common factor (Connor, Korajczyk & Linton,
2006; Herskovic, Kelly, Lustig & Van Nieuwerburgh, 2016), and volatility
changes alone create spurious evidence of contagion (Forbes & Rigobon,
2002). What is new here is showing how much this matters for *directed
tail networks*, and removing it with a cross-sectional rather than a
model-based correction.

### 2.3 Inference

**Circular-shift permutations.** The event panel is rolled by a random lag
of at least 250 days, with the same lag for every source. This keeps
crash clustering, outcome dependence and the cross-sectional pattern of
events, and breaks only their alignment.

**Pooled null.** Each edge's observed statistic is standardised by the
mean and SD of its own permutation draws. The draws of all edges,
standardised the same way, form one empirical null for z, which gives
`N(N−1) × P` null values. This is the pooled permutation null of Tusher,
Tibshirani & Chu (2001), in the spirit of Efron's (2004) empirical null.
Benjamini–Hochberg at 5% then selects edges.

**Leave-one-out standardisation.** Each null draw must be standardised by
the mean and SD of the *other* draws. A draw standardised by moments that
include itself is bounded (`|z*| ≤ √(P−1)`), which makes the pooled null
slightly too thin. That is harmless for 132 edges but not for 188,790,
where the BH threshold sits in the extreme tail: in the firm-scale
simulation, in-sample standardisation let through about 7 false edges per
null panel, and leave-one-out standardisation let through none (§6.1).

### 2.4 Why the inference is valid

**What the test assumes.** Fix an edge A → B and let `E_A` be A's event
indicator series and `Y_B` B's filtered outcome series. Suppose the
pair `(E_A, Y_B)` is jointly stationary and, under the null, the two series
are *independent of each other*. Then rolling `E_A` by any lag gives a pair
with exactly the same joint distribution as the original, apart from the
single seam where the series wraps around. The observed statistic and its
`P` shifted copies are then approximately exchangeable. The permutation
p-value is therefore approximately valid, not exactly valid: shifts are
random and at least 250 days, and the filtered series are only roughly
stationary. The approximation is what the simulations in §4 check. The
logic is the standard permutation argument for time series under
stationarity (cf. Chernozhukov, Wüthrich & Zhu, 2021, who develop
permutation inference for a different problem, synthetic controls; the
circular-shift test is an adaptation of that general logic, not a theorem
taken from that paper).

**What the shift preserves and what it breaks.**
- *Preserved:* the entire time-series structure of each side. That means
  the clustering of A's crashes, the autocorrelation and volatility
  dynamics of B's outcomes, and, because every source is shifted by the
  same lag, the cross-sectional pattern of events across sources.
- *Broken:* only the alignment between events and outcomes, at every lag
  at once.

So the null actually tested is stronger than "no lag-1 tail spillover".
It is "the filtered events and outcomes are independent processes". Any
remaining dependence between them breaks validity: a shared volatility
regime, a same-day market move, or a common sector factor. That is exactly
why filtering comes first. The market residual, the EWMA scale and the
cross-sectional scale are there to make the independence null plausible
for non-spillover pairs. The simulations (§4) test this directly by
building such dependence in, and the factor-removal checks (§5.2, §6.3)
test it on real data.

**Stationarity and the minimum shift.**
- *Stationarity.* Shift-invariance needs stationarity. Over 1927–2026 or
  2015–2024 raw returns are not stationary, but the two-way-standardised
  series are much closer to it, since level, market and volatility have
  been removed.
- *Minimum shift.* Shifts are at least 250 trading days, so a shifted
  event series is never close enough to its original position for
  residual short-run dependence to survive.
- *The seam.* The wrap-around joins the end of the sample to its start,
  which touches at most one window of length 1 in thousands of days.

**When pooling standardised draws is justified.** Per-edge permutation
p-values are valid but too coarse for BH, which is why the draws are
pooled. Pooling replaces each edge's own null with the average null shape
across edges, so it is justified when the standardised null distributions
are approximately the same for all edges: a common shape after location
and scale are removed. That is plausible here because every edge uses the
same event rate, the same ES level and outcomes on the same standardised
scale. Two refinements make it hold as well as possible:
1. **Leave-one-out standardisation** (§2.3) makes each pooled draw
   standardised exactly as the observed statistic is, so the two are
   exchangeable within an edge.
2. The pool is very large (`N(N−1) × P` draws), so the empirical null has
   no resolution floor.

Pooling would fail if some edges had much heavier-tailed null
distributions than others, for example firms with far fewer events or
extreme outcome tails. Those edges would be over-rejected and the rest
under-rejected. The stale-price exclusion and the volatility floor (§3)
remove the most extreme cases, and calibration is checked rather than
assumed:
- pure-null false-network rates of 0.02–0.06 at 12 industries (§4);
- 0 false edges at 435 firms (§6.1);
- uniform grouped-contrast p-values over 120 null panels (§6.3).

**Two propositions.** These are stated with their conditions. Proposition 1
is exact under process independence; everything beyond that is labelled as
approximate.

*Proposition 1 (circular-shift test: exact under independence, up to the seam).*
Let the event process `{E_t}` and the outcome process `{Y_t}` be independent
and stationary. For a shift `s`, let `S(s)` be the edge statistic computed on
the pair `(E_{t+s mod T}, Y_t)`. Conditional on the outcome path, `S(s)` has
the same distribution as `S(0)` for every `s`, except for the pairs whose
shifted lag crosses the sample seam. So if the shift is drawn uniformly over
all `T` positions, the circular-shift p-value is exactly valid up to the
seam: `P(p̂ ≤ α) = α + O(1/T)`.

*Two departures from that ideal, both stated honestly.* (a) Our shifts are
drawn from `[250, T−250]`, not from all `T` positions, to keep shifted
pairs away from short-run dependence. That restriction removes the exact
invariance of the shift group, so the result is approximate, not exact.
(b) Under dependence between `E` and `Y`, the shifted statistics no longer
have the null distribution, and the test is valid only to the extent that
the shift destroys the dependence. We have no closed-form bound for this;
it is a heuristic, checked by the simulations (§4) and the null panels
(§6.3).

*Proposition 2 (pooled null: approximate, with a sketch).* Suppose the
standardised null of each edge `e` is `G_e = G + δ_e` with `sup_x |δ_e(x)| ≤ η`
for a common `G`, and let the leave-one-out moments have error `O_p(P^{−1/2})`.
Then, under the independence conditions of Proposition 1, each pooled
p-value satisfies `|P(p̃_e ≤ α) − α| ≤ 2η + O(P^{−1/2})`. This is a sketch
for a single edge.

*What we do not claim.* We prove no FDR statement for Benjamini–Hochberg
applied to pooled p-values. Errors across the `N(N−1)` edges are dependent,
and their effect on the BH threshold is not controlled by the single-edge
bound. FDR control is therefore approximate, and we verify it empirically:
FDR of 1–3% in the 12-industry simulation (§4), and zero false edges in the
435-firm null panels (§6.1).

*What the propositions say in practice.* The 2η term is the case for
caution: pooling fails if edges have very different null shapes, for
instance firms with few events. The `O(P^{−1/2})` term is why the
leave-one-out draws matter, and why more shifts (1,999 rather than 199)
were used for the headline result.

**Multiplicity.** Edge p-values are dependent, since edges share sources
and targets. Benjamini–Hochberg is guaranteed under positive regression
dependence (Benjamini & Yekutieli, 2001), which we do not prove holds
here. Its FDR control is again verified by simulation (FDR 1–3%, §4).

### 2.5 Benchmarks

| Method | Measures | Reference |
|---|---|---|
| Linear Granger (HC1) | mean lead-lag, controlling own lag and market | Granger (1969) |
| Granger causality in risk | lag-1 correlation of exceedance indicators, asymptotic p | Hong, Liu & Wang (2009) |
| Exceedance, same inference | the HLW statistic run through §2.2–2.3 | — |
| Diebold–Yilmaz | generalised FEVD connectedness, VAR(1), H = 10, top-k edges | Diebold & Yilmaz (2012, 2014) |

## 3. Data

* **Industries:** daily value-weighted Fama–French 12- and 49-industry
  portfolios (36 of the 49 have complete histories) and the market
  (Mkt−RF + RF), March 1927 to October 2026, 26,150 trading days, from
  Kenneth French's data library.
* **Firms:** Bloomberg daily closes for 500 S&P 500 constituents
  (2015–2024), with top suppliers, top customers and top 20 holders.
  - *Trading days:* the workbook stores calendar days with forward-filled
    weekends, so returns use NYSE trading days from the French market file.
  - *Exclusions:* 435 firms have complete data and no stale-price runs.
    SMCI is excluded for 349 identical consecutive closes during its
    2018–2019 Nasdaq delisting. Before that exclusion, its standardised
    returns reached about 10⁶ SD and inflated every firm-level null.
  - *Links:* 814 in-sample supplier → customer pairs.
  - *Not redistributed:* the workbook is proprietary licensed data, sourced
    via Bloomberg Terminal and the Bloomberg Data License program through a
    Hedge Fund's license, and redistribution to third parties is prohibited
    under the Bloomberg terms of use. It is therefore not in the repository,
    and the firm-level scripts cannot be rerun without it (README, "Data
    Access"). Their outputs are committed, with no link flags.

## 4. Simulation study (12 industries)

**Design** (`tailnet/simulate.py`): 12 industries with GARCH(1,1)-t₅
market and idiosyncratic processes sharing a persistent common volatility
factor. Planted edges, each triggered by the source's idiosyncratic 5%
crash:
- 8 *tail* edges: B's next-day shock is scaled by κ = 2.5 (1.8 in the
  "weak" scenario);
- 8 *mean* edges: a 0.6 SD downward shift;
- 2 *market* sources: tomorrow's market falls one SD. These are not
  direct edges.

The "sector" scenarios add two latent GARCH sector factors, each loading
on 4 industries. Panels have T = 4,000 or 12,000 days, with 100
replications per cell; methods are scored on the direct network
(`results/simulation/summary.csv`, Figures 1–2).

**FDR.** Each cell shows T = 4,000 / 12,000.

| method | baseline | no common vol | weak tail | sector factors |
|---|---|---|---|---|
| **ΔES, two-way, pooled LOO null** | **.017 / .011** | **.015 / .013** | **.014 / .014** | **.028 / .029** |
| ΔES, two-way, normal-approx p | .059 / .021 | .045 / .023 | .063 / .028 | .071 / .051 |
| ΔES, two-way, iid permutations | .014 / .011 | .018 / .011 | .007 / .013 | .031 / .030 |
| ΔES, two-way, 2 PC factors removed | .055 / .071 | .078 / .090 | .038 / .067 | .029 / .040 |
| ΔES, EWMA only (one-way) | .277 / .586 | .103 / .190 | .318 / .622 | .394 / .652 |
| ΔES, raw returns | .653 / .855 | .077 / .094 | .614 / .847 | .656 / .834 |
| Exceedance, same inference | .022 / .011 | .019 / .019 | .006 / .004 | .033 / .030 |
| Granger in risk, asymptotic p | .046 / .022 | .038 / .029 | .038 / .016 | .058 / .043 |
| Linear Granger | .043 / .042 | .048 / .044 | .045 / .058 | .069 / .140 |
| Diebold–Yilmaz top-k (oracle k) | .603 / .469 | .518 / .438 | .601 / .482 | .878 / .876 |

**Power on tail edges**, T = 4,000 / 12,000:

| method | baseline | weak tail | sector factors |
|---|---|---|---|
| ΔES (proposed) | .69 / .99 | .19 / .79 | .75 / .99 |
| Exceedance, same inference | .66 / .98 | .21 / .72 | .70 / .98 |
| Granger in risk, asymptotic p | .76 / .99 | .30 / .78 | .80 / .99 |
| ΔES, 2 PC factors removed | .33 / .71 | .09 / .44 | .30 / .81 |

Mean-shift and linear Granger reach at most .05 and .01; Diebold–Yilmaz
reaches .09–.15. **Power on mean edges** (baseline): ΔES .13 / .67, linear
Granger .51 / .97, mean shift .79 / 1.00.

**Pure null** (no spillovers, common volatility on): probability of any
false edge, which here equals the FDR, and mean false edges out of 132.
Each cell shows T = 4,000 / 12,000.

| method | P(≥1 false edge) | mean false edges | with sector factors: P(≥1) |
|---|---|---|---|
| **ΔES, pooled LOO null** | **.04 / .02** | **.05 / .02** | **.06 / .06** |
| ΔES, normal-approx p | .27 / .09 | .37 / .11 | .24 / .15 |
| Exceedance, same inference | .04 / .03 | .05 / .04 | .01 / .05 |
| Granger in risk, asymptotic p | .14 / .07 | .15 / .10 | .13 / .08 |
| EWMA only (one-way) | .76 / .99 | 5.4 / 50.2 | .51 / .95 |
| raw returns | .75 / 1.00 | 12.0 / 87.5 | .83 / 1.00 |

**Readings:**
1. **Filtering dominates.** Without the cross-sectional scale the FDR
   *rises* with sample size (0.28 → 0.59), the signature of bias. This is
   the network analogue of Forbes & Rigobon's (2002) point that
   heteroskedasticity alone creates apparent contagion.
2. **Inference matters next.** The normal approximation multiplies null
   false edges five- to sevenfold, and HLW's asymptotic p-values
   over-select at T = 4,000. Both problems disappear under the pooled null.
3. **The statistic matters least.** ΔES and the exceedance statistic are
   within a few points of each other on every row. Both see tail edges
   that mean-based tests miss, and both trade away mean-edge power.
4. **Sector factors are a mild confounder in this design.** With sector
   factors and no spillovers, the false-network rate stays at 0.06.
   Removing two PC factors costs half the power and does not lower the FDR
   here, so with 12 assets factor removal is a robustness check, not a
   default.
5. **Circular and iid permutations agree here** (FDR within 0.007). After
   two-way standardisation, events in this design are close to serially
   independent. The circular scheme is kept for real data, where crash
   clustering is stronger.

![Simulation](figures/fig1_simulation.png)

## 5. Industry networks, 1927–2026

### 5.1 Full sample (`results/empirical/`, Figure 3)

| | 12 industries | 36 industries |
|---|---|---|
| ΔES direct edges | **0** / 132 | **8** / 1,260 |
| ΔES total edges | 5 | 0 |
| Exceedance, same inference (direct) | 1 | 11 (3 shared with ΔES) |
| Granger in risk, asymptotic p | 1 | 52 |
| Linear Granger | 42 | 268 |
| Diebold–Yilmaz connectedness of idiosyncratic residuals | 5.4% | 10.6% |

* All five 12-industry total edges start at **Business Equipment**
  (tech) and run through the market. There are no direct edges.
* The 8 direct edges among 36 industries are Beer → Food, Chemicals →
  Machinery, Steel → Mines, Mines → Steel, Textiles → Business Services,
  Business Services → Real Estate, Retail → Telecom and Meals → Finance.
  Two of them (Mines → Steel, Retail → Telecom) have no linear Granger
  counterpart.
* Linear Granger's hundreds of edges are mostly mean lead-lag, a known
  consequence of nonsynchronous trading in portfolio returns (Lo &
  MacKinlay, 1990).

### 5.2 Latent-factor robustness (`factor_robustness.csv`)

| PC factors removed (beyond market) | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 36 industries: direct edges | 8 | 5 | 3 | **0** | 1 | 0 |
| of which also found with 0 factors removed | 8 | 4 | 2 | 0 | 1 | 0 |

After three latent factors are removed, none of the eight industry edges
survives. There are two readings, and the data cannot fully separate them:
- **Shared sector factors.** The edges are same-day sector co-movement whose
  volatility clusters, not transmission. The Steel ⇄ Mines pair, the most
  "economic-looking" edge, would then reflect a common metals factor.
- **Lost power.** Removing factors also removes signal. In the 12-industry
  simulation, taking out two factors cut tail-edge power roughly in half
  (0.75 → 0.30 with sector factors; §4), so some genuine edges could drop
  below the BH threshold.

The steady decline (8, 5, 3, 0) is consistent with either reading. What it
does show is that none of these edges is robust enough to treat as
established transmission.

With only 12 industries, removing four factors *creates* 11 unrelated
edges. Taking 4 of 12 dimensions out of a cross-section leaves strong
mechanical dependence in the residuals, so that column is not
interpretable.

### 5.3 Through time and out of sample (Figures 4–5)

* **Rolling 10-year windows (91):** the direct network is empty in 84 and
  never exceeds 1.5% density, and the total network is empty in all 91.
  Over the same windows, Diebold–Yilmaz connectedness of total
  standardised returns is 77–88%. Shared *variance* is pervasive; directed
  next-day *crash* transmission is not.
* **Out of sample** (learn on 1927–1999, test on 2000–2026, 36 industries):
  - The pre-2000 direct network has only 2 edges, and neither replicates.
    The test period itself has no edges.
  - Adding the network to VaR forecasts raises 1% tick loss by 0.018%
    (Diebold–Mariano p = 0.0035). That is still inside the 95% range of
    500 same-size random networks (−0.026% to +0.010%), so it is
    indistinguishable from chance.
  - Replication rates carry Wilson intervals; with 1–11 edges they span
    most of [0, 0.8]. Only the HLW asymptotic network (48 edges, 0.17,
    interval 0.09–0.30) replicates clearly above the 0.055 base rate, and
    it does not improve VaR (p = 0.17).

## 6. Firms and supply chains, 2015–2024

### 6.1 What can the firm-level test detect? (`scripts/run_firm_power.py`, Figure 7)

The simulation mirrors the real panel: about 435 GARCH-t series, 2,455
days, about 123 events per firm and common volatility. Tail spillovers of
strength κ are planted on a share π of the "linked" pairs. The power grid
below uses 436 firms and 820 linked pairs, the sizes before the SMCI
exclusion. The null-size check uses the final 435 firms and 814 pairs.
There are 6 replications per cell.

| κ (π = 1) | 1.0 | 1.25 | 1.5 | 2.0 | 2.5 |
|---|---|---|---|---|---|
| true ΔES on transmitting pairs (SD) | 0 | 0.17 | 0.38 | 0.78 | 1.08 |
| **grouped contrast**: rejection rate | 0.17 | **1.00** | **1.00** | **1.00** | **1.00** |
| **edge-level** BH power | — | 0.00 | 0.00 | 0.09 | 0.28 |
| false edges per panel | 0 | 0 | 0 | 5.5 | 14 |

* **Edge-by-edge discovery is badly underpowered at firm scale.** A pair
  needs a ΔES near 1 SD to have even a one-in-four chance of
  detection. A result of "no significant firm edges" therefore does not
  show that contagion is rare.
* **Grouped contrasts are powerful.** They detect effects in every
  replication down to ΔES = 0.17, and also when only 10% of linked pairs
  transmit (κ = 2.5, π = 0.1). Their false-positive rate, from 120
  separate null panels at the real size (435 firms, 814 pairs), is 6.7%
  (SE 2.3%), consistent with the nominal 5%, and the null p-values are
  uniform (Kolmogorov–Smirnov p = 0.52).
* Under the null, the leave-one-out pooled null finds **0** false edges;
  in-sample standardisation found 6.8 per panel.

### 6.2 Empirical results (`results/firm_level/`, Figure 6)

Each linked group's mean ΔES is compared with unlinked pairs in the same
decile of same-day idiosyncratic co-movement, because linked firms
co-move more. Inference uses 199 circular shifts. Results are shown
without and with 5 latent factors removed (`results/firm_level_pca5/`).

| contrast (direct network) | estimate (SD) | z | one-sided p (1,999 shifts) | with 5 factors removed: z (p) |
|---|---|---|---|---|
| **upstream: customer crash → supplier** | **+0.033** | **2.50** | **0.0045** | **2.66 (0.0035)** |
| downstream: supplier crash → customer | +0.005 | 0.31 | 0.38 | 0.43 (0.33) |
| common ownership (top vs bottom quintile) | +0.004 | 1.22 | 0.11 | −1.32 (0.91) |

These come from `scripts/run_firm_robustness.py`, which evaluates the
contrasts on the fly and can afford 1,999 shifts. The 199-shift main run
gave p ≤ 0.005 for upstream, which is the smallest value 199 shifts can
produce, hence the rerun.

* **Upstream tail propagation: a confirmation, not a discovery.** That a
  customer's distress hurts its suppliers is established.
  - Suppliers' stock prices fall when a major customer files for
    bankruptcy or enters distress (Hertzel, Li, Officer & Rodgers, 2008).
  - Customer bankruptcies raise suppliers' and creditors' CDS spreads and
    lower their stock prices (Jorion & Zhang, 2009).
  - Suppliers react to customers' earnings news (Pandit, Wasley & Zach,
    2011).
  - Customer returns predict supplier returns (Cohen & Frazzini, 2008),
    and the same holds across supply-chain-linked industries (Menzly &
    Ozbas, 2010).
  - Daily extreme losses of customers raise suppliers' extreme-loss
    probability on the following day (Berger & Gençay, 2020), and
    stock-price crashes spread from customers to suppliers, with effects
    lasting up to two weeks (Qiu, Xu, Yeung & Zeng, 2024).

  What this project adds is a test under four conditions that the closest
  prior work did not impose together. Berger & Gençay (2020) already use
  daily tail events, so the difference is not the event type. The
  differences are (i) a common-volatility filter, (ii) comparison with
  unlinked pairs matched on same-day co-movement, (iii) removal of up to
  five latent factors, and (iv) calibrated circular-shift permutation
  inference. §6.4 shows that these conditions change the answer: the raw
  supplier-doubling that Berger & Gençay report appears for unlinked pairs
  as well. The effect that survives is about 3% of an SD of ES. It survives a Bonferroni correction
  across the three contrasts (3 × 0.0045 = 0.014) and every robustness
  variant (§6.3), and it is small enough that no individual pair is
  significant (§6.1). Its direction is opposite to the real-side
  propagation of production disruptions, which runs downstream from
  suppliers to customers (Barrot & Sauvagnat, 2016; Carvalho et al., 2021).
  Qiu et al. (2024) document customer-to-supplier crash spread, which agrees
  in direction with our upstream result.
  Financial markets, in contrast, appear to price a customer's distress
  into its suppliers' tails.
* **No downstream effect.** The 95% upper bound is 0.005 + 1.645 × 0.014
  = **0.027 SD**.
* In the *total* network (including tomorrow's market move) the upstream
  contrast is positive but not significant (z = 0.76), and it reaches
  p = 0.04 after factor removal.
* **Edge discovery:** with the pooled null there are 0 direct and 0 total
  edges out of 188,790. The normal approximation reports 1,074 and 653.
  *Consistency check:* three held-out permutation draws, treated as
  observed data, give 0 edges under the pooled null and 322–637 (direct)
  or 234–527 (total) under the normal approximation. A held-out draw is
  exchangeable with the null pool by construction, so this checks
  internal consistency only. The independent validation is the
  simulation in §6.1.

### 6.3 Robustness of the upstream result (`results/firm_level/robustness.csv`)

An earlier version of this analysis, before the stale-price exclusion and
the leave-one-out calibration, put the upstream contrast at z = −0.38. That
run's null was dominated by one corrupted series (§3). Because the finding
is the headline, it is checked along every dimension we could vary:

| variant | upstream ΔES (SD) | z | one-sided p | drop-one-customer: z range (largest p) | downstream z |
|---|---|---|---|---|---|
| baseline (crash = bottom 5%, ES 20%) | 0.033 | 2.50 | 0.0045 | 2.27–2.78 (0.009) | 0.31 |
| 5 latent factors removed | 0.031 | 2.66 | 0.0035 | 2.30–2.99 (0.014) | 0.43 |
| crash cutoff 2.5% | 0.038 | 2.09 | 0.016 | 1.81–2.30 (0.034) | 0.07 |
| crash cutoff 10% | 0.019 | 1.95 | 0.027 | 1.74–2.19 (0.046) | 0.34 |
| ES level 10% | 0.056 | 2.66 | 0.004 | 2.47–2.98 (0.007) | −0.28 |
| ES level 30% | 0.024 | 2.30 | 0.009 | 2.03–2.60 (0.021) | 0.54 |

The baseline and factor-removed rows use 1,999 shifts; the others use 999.
"Drop-one" removes, in turn, each of the 10 customers with the most
supplier links (Amazon 34, Walmart 26, CDW 23, Apple 16, Microsoft 15,
Costco 15, McKesson 14, Alphabet 13, Lowe's 13, Cencora 13).

* **The upstream effect is positive and significant at 5% in all 66
  specifications** (6 variants × 11 samples). It grows deeper in the tail
  (ES 10%: 0.056 SD) and weaker with a looser crash definition (10%
  cutoff: 0.019 SD), which is the pattern a genuine tail effect should
  show.
* **No single customer drives it.** Dropping Amazon, Walmart or any other
  top customer moves z by at most about 0.3 in the baseline.
* **Downstream stays null in every variant** (z between −0.28 and 0.54).
* **Common ownership is not robust.** It is significant only at the 2.5%
  cutoff (p = 0.025) and reverses sign after factor removal.

**Size of the grouped test.** In 120 pure-null panels at the real panel
size, the test rejects at 5% in 6.7% of panels (SE 2.3%), and its p-values
are uniform (KS p = 0.52; `results/simulation/firm_power_null_contrast.csv`).
The upstream z of 2.5 is therefore not explained by an over-sized test.

### 6.4 Comparison with Berger & Gençay (2020): what the doubling is made of

Berger & Gençay (2020) report that when a customer suffers an extreme
daily loss, the probability that a supplier suffers an extreme loss the
next day roughly doubles. Their measure conditions on a VaR built from
conditional volatility, so it already contains a volatility filter. We
compute a *raw-return analogue* of their measure (the exceedance statistic
of Hong, Liu & Wang, 2009, on raw returns) and then add filters one at a
time. The hit rate is compared with a 5% base, so a ratio of 2 means the
doubling (`results/firm_level/berger_gencay_comparison.csv`, 999 shifts each).

| specification | supplier hit rate after customer extreme loss: linked | controls | linked excess (z, one-sided p) |
|---|---|---|---|
| raw returns (analogue), matched controls | 9.8% (×1.97) | 10.5% (×2.10) | −0.0067 (z = −4.10, p > 0.99) |
| raw returns (analogue), unmatched controls | 9.8% (×1.97) | 10.1% (×2.02) | −0.0025 (z = −1.66, p = 0.955) |
| EWMA volatility filter only, matched controls | 6.4% (×1.27) | 6.1% (×1.22) | +0.0025 (z = 2.38, p = 0.011) |
| EWMA volatility filter only, unmatched controls | 6.4% (×1.27) | 6.0% (×1.20) | +0.0036 (z = 3.50, p = 0.001) |
| **EWMA + cross-sectional scale (ours), matched controls** | **5.5% (×1.10)** | **5.2% (×1.05)** | **+0.0025 (z = 2.61, p = 0.005)** |
| EWMA + cross-sectional scale, unmatched controls | 5.5% (×1.10) | 5.1% (×1.02) | +0.0037 (z = 4.02, p = 0.001) |

Figure 8 plots the same comparison. Reading the table:

1. **The doubling is generic.** In the raw-return analogue, the supplier
   hit rate after a customer's extreme loss is about 10% for linked pairs
   and 10–10.5% for unlinked pairs. Whatever doubles the probability is
   common to all pairs, and the most plausible source is market-wide stress
   and volatility clustering, not supply-chain transmission.
2. **Volatility filtering removes most of the doubling for every pair.**
   With the EWMA filter alone, the hit rate for linked pairs falls from about
   10% to 6.4% (×1.27), and for controls from about 10% to 6.1% (×1.22). A
   link-specific excess of about 0.25 percentage points survives the EWMA
   filter alone (z = 2.4 matched).
3. **The cross-sectional scale changes the answer only a little.** Adding
   it moves the matched z from 2.38 to 2.61. Its role is network-level
   false-edge control (§4), not this result. We report the two-way number
   because it is the one used everywhere else in the paper.
4. **Matching shrinks the excess, and we keep the stricter number.** Matching
   controls on co-movement reduces the unmatched excess (z = 4.0 with the
   two-way filter; z = 3.5 with EWMA only) to the matched values (z = 2.6 and
   2.4). Part of the unmatched excess is therefore common co-movement, which
   the matching removes.
5. **The HLW exceedance statistic and the dES statistic agree.** The filtered
   dES contrast is significant (§6.2–6.3), so the upstream conclusion does not
   depend on which statistic is used.

**The significantly negative raw contrasts (z = −4.1 and −5.7).** These are
significant, and we have not identified their cause. We checked the two
obvious candidates. Linked firms are only slightly more volatile than the
rest (median daily SD 1.86% against 1.79%), and their market betas are only
slightly higher (median 0.97 against 0.94). Neither difference is large
enough to produce z = −4, so volatility and beta alone do not explain the
sign. Raw tail measures are dominated by market-wide days, and the matched
controls were chosen on filtered co-movement, not on raw exposure, so the
raw contrasts compare pairs that differ in ways we have not isolated. We
therefore rely on the filtered results for inference, and report the raw
negative contrasts as a significant finding with an open mechanism.

*Caveat on comparability.* Berger & Gençay condition on customers' losses
beyond their own VaR, which is a conditional-volatility measure. Our raw
analogue conditions on customers' 5% tail days, and our filtered events are
idiosyncratic 5% tail days. The table compares the same measure under
different filters, not the same data as their paper.

## 7. Discussion

Over a century of industry returns and a decade of firm returns, the
pattern is consistent:
- What standard tools call tail contagion is mostly **common volatility,
  mean lead-lag, or tail-inaccurate p-values**.
- What survives correct filtering and inference among industries looks
  like **shared sector factors**, and it does not persist.
- Among firms, the one channel that survives is **upstream** (customer to
  supplier), the channel earlier event studies of customer distress had
  already found. Its daily-tail size depends on the filter: the raw-return
  analogue of the Berger & Gençay supplier doubling is generic, and the
  link-specific part is about 0.25 percentage points after filtering and
  matching (§6.4). It is small, and only a pooled test can see it.

The methodological lesson is that for network-scale tail inference,
filtering and calibration matter more than the choice of tail statistic.

## 8. Limitations

* **Horizon.** Only next-day transmission is tested. Slower contagion,
  and same-day spillovers (which daily data cannot separate from common
  shocks), are out of scope.
* **Look-ahead in links.** The Bloomberg links and constituent list are
  recent single snapshots applied to 2015–2024. This look-ahead and
  survivorship bias the test *toward* finding link effects, so the upstream
  result should be re-checked with point-in-time links before it is taken
  as established.
* **Fragility history.** The upstream contrast changed sign between versions
  of this analysis, because of one corrupted series (§3, §6.3). The
  robustness table addresses this, but the result rests on a single decade
  of data.
* **Small industry networks.** With 2–8 edges, out-of-sample replication
  rates are uninformative; their intervals are reported for that reason.
* **Choices.** Events are bottom-5% idiosyncratic days and spillovers use
  20% ES. Other choices are possible; the code exposes both parameters.
* **Common-volatility scale.** The median assumes fewer than half of the
  targets are hit on any day, which holds in all designs here.
* **Power-study replications.** The power grid uses 6 replications per
  cell, so its rejection rates are coarse, although the contrast between
  edge-level and grouped power is unambiguous. That grid was run at 436
  firms and 820 linked pairs, before the SMCI exclusion; the real panel has
  435 and 814, and the difference is immaterial. The grouped test's size is
  checked separately with 120 null panels at 435 / 814.

## 9. Related work

Tail and distributional Granger causality have been studied through:
- VaR-exceedance tests (Hong, Liu & Wang, 2009);
- kernel tests of causality in distribution (Candelon & Tokpavi, 2016);
- tail-event networks (Härdle, Wang & Yu, 2016; Mazzarisi et al., 2020);
- CoVaR and CoES (Adrian & Brunnermeier, 2016);
- an entropic-optimal-transport distributional Granger test (Wang, 2026).

Connectedness networks follow Billio et al. (2012) and Diebold & Yilmaz
(2012, 2014).

**Common volatility.** Heteroskedasticity-induced spurious contagion is
Forbes & Rigobon (2002). The common factor in idiosyncratic volatility is
documented by Connor, Korajczyk & Linton (2006) and Herskovic, Kelly,
Lustig & Van Nieuwerburgh (2016).

**Supply chains.**
- Distress propagation from customers to suppliers: Hertzel et al.
  (2008); Jorion & Zhang (2009).
- Daily tail-event spillovers along customer–supplier links: Berger &
  Gençay (2020).
- Crash spillovers along the supply chain: Qiu, Xu, Yeung & Zeng (2024).
- Information transfer along supply chains: Pandit, Wasley & Zach (2011).
- Return predictability along economic links: Cohen & Frazzini (2008);
  Menzly & Ozbas (2010).
- Real-side propagation through production networks: Barrot & Sauvagnat
  (2016); Carvalho, Nirei, Saito & Tahbaz-Salehi (2021).

**Inference.** The general permutation logic for time series under
stationarity follows Chernozhukov, Wüthrich & Zhu (2021), who develop it
for synthetic controls; the circular-shift adaptation is ours. Pooled permutation and empirical
nulls are Tusher, Tibshirani & Chu (2001) and Efron (2004). BH under
dependence is Benjamini & Yekutieli (2001).

The contributions here are:
1. the cross-sectional volatility standardisation for tail-network
   inference;
2. the leave-one-out pooled circular-shift null, with its validity
   conditions (§2.4) and its validation at firm scale;
3. the power analysis showing why edge-level discovery cannot settle the
   firm-level question;
4. a decomposition of the Berger & Gençay (2020) supplier-doubling result
   into a generic component and a smaller link-specific component under
   filtering and matched controls.

The literature search behind these claims was targeted, not exhaustive.

## Figures

| | |
|---|---|
| ![](figures/fig1_simulation.png) **Fig. 1** Simulation: FDR and power | ![](figures/fig2_pure_null.png) **Fig. 2** False edges under the pure null |
| ![](figures/fig3_industry_networks.png) **Fig. 3** Industry tail networks | ![](figures/fig4_rolling.png) **Fig. 4** Rolling density vs DY connectedness |
| ![](figures/fig5_out_of_sample.png) **Fig. 5** Out-of-sample replication and VaR | ![](figures/fig6_firm_level.png) **Fig. 6** Firm-level contrasts and edge counts |
| ![](figures/fig7_firm_power.png) **Fig. 7** Firm-scale power | ![](figures/fig8_berger_gencay.png) **Fig. 8** Supplier doubling: generic vs link-specific |

## Reproducing

```bash
uv sync --dev && uv run pytest -q
uv run python scripts/run_simulation.py --reps 100            # ~10 min on 10 cores
uv run python scripts/run_firm_power.py --reps 6 --perms 99   # ~10 min
uv run python scripts/run_empirical.py                        # downloads French data on first run
uv run python scripts/run_firm_level.py --perms 199           # needs the Bloomberg workbook (not included)
uv run python scripts/run_firm_level.py --perms 199 --pca 5
uv run python scripts/make_figures.py
```

## References

- Berger, T., & Gençay, R. (2020). Volatility spillover along the supply chains: A network analysis on economic links. *Journal of Risk*, 22(5). (Page numbers not verified.)
- Qiu, B., Xu, F., Yeung, A. C. L., & Zeng, C. (2024). Contagious stock price crashes along the supply chain. *Production and Operations Management*, 33(8), 1679–1699. doi:10.1177/10591478241254854.
- Adrian, T., & Brunnermeier, M. K. (2016). CoVaR. *American Economic Review*, 106(7), 1705–1741.
- Barrot, J.-N., & Sauvagnat, J. (2016). Input specificity and the propagation of idiosyncratic shocks in production networks. *Quarterly Journal of Economics*, 131(3), 1543–1592.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B*, 57(1), 289–300.
- Benjamini, Y., & Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. *Annals of Statistics*, 29(4), 1165–1188.
- Billio, M., Getmansky, M., Lo, A. W., & Pelizzon, L. (2012). Econometric measures of connectedness and systemic risk in the finance and insurance sectors. *Journal of Financial Economics*, 104(3), 535–559.
- Candelon, B., & Tokpavi, S. (2016). A nonparametric test for Granger causality in distribution with application to financial contagion. *Journal of Business & Economic Statistics*, 34(2), 240–253.
- Carvalho, V. M., Nirei, M., Saito, Y. U., & Tahbaz-Salehi, A. (2021). Supply chain disruptions: Evidence from the Great East Japan Earthquake. *Quarterly Journal of Economics*, 136(2), 1255–1321.
- Chernozhukov, V., Wüthrich, K., & Zhu, Y. (2021). An exact and robust conformal inference method for counterfactual and synthetic controls. *JASA*, 116(536), 1849–1864. (Cited for the general permutation logic only; the circular-shift test is not a result of this paper.)
- Cohen, L., & Frazzini, A. (2008). Economic links and predictable returns. *Journal of Finance*, 63(4), 1977–2011.
- Connor, G., Korajczyk, R. A., & Linton, O. (2006). The common and specific components of dynamic volatility. *Journal of Econometrics*, 132(1), 231–255.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Diebold, F. X., & Yilmaz, K. (2012). Better to give than to receive: Predictive directional measurement of volatility spillovers. *International Journal of Forecasting*, 28(1), 57–66.
- Diebold, F. X., & Yilmaz, K. (2014). On the network topology of variance decompositions: Measuring the connectedness of financial firms. *Journal of Econometrics*, 182(1), 119–134.
- Efron, B. (2004). Large-scale simultaneous hypothesis testing: The choice of a null hypothesis. *JASA*, 99(465), 96–104.
- Forbes, K. J., & Rigobon, R. (2002). No contagion, only interdependence: Measuring stock market comovements. *Journal of Finance*, 57(5), 2223–2261.
- French, K. R. Data Library. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. *Econometrica*, 37(3), 424–438.
- Härdle, W. K., Wang, W., & Yu, L. (2016). TENET: Tail-Event driven NETwork risk. *Journal of Econometrics*, 192(2), 499–513.
- Herskovic, B., Kelly, B., Lustig, H., & Van Nieuwerburgh, S. (2016). The common factor in idiosyncratic volatility: Quantitative asset pricing implications. *Journal of Financial Economics*, 119(2), 249–283.
- Hertzel, M. G., Li, Z., Officer, M. S., & Rodgers, K. J. (2008). Inter-firm linkages and the wealth effects of financial distress along the supply chain. *Journal of Financial Economics*, 87(2), 374–387.
- Hong, Y., Liu, Y., & Wang, S. (2009). Granger causality in risk and detection of extreme risk spillover between financial markets. *Journal of Econometrics*, 150(2), 271–287.
- J.P. Morgan/Reuters (1996). *RiskMetrics — Technical Document*, 4th ed.
- Jorion, P., & Zhang, G. (2009). Credit contagion from counterparty risk. *Journal of Finance*, 64(5), 2053–2087.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84.
- Lo, A. W., & MacKinlay, A. C. (1990). An econometric analysis of nonsynchronous trading. *Journal of Econometrics*, 45(1–2), 181–211.
- Mazzarisi, P., Zaoli, S., Campajola, C., & Lillo, F. (2020). Tail Granger causalities and where to find them: Extreme risk spillovers vs. spurious linkages. arXiv:2005.01160.
- Menzly, L., & Ozbas, O. (2010). Market segmentation and cross-predictability of returns. *Journal of Finance*, 65(4), 1555–1580.
- Pandit, S., Wasley, C. E., & Zach, T. (2011). Information externalities along the supply chain: The economic determinants of suppliers' stock price reaction to their major customers' earnings announcements. *Contemporary Accounting Research*, 28(4), 1304–1343.
- Pesaran, H. H., & Shin, Y. (1998). Generalized impulse response analysis in linear multivariate models. *Economics Letters*, 58(1), 17–29.
- Tusher, V. G., Tibshirani, R., & Chu, G. (2001). Significance analysis of microarrays applied to the ionizing radiation response. *PNAS*, 98(9), 5116–5121.
- Wang, T. (2026). Testing distributional Granger causality with entropic optimal transport. *Journal of Time Series Analysis*. doi:10.1111/jtsa.70057.
