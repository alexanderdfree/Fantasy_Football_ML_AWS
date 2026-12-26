# Comparison Against Expert Projection Sources

Under **Accuracy → Models vs experts**, the dashboard grades the model used
to rank players in **Upcoming projections** against independent expert forecasts. It uses the same regular-season
player-weeks and shared scoring components for every source. This replaced
the old static summary on 2026-09-10. The 2025 season informed A/B decisions,
so these results describe a **development-season backtest**.

**September 25, 2026 replay.** On generation `a475355f`, experts led the
served LightGBM on all WR rows. This was the only comparison with a decisive
gap on both metrics. Other eligible rows were inconclusive. See
[ADR-0024](adr/0024-fair-comparison-and-evaluation-cohorts.md#uncertainty-and-winner-rule)
for the intervals and the information available during the backtest.

<a id="reading-the-comparison-tab"></a>

## Reading Models vs experts

The [comparison builder](../src/prediction/comparison.py) selects each cohort
before checking forecast coverage. It scores only the regular-season rows
shared by every included source. The size of the selected cohort and the
number of comparable player-weeks can differ. A missing forecast never
promotes the next player into the cohort.

| Position | Graded experts | Scoring detail |
|---|---|---|
| QB, RB, WR, TE | RotoWire via Sleeper and ESPN | Apply the position's projected components to forecasts and actuals. A WR rushing-only forecast can legitimately score zero on receiving and fumble components. |
| K | ESPN | NFL.com cannot supply the matching field-goal yardage and miss counts. |
| DST | RotoWire via Sleeper and ESPN | Use common defensive components and the yards-allowed tier. Ordinary fantasy totals also include points allowed. |

The pregame depth-chart starters and prior-season elite cohorts use no
graded forecast for selection. Season leaders (top 12 or 30) and the archived
expert reference (RotoWire, ESPN for K) carry no verdict. Weekly leader capture
is a separate ranking diagnostic. NFL.com's offensive archive duplicates
RotoWire and 10 of its 18 weeks in 2025 predate the final injury report.
[Scoring](../src/shared/comparison_scoring.py) treats a provider's all-zero
published stat line as a missing forecast.

[Paired intervals](../src/shared/comparison_uncertainty.py) resample players
with all their weeks together. For each metric, compare the first eligible
model in the [position's ranking chain](../src/contracts/api.py) with the best
expert selected on each draw. A negative gap favors the model. Both 95%
intervals must exclude zero in the same direction to name a winner. The
best-of-four model result provides context only. An inconclusive result
cannot establish equal performance.

**Historical results begin below.** The May and July benchmark tables, the
per-provider studies and the September ESPN summary used different forecast
pools and model generations. Statements about “current” artifacts in the
original findings refer to the dated run in that section. Use ADR-0024 for
decisions about source eligibility today.

## Methodology

The studies below compare weekly fantasy point predictions with industry
projection sources and academic results. The dated tables preserve the
original scoring, model and coverage choices.

The historical runs used the following setup.

- **Training data** covered 2013–2023 for the shared splits, with 2012 as prior-season context. The [kicker dataset](../src/k/config.py) starts in 2015.
- **Validation set:** 2024 NFL season (for hyperparameter tuning and early stopping)
- **Test set:** 2025 NFL season (never fit or early-stopped on, but used to compare model changes during development, so it is a development-season backtest rather than an untouched holdout)
- **Scoring format:** Full PPR (1 point per reception)
- **Primary metric:** MAE (Mean Absolute Error) on total weekly fantasy points
- **Player pools** varied by study. The model benchmark used eligible game rows. Each source-specific study depended on its own match coverage.
- **Historical reconstruction** uses prior games and available context. QB participation serves as a proxy for missing pregame role information. This limits claims about what was known before kickoff.
- **Architectures:** Ridge regression (per-target), Multi-Head NN (shared backbone + per-target heads), Attention NN (per-target heads with per-target attention over player history; opponent-context attention is DST-only since #1175 — QB/RB/WR/TE use single-branch player-history attention), LightGBM (per-target boosted trees). Trained per position (QB, RB, WR, TE, K, DST).

These limitations affect how the results can be interpreted.

- Published 2019–2023 rankings used curated pools such as top-20 QBs, top-50 RBs and WRs, and top-20 TEs. The 2025 model sample includes lower-volume players.
- Most expert accuracy rankings report *relative* rankings (1st, 2nd, 3rd by position) rather than raw MAE values, making direct numerical comparison difficult.
- Scoring format differences (standard vs. half-PPR vs. full PPR) shift absolute point totals and therefore MAE.
- The historical studies include NFL.com, Sleeper/RotoWire, FFToday and ESPN.
  The dashboard grades RotoWire and ESPN, lists the NFL.com exclusion
  and leaves FFToday as an internal benchmark.
- **Training and evaluation answer different questions.** Per-head losses
  depend on the architecture. For example, gated RB/WR/TE attention models
  use a reception hurdle, while the ungated network uses Huber for that head.
  See [method contracts](method_contracts.md#41-srcsharedtrainingpy). MAE
  rewards forecasts near the conditional median. RMSE gives large misses
  more weight and rewards forecasts near the conditional mean. Both are
  useful even when a provider's own training objective is unknown (Gneiting
  2011, Taggart 2022).
- Published thresholds and academic scores give context only. A lower MAE than another study’s RMSE does not show better accuracy.

---

## Our Model Performance

The [2026-05-29 benchmark](../benchmark_history/2026-05-29T11-00-49_9de4d84.json) measured these results on the 2025 season.

| Model | QB MAE | QB R² | RB MAE | RB R² | WR MAE | WR R² | TE MAE | TE R² | K MAE | K R² | DST MAE | DST R² |
|-------|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ridge Regression | 6.539 | 0.273 | 4.502 | 0.360 | 4.779 | 0.312 | 3.726 | 0.316 | **4.008** | **0.018** | 5.203 | 0.044 |
| Multi-Head NN | **6.514** | **0.275** | 4.302 | 0.419 | 4.256 | **0.368** | 3.515 | **0.336** | 4.167 | -0.096 | 5.115 | **0.084** |
| Attention NN | 6.585 | 0.249 | **4.179** | 0.418 | 4.292 | 0.352 | **3.508** | 0.325 | 4.221 | -0.099 | **5.107** | 0.061 |
| LightGBM | 6.693 | 0.242 | 4.195 | **0.425** | **4.238** | 0.361 | 3.595 | 0.317 | 4.133 | -0.051 | 5.271 | 0.016 |
| **Best (MAE)** | NN 6.514 | NN 0.275 | Attn NN 4.179 | LGBM 0.425 | LGBM 4.238 | NN 0.368 | Attn NN 3.508 | NN 0.336 | Ridge 4.008 | Ridge 0.018 | Attn NN 5.107 | NN 0.084 |

> **2026-07-13 update.** After the [QB artifact repair](../todo/expert-gap-investigation-2026-06.md)
> and subsequent retraining, attention-NN QB MAE moved from 6.585 in May
> to **5.791** in the [July 5 benchmark](../benchmark_history/2026-07-05T09-04-24_b8d6c00.json).
> The paired July studies used that later model generation.

**Per-target MAE breakdown** (Attention NN, in native stat units):

| Position | Per-target MAE |
|----------|----------------|
| **QB** | passing_yards: 67.8 yds, rushing_yards: 11.0 yds, passing_tds: 0.89, rushing_tds: 0.25, interceptions: 0.64, fumbles_lost: 0.29 |
| **RB** | rushing_yards: 18.1 yds, receiving_yards: 9.5 yds, receptions: 0.98, rushing_tds: 0.32, receiving_tds: 0.10, fumbles_lost: 0.08 |
| **WR** | receiving_yards: 20.3 yds, receptions: 1.37, receiving_tds: 0.30, fumbles_lost: 0.01 |
| **TE** | receiving_yards: 14.9 yds, receptions: 1.20, receiving_tds: 0.29, fumbles_lost: 0.01 |

For K and DST, see the signed [kicking totals](../src/k/config.py) and the tiered [defensive totals](../src/dst/config.py).

---

## Industry Expert Source Rankings

The following rankings come from Fantasy Football Analytics (FFA), which tracks projection accuracy across major sources using MAE on weekly fantasy points (2019-2023 seasons).

### Expert Accuracy Rankings by Position

| Position | #1 Source (3-year) | #2 Source | #3 Source | Notes |
|----------|-------------------|-----------|-----------|-------|
| **QB** | FantasySharks | FFToday | FFA Average | CBS historically strong over 5-year window |
| **RB** | FFToday | FFA Average | CBS | CBS led the 5-year period; FFToday surged recently |
| **WR** | FFToday | FFA Average | NumberFire | FFToday dominates both 3-year and 5-year windows |
| **TE** | FFToday | NumberFire | FFA Average | NumberFire historically strong |

**FFA Average** (a consensus aggregate of multiple sources) consistently ranks in the top 3 across all positions, demonstrating the power of ensemble approaches --- similar to how our Ridge / NN / Attention NN / LightGBM comparison explores model diversity.

### FantasyPros Consensus

FantasyPros aggregates projections from 40+ expert sources. A 2012 analysis found the consensus explained approximately 67% of variance in actual fantasy points (R² ~ 0.67), outperforming any individual source. This remains the gold standard for expert projections.

### ESPN, Yahoo, CBS Individual Performance

- **ESPN:** Limited public accuracy data (only available for 2019 and 2023 seasons in FFA tracking). Known to systematically underpredict quarterbacks and kickers.
- **Yahoo:** Not prominently featured in multi-year accuracy comparisons. Justin Boone (Yahoo Fantasy) won FantasyPros' 2025 in-season accuracy award.
- **CBS:** Consistently in the top 5 across all positions over 5-year windows; historically the most balanced single source.

---

## NFL.com Head-to-Head Baseline

The retired NFL.com baseline (`90498539e6d6:src/analysis/analysis_nflcom_baseline.py`)
and the archive below predate the source-independence audit. NFL.com remains
display-only. Neither the dashboard nor the research commands grade this source.

The original analysis joined [hvpkod/NFL-Data](https://github.com/hvpkod/NFL-Data)
to [nflverse weekly stats](https://github.com/nflverse/nflverse-data) by
`player_id`, `season` and `week`. The K row compared bucket-scored projections
against field-goal yardage and PAT actuals. These components differ, so the K
gaps below cannot establish a winner. DST had no projections in this archive.

### NFL.com Accuracy on the 2025 Test Season

| Position | n | NFL.com MAE | NFL.com RMSE | NFL.com R² |
|----------|---:|---:|---:|---:|
| **QB** | 664 | 5.713 | 7.607 | 0.321 |
| **RB** | 1,577 | 4.110 | 5.965 | 0.471 |
| **WR** | 2,498 | 3.983 | 5.720 | 0.378 |
| **TE** | 1,281 | 3.390 | 4.991 | 0.331 |
| **K** | 542 | 4.358 | 5.510 | -0.125 |
| **DST** | — | — | — | (no NFL.com data) |

### Side-by-side With Our Model (PPR, 2025)

> **Dated research snapshot.** This table picks the best of four models after the fact and grades NFL.com (now excluded as a stale RotoWire copy) on different rows from the models. It is not a fair scoreboard; see the live Comparison tab's paired intervals.

The model column takes the lowest MAE per position in the [July 5 benchmark](../benchmark_history/2026-07-05T09-04-24_b8d6c00.json).

| Position | Our MAE (best model) | NFL.com MAE | Delta |
|----------|---:|---:|---:|
| **QB** | 5.741 (LightGBM) | 5.713 | ≈ tied (NFL.com by 0.03) |
| **RB** | 4.067 (Attention NN) | 4.110 | ≈ tied (we lead by 0.04) |
| **WR** | 3.973 (Attention NN) | 3.983 | ≈ tied (we lead by 0.01) |
| **TE** | 3.331 (Multi-Head NN) | 3.390 | ≈ tied (we lead by 0.06) |
| **K**  | 3.997 (Ridge) | 4.358 | We lead by 0.36 |
| **DST** | 5.092 (Attention NN) | — | (no NFL.com DST data) |

No position now shows a material MAE gap to NFL.com. QB — for most of this document's history the position where NFL.com led by ~0.8 MAE pts — is within 0.03 after the stale-QB served-artifact fix and the June–July retrains; that old gap was partly a measurement artifact (the pre-regen QB artifacts; see the significance-tested section below) and partly an older model generation. RB/WR/TE sit within ±0.06 (below the run-to-run variance we typically see between benchmark snapshots), and K looked like a clean win only against NFL.com's bucket-scored kicker total, which ADR-0024 excludes as not comparable to our made-yardage and miss targets; the served K model, Ridge, is ahead of ESPN on MAE alone, a statistical tie on the live tab. (The K model keys directly off cached PBP after the `fg_yards_made` schema fix in #227.)

The same-sample significance tests below confirm the eyeball read: QB/RB/WR/TE are all statistical MAE ties against NFL.com (dated: NFL.com offense is no longer graded). The expert edge that *does* survive on current artifacts is not MAE but the boom/bust tail and rank ordering at RB/WR (ΔRMSE + Spearman — see the RotoWire table and [todo/expert-edge-action-plan.md](../todo/expert-edge-action-plan.md)); touchdown variance still dominates QB error for everyone, model and experts alike.

**Caveats:**
- Single test season (2025). 2024 was used for hyperparameter tuning and 2025 for A/B decisions during development, so it is a development-season backtest rather than a clean held-out comparison; the analysis script is multi-season-capable and will pool across years automatically as `TEST_SEASONS` grows.
- NFL.com's archive lists every rostered player: 64–77% of 2025 offense rows are all-zero placeholders, now treated as missing forecasts, not 0.0. Its component forecasts reproduce RotoWire's series, and 10 of 18 2025 weekly files predate the final injury report, so the live comparison no longer grades NFL.com offense.
- The 92.2% NFL.com name-match rate (see the loader logs) drops ~7.8% of NFL.com rows that couldn't be joined to a `gsis_id` — mostly free-agent placeholders ("Alex Hale (K, FA)", etc.).

### Significance-tested head-to-head (`analysis_expert_comparison.py`)

The [paired research script](../src/analysis/analysis_expert_comparison.py)
scores RotoWire, ESPN and the internal FFToday benchmark separately against
the attention NN on each source’s intersection with the model, using shared
components for both forecasts and actuals. Different experts can therefore
have different sample sizes. The tab uses one common sample across its
graded sources. The research output includes the following diagnostics.

- **MAE and RMSE** for each side (see the loss-vs-metric caveat above for why both).
- **Ranking** quality — top-K hit-rate and Spearman ρ — because fantasy is a selection problem and rank metrics are loss-agnostic.
- A **paired significance test** — a player-clustered bootstrap CI on ΔMAE / ΔRMSE (primary) plus a Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction (Diebold & Mariano 1995). This is what separates a real edge from run-to-run noise.

The historical example below used the intersection of model and NFL.com rows, a smaller sample than the baseline table above.

**QB 2025 head-to-head** (n = 663 common player-weeks; model = the served attention NN, scored from the 2026-07-05 predictions-cache snapshot; regenerated 2026-07-13):

| Metric | Model | NFL.com | Δ (model − expert) | 95% CI | DM p |
|--------|---:|---:|---:|:--:|---:|
| MAE | 5.888 | 5.756 | +0.133 | [-0.09, 0.36] | 0.24 |
| RMSE | 7.393 | 7.702 | -0.309 | [-0.67, 0.02] | 0.040 |
| Top-12 hit rate | 0.491 | 0.491 | — | — | — |
| Spearman ρ | 0.530 | 0.536 | — | — | — |

Both QB bootstrap intervals included zero. The RMSE Diebold–Mariano
test gave p = 0.040, but this does not meet the paired two-metric rule. The
earlier QB MAE gap (6.596 vs 5.756, Δ +0.840, DM p = 8.6e-7) involved
[stale serving artifacts and an older fit](../todo/expert-gap-investigation-2026-06.md).
Regeneration and retraining brought full-pool QB MAE to 5.83 in the serving
cache and 5.79 in the July 5 benchmark.

Run `python -m src.analysis.analysis_expert_comparison` to evaluate each
position using a fresh fit with isolated outputs. The report defaults
to PPR and `TEST_SEASONS` and writes
`analysis_output/expert_comparison.json`. Re-running on a later checkout uses
that checkout's recipe and inputs.

### Second expert: Sleeper (RotoWire)

[Sleeper projections](../src/data/expert_sources.py) come from one provider,
RotoWire. Offensive rows use the nflverse `sleeper_id` to `gsis_id` crosswalk.
DST rows use team IDs. K is excluded.

**Capture-time limits.** After dropping placeholders, RotoWire MAE was
**QB 6.21, RB 4.32, WR 4.20, TE 3.57** in the 2025 source check. The
corresponding NFL.com values were 5.71, 4.11, 3.98 and 3.39 on different
samples. Fractional projections such as 1.78 passing TDs for Lamar Jackson in
Week 1 argue against copying final box scores. They cannot establish when
a forecast was captured or whether it was revised. The later source audit
found that NFL.com reproduced RotoWire's series.

The **July 2026 model vs RotoWire study** used the July 5 attention-NN
prediction cache, regenerated July 13. Offense results reflect the intersection
with RotoWire's player pool. At the time, DST used all ten targets including
`special_teams_tds` from `st_td`. The shared comparison now excludes points
allowed. The nominal source ranking in the original interpretation below was
superseded by the September source-independence audit.

| Pos | n | Model MAE | RW MAE | ΔMAE | 95% CI | DM p | ΔRMSE | RMSE DM p |
|-----|---:|---:|---:|---:|:--:|---:|---:|---:|
| QB | 545 | 6.382 | 6.243 | +0.139 | [-0.06, 0.39] | 0.14 | +0.126 | 0.21 |
| RB | 1447 | 4.403 | 4.328 | +0.075 | [-0.07, 0.21] | 0.20 | **+0.231** | **8.4e-4** |
| WR | 2295 | 4.238 | 4.228 | +0.011 | [-0.08, 0.10] | 0.81 | **+0.245** | **5.2e-6** |
| TE | 1165 | 3.547 | 3.611 | -0.063 | [-0.15, 0.03] | 0.17 | +0.068 | 0.25 |
| DST | 544 | 5.092 | 5.133 | -0.041 | [-0.17, 0.10] | 0.49 | -0.006 | 0.92 |

> **Dated research snapshot (2026-07).** The live tab's served-model intervals (2026-09-25 replay) decide one row, WR all rows, for the experts; every other row is a tie, with the served models behind on RMSE alone at RB and TE.

The QB gap between the RotoWire and NFL.com tables (6.24 vs 5.76) is not two experts disagreeing: NFL.com's archive is RotoWire's own series graded on different rows and captured early in 10 of 18 weeks (ADR-0024). On the served artifacts of that date the model **tied RotoWire on MAE at every covered position** — including RB and WR, where earlier revisions of this table (computed against the pre-regen model generation) recorded statistically significant losses (Δ +0.217 / +0.132, p ≤ 0.003; now Δ +0.075 / +0.011, p = 0.20 / 0.81) — and QB now reads the same against both experts (a tie; the old "trails NFL.com, ties RotoWire" split was the stale-QB-artifact era, see above). What survives, and decisively, is RotoWire's **RMSE edge at RB and WR** (Δ +0.23 / +0.25, DM p ≤ 8.4e-4), with Spearman ρ trailing at both (0.715 vs 0.749; 0.620 vs 0.654): a boom/bust-tail + rank-ordering edge, the same shape the multi-season rolling-origin study pinned down and monotone recalibration cannot close ([todo/expert-gap-investigation-2026-06.md](../todo/expert-gap-investigation-2026-06.md) §1a/§3). NFL.com shows the same residual shape at WR (ΔRMSE +0.12, DM p = 0.015, on a WR MAE dead-tie). MAE parity with the ordering gap still open is exactly why the action plan targets RB/WR *ordering*, not calibration.

### ESPN historical comparison (added 2026-09-10)

[The ESPN adapter](../src/data/espn_projections.py) caches one season per
file and bridges athlete IDs through the nflverse `espn_id` crosswalk. DST
uses normalized franchise codes. The study checked 2018–2025 regular-season
weekly forecasts (`statSourceId=1`, `statSplitTypeId=1`). It excluded actuals,
season totals, metadata-only placeholders and incomplete **2023 Week 1**.
Sparse receiving-only RB forecasts remain eligible.

The original study rescored raw stats for all six positions. For K,
[ESPN stat 214](https://github.com/cwendt94/espn-api/blob/master/espn_api/football/constant.py)
supplied made field-goal yardage. Missing yardage excluded a row. The
historical DST results applied tiers to projected points and yards allowed,
counting return touchdowns once. The current comparison excludes the
points-allowed tier.

The following **2025 ESPN results** were measured on source-specific samples. They cannot establish a cross-source winner.

| Position | Matched rows | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| QB | 547 | 6.1134 | 7.5947 | 0.1316 |
| RB | 1,327 | 4.6947 | 6.3443 | 0.4191 |
| WR | 2,189 | 4.3996 | 5.9115 | 0.3524 |
| TE | 1,129 | 3.6536 | 5.1603 | 0.3042 |
| K | 539 | 4.0939 | 5.1317 | 0.0157 |
| DST | 544 | 5.1441 | 6.6202 | 0.0970 |

**Provenance limit:** ESPN does not document immutable kickoff snapshots. Fractional forecasts and substantial forecast errors argue against wholesale box-score substitution in the checked data, but do not prove point-in-time integrity. Missing projections stay missing. The 2023 Week 1 exclusion must remain unless a separately verified archive fills it. The 2018–2021 QB archive contains many tiny backup forecasts, so a naive near-exact-error threshold can mistake that cohort for backfilled actuals.

The retired static summary builder (`90498539e6d6:src/analysis/build_comparison_summary.py`)
wrote per-source statistics and retrospective leader sets. Dashboard grading
uses the published prediction table and matching archived reference. The
[reference builder](../src/scripts/build_evaluation_reference.py) ranks a
single source for each position, ESPN for K and RotoWire for the other five.

The [off-container builder](../src/prediction/build_snapshot.py) checks
provider completeness before publishing a serving generation. Recovery
happens during a new build. Restarting an artifact-only worker will reload
a published snapshot.

### Third expert: FFToday (the ≥2013 archive)

The [FFToday loader](../src/analysis/fftoday_loader.py) reads archived weekly
offense grids dating to 2010. The 2013–2025 study matched 99.0% of 38,275
rows by name to GSIS IDs, including retired players and historical teams.
FFToday omitted fumbles, which the study treated as zero (roughly 0.1 point
per game). K and DST are outside this study. Keep the data **internal to
benchmarking** and out of serving and model features.
See the [source investigation](../todo/new-sources-research-2026-06.md).

The 2026-07-06 backfill screen checked 36,788 joined rows across
13 seasons and four positions. Near-exact matches ranged from 2.5% to 9.4%
against a 30% flag threshold. Residual standard deviation ranged from 5.6
to 9.3 points. No season triggered the check that had detected backfilled
NFL.com data for 2021–2023. This supports historical analysis back to 2013
but cannot verify kickoff-time capture. See the
[research plan](../todo/expert-edge-action-plan.md).

**Full-pool accuracy vs actuals (PPR, 2013–2025 pooled):** MAE **QB 6.13, RB 5.95, WR 7.16, TE 5.02**; signed bias +0.72 / +0.58 / **+2.66** / +0.39. Two reads: FFToday projects a much *deeper* slate than NFL.com/RotoWire (bench-depth rows included), so these levels are **not comparable** to the other experts' pool-specific MAEs — and FFToday systematically **over-projects WR** by ~2.7 pts/game, by far its largest bias.

**Model vs FFToday (PPR, 2025)** (model = production Attention NN, reconstructed from the served artifacts with the Ridge-identity validation passing at Δ=0.0000 per position — re-verified identical from the 2026-07-05 predictions-cache snapshot on 2026-07-13; same-sample inner join on FFToday's covered slate — deeper than RotoWire's, hence the higher model MAEs than the RotoWire table):

| Pos | n | Model MAE | FFT MAE | ΔMAE | 95% CI | DM p |
|-----|---:|---:|---:|---:|:--:|---:|
| QB | 544 | 6.384 | 6.221 | +0.163 | [-0.07, 0.44] | 0.124 |
| RB | 892 | 5.730 | 5.633 | +0.097 | [-0.06, 0.26] | 0.214 |
| WR | 886 | 5.952 | 6.096 | **-0.144** | [-0.36, 0.07] | 0.168 |
| TE | 689 | 4.506 | 4.687 | **-0.181** | **[-0.32, -0.05]** | **0.030** |

**Dated research snapshot (2026-07-06); FFToday is not graded on the live tab.** Against the weakest of the three experts, the model **tied QB and RB** (CIs span zero), **leaned better on WR** (Δ −0.14, not significant), and **beat FFToday on TE** (CI excludes zero, DM p = 0.03, one test among many with no multiplicity correction) — the model's first statistically significant same-sample win over a human expert at a skill position. The expert-strength ordering this implies (NFL.com ≈ RotoWire, which share one projection series, > FFToday) is consistent with the per-expert verdicts above; on the current served artifacts the model sits at MAE parity with NFL.com and RotoWire and ahead of FFToday at TE (with a WR lean), which sharpens the roadmap's focus: the gap left to close is specifically the *stronger* experts' RB/WR tail + ordering edge.

---

## Published Accuracy Thresholds

Fantasy Projection Lab and Fantasy Football Analytics provide general benchmarks for weekly projection quality:

| MAE Range | Interpretation |
|-----------|---------------|
| **< 5.0 pts** | Competitive with professional projection sources |
| **5.0 - 7.0 pts** | Within the range of established projection systems |
| **> 7.0 pts** | Likely adding noise relative to simple baselines |

---

## Academic ML Benchmarks

| Study | Method | Key Result | Reference |
|-------|--------|------------|-----------|
| **Kapania (Stanford CS 229, 2012)** | Ridge, Bayesian Ridge, ElasticNet, Random Forest, Gradient Boosting | R² = 0.53-0.61 across seasons; performance comparable to FantasyData.com | [cs229.stanford.edu](https://cs229.stanford.edu/proj2012/Kapania-FantasyFootballAndMachineLearning.pdf) |
| **Dross (INST 414, 2023)** | k-NN, Linear Regression | RB RMSE: 4.19 (k-NN); WR RMSE: 3.64 (Linear Regression); R² up to 0.59 | [Medium](https://medium.com/inst414-data-science-tech/predicting-nfl-players-fantasy-performance-362f5f1828d3) |
| **Hua et al. (arXiv:2111.02874, 2021)** | Deep Learning + NLP (ESPN text features) | RMSE: 6.78 across positions | [arXiv](https://arxiv.org/pdf/2111.02874) |
| **SMU Data Science Review (2024)** | Ensemble Neural Networks | Improved prediction accuracy over single models for top-12 classification | [SMU Scholar](https://scholar.smu.edu/datasciencereview/vol8/iss2/7/) |
| **Chant (2023)** | Multi-season regression models | R² = 0.53 (1 year), 0.61 (2 years), 0.81 (in-season with 5+ weeks) | [jadenchant.github.io](https://jadenchant.github.io/pages/projects/nfl_fantasy_pt/) |
| **Beal, Norman & Ramchurn (IJCSS, 2020)** | LR / LSTM / RBF / Random Forest (best per position) | Per-game RMSE (FanDuel scoring): QB 6.89, RB 6.07, WR 4.39, TE 4.10, DEF 3.85, K 3.28 | [Southampton ePrints](https://eprints.soton.ac.uk/445995/1/DFS_IJCSS.pdf) |
| **Lutz (arXiv:1505.06918, 2015)** | SVR, Neural Net (QB only) | QB RMSE ≈ 7.8 (standard scoring, top-24 QBs) | [arXiv](https://arxiv.org/abs/1505.06918) |

> **Scoring-format caveat:** these RMSE figures are *context, not a like-for-like target*. Beal et al. and Lutz use FanDuel / standard scoring (not full PPR), and Beal et al.'s per-position models use player-history-only features (narrower inputs than ours), which deflates their WR/TE/K RMSE. Also note many "fantasy RMSE" numbers online are actually MAE, R², normalized error, or win-rate — verify what each measures before citing.

---

## Position-by-Position Analysis

> These figures describe the May 29 benchmark. The industry bands are
> descriptive. In particular, the old comparison with NFL.com K uses
> incompatible scoring components and cannot establish a win.

### Quarterbacks

**Our best MAE: 6.514 (Multi-Head NN)** --- falls within the 5.0-7.0 "established systems" range.

QBs are generally considered the most predictable position due to consistent volume (30+ pass attempts per game), yet our R² is moderate (0.242–0.275 across models). The per-target breakdown reveals why: `passing_tds` and `rushing_tds` carry meaningful per-game volatility (a QB throwing 1 vs. 3 TDs swings the score by 8 fantasy points), and this volatility limits any model's predictive power on a weekly basis. The `passing_yards` head alone accounts for the bulk of fantasy-point variance (MAE 68 yards × 0.04 pts/yd ≈ 2.7 fantasy points).

The cited ESPN text study reported RMSE of 6.78. Its metric differs from
the QB MAE of 6.51 above, so those numbers cannot rank the two methods.

### Running Backs

**Our best MAE: 4.179 (Attention NN)** --- in the "competitive" range (< 5.0), narrowly.

RBs are among the most volatile fantasy positions due to game-script dependence and TD variance, making a sub-5 MAE a solid result. For context:
- The k-NN study reported RB RMSE of 4.19. Compare it with like-for-like RMSE on the same player pool before drawing a conclusion.
- Our best R² of 0.425 (LightGBM) is just under the 0.53–0.61 range reported by Kapania's multi-season Stanford study — but our test set is the full 2025 RB pool, not just starters, which suppresses R² on a noisier denominator.
- Per-target MAE distributes the error: rushing_yards 18.1 yds × 0.1 ≈ 1.8 pts; receiving_yards 9.5 yds × 0.1 ≈ 1.0 pt; receptions 0.98 × 1.0 ≈ 1.0 pt; rushing_tds 0.32 × 6 ≈ 1.9 pts. TDs remain the dominant single source of error in fantasy-point space.

### Wide Receivers

**Our best MAE: 4.238 (LightGBM)** --- competitive (< 5.0), with LightGBM edging the attention NN by ~0.05 MAE points.

WR is a tight race between the trees and the neural models: receiver production has strong route/scheme/coverage dependencies that the attention NN captures via learned attention over player history (opponent-defense signal reaches the WR models only through static `opp_def_*` features for Ridge/LightGBM since #1175 disabled the WR opponent-attention branch), but LightGBM narrowly takes the MAE this run while the Multi-Head and attention NNs stay within ~0.05.
- The academic linear regression benchmark for WRs reported RMSE of 3.64, which is lower but used a curated player pool (top 50 WRs only) and a different season.
- Our best R² of 0.368 (Multi-Head NN) sits within the published WR consistency range (R² ~ 0.30–0.65 depending on methodology).
- Per-target MAE (Attention NN): receiving_yards 20.3 yds × 0.1 ≈ 2.0 pts is the largest contributor; receptions 1.37 × 1.0 (PPR) ≈ 1.4 pts; receiving_tds 0.30 × 6 ≈ 1.8 pts.

### Tight Ends

**Our best MAE: 3.508 (Attention NN)** --- comfortably in the competitive range.

TEs are the lowest-volume offensive skill position and produce the lowest-variance fantasy outputs of QB/RB/WR/TE, which gives the model a structurally easier target — most starting TEs land in a 4–10 point band most weeks. The attention NN narrowly edges LightGBM (3.508 vs 3.595 MAE); per-target the receptions head (1.20 MAE) carries proportionally more of the fantasy-point error than for WR because TE target volume is lower (3–5 targets/game typical).

### Kickers

**Our best MAE: 4.008 (Ridge)** --- in the competitive band, on a position no public benchmark covers carefully.

K is interesting because kicker fantasy production is *highly* opponent/weather/coach dependent — and our model beat NFL.com's bucket-scored kicker total here (4.008 vs 4.358 MAE), a total ADR-0024 now excludes as not comparable; against ESPN's kicker forecast (near-constant field-goal counts, so a weak baseline) the served Ridge is ahead on MAE alone, a statistical tie on the live tab, after the `fg_yards_made` schema fix in #227 restored the FG-distance signal that had been silently dropped from the PBP cache. K's R² hovers near zero across all four models (−0.10 to 0.02); on this position, "low MAE + near-zero R²" is the right operating point — kicker variance week-to-week is too high to extract a meaningful rank-order signal, but absolute prediction error is tight.

### Defense / Special Teams

**Our best MAE: 5.107 (Attention NN)** --- in the 5.0–7.0 "established systems" band.

DST landed via commit `cc0c627` with a 10-target attention model (sacks, INTs, fumble recoveries, fumbles forced, safeties, def TDs, blocked kicks, ST TDs, points allowed, yards allowed) plus a parallel opp-OFFENSE attention branch (PR #223) that conditions defensive predictions on the offense being faced. The Attention NN and the Multi-Head NN (no attention) are effectively tied on DST (5.107 vs 5.115 MAE) — DST signal is structurally simpler than skill-position production, so the attention branch is roughly on par with the plain NN rather than pulling decisively ahead on the current feature set.

---

## Key Findings

> **Original May–July 2026 interpretation.** The September audit supersedes
> the expert ranking and win claims below. The studies counted NFL.com and
> RotoWire separately, used different samples across providers and included
> the incompatible NFL.com K total. Read the [comparison rules](adr/0024-fair-comparison-and-evaluation-cohorts.md)
> before using these results.

1. **The May snapshot placed all six best MAEs below 7.0.** QB and DST were in the 5.0–7.0 range. RB, WR, TE and K fell below 5.0.

2. **The lowest MAE varied by position and run.** In May, the Multi-Head NN led at QB, the Attention NN at RB, TE and DST, LightGBM at WR and Ridge at K. In the July benchmark, LightGBM moved ahead at QB, Attention NN at WR and Multi-Head NN at TE. These retrospective minima do not identify the model selected for a future game.

3. **Dated research snapshot (2026-07-13; it grades NFL.com offense and K, both since excluded).** The live tab's paired intervals (2026-09-25 replay of generation `a475355f`) find every cohort row a statistical tie for the best of four models, while the served models lose WR (all rows) on both metrics and trail the best expert on RMSE alone at RB and TE; the first out-of-sample record (2026 weeks 1–2, pre-kickoff archived forecasts, a session replay not yet committed) has the Attention NN behind RotoWire by +0.26 MAE [+0.10, +0.43] pooled, with the served WR model LightGBM +0.49 and the Attention NN +0.52 at WR. As of that snapshot: **no expert held a significant MAE edge at any position on the then-served artifacts; the experts' surviving edge was the boom/bust tail + rank ordering at RB/WR.** NFL.com, RotoWire (via Sleeper), and FFToday all publish scoring-grade raw projections we can join to actuals. On 2025 (served attention NN, 2026-07-05 predictions-cache snapshot, regenerated 2026-07-13) the paired significance test (player-clustered bootstrap CI + Diebold-Mariano) shows **every ΔMAE CI at QB/RB/WR/TE either spanning zero or favoring the model, against all three experts** — including QB vs NFL.com (Δ +0.133, p = 0.24), where earlier revisions reported a decisive loss (Δ +0.840, p = 8.6e-7) that traced to the pre-regen stale QB serving artifacts ([todo/expert-gap-investigation-2026-06.md](../todo/expert-gap-investigation-2026-06.md) §2/§6), and RB/WR vs RotoWire (Δ +0.075 / +0.011, p = 0.20 / 0.81), previously significant losses from the same era. The only significant MAE separations now run **in the model's favor**: TE vs FFToday (Δ −0.18, DM p = 0.03, CI excluding zero — the model's first significant same-sample win at a skill position) and, more tentatively, K vs NFL.com (Δ −0.165, DM p = 0.04, though the primary bootstrap CI grazes zero on MAE; the RMSE CI does exclude it). The model **ties RotoWire on DST** (Δ −0.04, p = 0.49) — a head-to-head only Sleeper enables. What remains statistically real for the experts is the **RMSE + ordering edge at RB/WR**: vs RotoWire ΔRMSE +0.23 / +0.25 (DM p ≤ 8.4e-4) with Spearman trailing at both, and vs NFL.com ΔRMSE +0.12 at WR (p = 0.015) — the boom/bust-tail + rank-ordering gap the multi-season rolling-origin study replicates every season. Expert strength still orders NFL.com > RotoWire > FFToday. Four historical scripts backed this snapshot, including the retired baseline (`90498539e6d6:src/analysis/analysis_nflcom_baseline.py`) (NFL.com vs actuals), `src/data/expert_sources.py` (RotoWire ingest), `src/analysis/fftoday_loader.py` (FFToday archive ingest, vet-gated), and `src/analysis/analysis_expert_comparison.py` (same-sample model-vs-each-expert with ranking + paired bootstrap / Diebold-Mariano significance).

4. **Other expert sites largely publish relative rankings, not per-game error.** FantasyPros ranks experts 1st/2nd/3rd by position — its "accuracy gap" is converted to z-scores before aggregation, so no raw MAE/RMSE is surfaced. FFA *does* compute the full error suite: its [2013 post](https://fantasyfootballanalytics.net/2013/05/the-best-fantasy-football-projections.html) published raw R²/MAE/RMSE (e.g., NFL.com RMSE 62.47, FantasyPros 45.36), but those are **single-league, full-season totals** (not per-game), and its current per-game MAE/RMSE lives behind the FFA Insider paywall. So a like-for-like *per-game* numeric comparison against those sources isn't possible from free, citable data — though our results fall within the ranges where professional projection systems operate. (DFS/industry sources — 4for4, Establish The Run, Subvertadown, PFF — publish "most accurate" marketing with no citable raw error metric.)

5. **TD variance remains the structural ceiling at QB.** Per-target QB MAE is dominated by `passing_yards` (68 yds = 2.7 fantasy pts) and `passing_tds` (0.89 TDs = 3.5 fantasy pts at 4 pts/TD). The TD head is the single largest contributor and has the lowest R² of any QB target — week-to-week QB TD output is closer to noise than to a learnable signal at this player-pool size.

6. **Acting on the gap:** the sequenced work plan for closing the expert edge — per-position best-ranker head selection (shipped: the NextWeek "rank" sort uses LightGBM for RB/WR), the FFToday third benchmark (shipped: full-archive vet **CLEAN** + the 2025 head-to-head above, 2026-07-06), the B2 PROE/pace RB ordering screen, and the bias-calibration cohort work — lives in [todo/expert-edge-action-plan.md](../todo/expert-edge-action-plan.md).

---

## Sources

1. Fantasy Football Analytics. "Which Fantasy Football Projections Are Most Accurate?" (Dec 2024). https://fantasyfootballanalytics.net/2024/12/which-fantasy-football-projections-are-most-accurate.html
2. FantasyPros. "2025 Fantasy Football Accuracy Scores." https://www.fantasypros.com/nfl/accuracy/
3. Fantasy Projection Lab. "What Makes a Fantasy Projection Accurate: Metrics and Benchmarks." https://fantasyprojectionlab.com/what-makes-a-projection-accurate
4. Kapania, N. "Fantasy Football and Machine Learning." Stanford CS 229 (2012). https://cs229.stanford.edu/proj2012/Kapania-FantasyFootballAndMachineLearning.pdf
5. Hua, R. et al. "Deep Artificial Intelligence for Fantasy Football Language Understanding." arXiv:2111.02874 (2021). https://arxiv.org/pdf/2111.02874
6. Dross, E. "Predicting NFL Players Fantasy Performance." INST 414 (2023). https://medium.com/inst414-data-science-tech/predicting-nfl-players-fantasy-performance-362f5f1828d3
7. "Data Analysis on Predicting the Top 12 Fantasy Football Players by Position." SMU Data Science Review, Vol. 8, No. 2 (2024). https://scholar.smu.edu/datasciencereview/vol8/iss2/7/
8. Chant, J. "NFL Fantasy Point Prediction." (2023). https://jadenchant.github.io/pages/projects/nfl_fantasy_pt/
9. Gneiting, T. "Making and Evaluating Point Forecasts." *Journal of the American Statistical Association* 106(494), 746–762 (2011). https://arxiv.org/abs/0912.0902
10. Taggart, R. J. "Point forecasting and forecast evaluation with generalized Huber loss." *Electronic Journal of Statistics* 16(1), 201–231 (2022). https://arxiv.org/abs/2108.12426
11. Diebold, F. X. & Mariano, R. S. "Comparing Predictive Accuracy." *Journal of Business & Economic Statistics* 13(3), 253–263 (1995). https://www.tandfonline.com/doi/abs/10.1080/07350015.1995.10524599
12. Beal, R., Norman, T. J. & Ramchurn, S. D. "Optimising Daily Fantasy Sports Teams with Artificial Intelligence." *International Journal of Computer Science in Sport* 19(2), 21–35 (2020). https://eprints.soton.ac.uk/445995/1/DFS_IJCSS.pdf
13. Lutz, R. "Fantasy Football Prediction." arXiv:1505.06918 (2015). https://arxiv.org/abs/1505.06918
