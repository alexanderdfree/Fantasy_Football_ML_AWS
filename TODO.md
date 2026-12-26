# Bugs & Potential Issues

Search the [incident index](todo/fixed-archive.md) before reopening a proposal.
The entries below include open questions and the measurements that constrain
them. Check the code, [decision records](docs/ARCHITECTURE.md) and relevant
release before relying on an older run. Use the
[comparison rules](docs/adr/0024-fair-comparison-and-evaluation-cohorts.md)
for new evaluations. Earlier expert comparisons used different cohorts and
source eligibility.

---

## Open
### [PLAN] #1565 held model fixes — per-fix isolation design (recorded, not launched)
- **Design doc:** [todo/audit-model-fix-isolation-2026-09.md](todo/audit-model-fix-isolation-2026-09.md) — one diagnostic image with module switches, one `ab_harness` fan-out (`baseline_rep` + `fix1`…`fix5` + `stack`) and a no-fit identity gate for the model/data-preparation fixes held out of `codex/audit-runtime-correctness` (#1565). Building the branch, spec and gate, and launching cells, each need an explicit owner go.
### [PLAN] Synthetic history follow-ups (ADR-0029) — QB/RB/WR/TE/DST shipped; K next
- **Tracker:** the "Follow-up sequence" in [docs/adr/0029-synthetic-player-history-diagnostics.md](docs/adr/0029-synthetic-player-history-diagnostics.md). Schema 2/3 (forecast context + `src/analysis/synthetic_replay.py`), the transform layer (`src/analysis/synthetic_transforms.py`, preset fixtures, `src/analysis/synthetic_response.py`), the RB/WR/TE registry entries + `src/analysis/synthetic_history_sources.py`, and DST (team donors, the never-resampled opponent-offense stream, raw-cache exporter) landed; next PR: K (nested per-kick history, `kicks.parquet`, four-dimensional tensors). Each PR stays under `src/analysis/`, `tests/analysis/`, `docs/adr/` (no retrain or benchmark gate).
### [OPEN] TE train frame carries duplicated game rows from a player-id bridge collision (2017, `00-0032430`)
- **What:** the prepared TE train frame (`_prepare_position_data("TE", …)`) has three games duplicated for `00-0032430` (MIN, 2017 weeks 15-17): identical weekly stats, two different `snap_pct_raw` values (0.74/0.28, 0.66/0.12, 0.63/0.03). The raw snap counts list two PFR ids for those games (`MorgDa01` David Morgan and `CartKy01` Kyle Carter) and the player-id bridge resolves both to the same GSIS id, so the snap merge fans out. Surfaced by the ADR-0029 TE source export; the synthetic-history donor pool excludes that player-season and records it (`donor_pool_exclusions`) rather than repairing it. QB/RB/WR train frames have no duplicate keys.
- **Fix:** verify which PFR id belongs to `00-0032430` in `player_id_bridge_v2` (`src/data/`), correct the bridge (or make the snap merge dedupe by GSIS id and reject one-to-many bridges loudly), then confirm `pd.DataFrame.duplicated(["player_id", "season", "week"])` is empty for every position's prepared train frame. Touches `src/data/`, so it fires the six-position retrain gate; expect a Δ≈0 retrain (six rows).
### [TESTED, REJECTED] Bounded-flag scaling for injury ordinal codes — encoding is NOT the lever (2026-09-08)
- **Verdict:** measured flat on the Batch GPU fleet and **left default-OFF**. The input-space pathology below is real and reproducible, but fixing it does not change the model's questionable-cohort behaviour beyond seed noise. **Do not re-propose "stop z-scoring the injury flags" without a new mechanism** — this A/B already ran.
- **Run:** `s3://ff-predictor-training/ab_runs/ab_flag_scaling-20260908T030047Z-92051b3/` — QB/RB/WR/TE × {baseline, range=1.0, range=4.0} × 3 seeds = 36 cells, 0 failed, image `92051b3`. Ridge-invariance sentinel Δ=0.000000 on **all 24** treatment cells, confirming the change is genuinely NN-only.
- **Decision statistic** (the healthy cohort as control, paired within seed, so per-seed training noise common to both cohorts cancels): `D = [Δbias_questionable] − [Δbias_healthy]`. Pooled over 12 position×seed pairs — **Attention NN: r1 −0.003±0.241 (|t|=0.04), r4 +0.036±0.291 (|t|=0.43)**. Dead flat. Base NN: r1 −0.093±0.220, r4 +0.125±0.215 — **opposite signs**, which is incoherent for a mechanism where both arms do the same thing at different magnitudes (if it were real, r1 and r4 would agree in direction with r4 stronger).
- **The raw per-cohort deltas look bigger than they are** — e.g. TE attention questionable bias +0.446. But the *healthy* bias moved +0.356 in the same arm: the arms shift the whole model, not the tagged cohort. That is exactly why the control cohort is in the metric; reading the questionable row alone would have produced a false positive here.
- **Why it is flat, most likely:** the tag is largely redundant. The NN already sees `days_rest`, `is_returning_from_absence`, and the full `snap_pct_raw` / usage sequence through the attention branch, and a 4%-prevalence flag backed by 2,755 training rows carries little marginal information however it is encoded.
- **The pathology is still real** (kept because it is a genuine input-space fact, and the lever is ready if injury features ever get richer — cf. the "injury body-part TEXT, currently collapsed to 2 ordinals" lead in the new-sources research): `game_status` is ~96% constant at 1.0, train std ~0.099, so every Questionable row lands at z=-4.83 → truncated to the -4.0 `FEATURE_CLIP` floor, indistinguishable from Doubtful and Out. The clip fires on 4.0% RB / 5.3% WR / 4.1% TE / 2.2% QB of rows. LightGBM is scale-invariant and never sees it. `nn_bounded_flag_range` (default `None`) is the knob; `src/tuning/ab_flag_scaling.py` re-runs the screen.
- **Ground truth worth keeping** (train+val+test residual vs own L5 mean, conditional on playing): the questionable penalty is roughly **flat in absolute FP across tiers** (WR -0.81 bottom quartile → -1.84 top decile; RB -0.34 → -1.87) and only shrinks as a *percentage* (WR -40% → -9%). An additive penalty on a higher base is automatically a smaller percentage, so the current additive head is approximately the right functional form — **do not propose a multiplicative/gated injury penalty to "protect elite players"**; it would make elites worse, not better.
- **Caveat for any re-run:** the questionable cohort is tiny in test — QB **n=9**, TE 39, RB 58, WR 102. QB is unmeasurable at this sample size regardless of method.
- **Serving parity.** Training aggregates game and practice status together.
  The [live builder](src/prediction/upcoming.py) derives game status and Out
  exclusions from one validated ESPN report. Practice data comes from separate
  reports with fitted-mean imputation for uncovered players. A missing required
  injury report blocks publication. In the recorded experiment, clipping
  saturated both ordinals. If a new encoding separates them, verify the paired
  inputs on the live path before generalizing an offline result.

### [PRIORITY] Shared parallel A/B / ablation harness (device-autodetect)
- The [parallel harness](src/tuning/ab_harness.py) shipped with
  [isolated outputs and a worked example](todo/ab_harness_priority.md#what-shipped).
  It replaces the sequential 2026-06-08 experiment that overwrote RB artifacts
  three times.
- **Remaining verification.** Reproduce the RB/WR role-inheritance A/B with
  [distinct feature sets](todo/ab_harness_priority.md#follow-ups-not-in-this-pr).
  Both features now ship, so appending them to the current config would
  duplicate columns.

### [RESEARCH] New external data sources (feature + expert) — ≥2013-verified sweep
- **Findings doc:** [todo/new-sources-research-2026-06.md](todo/new-sources-research-2026-06.md) — multi-agent (Opus-4.8) discovery → adversarial ≥2013-history + backfill verification → rubric-scored ranking of NEW feature/expert sources. Read-only; no model/loader change.
- **Candidates from the June review.** CPOE, opponent-adjusted EPA and injury
  body-part text use already ingested sources. The review rejected FantasyPros
  historical projections because the pool omitted retired players.
- **Completed screens.** The July 2026 [PROE/pace screen](todo/fixed-archive/proe-pace-rejection-2026-07.md)
  found no material ordering gain for the served RB ranker. Reopen only with
  new evidence. The [O-line continuity study](todo/fixed-archive/oline-continuity-confirmation-2026-07.md)
  supported TE under its recorded conditions. Activation requires a comparison
  under current production conditions and an owner decision.
- **WR/TE coverage (#1210).** The June review found no usable player-level
  coverage source reaching 2013. Its earliest dates were 2019 for PFF coverage,
  2015 for SIS, 2019/2022 for FTN, 2018 for PFR advanced stats and 2016 for NGS.
  Revisit only as a post-2015 secondary study. Team-level proxies already failed
  an A/B.

### [PLAN] Expert-edge action plan — close the RB/WR/TE ordering gap vs experts
- **Plan doc:** [todo/expert-edge-action-plan.md](todo/expert-edge-action-plan.md) — the sequenced levers from the expert-comparison body of work (expert-gap investigation, new-sources research, rookie/attn accuracy findings), one tracked roadmap.
- **July 6, 2026 results (PR #1477 and follow-up).** LightGBM ranked RB
  and WR first on the Next Week board after beating attention on lineup
  regret in four rolling seasons. See the [current ranking order](src/contracts/api.py).
  FFToday passed the historical check across 13 seasons (36,788 observations,
  2.5–9.4% near-exact against the 30% threshold, σ 5.6–9.3, zero flags).
  The 2013–2025 pull returned 38,275 rows with a 99.0% GSIS match. The
  loader's cache key was corrected (`_seasons_sig`, `_CACHE_VERSION` v2).
- The [dated 2025 head-to-head](docs/expert_comparison.md) found lower TE
  MAE against FFToday (Δ −0.181, DM p=0.03), ties on QB/RB and a WR lean.
  FFToday remains an internal benchmark. The September 25 served-model
  replay found no row that met the live winner rule in the models' favor.
- **Remaining work, each in a separate PR/session.** Extend `iso_edge` to
  FFToday's 2013+ archive with rolling-origin retrains, evaluate early-rookie
  bias calibration and investigate #1134 magnitude and same-day actives.
  Keep #1354 gated on `elite_top24` and #1210 gated on source coverage.

### [DEFERRED] Late-week eval exclusion — decided in findings, not yet wired into production eval
- **Findings:** [src/analysis/late_week_effect_findings.md](src/analysis/late_week_effect_findings.md) — the season's *final* week (wk17 ≤2020, wk18 2021+) is rest-noise, not a fantasy week; the doc recommends excluding it from **eval/reporting** only (training keeps all weeks, ablation-confirmed).
- **Gap (#615):** `src/shared/evaluation.py` + `src/shared/backtest.py` still iterate every `test_df['week'].unique()`, so the dashboard / `benchmark_history/` numbers grade against the final week. The findings bullet is now flagged "recommendation, NOT yet wired" rather than a shipped "Decision."
- **Why deferred:** a season-aware `max(week)`-per-season eval filter rebaselines *every* `benchmark_history` metric — a deliberate metric-path change needing an owner-approved full rebaseline (+ fixture updates + a benchmark_history doc note), not a silent ship.
### Tracked cohort feature A/Bs — games-gap and questionable-streak
- **Available metrics:** local and Batch benchmark summaries preserve cohort bias/MAE/n, including `week1`, `returning`, `questionable`, `inheritor` and `elite_top24`. The shared cohort/serialization implementation is complete ([PR #1537 record](todo/fixed-archive/fixed-batch-and-alternate-benchmark-paths-silently-omitted-elite-cohort-metr-add67964.md)); the two experiments below have different statuses.
- **Games-gap A/B — tested/rejected on 2026-07-06:** retain the [measurement and rejection](todo/fixed-archive/week1-games-gap-rejection-2026-07.md) and reusable `ab_games_gap` spec. A new calibration requires a current-regime cohort comparison; none of the rejected arms is activated.
- **Deferred questionable-streak A/B** (`consec_weeks_questionable`): the #1141 Olave wk13/14/17 cluster (Limited+Questionable every week, models ~5 under, experts right 2/3). Prior-weeks-only run-length of `game_status < 1.0` — current-week exclusion is **mandatory** for serving parity (live `game_status` is overridden post-featurization, [live builder](src/prediction/upcoming.py)). Judge on the now-tracked `questionable` cohort bias; overall MAE not expected to move (n≈9/position/season).
- **Related:** elite-tier under-prediction work continues in #1354 — the former "Tail accuracy for top-drafted players" entry, migrated out of this file by #1358 (`elite_top24` per-run tracking complements the PR #870 one-off diagnostic); inheritance magnitude under-correction stays in #1134/#1103.
### [ANALYSIS] ATTN week-by-week & subgroup accuracy — patterns + leads
- **Findings doc:** [todo/attn_accuracy_findings.md](todo/attn_accuracy_findings.md); reusable diagnostic [src/analysis/attn_weekly_accuracy.py](src/analysis/attn_weekly_accuracy.py) (read-only, multi-seed). Rerun: `python -m src.analysis.attn_weekly_accuracy --report report.md --figdir figs`.
- **What (robust across seeds 42+123, 7,177 test rows/seed):** the four models are ~tied overall (LightGBM 4.142 ≈ ATTN 4.158 < NN 4.198 < Ridge 4.307); the trustworthy signal is **per-position direction** — ATTN is the **best model on DST** and the **worst-of-the-learned-models on K** (Ridge wins K cleanly), loses by a hair on QB/RB/TE, and is a seed-coin-flip on WR. The dominant error structure is **regression-to-the-mean shared by all models** (over-predict Q1 by +2.7–3.5, under-predict Q4 ceiling games by −7 to −8); ATTN is the best-calibrated *learned* model at both tails.
- **Expert benchmark (`--experts`):** on the offense matched subset (QB/RB/WR/TE, rows both NFL.com & Sleeper project), season-long MAE ranks **LightGBM 4.293 < Sleeper 4.324 ≈ ATTN 4.325 < NN 4.369 < NFL.com 4.397 < Ridge 4.470** — our best model beats both experts, ATTN ties Sleeper, everything beats NFL.com except Ridge. Per-week wins: LightGBM 8 / Sleeper 6 / ATTN 2 / NN 1 / NFL.com 1. *(Dated single-seed 2026-06 read on the NFL.com+Sleeper subset: NFL.com is a stale RotoWire copy and is no longer graded, and the live tab's served-model verdicts as of 2026-09-25 decide no row for the models.)*
- **Leads (not yet acted on):** (1) K should not headline the attention NN — Ridge is robustly better; (2) the universal Q4 under-shoot dwarfs any model choice — a ceiling-aware/quantile loss head (tuned per the loss-weight↔δ coupling — `1/δ` for the MSE yards heads since PR #870 — not independently) would move accuracy more than swapping models; (3) DST is where attention genuinely pays off.
- **Status:** analysis complete + committed (docs-only). Leads above are candidates, not scheduled changes. (Related: the shipped Huber→MSE switch — PR #870, see [todo/fixed-archive.md](todo/fixed-archive.md) — directly attacks lead (2)'s Q4 under-shoot.)
### [MEASURED, REFRAMED] Week-1 empty-history accuracy
- The 2026-07-06 fleet measurement narrowed the observed under-projection to QB/K in that recorded regime; RB/TE leaned toward over-projection and WR was mixed. The games-gap, implied-total and RB-returning arms were tested and rejected. [Measurements, gates and run IDs](todo/fixed-archive/week1-games-gap-rejection-2026-07.md).
- Keep `week == 1` distinct from `n_prior_games == 0`, which includes fringe in-season debuts. Use `src/tuning/ab_games_gap.py` to refresh cohort bias on current production inputs/configuration before proposing another change.
- Any future calibration is a separate model-behavior PR, with direction across multiple seeds, overall/subgroup errors, and the QB passing-yards and attention-MAE guards. No rolling features enter attention's static branch.
<a id="gpu-launch-bound-levers-cuda-graph-built-single-process-streams-still-planned"></a>
### GPU launch-bound levers — graphs shipped; single-process streams closed
- **Current decision:** CUDA graphs are autodetect-ON for sm_80+. The **single-process, per-position CUDA-stream approach (Lever B) is CLOSED**, measured-negative on 2026-06-22 (1.03×); retain the subprocess model and core pool. Within-position **in-process overlap (B′) is also rejected** because it conflicts with graph capture and loses to graphed sequential training. The separate process-based/MPS proposal remains untested; it is not permission to revive the rejected in-process design.
- **Decision and evidence:** [todo/gpu_launch_bound_levers.md](todo/gpu_launch_bound_levers.md), especially Lever B and B′, retains the original concurrency sweeps, timings, rejected alternatives and remaining gates. Its early ~242s total / ~200s attention-stage diagnosis is historical, preceding the later graph optimizations; profile the current critical path before proposing another speed change.
- **Graph comparability:** on the FP32+TF32 default, the graph path is per-step exact; capture's dropout-RNG warmup contributes seed noise. The stronger multi-step trajectory caveat and graphed-vs-graphed rebaseline apply to **opt-in FP16**, not every current CUDA run. `FF_CUDA_GRAPH=0` forces the eager path. See [ADR-0017](docs/adr/0017-platform-autodetection-per-arch-optimization-policy.md).
- **Recorded Batch tuning setup:** Linux L4/g6 jobs used `--parallel-backend auto --n-jobs 3` with NVIDIA MPS, `FF_CUDA_GRAPH=1`, `FF_AMP_DTYPE=auto` (FP32+TF32 since 2026-06-22) and `FF_COMPILE=0`, in `scheduler_v2_mps_graph`. Macs/5080 hosts kept the thread backend unless MPS was forced; K's nested trainer no-ops graph capture. Verify the current launcher/config and namespace before reusing these settings.
- **Stop-rule:** `torch.compile` was measured-rejected (#641, +169% on 5080). Reconsider only with a new profile and the documented A/B gates.
### [PROPOSAL] Warm single-GPU MPS-packed training (Option B) — benchmark-gated, not built
- **Proposed ADR:** [todo/proposed-adr-warm-mps-packed-training.md](todo/proposed-adr-warm-mps-packed-training.md) — ADR-shaped sketch; promote using the next free `docs/adr/00NN-*.md` number only on a green benchmark gate.
- **What:** Pack all six positions onto **one warm `g6.4xlarge` (1× L4, 16 vCPU)** via real NVIDIA MPS (the AWS cousin of [gpu_launch_bound_levers.md](todo/gpu_launch_bound_levers.md) Lever B), **started/stopped per run — not always-on** (~$966/mo at 24/7 is rejected on cost). Iteration-*latency* play (kills Spot-acquisition + cold-start jitter), not throughput — the Spot fan-out's six dedicated GPUs finish *compute* faster (~2 min) and scale to zero.
- **Reuses:** the tuner's proven MPS plumbing (`tune_nn._NvidiaMPS` / `_run_mps_optimize` / `_mps_worker_entry`); orchestrator goes in `src/scripts/` (**not** `src/batch/` — fires the 6-position retrain detect).
- **Gate before any build:** metric parity (graphed-vs-graphed, ≥3 seeds) **and** wall-clock win measured **on the real L4** (the ~80%-idle headroom is a 5080 number; six-on-one-L4 efficiency is unproven) + MPS stability/OOM check. See the ADR's "Benchmark gate" section.
- **Fleet context:** production training is **not** MPS-packed (tuner-only), and the warm-EC2 path is sequential. [ADR-0013](docs/adr/0013-spot-fan-out-via-aws-batch.md) records the `ff-gpu-spot` migration from g4dn/T4 to g6/L4 on 2026-06-07 and diversification to **g6.xlarge + g5.xlarge** on 2026-06-22. Verify the live fleet and measure the gate on the intended L4 host before building.
- **Status:** Proposal committed (docs-only). Not built; no code/infra change made.
### [PRIORITY] PCA-before-Ridge for QB/TE — validate then maybe ship (harness ready, NOT yet run)
- **Priority handoff.** Likely lands **flat** (see "Prior") — pick up to close the loop, not as a metric win. A complete, smoke-verified validation harness exists; a future session just runs it on fresh splits and reads the numbers.
- **Context:** the feature-collinearity audit (#594, [src/analysis/analysis_feature_audit.py](src/analysis/analysis_feature_audit.py) + [findings](src/analysis/feature_audit_findings.md)) measured that **QB and TE feed a ~1e15-condition feature matrix straight into Ridge** (`ridge_pca_components=None`), while WR/RB/DST run PCA-before-Ridge (30/80/20). The hypothetical-PCA probe said ~53–56 components @ 99% variance would bring QB/TE to a well-conditioned ~17. Open question: does PCA-before-Ridge actually **lower QB/TE test MAE**, or does tuned Ridge L2 already absorb the conditioning so unsupervised PCA only adds bias (truncating low-variance PCs can drop real signal)?
- **Harness (DONE, smoke-verified): [src/tuning/ablate_ridge_pca.py](src/tuning/ablate_ridge_pca.py)** + [tests/tuning/test_ablate_ridge_pca.py](tests/tuning/test_ablate_ridge_pca.py). Ridge-only A/B at several `pca_n`, reporting val(2024)+test(2025) total MAE vs the no-PCA baseline. **Exact** A/B: PCA feeds only Ridge (NN/attention/LightGBM consume raw scaled features) and Ridge is deterministic — no seed noise, no GPU.
- **Inputs.** Verify that splits match the current feature recipe. Check whether
  `data/raw` or `data/splits` points to another checkout before rebuilding.
  Use [local data preparation](SETUP.md#first-time-data-pull-and-split) in an
  isolated directory. Never write through a parent symlink.
- **Command.** Preview with `--dry-run` first, then run
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m src.tuning.ablate_ridge_pca --positions QB TE`.
  These thread limits prevent the joblib/BLAS oversubscription seen in an
  earlier hour-long attempt. A candidate must beat `None` on both seasons
  beyond the recorded noise band (about 2%).
- **Pipeline.** Keep the harness's Ridge-only override through `run_pipeline`.
  A standalone `add_specific_features` sweep like the
  [WR diagnostic](src/wr/benchmark_ridge_variants.py) misses schedule inputs
  such as `is_dome` and `implied_opp_total` added at pipeline time. A production
  config change [scopes retraining](src/scripts/scope_positions.py) to the
  whole position, including the NN, and needs behavioral validation.

- **Ship criterion (all must hold):** a single `pca_n` improves **both** val and test beyond noise AND **Ridge is the served (best) model** for that position in the latest `benchmark_history` (else the served prediction never sees the gain). If criteria fail, record a `[TESTED, REJECTED]` archive entry with the val+test table (mirrors the draft-capital precedent) and leave configs unchanged.
- **Prior (why low priority):** #594 concluded collinearity "isn't hurting predictions" because tuned Ridge L2 + the robust NN/tree models already handle it; even where PCR was tuned the gain was small (WR −0.094, RB ~−0.002 MAE) and Ridge isn't the served best-model everywhere. Expect flat. Validate to confirm, don't assume a win.
### [OPEN] QB min-games relaxation — served Ridge benefits but attention regresses established QBs (excluded from the RB/WR/TE ship)
- **Context:** the train-only min-games relaxation shipped for RB/WR/TE ([todo/fixed-archive.md](todo/fixed-archive.md): *"[FIXED] Train-only `MIN_GAMES_PER_SEASON` filter…"*). QB was **excluded** — its full-model picture is mixed, unlike the clean skill-position wins. Harness: [src/tuning/ablate_min_games.py](src/tuning/ablate_min_games.py).
- **Evidence (QB {1,3,6} × 8 full-model seeds):** relaxing 6→1 helps the cold-start subgroup on *every* model (`would_filter` Δ: ridge +1.016, attn +1.220±0.472, lgbm +1.502±0.386 — low-vol MAE ~7–8 → ~6), **but the attention NN regresses established QBs** (`kept` Δ attn **−0.404±0.158**, lgbm −0.101±0.030; ridge/nn ≈0). QB's *served* model is **Ridge** (best ALL MAE 6.54), which relaxes cleanly (ALL 6.54→6.35, `kept` +0.010) — so QB-via-Ridge passes the ship criterion, but the served best-model is close enough (attn 6.61 vs ridge 6.54 at thr6) that a retrain could flip it to attention and make the −0.404 regression user-facing. **Threshold 3 is unusable** (attn ALL 6.95±0.75 / `kept` 7.18±1.01 — worse than both 1 and 6).
- **Why deferred:** the single-seed deterministic view said "QB ALL +0.264, ship it"; the 8-seed full-model run surfaced the attention `kept` regression — a clean instance of validate-on-the-served-model-not-a-proxy. Forcing QB into the retrain risks regressing established-QB predictions on a best-model flip.
- **To pick up:** decide per-*target* (not per-position) — relax QB only where the served model is regression-free (Ridge/nn), or pair it with a fix for the attention `kept` regression (the rookie early-game calibration entry above targets the same early-career QB rows). Judge `would_filter` vs `kept` per served model, ≥8 seeds. The `min_games_per_season` `PositionConfig` knob already exists — set QB's once clean.
### [ACKNOWLEDGED] K features use cross-season rolling windows
- **File:** `src/k/features.py:43`
- **What:** Kicker features group by `["player_id"]` only (no season reset), so rolling windows span across seasons. A kicker's late-season 2024 stats influence early-2025 predictions.
- **Rationale:** Kickers have stable multi-year careers and small per-season sample sizes (~17 games), so cross-season windows provide more signal. Comment above the `grp` assignment records this rationale.
- **Risk:** If a kicker changes teams or role between seasons, stale cross-season features could mislead the model. Likely small impact.

<a id="low-drop_lasttrue-silently-discards-training-samples"></a>

### [LOW] Measure the effect of dropping incomplete training batches

The [training loaders](src/shared/training.py) shuffle training rows and use
`drop_last=True`. With 32,521 rows and batches of 512, 265 rows are omitted
per epoch. Which rows are omitted can change each epoch. Measure exposure
across epochs and seeds, including early stopping, before changing training.
Validation retains partial batches. Check static-shape requirements for
[GPU execution](agent-guides/stop-rules.md#gpu-execution).

<a id="low-drop-ridgemultitargetpredict_total-elasticnetmultitargetpredict_total"></a>

### [LOW] Review the default for `predict_total` on linear models

[`_MultiTargetLinear.predict_total`](src/shared/models.py) supports both Ridge
and ElasticNet. With `pos=None` it adds raw heads without weights. Specifying
the position uses the corresponding fantasy scoring rule. Check callers and
the six position test suites, including [ElasticNet tests](tests/shared/test_elasticnet.py),
before removing or changing the default. Never use the unweighted result for
ranking. A shared model change needs benchmark evidence.

### [LOW] Defer per-position `CONFIG = build_pipeline_config(...)` to function level

All six `src/{pos}/run_pipeline.py` modules build `CONFIG` at import time.
Review whether lazy construction would improve import diagnostics. Check
tests and callers that access the module-level config before changing that
interface. This follow-up dates to #314 (L-S17).

<a id="low-63-fully-empty-columns-carried-in-every-unified-split-dead-weight"></a>
<a id="low-datasplits-schema-non-uniform-test2025-carries-56-raw-columns-absent-in-trainval"></a>

### [LOW] Verify empty columns and availability drift on one data release

The earlier [data profile](src/analysis/analysis_training_data_profile.py)
reported 63 columns empty in training and 56 columns with large differences
in availability across splits. These tests can overlap. The first counts
training columns with 100% missing values. The second flags null rates that
differ by more than 50 percentage points between splits.

- Recheck `game_id`, `def_*`, return stats and fumble recovery fields on the
  same [data release](docs/adr/0026-coherent-training-data-releases.md) across
  [training, validation and test](src/config.py). Distinguish a missing column
  from a present column with missing values and from an observed zero.
- Trace uses in the [loader](src/data/loader.py), [feature builder](src/features/engineer.py),
  [split builder](src/data/split.py), position configs, historical and live
  prediction, and evaluation before pruning any field. K and DST also build
  position-specific frames. Review [split checks](.github/workflows/refresh-splits.yml)
  if the schema changes.
- Confirm any storage savings and compare prepared inputs directly on all six
  positions. A matching Ridge MAE alone cannot establish equivalence.

---

## Archive (Fixed)

Use the [fixed-issue index](todo/fixed-archive.md) to find individual records.
Follow the [incident format](agent-guides/delivery.md#decision-and-incident-records)
when resolving a non-trivial issue. Older design history lives in the
[architecture archive](docs/architecture-history.md).

### Retired hypotheses

These older questions were closed by checking the implementation. No model
or runtime change was required.

<a id="low-_cache-dict-grows-without-eviction"></a>
<a id="uncertain-kdst-index-collision-in-_load_base_data_locked"></a>

- [Serving state](src/artifacts/snapshot_state.py) owns its caches and supports
  [generation invalidation](src/artifacts/snapshot_runtime.py). The
  [historical builder](src/prediction/historical.py) assigns K and DST
  rows above the maximum existing index, so gaps cause no overlap.

<a id="low-k-targets-overwrite-fantasy_points-column"></a>
<a id="low-redundant-nan-handling-in-feature-engineering"></a>
<a id="uncertain-team-share-features-computed-per-split"></a>

- [K targets](src/k/targets.py) recompute totals from raw inputs on a copy.
  [Safe division](src/shared/feature_build.py) handles infinity as well as
  missing values. Using `fillna` alone would miss nonzero values divided by zero.
  [Season splits](src/data/split.py) keep each [team-week](src/shared/position_data.py)
  together when calculating position shares.
