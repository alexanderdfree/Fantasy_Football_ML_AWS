# ADR Changelog

- 2026-12-26 · Verify live roster exclusions, club depth charts and contract coverage, and explain pending roof and kicker decisions · (PR pending) · → ADR-0018

- 2026-12-26 · Add cross-platform `uv.lock`, static security/doc/typecheck lint gates, declarative CloudFormation foundation with GitHub OIDC migration, digest-pinned Dockerfiles with opt-in decoupled runtime bundles, warm-AMI cost/expiry plans, balanced test sharding, and AI quota protection · (PR #1693) · → ADR-0032

- 2026-12-26 · Reconcile live player status, verify publication and kickoff deadlines, and disclose matched provider coverage across six positions · (PR #1692) · → ADR-0018

- 2026-12-26 · Isolate RB, WR and TE tuning studies after correcting reception expectations. · (PR #1608) · → ADR-0015

- 2026-12-26 · Pin league-wide roster releases for forecasts, grading and the player directory. · (PR #1691) · → ADR-0031

- 2026-12-26 · Track 2026 ESPN and Sleeper accuracy on the published pregame scoring basis · (PR pending) · → ADR-0018

- 2026-12-26 · Default model selection and accuracy reports to RMSE, align eager tuning with the retained checkpoint and keep paired RMSE and MAE verdicts · (PR pending) · → ADR-0002, ADR-0015, ADR-0024

- 2026-12-26 · Share seasonal play-by-play downloads within one data refresh. · (PR #1687) · → ADR-0026

- 2026-12-26 · Upgrade Python to 3.15, Torch to 2.16 with CUDA 13.2, and the dashboard toolchain to Node.js 26 LTS · (PR #1685) · → ADR-0008, ADR-0015, ADR-0017, ADR-0023

- 2026-12-26 · Share the final holdout fit and the offense target builder. · (PR #1682) · → ADR-0002
- 2026-12-26 · Give training and checkpoint reconstruction one argument mapping. · (PR #1682) · → ADR-0004
- 2026-12-26 · Build each upcoming forecast once per offline invocation. · (PR #1682) · → ADR-0018
- 2026-12-26 · Share experiment submission, checkpointing and result collection. · (PR #1682) · → ADR-0020
- 2026-12-26 · Retire static comparison totals and standalone NFL.com grading. · (PR #1682) · → ADR-0024
- 2026-12-26 · Share archive joins and read producer membership from the pinned revision. · (PR #1682) · → ADR-0026
- 2026-12-26 · Unify serving generation publication and position dispatch. · (PR #1682) · → ADR-0027

- 2026-12-26 · Share report requests in React and single-response loading in Swift. · (PR #1679) · → ADR-0023

- 2026-12-26 · Separate development, retrospective confirmation, fixed-budget refitting and timestamped forecast evaluation · (PR #1683) · → ADR-0001, ADR-0018, ADR-0024
- 2026-12-26 · Seal archived expert references for every rolling origin and expose missing ESPN kicker slates. · → ADR-0024

- 2026-12-25 · Isolate the file-based dashboard preview and portable HTML export from Flask · (PR #1677) · → ADR-0023

- 2026-12-26 · Grade archived production forecasts by game in the 2026 season tracker · (PR #1684) · → ADR-0018

- 2026-12-26 · Split CPU and CUDA layers, gate warm images on paired execution and pull timings, and add Batch resource controls · (PR #1680) · → ADR-0008, ADR-0019, ADR-0022

- 2026-12-26 · Reuse verified data and model transfers, reduce snapshot rework and support measured task sizing · (PR #1680) · → ADR-0026, ADR-0027, ADR-0028

- 2026-12-25 · Fix mid-week upcoming-week history cutoff (`week < target_week`), add official NFL.com 90-minute gameday inactives with `INA` vacancy parity and `:47` gameday crons, repair ATL/IND roof HTML parsers, resolve Week 16 roster/practice identity gaps, and auto-close `refresh-splits` alert issues on recovery · (PR pending) · → ADR-0018

- 2026-12-25 · Restrict the date-of-birth exception to verified exclusions and disclose missing gameday lists by kickoff window · (follow-up to #1670) · → ADR-0018

- 2026-12-25 · Group dashboard pages by task, add a model guide and separate release notes from weekly accuracy · (PR #1669) · → ADR-0023

- 2026-12-26 · Reconcile snap identities, enforce a single rate per game and admit verified 2012 context · (PR #1681) · → ADR-0026

- 2026-12-26 · Use one benchmark command parser and rolling-origin option. Direct position CV stays available. · (PR #1672) · → ADR-0001
- 2026-12-26 · Share the position callable loader, tiny configuration and model checks across the six positions. Remove unweighted raw-stat totals. · (PR #1672) · → ADR-0002
- 2026-12-26 · Retire the unused ElasticNet training and CV branches. Keep Ridge, both neural families, LightGBM and the separate opt-in TabPFN benchmark. · (PR #1672) · → ADR-0003
- 2026-12-26 · Unify approved-only fallback for unbound consumers. Identified downloads replace complete verified generations and require matching receipts. · (PR #1672) · → ADR-0011
- 2026-12-26 · Share holdout and CV reporting. Parallel workers honor the existing device resolver. · (PR #1672) · → ADR-0012
- 2026-12-26 · Drop the predecessor transfer utility. Local inference revokes stale results on a failed refresh. · (PR #1672) · → ADR-0014
- 2026-12-26 · Read upcoming forecasts through the artifact package. The offline builder uses the same verified schedule for all positions. · (PR #1672) · → ADR-0018
- 2026-12-26 · Submit one position grid through the shared Batch launcher and dispatch eager and stacked units through the same A/B runner. · (PR #1672) · → ADR-0020
- 2026-12-26 · Move attention knob effects and control checks into the shared A/B summary. Keep Optuna fANOVA as the independent attribution command. · (PR #1672) · → ADR-0021
- 2026-12-26 · Share prediction controls and endpoint stores. Retire unused client components. · (PR #1672) · → ADR-0023
- 2026-12-26 · Remove import shims and duplicate recipe views. Use named preparation fields, explicit state access and one verified release rollout. · (PR #1672) · → ADR-0027
- 2026-12-26 · Use the same historical release producer in local builds, CI and scheduled maintenance. · (PR #1672) · → ADR-0028
- 2026-12-26 · Replay exact results through the same reporting and cohort code as fresh fits. · (PR #1672) · → ADR-0030

- 2026-10-19 · Add an actual-observation Sleeper snap fallback for live history; preserve native values, archived inputs and all remaining source warnings · (PR #1655) · → ADR-0018

- 2026-10-18 · Resolve remaining live practice, inactive-roster identity and roof gaps through attributed official sources, preserving derived-absence and event-time semantics · (PR #1653; follow-up to PR #1649) · → ADR-0018

- 2026-09-25 · Comparison verdicts grade the served model (ADR-0003 head selection) against the best expert with the best-of-four gap as context; season-leader and expert-reference cohorts carry no verdict; the backtest information set is disclosed on the tab and Timeline · (PR #1641) · → ADR-0024

- 2026-09-25 · Fairness re-audit — all-zero provider rows count as missing; NFL.com offense, a stale RotoWire copy, is no longer graded; forecast-free depth-chart and prior-season headline cohorts; a secondary RotoWire reference (ESPN for K, v4); paired bootstrap intervals with a both-metrics winner rule; Timeline graded on RotoWire+ESPN with edge intervals; 2025 labelled a development-season backtest; cache schema 12 · (PR #1595) · → ADR-0024

- 2026-09-24 · Deliver the corrected ZTNB expectation after technical checks despite disclosed historical forecast regressions; preserve legacy checkpoint interpretation · (PR #1608) · → ADR-0005

- 2026-09-18 · Correct the gated hurdle head's reception expectation to the zero-truncated NB mean with checkpointed legacy semantics (isolated from #1575; historical proposal) · (PR #1608) · → ADR-0005

- 2026-09-23 · Enforce DST synthetic-export cache compatibility before loading and preserve observed zero opponent counts · (PR #1599) · → ADR-0029

- 2026-09-18 · DST `build_data` drops unplayed (NaN-score) REG fixtures by default; the live upcoming-week special-teams builder opts back in via `include_unplayed=True` (#1520) · (PR pending) · → ADR-0018

- 2026-09-18 · DST synthetic-history schema with team donors, the never-resampled opponent-offense stream in generation and replay, a raw-cache DST exporter and two recipes · (PR #1599) · → ADR-0029

- 2026-09-18 · RB/WR/TE synthetic-history schemas, registry-driven generation and replay, skill-position source exporter and six shipped recipes · (PR #1593) · → ADR-0029

- 2026-09-18 · Add PPR-RMSE selection machinery (`ridge_selection_metric`/`nn_selection_metric`/`lgbm_selection_metric`) with defaults unchanged (`raw_mae`/`weighted_mae`/`per_target`); any flip needs the dual-metric + protected-cohort gate · (PR pending) · → ADR-0002

- 2026-09-18 · Declared usage/efficiency/role transforms with team accounting and an opaque-signal policy, extreme QB fixtures and paired model-response reports · (PR #1592) · → ADR-0029

- 2026-09-18 · Training-pipeline baseline, ranking, backtest and cohort reports now use the same certified shared-component truth as serving/analysis, with season-aware weekly slates · (PR pending, extracted from #1565) · → ADR-0024

- 2026-09-18 · Optimize NN (eager/stacked/history) and LightGBM tuning on validation PPR fantasy-point RMSE in new study namespaces (`scheduler_v3_fp_rmse_ppr_v1*`, `history_v3_fp_rmse_ppr_v1*`, `lgbm_ppr_rmse_v1*`; the `scheduler_v2*`/`scheduler_v3*`, `history_v2*`/`history_v3*` and `lgbm_seedavg_v1*` studies are orphaned, not migrated) and aggregate the namespaces the retune workflow submits; production selectors unchanged · (PR pending) · → ADR-0015

- 2026-09-18 · Replay QB synthetic cohorts against saved checkpoints with exported forecast context, per-family readiness and recorded responses · (PR #1590) · → ADR-0029

- 2026-09-17 · Exact experiment result reuse and fresh validation boundaries · (PR #1589) · → ADR-0030

- 2026-09-17 · Extract verified ECR digest pins for isolated A/B images while retaining source-SHA compatibility · (PR #1584) · → ADR-0020

- 2026-09-11 · Preserve legacy task health during strict artifact-readiness migration with a 200-only query bridge · (PR #1577) · → ADR-0027

- 2026-09-11 · Repair data isolation, observation provenance and client boundaries after consolidation · (PR #1566 follow-up) · → ADR-0027

- 2026-09-11 · Repair finite paired offline scoring and incomplete provider cache boundaries · (PR #1574 follow-up) · → ADR-0024

- 2026-09-11 · Integrate maintenance with canonical snapshot publication, generation-aware readiness rollout and durable bounded recovery · (PR #1577) · → ADR-0028

- 2026-09-10 · Start reproducible QB donor-history diagnostics with explicit input scope and provenance · (PR #1578) · → ADR-0029

- 2026-09-10 · Remove repository Codex model, reasoning, and context pins; inherit personal defaults and session selections · (PR #1579) · → ADR-0025
- 2026-09-10 · Remove ML dependencies from the serving image and move offline prediction builders and providers out of HTTP code · (PR #1566 follow-up) · → ADR-0027
- 2026-09-10 · Restore historical QB role reconstruction and use pregame depth for upcoming availability · (PR pending) · → ADR-0004

- 2026-09-10 · Preserve projection availability through refresh failures, recover prior S3 versions, and shorten schedule/delivery delays · (PR #1572) · → ADR-0018
- 2026-09-10 · Exclude non-shared DST points allowed, enforce NFL.com source eligibility, and pair offline comparison cohorts · (PR pending) · → ADR-0024
- 2026-09-10 · Correct Timeline scoring and source populations, retain K/DST comparisons, and report fixed per-model records · (PR #1573) · → ADR-0024
- 2026-09-10 · Add opt-in AWS daily/intraday inference and weekly data correction workflows with staged activation, shared publication leases, and public freshness verification · (PR pending) · → ADR-0028

- 2026-09-10 · Recover corroborated live roster identities and practice aliases, disclose omitted players, and include unqualified QBR appearances · (PR #1569) · → ADR-0018

- 2026-09-10 · Isolate and order model publication, retain concurrent artifacts, publish coherent cache generations, and expose initialization failures · (PR #1560) · → ADR-0011, ADR-0014
- 2026-09-10 · Correct training event/identity/depth/availability semantics and K filtering; publish coherent data releases with safe live overlays and rollout gates · (PR #1564) · → ADR-0001, ADR-0002, ADR-0004, ADR-0026

- 2026-09-10 · Isolate training history by run, publish from completing jobs beyond the workflow wait, and refresh the History view · (PR #1559) · → ADR-0013, ADR-0023

- 2026-09-10 · Bind models, prepared data and execution to explicit contracts; coordinate publication/retention; serve verified snapshot generations and validate both clients · (PR #1566) · → ADR-0027, ADR-0011

- 2026-09-10 · Repair conflicting macOS OpenMP runtimes in the selected Python environment · (PR #1554) · → ADR-0017
- 2026-09-10 · Remove superseded research/environment prescriptions and enforce shared gates in emitted post-PR instructions · (PR #1557) · → ADR-0025

- 2026-09-10 · Delete superseded recommendations and consolidate agent rules and memory retrieval pointers · (PR #1553) · → ADR-0025
- 2026-09-10 · Verify live injury/roster snapshots, publish availability transitions, expose freshness/coverage, recover upstream QBR and current player metadata, revalidate browser projections · (PR pending) · → ADR-0018

- 2026-09-10 · Scope agent guidance and preserve incident evidence through indexed retrieval; qualify metric-identity claims · (PR pending) · → ADR-0025, ADR-0017
- 2026-09-10 · Repair skill/prompt loading and shared workflow scope, authorization, isolation, and merge checks · (PR #1558) · → ADR-0025
- 2026-09-10 · Owner-selected shared-component comparison truth, ESPN K reference, and explicit scoring metadata · (PR pending) · → ADR-0024
- 2026-09-10 · Restore played offensive observations, correct opponent-score history, and align D/ST net-yard and K blocked-miss targets · (PR pending) · → ADR-0001, ADR-0002, ADR-0004


- 2026-09-10 · ESPN historical expert comparisons (2018+, all six positions), shared raw-stat scoring, per-season cache and 2023 Week 1 exclusion; Comparison accuracy + quartile bias, refreshed 2025 summary and serving cache schema 8; no retrain · (PR pending) · → ADR-0018
- 2026-09-10 · Share the eager/A-B grid executor and output isolation; preserve reporting and Batch contracts · (PR #1542) · → ADR-0020
- 2026-09-10 · Retire training-skipped marker workflow and tracked placeholders; retain real benchmark fallback and legacy API parsing · (PR #1542) · → ADR-0010
- 2026-09-10 · Full-score matched expert comparison, regular-season cohorts, and pregame top-24 reporting through Batch/local/CV serialization · (PR pending) · → ADR-0024

- 2026-09-10 · Live K/DST frames with independent current-season history, explicit kick/opponent inference inputs, event-specific forecast weather and source coverage checks · (PR pending) · → ADR-0018


Terse, chronological log of architecture changes — one line each: `YYYY-MM-DD · summary · (PR #N) · → ADR-00NN`. Full rationale lives in the per-decision
files in this directory; pre-split detail is in [../architecture-history.md](../architecture-history.md).

- 2026-09-10 · Retain K no-attempt appearances and align nested kick/game history masks in training and serving; current history caps and target schema preserved · (PR pending) · → ADR-0004

- 2026-09-10 · Clarify the React component kit's live DropdownMenu and dormant primitives, with pointers to the components used by current views · (PR pending) · → ADR-0023
- 2026-09-10 · Refresh Python, frontend, and CI dependencies; Torch 2.14 across CPU/CUDA environments, NumPy hold lifted, Optuna 5 sampler settings preserved, React 19.3 + Chart.js 4.5.1 · (PR pending) · → ADR-0008, ADR-0015, ADR-0023

- 2026-09-10 · Restore live-season and held-out-year context, validated current QBR source, official practice-report coverage, and game/venue/weather inputs; correct implied-total direction with model rebaselining · (PR pending) · → ADR-0016, ADR-0018
- 2026-08-24 · "ESPN" expert projections column added to the Next Week tab (third expert next to NFL.com/RotoWire): ESPN fantasy API stock-PPR `leaguedefaults/3` appliedTotal via the no-custom-UA `_get_json` + existing gsis crosswalk; standard/half-PPR derived exactly by removing the reception weight (verified vs `leaguedefaults/1`); 0.00 bench placeholders dropped; upcoming-week surface only; serving-only, no retrain · (PR #pending) · → ADR-0018
- 2026-08-24 · Upcoming-week builder: ESPN WAF 403 block (silent 20-day artifact freeze — every scoreboard probe read as "offseason", CI stayed green, S3 never updated) fixed by dropping the custom `ff-predictor/1.0` UA (honest `Python-urllib` default passes; spoofed-browser UAs also blocked) + fail-loud builder (`EspnUnreachableError` on unverifiable offseason, non-zero exit on `no_slate`/`no_roster`, raise on failed configured S3 upload); serving-only, no retrain · (PR #1495) · → ADR-0018
- 2026-07-13 · Split-branch pipeline results regained `*_ranking` (top12 was a silent 0 in every split-mode history row since 2026-06-11); missing rankings now surface as `null` in summaries; merge-job metrics assembly extracted to pure `_merged_split_metrics` + regression-pinned · (PR #1486) · → ADR-0019
- 2026-06-22 · Retired the FP16-era CUDA-graph GradScaler diagnostics (`FF_AMP_FIXED_SCALE`/`FF_AMP_INIT_SCALE`/`FF_GRADSCALER_TRACE_*` + the scaler-trace machinery in training.py; deleted `src/analysis/cuda_graph_gradscale.py` + test) — vestigial after the FP32 default dropped the default-path GradScaler; numerically inert (env-gated default-off; FP16 opt-in path + skip-detection kept) · (PR #pending) · → ADR-0017
- 2026-06-22 · Batch image cu126→cu130 + torch 2.12.0→2.12.1 (numerics rebaseline, 6-pos retrain); EC2 rollback host g4dn/T4→g6/L4 (T4 retired; disabled path); recommended_cuda_wheel cu130 for sm_75+; deps bumped (scipy/boto3/pytest/ruff; numpy held at 2.4.6 — numba/py3.12) · (PR #pending) · → ADR-0017
- 2026-06-22 · Docs: rescoped the `FF_CUDA_GRAPH` metric-path-divergence / "graphed rebaseline" narrative to the opt-in FP16 path only (the FP32+TF32 default graphed path is per-step bit-exact / effectively inert); added an ADR-0017 Current-status note; fixed stale "FP16 default" prose (AGENTS.md, TODO.md, infrastructure-audit, training.py comments); docs-only · (PR #pending) · → ADR-0017
- 2026-06-22 · Batch GPU Spot capacity fallback fixed: g6-primary/g5-fallback queue order (which only falls back on misconfiguration, never Spot starvation) folded into ONE diversified `ff-gpu-spot` CE (`instanceTypes`=g6.xlarge+g5.xlarge, SPOT_PRICE_CAPACITY_OPTIMIZED); `ff-gpu-spot-g5` retired; infra-only, no retrain · (PR #pending) · → ADR-0013
- 2026-06-22 · Lever A3 optimizer-tail full-iteration capture (FF_CUDA_GRAPH_OPT, autodetect-ON sm_80+) — strictly inert (local Δ=0 gate), ~8-24% of attn-NN step · (PR #pending) · → ADR-0017
- 2026-06-22 · NN training default flipped FP16 autocast → FP32+TF32 (FP16 now opt-in via FF_AMP_DTYPE=fp16); metric-path change, 6-pos rebaseline · (PR #pending) · → ADR-0017
- 2026-06-20 · ADR-0004 condq eager confirmation: the production retrain (`ac3686f`, authoritative) did NOT reproduce the stacked screen wins — RB/TE flat, WR +0.046 RMSE regress; Ridge byte-identical (attention-only); KEPT enabled for RB/WR/TE as an owner forward-bet for #1210, not a measured win; serving healthy post-roll (all attn_nn, no NaN; `ecs_rollout` red only on a `services-stable` waiter timeout) · → ADR-0004
- 2026-06-20 · ADR-0004 `condq` (context-conditioned attention queries, #121) ENABLED for RB + WR + TE: an RMSE re-screen (`condq-screen-stacked-80494dd`) found it MAE-flat but tail-trimming (RB attn-NN RMSE −0.051±0.028, 24/24; TE tail gain at a small median cost); RB/TE earned on the screen, **WR an owner forward-bet** (WR regresses on the screen — attributed to a CB-level matchup-feature data gap, not a broken mechanism; re-screen when those features land, #1210); QB/K/DST stay OFF (QB overfit; K/DST noise); plumbed via `PositionConfig.attn_condition_queries_on_static` through both the cfg + `registry` served-kwargs paths (arch-changing retrain) · (PR #1198) · → ADR-0004
- 2026-06-19 · ADR-0004 default-OFF attention-architecture extension ablation (MAE round): no flag (#109–121) beats the AttentionPool baseline on MAE; `selfattn` regresses (RB Δ +0.116 / QB +0.076, eager `launch_ablate` #1180); none adopted on MAE — `condq` later adopted for RB on the RMSE re-screen (above) · → ADR-0004
- 2026-06-19 · ADR-0020 Batch path extended to the eager `ablation_runner` family: new launcher `src/tuning/launch_ablate.py` + container entry `src/tuning/ablate_batch.py` ride the `--mode=tune` dispatch via `FF_TUNE_ABLATE_MOD`, reusing the `ff-ab-job` clone + per-cell S3 checkpoint/resume; gives the vmap-incompatible `selfattn` arm a GPU home (eager FP16 A/B, `--cuda-graph false` default) · (PR #1180) · → ADR-0020
- 2026-06-15 · ADR-0021 #1172 stacked-path fixes: `ab_knob_doe` runs the FULL pipeline (disabling the non-attn models dropped the stacked Phase-A into an early return that omits `test_df` → KeyError on every cell); `ab_feature_screen` sources family→columns from `PositionConfig.include_features`/`_FAMILY_COLS` and declares `expect_ridge_identical=False` (reading the absent runtime `cfg["include_features"]` silently no-opped the drop → null ΔRidge=0); unit fixtures now assert against the real built CONFIG; Status stays Proposed, stacked re-validation deferred (no GPU spend) · (PR #1176) · → ADR-0021
- 2026-06-15 · Opponent-defense attention branch DISABLED for QB/RB/WR/TE (`opp_attn_history_stats=[]`): 24-seed stacked Batch A/B (`src/tuning/ab_opp_def.py`) showed it does not improve the attn NN (QB −0.074 / RB −0.027 / TE −0.013 MAE, WR +0.009 within noise), overturning #214's single-seed claim; attention-only (static `opp_def_*_L5` kept for Ridge/LGBM); DST opp-offense untouched · (PR pending) · → ADR-0004
- 2026-06-15 · `FF_CUDA_GRAPH_FULL` promoted opt-in → production default (autodetect-ON sm_80+, force-off override): prod training captures gather+fwd+loss+bwd in one graph; owner-approved second graphed rebaseline (per-step bitwise-exact, FP16+GradScaler trajectory drift ~0.5% worst-target like model-only); Batch-validated (determinism + bounded divergence) before promotion; `cuda_graph_full_active` stamped into History rows; next 6-position retrain rebaselines · → ADR-0017
- 2026-06-15 · Proposed: knob DoE (#720 re-homed) + net-new feature-family selection screen as stacked `ab_harness` specs — reuse the validated vmap stacked path + Ridge sentinel + #720 PB/main-effects engine instead of hand-rolling vmap or a fresh DoE engine; CPU logic unit-tested, stacked GPU run pending off-box validation · (PR pending) · → ADR-0021
- 2026-06-11 · Batch GPU execution path for the shared A/B harness: per-position Spot jobs ride the `--mode=tune` env dispatch (`FF_TUNE_AB_SPEC` → `src/tuning/ab_batch.py`), cells checkpoint per-cell JSONs to `ab_runs/{run_id}/` for Spot resume, launcher (`src/tuning/launch_ab.py`) clones an `ff-ab-job` definition for arbitrary image SHAs, batch-image.yml gains non-main guards (no `:latest`, no job-def registration), ab-batch.yml dispatch workflow added · → ADR-0020
- 2026-06-11 · Split Batch training enabled as production default (`BATCH_SPLIT_ACTIVE=true`) after first full 6-position split run: 18 jobs green, merge deps honored, Δ=0.0000 vs same-image monolithic baseline across all models/positions · → ADR-0019
- 2026-06-11 · Spot G+VT quota raised 24→64 vCPU (OD G+VT 4→24); live GPU CEs + setup.sh `MAX_VCPUS` raised to 64 and the GPU-CE reconcile branch now diffs/updates `maxvCpus` — two concurrent fan-outs (or train + tune fleet) no longer starve at the CE ceiling · → ADR-0013
- 2026-06-11 · train-batch wait/append hardened: 5h wait (`FF_WAIT_TIMEOUT=18000`, job ceiling 350m), post-timeout recovery step re-checks submitted Batch job ids (launch.py `FF_BATCH_JOB_IDS_FILE` breadcrumb) and proceeds with the benchmark append + dedup marker when all SUCCEEDED, else files a tracking issue + fails loud; b8d3f3f/2fd5449 benchmark rows backfilled (Spot starvation had silently skipped them) · → ADR-0013
- 2026-06-11 · tune_nn forces eager (FF_CUDA_GRAPH=0 → scheduler_v2 namespace) for thread-backend runs with n_jobs>1 on would-capture hosts: torch.cuda.graph global-mode capture races other trial threads' in-flight GPU work (cudaErrorIllegalState, Batch g6/L4); mps backend and n_jobs==1 stay graphed · → ADR-0017
- 2026-06-10 · Split Batch training into opt-in GPU NN branch + c8a CPU Ridge/LightGBM branch + merge-only publisher; branch artifacts stage under `split-runs/{run_id}/{POS}/{branch}/`, CPU jobs use dynamic-core sequential leases, and GPU/CPU job-definition revisions are pinned independently · → ADR-0019
- 2026-06-08 · Batch Spot queue now prefers g6/L4 but falls back to g5/A10G for capacity: setup.sh creates/reconciles separate CEs (`ff-gpu-spot` order=1, `ff-gpu-spot-g5` order=2) instead of one mixed instanceTypes CE, because Batch CE order preserves g6 preference while Spot allocation inside one CE can choose any pool; A10G maps to g5 in benchmark labels and Batch NN tuning auto-MPS now covers A10G · → ADR-0013/0017
- 2026-06-08 · Upcoming-week live inputs (round 2): wired `practice_status` (nflverse load_injuries primary, exact training Full/Limited/DNP→2/1/0 encoding; free Sleeper players-dump fallback when nflverse empty in-season, month-gated for offseason) + current-season `contract_*` (nflverse load_contracts/OTC via the training derive_active_contracts; advances age/years vs the carry-forward). New src/serving/live_sources.py (defensive); `_fill_current_week_context` precedence live → carry-forward → default. Holistic source map (researched): ESPN=real-time slate, nflverse=official slow feeds (practice/contracts), Sleeper=practice fallback only; weather (Open-Meteo) deferred, no paid feeds. Same-frame A/B: contracts land (Lamar attn 19.46→19.32), practice offseason no-op, board sane. Serving-only, no retrain · (PR #1101) · → ADR-0018
- 2026-06-08 · Upcoming-week 2026 inputs: wired the player's LIVE ESPN depth chart → `depth_chart_rank` (precedence live → carry-forward → default) + live injury `game_status`, replacing a carry-forward that reached 2 seasons back (a no-latest-season backup inherited a starter rank → the attn NN ranked Ravens QB2 Skylar Thompson above Lamar Jackson, attn 17.6 vs 19.5). `espn_live.fetch_depth_chart_ranks` (core /depthcharts, re-rank + clamp to nflverse [1,3], prior-season fallback) + `fetch_injury_status_map` (→ loader.py status encoding); same-frame A/B Skylar attn 17.6→4.3, board sane. practice_status (no ESPN data) / weather / contracts deferred. Serving-only, no retrain · (PR #1092) · → ADR-0018
- 2026-06-08 · Serving predictions cache/snapshot row contract now includes scoring-aware NFL.com and RotoWire expert projections, with a cache schema version to force hydrate misses for old caches; Season Leaders gets persisted column visibility and modal expert lines · → ADR-0014
- 2026-06-08 · Exposed per-position TabPFN-3 tuning levers — `tabpfn_softmax_temperature` (calibration), `tabpfn_auto_scale_n_estimators` (honor `n_estimators` exactly), `tabpfn_inference_config` (dict passthrough to the advanced `InferenceConfig`, e.g. `REGRESSION_Y_PREPROCESS_TRANSFORMS`); all default to TabPFN's own values, so inert until changed. Threads `PositionConfig → build_pipeline_config → _build_tabpfn → _new_regressor`. Still default-off, benchmark-only · → ADR-0003
- 2026-06-08 · Upgraded the `TabPFNMultiTarget` comparison variant v2 → **TabPFN-3** (latest; `tabpfn` 8.x default, `model_path='auto'`): faster (KV-cached, ~20× over 2.5) + stronger (TabArena pareto-dominant), runs every position in-regime (no `ignore_pretraining_limits`); only wrapper change is the 8.x `n_jobs`→`n_preprocessing_jobs` rename. WR pilot (single seed): TabPFN-3 is the **best model at 3.912 total FP MAE** (beats the Attn NN 3.989; v2 was 2nd at 4.004), ~90s fit (v2 ~355s). Now **non-commercial-licensed** → benchmark-only, can never be served (v2 was the last servable checkpoint); still default-off, dormant, not in requirements. Decision unchanged — independent comparison, no ensemble · → ADR-0003
- 2026-06-08 · Added `TabPFNMultiTarget` (TabPFN v2 pretrained tabular transformer) as an opt-in, **default-off** 5th model variant — dormant infrastructure: never trained, served, or displayed in prod, and `tabpfn` is not in any requirements file (lazy import, CI unaffected); WR pilot was competitive (2nd of 5; best of all models on receptions) but did not beat the Attention NN and is transductive / ~27× slower (ran 2.5× over TabPFN's ~10k-sample limit); decision unchanged — independent comparison, no ensemble · → ADR-0003
- 2026-06-08 · Upcoming-week artifact build moved OUT of serving → scheduled CI job: two in-serving deploys rolled back (worker OOM + a runtime 2025-PBP download failure, even at 4 vCPU/8GB) because a 2-worker serving task can't host load_raw_data+build_features+inference; new [refresh-upcoming-week.yml](../../.github/workflows/refresh-upcoming-week.yml) (cron 3h + on train-batch completion + manual) builds + uploads upcoming_week.json to S3, serving only downloads + serves it (`sync_artifact_from_s3`), reverted to 2 vCPU/4GB; deploy.yml drops the 20-min stability wait · (PR #1076) · → ADR-0018
- 2026-06-08 · Live upcoming-week predictions homepage (new default serving tab): QB/RB/WR/TE projections for the next unplayed week; live slate (schedule/odds/rosters/injuries) from ESPN's free API (`e7be5987e097:src/serving/espn_live.py`); synthetic rows spliced onto nflverse history + run through `build_features` for byte-identical featurization; in-serving 3h background poller serves an off-disk artifact (`/api/upcoming_week`); QB cold-start inflation found+fixed (carry `depth_chart_rank`/contracts forward + health defaults); serving-only, no retrain · (PR #1069) · → ADR-0018
- 2026-06-07 · Cold-start image-slim (Stage 1): Batch training image base swapped conda `pytorch/pytorch:2.12.0-cuda12.6-cudnn9-runtime` (~3.7GB compressed pull) → `nvidia/cuda:12.6.3-base-ubuntu24.04` (~86MB) + pip `torch==2.12.0+cu126` (same version; `*-base` flavor so the wheel brings its own CUDA libs, no `*-cudnn-runtime` double-count); attacks the ~122s pull half of the ~258s cold-start; torch-distribution change ⇒ NN rebaselines within noise, Ridge byte-identical; build-time import smoke; first built on merge (no PR build / no local daemon); 6-position retrain · → ADR-0013
- 2026-06-07 · `benchmark.py` becomes the autodetect front door for local multi-position training: `main()` resolves `-j` (autodetect → all positions on a CUDA box with ≥12 cores, else sequential) and lazily delegates to `parallel_train.orchestrate`, so the documented `python -m src.benchmarking.benchmark` now fans out in parallel on the 9950X3D/5080 instead of looping sequentially; `--sequential`/`-j 1` force the in-process loop; reuses the existing core-pool engine, orchestration-only (numerically inert), no retrain · → ADR-0017
- 2026-06-07 · "Warm serving cache" `/warm` poll split out of `train-batch.yml`'s train job into its own parallel `warm_cache` job (`needs: train`) so its up-to-180s poll no longer delays the benchmark-history commit + dedup success-marker write (~3min sooner); best-effort + ALB-only, unchanged `/warm` semantics; CI-ordering only, no retrain · → ADR-0014
- 2026-06-07 · SOCI cold-start optimization removed — never worked on Batch: ECS-EC2 `amazon-ecs-agent` doesn't pull through the soci snapshotter (Fargate-only, containers-roadmap#1832); a fully-correct config still pulled in 103s, and this is the ECS-agent's limit not the GPU arch (so the g4dn→g6 migration doesn't unblock it). Removed `ff-batch-lt` LT + `userdata.sh` + the CI index-publish step; cold-start is the ~120s full pull it always was · → ADR-0013
- 2026-06-07 · Benchmark History hardware label is now **derived at runtime** by `src/batch/benchmark.py` from `gpu_name` + `cuda_graph_active` (and `sm`) that `src/batch/train.py` stamps into each position's `benchmark_metrics.json`, superseding `train-batch.yml`'s hardcoded `g6.xlarge (Spot, CUDA-graph)` string (now only a fallback) so the label tracks the live CE — and the `, CUDA-graph` suffix — with no workflow edit if the hardware ever changes again; the `train.py` path-trigger fires a numerically-inert 6-position retrain (metadata-only — Ridge-identity tell holds) · → ADR-0017
- 2026-06-07 · Live `ff-gpu-spot` Batch CE actually migrated `g4dn.xlarge`→`g6.xlarge` (the 2026-05-31 flip silently no-op'd — setup.sh's reconcile path only updated the launch template, never `instanceTypes`); reconcile extended to diff+update `instanceTypes`; re-applies the g6/L4 docs reverted in #936 now that the migration is genuinely deployed (graphs autodetect ON → graphed rebaseline) · → ADR-0013
- 2026-06-05 · `FF_CUDA_GRAPH` reversed to **autodetect-ON for sm_80+** (g6/L4 + 5080; env demoted to a force-off override): deliberately moves the sm_80+ metric path per-arch (non-byte-identical to CPU/CI) for the launch-bound ~1.5-1.8×, graphed benchmark rebaseline, no pre-merge A/B; supersedes the same-day opt-in plumbing entry below; fires a 6-position retrain · → ADR-0017
- 2026-06-05 · Plumbed the production-Batch opt-in for `FF_CUDA_GRAPH` (new `FF_BATCH_CUDA_GRAPH` repo variable → `train-batch.yml` → `launch.py` forwards it into each position's `containerOverrides`); unset by default so production stays eager/byte-identical pending an L4 quality A/B; graphed benchmark rows self-label `g6.xlarge (Spot, CUDA-graph)` for a clean rebaseline; no retrain · → ADR-0017
- 2026-06-05 · D4: per-game game-script + final-score tokens added to WR/QB/TE/K attention history (RB already carried them) — closes the environment-blind history gap so the NN can learn matchup-driven week-to-week variance; config-only (columns already train-time-merged by build_position_features, no splits regen); retrains WR/QB/TE/K · → ADR-0004
- 2026-06-01 · D1: benchmark-history CLIs' `--cv` is now a deprecated alias for rolling-origin walk-forward reporting; internal expanding-window CV remains for ad-hoc/tuning callers; no retrain · → ADR-0001
- 2026-06-01 · Batch NN tuner: six-position g6 fan-out retained, `--parallel-backend auto` resolves native-Linux L4/g6 to 3 NVIDIA MPS workers with `FF_CUDA_GRAPH=1` while Mac/5080 stay on thread mode; study namespace split to `scheduler_v2_mps_graph`; tuner-only, production defaults unchanged · → ADR-0017
- 2026-06-01 · D17: LightGBM Optuna tuner self-starts core-pool leasing for parallel local trials and defaults to seed-averaged trial scoring over 42,43,44 with seed-versioned study storage; tuner-only, no retrain · → ADR-0017
- 2026-06-01 · D15: issue #720 attention-knob experiment runner adds test-MAE fANOVA and Plackett-Burman DoE screens over eight attention-only knobs; tuner-only, no retrain · → ADR-0015
- 2026-05-31 · D4: newest-first attention history ordering (index 0 = most-recent game) across all 3 sequence builders, so the learned positional embedding is recency-indexed; ALiBi formula kept correct (games_ago == position); 6-position retrain · → ADR-0004
- 2026-06-01 · Corrected stale ADR references after config consolidation, unused display constants, and EC2 rollback sequencing docs; documentation-only · → ADR-0002/0004/0006/0007/0009
- 2026-06-01 · Corrected D13 g6 Spot per-run cost estimate to match operator runbook math; documentation-only · → ADR-0013
- 2026-05-31 · Split ARCHITECTURE.md into per-decision ADR files under docs/adr/; froze the prior Update history to architecture-history.md · → index in [../ARCHITECTURE.md](../ARCHITECTURE.md)
- 2026-05-31 · D12: launch-bound NN hot-path cuts (−15.6% QB) + `torch.compile` measured +169%/+62% (stays off on all archs); fused-AdamW MAE cost isolated deterministically to +0.89% base-NN / −0.18% attention · (PR #655) · → ADR-0012
- 2026-05-31 · D1: per-position `min_games_per_season` knob — RB/WR/TE→1, QB deferred; triggers a 6-position retrain · (PR #656) · → ADR-0001
- 2026-05-31 · Distributed 48 decision-scoped entries from the frozen Update history into their per-decision `## Changelog` sections; 13 non-decision entries (serving/analysis/CI/tooling) remain in architecture-history.md · → all ADRs
- 2026-05-31 · Local parallel trainer: work-conserving CPU core pool (`src/shared/core_pool.py`) replaces the static per-slice `LGBM_N_JOBS` (immutable post-spawn) — each position leases `ceil(cores/active)` per CPU stage so cores freed by finished positions widen survivors' thread counts; numerically inert, opt-in via `FF_CORE_POOL_ADDR`; dispatch order from measured `benchmark_history` · (PR #670) · → ADR-0017
- 2026-05-31 · `FF_CUDA_GRAPH` opt-in CUDA-graph NN training (sm_80+, off by default): 1.84× attn-NN speedup but NOT bit-inert (~0.5% eval drift — FP16+GradScaler amplifies a per-step-exact graph; LN/FP32/det-stop fixes all fail/cost the speedup) → local-iteration knob, not for benchmark A/Bs; off-by-default ⇒ production byte-identical · → ADR-0017
- 2026-06-01 · CUDA-graph benchmarkability follow-up: graph-vs-graph clean; BN warmup restore inert; fixed-scale 512 removes GradScaler schedule drift but graph-vs-eager still differs at fixed 2130 steps, so `FF_CUDA_GRAPH=1` A/Bs need graphed rebaselines and remain incomparable to eager baselines · → ADR-0017
- 2026-06-10 · tune_nn study namespace keys off the actual capture decision (`cuda_graph_enabled()`), not raw `FF_CUDA_GRAPH` truthiness (force-OFF override post-cutover); completes PR #1120 (which added the thread-graph namespace `scheduler_v2_graph` the env-keying never selected) · → ADR-0015
- 2026-06-11 · `FF_CUDA_GRAPH_FULL` opt-in full-step CUDA-graph capture (gather+forward+branchless-loss in one graph; tune jobs default-on in isolated `*_graphfull` study namespaces, training default-off pending Batch gates) · → ADR-0017
- 2026-06-15 · Prediction cache moved to an off-container CI build (refresh-splits builds + uploads it before the ECS roll, via `src/scripts/build_serving_cache.py`) + serving task bumped to 8 GB (deploy.yml now pins cpu/memory from `infra/aws/task-definition.json`) after a splits-refresh fingerprint drift left fresh tasks OOM-looping the in-container recompute · → ADR-0014
- 2026-06-15 · Ported the two stackable legacy NN ablations to `ab_harness` specs (`ab_attn_arch` drops `entropy`; `ab_scheduler_type` drops `plateau`) so they inherit the GPU-default N=24 stacked-seed regime; `rb_gate`/`batch_lr` evaluated and deliberately left eager · (PR pending) · → ADR-0020
- 2026-06-19 · Post-train ECS rollover re-added to `train-batch.yml` (`ecs_rollout` job: `force-new-deployment` + `wait services-stable`), partially reverting the 2026-05-21 simplification: the in-flight poller can't heal an architecture-changing retrain (#1175's opp-def-branch removal left serving load_state_dict'ing a two-branch checkpoint against single-branch code → NaN attn for QB/RB/WR/TE for ~4 days), so a per-train forced rollover guarantees a clean boot-time reload while the poller stays the between-train fast-path · (PR pending) · → ADR-0014
- 2026-06-22 · Warm pre-pulled GPU AMI for Batch cold-start: `infra/batch/build-warm-ami.sh` bakes the training image's base layers into an ECS-GPU AMI; `FF_BATCH_AMI_ID=<ami> setup.sh` attaches it to the GPU CE via a version-pinned `ff-warm-ami-lt` launch template (opt-in, default-unset no-op, GPU-CE-scoped) to skip the ~122 s image pull on the orchestration-bound cold-start · (PR pending) · → ADR-0022
- 2026-07-02 · Upcoming-week inference frame widened to season-to-date (mid-season attention-history/L3/`season_starts_to_date` cold-start fix, #1411; predictions sliced back to week W) + odds-less slate `spread_line` None guard (#1400) · (PR pending) · → ADR-0018
- 2026-07-04 · Docs: ADR-0020 context/changelog rescoped to the FP32+TF32 (AMP-off) fleet default (FP16 opt-in via FF_AMP_DTYPE=fp16, graphs effectively inert on the default); stale FP16 / 2.0-per-δ prose fixed in AGENTS.md, SETUP.md, ADR-0015 · (PR pending) · → ADR-0020
- 2026-07-05 · Serving dashboard rebranded to the Fantasy Football Predictor design system: midnight blue-black surface ramp + electric-blue `--accent` (green demoted to `--positive` success semantics), position/model hues promoted to CSS custom properties, new logo-mark favicon, and a persisted OLED night mode (`html[data-theme="oled"]`, header sun/moon toggle, pre-paint inline script; Chart.js colors now read the active theme's tokens) · (PR pending) · → ADR-0023
- 2026-07-05 · Frontend rewritten as React (sources `src/serving/frontend/`, esbuild-committed bundle at the old `static/js/app.js` path, Node-free runtime, CI `frontend-bundle` staleness guard); design-system component primitives adopted under `frontend/src/ds/` · (PR pending) · → ADR-0023
- 2026-07-05 · Changelog & Timeline dashboard tab: `/api/timeline` (live weekly per-source MAE incl. experts, per-week winner, common-rows edge, season summary) + committed owner-curated `src/serving/release_changelog.json` (seeded from real benchmark_history milestones) + React TimelineView (8th tab, `#timeline`; existing History keeps `#history`) · (PR pending) · → ADR-0023
- 2026-07-05 · Upcoming-week artifact gains NFL.com + RotoWire projections: CI builder fetches both feeds for the slate week (`load_nflcom_with_gsis_id` gains a `weeks=` passthrough with its own cache key; Sleeper already weekly), projects via the existing core helpers, folds an expert digest into the rebuild signature; homepage renders the columns feature-detected (old artifacts show the classic 3 columns) · (PR pending) · → ADR-0018
- 2026-07-06 · NextWeek "rank" sort flipped to per-position best-ranker head selection (LightGBM for RB/WR; selection, not ensembling) + FFToday backfill vet CLEAN (2013/2019/2024 sample) with the loader's season-list cache-key collision fixed (`_seasons_sig`, cache v2) + tracked expert-edge action plan (todo/expert-edge-action-plan.md) · (PR pending) · → ADR-0003
