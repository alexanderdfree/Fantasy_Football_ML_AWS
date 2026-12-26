# Fixed archive — index

### [FIXED] Upcoming projections conflated verified exceptions and game-day decisions with source failures
[Read the incident record](fixed-archive/upcoming-source-quality-2026-12.md).

### [FIXED] Synthetic feature tests could fetch team statistics
[Read the incident record](fixed-archive/local-feature-test-inputs.md).

### [FIXED] An equal-size checkpoint replacement could reuse stale accuracy results
[Read the incident record](fixed-archive/accuracy-checkpoint-reuse-2026-12.md).

### [FIXED] Python 3.15 slice constants disabled exact experiment reuse
[Read the incident record](fixed-archive/python-slice-reuse-2026-12.md).

### [FIXED] Experiment launch accepted incompatible grids and rejected two attention variants
[Read the incident record](fixed-archive/experiment-dispatch-2026-12.md).

### [FIXED] Inner folds inherited later-season training rules and game histories lacked key checks
[Read the incident record](fixed-archive/season-fold-integrity-2026-12.md).

### [FIXED] Training releases omitted the 2022–2024 expert references
[Read the incident record](fixed-archive/rolling-expert-reference-2026-12.md).

### [FIXED] Dashboard wiki source links used the placeholder GitHub owner
[Read the incident record](fixed-archive/wiki-github-owner-2026-12.md).

### [FIXED] Public examples and research records exposed private deployment details
[Read the incident record](fixed-archive/public-deployment-identifiers-2026-12.md).

### [FIXED] Snap history conflated players and lacked the available 2012 season
[Read the incident record](fixed-archive/snap-history-2026-12.md).

### [FIXED] Missing prior QB ratings were treated as measured zeros
[Read the incident record](fixed-archive/qb-prior-rating-2026-12.md).

### [FIXED] Source gaps displaced forecasts and serving mixed generations
[Read the incident record](fixed-archive/forecast-publication-2026-12.md).

### [FIXED] Experiment reuse missed runtime replacements and leaked command settings
[Read the incident record](fixed-archive/experiment-inputs-2026-12.md).

### [FIXED] A superseded automatic Batch run repeated a newer training fleet
[Read the incident record](fixed-archive/batch-overlapping-producer-wait-2026-12.md).

### [FIXED] Reloads changed input identities and could omit the serving generation
[Read the incident record](fixed-archive/aws-validation-identities-2026-12.md).

### [FIXED] Mid-week completed games froze upcoming refreshes and Week 16 live source gaps degraded coverage
[Read the incident record](fixed-archive/live-midweek-inactives-coverage-2026-12.md).

### [FIXED] Parallel device override, raw totals and stale serving refreshes
[Read the incident record](fixed-archive/consolidated-runtime-2026-12.md).

### [FIXED] Live snap history lacked a verified actual-observation fallback
[Read the incident record](fixed-archive/live-sleeper-snap-fallback-2026-10.md).

### [FIXED] Opening the dashboard template from disk stalled at the loading screen
[Read the incident record](fixed-archive/dashboard-file-preview-2026-12.md).

### [FIXED] Mobile dashboard controls exceeded the viewport
[Read the incident record](fixed-archive/mobile-dashboard-layout-2026-10.md).

### [FIXED] Dashboard team and DST logos depended on external image requests
[Read the incident record](fixed-archive/dst-local-team-logos-2026-10.md).

### [FIXED] Upcoming source coverage lost practice identities and London's weather
[Read the incident record](fixed-archive/live-source-coverage-2026-10.md).

### [FIXED] refresh-splits died seven times on the first play-by-play request of the D/ST pass
[Read the incident record](fixed-archive/nflverse-pbp-first-request-hang-2026-09.md).

### [FIXED] Model-vs-expert comparison graded a stale duplicate expert, used an expert-selected headline cohort and declared winners from noise
[Read the incident record](fixed-archive/expert-comparison-fairness-2026-09.md).

### [FIXED] Chaining a gate with its dependent action shipped a failing test and closed PRs #622 and #627
[Read the incident record](fixed-archive/gate-chaining-closed-prs-2026-05.md).

### [FIXED] PR #292 merged before its userdata ordering fix was committed
[Read the incident record](fixed-archive/pr-292-merged-without-late-fix.md).

### [FIXED] Rebase resolution committed conflict markers and rebased the wrong branch
[Read the incident record](fixed-archive/rebase-resolution-mistakes-2026-05.md).

### [FIXED] Worktree sessions wrote their edits into the parent checkout
[Read the incident record](fixed-archive/worktree-parent-checkout-edits-2026-05.md).

### [FIXED] Gated hurdle head reported the untruncated NB mean as the reception expectation
[Read the incident record](fixed-archive/ztnb-reception-expectation-2026-09.md).

### [FIXED] Hurdle count likelihoods lost probability mass and gradient direction at low positive rates
[Read the incident record](fixed-archive/count-likelihood-precision-2026-09.md).

### [FIXED] CI test scope missed unknown paths mixed with recognized changes
[Read the incident record](fixed-archive/ci-test-scope-rollout-2026-09.md).

### [FIXED] Optional comparison tables stayed loading and Timeline labels assumed two experts
[Read the incident record](fixed-archive/comparison-empty-ui-labels-2026-09.md).

### [FIXED] Nested (K) served-kwargs builder dropped `nn_head_hidden_overrides` the training factory consumes
[Read the incident record](fixed-archive/audit-1499-nested-served-kwargs-head-overrides.md).

### [FIXED] DST `build_data` fabricated team-week rows for unplayed fixtures
[Read the incident record](fixed-archive/audit-1499-dst-unplayed-fixtures.md).

### [FIXED] Web client retained stale Wiki responses, hidden filters and mismatched comparison claims
[Read the incident record](fixed-archive/runtime-web-client-audit-2026-09.md).
### [FIXED] iOS client retained stale responses, colliding run identities and broken Wiki navigation
[Read the incident record](fixed-archive/runtime-ios-client-audit-2026-09.md).
### [FIXED] Provider hook paths, workflow inputs and infrastructure ownership diverged
[Read the incident record](fixed-archive/runtime-tooling-audit-2026-09.md).

### [FIXED] benchmark-batch spliced the unvalidated `image_sha` dispatch input into a `python -c` source string
[Read the incident record](fixed-archive/audit-1499-benchmark-batch-image-sha-injection.md).

### [FIXED] Comparison coverage, FFToday cache identity and analysis reporting seeds (from #1565)
[Read the incident record](fixed-archive/runtime-serving-analysis-audit-2026-09.md).
### [FIXED] Architecture tab still described the pre-#870 Huber loss and the retired `val_mae_total` monitor
[Read the incident record](fixed-archive/audit-1499-architecture-tab-training-loop-copy.md).

### [FIXED] CI image-cache exports were discarded on exact hits
[Read the incident record](fixed-archive/ci-roi-scoping-image-cache-2026-09.md).

### [FIXED] Exact experiment reuse and prediction-cache identity
[Read the incident record](fixed-archive/exact-experiment-reuse.md).

### [FIXED] A/B job revisions retained mutable image tags
[Read the incident record](fixed-archive/batch-experiment-image-digest-pins.md).

### [FIXED] Upcoming refresh mixed legacy hydration with historical provider replay
[Read the incident record](fixed-archive/upcoming-sealed-data-live-provider-boundaries.md).

### [FIXED] K and D/ST cross-validation folds imputed game context before slicing
[Read the incident record](fixed-archive/kdst-fold-imputation-2026-09.md).
### [FIXED] Consolidated data isolation, truth provenance and client boundaries
[Read the incident record](fixed-archive/consolidated-contract-review-followup.md).

### [FIXED] Consolidated offline comparison and provider-cache boundaries
[Read the incident record](fixed-archive/consolidated-evaluation-review-followup.md).

### [FIXED] Reporting discarded optional model-selection provenance
[Read the incident record](fixed-archive/selection-reporting-provenance.md).

### [FIXED] Fantasy-point RMSE selection could not be compared against the raw-stat selectors (machinery added; defaults unchanged)
[Read the incident record](fixed-archive/nn-selection-metric-alignment.md).
### [FIXED] Scheduled maintenance used the superseded cache and rollout protocols
[Read the incident record](fixed-archive/maintenance-contract-consolidation-2026-09.md).

### [FIXED] Consolidated research dataset, population and execution contracts
[Read the incident record](fixed-archive/consolidated-research-review-followup.md).

### [FIXED] Expert forecasts lost scoring components outside the model target list
[Read the incident record](fixed-archive/expert-forecast-scoring-components.md).

### [FIXED] Pipeline reports scored full fantasy points and merged seasons' weekly slates
[Read the incident record](fixed-archive/pipeline-reporting-truth-2026-09.md).
### [FIXED] QB availability rewrite removed the intended historical role proxy
[Read the incident record](fixed-archive/qb-role-reconstruction.md).

### [CONFIRMED — ship pending] E2 O-line continuity for TE (expert-edge Phase 2b)
[Read the incident record](fixed-archive/oline-continuity-confirmation-2026-07.md).

### [TESTED, REJECTED] B2 team PROE / pace season-to-date features (expert-edge Phase 2 RB-ordering lever)
[Read the incident record](fixed-archive/proe-pace-rejection-2026-07.md).

### [FIXED] Validation loss averaged batch means, over-weighting a short final batch
[Read the incident record](fixed-archive/validation-sample-weighting-2026-09.md).
### [TESTED, REJECTED] Week-1 empty-history calibration arms (career games-gap, implied-total×no-history, RB returning re-add) — no arm clears the gates; QB attention destabilizes; the measurement reframes the cohort to QB/K-only
[Read the incident record](fixed-archive/week1-games-gap-rejection-2026-07.md).

### [FIXED] Delayed upcoming refreshes and artifact replacement reduced availability
[Read the incident record](fixed-archive/upcoming-refresh-availability-2026-09.md).

### [FIXED] DST scoring semantics, historical expert eligibility and offline comparison cohorts
[Read the incident record](fixed-archive/expert-fairness-scoring-eligibility-cohorts-2026-09.md).

### [FIXED] Timeline used incompatible actuals, source populations, and hindsight winners
[Read the incident record](fixed-archive/timeline-fair-comparisons.md).

### [FIXED] Live QBR qualification and roster/practice identity joins omitted available data
[Read the incident record](fixed-archive/live-source-identity-qbr-2026-09.md).

### [FIXED] Concurrent model/cache publication and serving recovery failures
[Read the incident record](fixed-archive/serving-publication-concurrency-2026-09.md).

### [FIXED] Training labels, role semantics, identity joins and raw/split generations diverged
[Read the incident record](fixed-archive/training-data-audit-remediation-2026-09.md).

### [FIXED] Out-of-order and late Batch runs lost or mislabeled History rows
[Read the incident record](fixed-archive/training-history-arrivals.md).

Historical evidence, retrieved one issue at a time. Search these titles, then open only the matching entry. Old paths, settings, measurements and prescriptions describe the incident at its recorded revision; verify the current implementation and relevant ADR before reusing a fix. Current standing constraints live in [the stop rules](../agent-guides/stop-rules.md).

### [FIXED] Incomplete cache/model identity and uncoordinated artifact publication
[Read the incident record](fixed-archive/design-boundary-contracts-2026-09.md).

### [FIXED] Shared projected components define both sides of expert comparison
[Read the incident record](fixed-archive/shared-component-comparison-2026-09.md).

### [FIXED] Skill metadata and workflow assumptions broke loading and safe delivery
[Read the incident record](fixed-archive/skill-workflow-repairs-2026-09.md).

Add a resolved issue as a separate file in `todo/fixed-archive/` using `### [FIXED] Title` and **File(s) / What / Fix / Lesson**. Add its heading and link here. Keep entries focused; update an existing lesson rather than repeating the same incident across guidance files.

The original headings remain here so existing fragment links still resolve.

### [FIXED] Experiments lost seeds, native frames, matched controls and scoring identity
[Read the incident record](fixed-archive/runtime-experiment-audit-2026-09.md).

### [FIXED] Failed CUDA optimizer capture retained warmup updates
[Read the incident record](fixed-archive/runtime-cuda-rollback-2026-09.md).

### [FIXED] Remote SessionStart installed outside the intended virtual environment
[Read the incident record](fixed-archive/remote-session-bootstrap.md).

### [FIXED] macOS tests and benchmarks crashed with multiple OpenMP runtimes
[Read the incident record](fixed-archive/macos-openmp-runtime-conflict.md).

### [FIXED] Post-PR hook revived a merge bypass and omitted deletion verification
[Read the incident record](fixed-archive/fixed-post-pr-hook-merge-gates.md).

### [FIXED] Startup guidance exceeded its load limit and duplicated stale decisions
[Read the incident record](fixed-archive/context-consolidation-2026-09.md).

### [FIXED] Training population and score semantics hid played games and changed targets
[Read the incident record](fixed-archive/training-data-semantics-2026-09.md).

### [FIXED] K no-attempt games disappeared from training and nested history
[Read the incident record](fixed-archive/fixed-k-no-attempt-games-disappeared-from-training-and-nested-history-8e454eb2.md).

### [FIXED] Lint CI drifted from the development Ruff pin
[Read the incident record](fixed-archive/fixed-lint-ci-drifted-from-the-development-ruff-pin-64a33e1e.md).

### [FIXED] K/DST missing from the live upcoming-week prediction path
[Read the incident record](fixed-archive/fixed-k-dst-missing-from-the-live-upcoming-week-prediction-path-e13201f8.md).

### [FIXED] Current-tree bloat: duplicated experiment execution, copied helpers, and unused skip markers
[Read the incident record](fixed-archive/fixed-current-tree-bloat-duplicated-experiment-execution-copied-helpers-and-0fd73d92.md).

### [FIXED] Serving Torch pin drifted from training and used the wrong index priority
[Read the incident record](fixed-archive/fixed-serving-torch-pin-drifted-from-training-and-used-the-wrong-index-prior-3cc6dfab.md).

### [FIXED] Expert comparison mixed scoring labels, coverage, and postseason-selected leaders
[Read the incident record](fixed-archive/fixed-expert-comparison-mixed-scoring-labels-coverage-and-postseason-selecte-070f28ba.md).

### [FIXED] Batch and alternate benchmark paths silently omitted elite cohort metrics (#1537)
[Read the incident record](fixed-archive/fixed-batch-and-alternate-benchmark-paths-silently-omitted-elite-cohort-metr-add67964.md).

### [FIXED] ESPN absent from historical expert comparisons
[Read the incident record](fixed-archive/fixed-espn-absent-from-historical-expert-comparisons-083a84ba.md).

### [FIXED] Live history omitted the current season and the held-out year's career context
[Read the incident record](fixed-archive/fixed-live-history-omitted-the-current-season-and-the-held-out-year-s-career-02519b09.md).

### [FIXED] QBR's schema-valid source was frozen at 2023
[Read the incident record](fixed-archive/fixed-qbr-s-schema-valid-source-was-frozen-at-2023-24867e14.md).

### [FIXED] Partial practice coverage silently became full participation
[Read the incident record](fixed-archive/fixed-partial-practice-coverage-silently-became-full-participation-58895c11.md).

### [FIXED] Live venue fields were neutralized and implied totals reversed
[Read the incident record](fixed-archive/fixed-live-venue-fields-were-neutralized-and-implied-totals-reversed-a6fc22eb.md).

### [FIXED] Machine-specific Codex catalog path prevented session startup on macOS
[Read the incident record](fixed-archive/fixed-machine-specific-codex-catalog-path-prevented-session-startup-on-macos-bdf22102.md).

### [FIXED] Upcoming-week builder read an ESPN WAF 403 outage as "offseason" — 20 days of green CI while serving a frozen artifact
[Read the incident record](fixed-archive/fixed-upcoming-week-builder-read-an-espn-waf-403-outage-as-offseason-20-days-3a88f25f.md).

### [FIXED] Batch-split benchmark rows recorded `{model}_top12 = 0` for a month — split branches never computed `*_ranking`, and the summary defaulted the hole to 0
[Read the incident record](fixed-archive/fixed-batch-split-benchmark-rows-recorded-model-top12-0-for-a-month-split-br-148c2888.md).

### [FIXED] NextWeek NFL.com column rendered as a wall of `--` off-season — expert columns were pair-gated, not per-source
[Read the incident record](fixed-archive/fixed-nextweek-nfl-com-column-rendered-as-a-wall-of-off-season-expert-column-197d5815.md).

### [FIXED] FFToday loader parquet-cache key collided across season lists — a sampled pull silently served a later full-range request
[Read the incident record](fixed-archive/fixed-fftoday-loader-parquet-cache-key-collided-across-season-lists-a-sample-923afc4c.md).

### [FIXED] RB team-HHI L3 rollings not stint-aware — a traded RB inherited the old team's backfield concentration (the missed second half of #1192/#1193)
[Read the incident record](fixed-archive/fixed-rb-team-hhi-l3-rollings-not-stint-aware-a-traded-rb-inherited-the-old-3b3d79de.md).

### [FIXED] DST `def_fumble_rec` summed opponent offensive fumbles-lost — undercounted real recoveries ~14% (missed special-teams), a scored 2-pt target head
[Read the incident record](fixed-archive/fixed-dst-def-fumble-rec-summed-opponent-offensive-fumbles-lost-undercounted-e0b4e4de.md).

### [FIXED] Pre-PR B2 benchmark gate: mtime freshness + hand-maintained path map → content fingerprints + scope_positions single-sourcing
[Read the incident record](fixed-archive/fixed-pre-pr-b2-benchmark-gate-mtime-freshness-hand-maintained-path-map-cont-e44f1742.md).

### [FIXED] Upcoming-week inference sliced its frame to one week — every mid-season week served as a Week-1 cold start (+ odds-less slate crash)
[Read the incident record](fixed-archive/fixed-upcoming-week-inference-sliced-its-frame-to-one-week-every-mid-season-74542986.md).

### [FIXED] Ruff's mtime+size cache false-skipped the per-file format hooks on same-size same-mtime-tick rewrites
[Read the incident record](fixed-archive/fixed-ruff-s-mtime-size-cache-false-skipped-the-per-file-format-hooks-on-sam-821c28b0.md).

### [FIXED] Inheritance out-set never matched relocated/gamebook team codes — `inherited_opportunity` silently 0 for OAK/SD/STL + ARZ/BLT/CLV/HST/SL seasons
[Read the incident record](fixed-archive/fixed-inheritance-out-set-never-matched-relocated-gamebook-team-codes-inheri-27c2cefa.md).

### [FIXED] TE/WR `prior_season_mean_catch_rate` skipped the leak-safe train-mean fill — rookies zero-filled to a strong negative z-score (RB #390 class)
[Read the incident record](fixed-archive/fixed-te-wr-prior-season-mean-catch-rate-skipped-the-leak-safe-train-mean-fi-7e5fd6c4.md).

### [FIXED] RB/TE team-share L3 rollings not stint-aware — mid-season trades mixed two teams' volume in the denominator (WR #674 class)
[Read the incident record](fixed-archive/fixed-rb-te-team-share-l3-rollings-not-stint-aware-mid-season-trades-mixed-t-ff783811.md).

### [FIXED] `_fetch_depth` cached partial depth coverage on a mid-season ESPN 404 — one transient miss poisoned the cache forever
[Read the incident record](fixed-archive/fixed-fetch-depth-cached-partial-depth-coverage-on-a-mid-season-espn-404-one-d9b16b2e.md).

### [FIXED] Stale `WIKI_DOCS` `attribution` entry broke `test_wiki` after `ATTRIBUTION.md` deletion
[Read the incident record](fixed-archive/fixed-stale-wiki-docs-attribution-entry-broke-test-wiki-after-attribution-md-286d5fd5.md).

### [TESTED] Attention-architecture default-OFF extensions (PRs #109–121) — 6 rejected; `condq` adopted for RB+WR+TE on an RMSE re-screen (WR a data-gap forward bet, #1210)
[Read the incident record](fixed-archive/tested-attention-architecture-default-off-extensions-prs-109-121-6-rejected-f1bf1cff.md).

### [FIXED] Attention NN MAE/RMSE missing for QB/RB/WR/TE in the Comparison + Model-Performance tabs — stale serving container after an architecture-changing retrain; in-flight poller can't heal it, no post-train ECS rollover
[Read the incident record](fixed-archive/fixed-attention-nn-mae-rmse-missing-for-qb-rb-wr-te-in-the-comparison-model-5a0bb8e1.md).

### [FIXED] Serving OOM-loop after a splits refresh — in-container prediction-cache recompute OOMs the 2-worker task; moved to a CI build + 8 GB
[Read the incident record](fixed-archive/fixed-serving-oom-loop-after-a-splits-refresh-in-container-prediction-cache-223db740.md).

### [FIXED] NFL.com Season Leaders column served all-null ("undefined") — numpy.int64 seasons rejected by nflreadpy's strict `isinstance(season, int)`
[Read the incident record](fixed-archive/fixed-nfl-com-season-leaders-column-served-all-null-undefined-numpy-int64-se-da2fdeb8.md).

### [FIXED] Batch tune default `--n-jobs auto` died at the ENTRYPOINT — launch_tune's string sentinel vs train.py's `type=int`
[Read the incident record](fixed-archive/fixed-batch-tune-default-n-jobs-auto-died-at-the-entrypoint-launch-tune-s-st-11ab4a4f.md).

### [FIXED] `python -m src.serving.app` served 404 for every route — the `__main__` branch ran a route-less duplicate Flask app
[Read the incident record](fixed-archive/fixed-python-m-src-serving-app-served-404-for-every-route-the-main-branch-ra-e4a14aca.md).

### [FIXED] "xdist race" unit flake — from-import copies of `_load_schedules` bypassed the conftest schedules stub; tests also fetched-and-wrote the REAL data/raw cache
[Read the incident record](fixed-archive/fixed-xdist-race-unit-flake-from-import-copies-of-load-schedules-bypassed-th-c98863be.md).

### [TESTED, REJECTED] vmap stacked seed-ensemble training (Lever C) — same-seed determinism across execution modes is unsatisfiable under fp32+Adam
[Read the incident record](fixed-archive/tested-rejected-vmap-stacked-seed-ensemble-training-lever-c-same-seed-determ-8b8c7741.md).

### [FIXED] Analysis prototypes' `_train_attention_holdout` calls broke on the `position` param — the signature guard only spot-checked a kwarg
[Read the incident record](fixed-archive/fixed-analysis-prototypes-train-attention-holdout-calls-broke-on-the-positio-ef8d1579.md).

### [FIXED] Inheritance RES/INA out-set was inert — the seasonal rosters frame passed the column guard
[Read the incident record](fixed-archive/fixed-inheritance-res-ina-out-set-was-inert-the-seasonal-rosters-frame-passe-fffb2c7a.md).

### [FIXED] train-batch cache-warm probe silently 404'd for weeks — stale apex SERVICE_URL
[Read the incident record](fixed-archive/fixed-train-batch-cache-warm-probe-silently-404-d-for-weeks-stale-apex-servi-776af4d6.md).

### [FIXED] train-batch wait timeout silently skipped the benchmark append (Spot starvation outlasted launch.py's 3h cap)
[Read the incident record](fixed-archive/fixed-train-batch-wait-timeout-silently-skipped-the-benchmark-append-spot-st-0a3d71ed.md).

### [FIXED] Concurrent thread-backend tune trials crash CUDA graph capture (cudaErrorIllegalState)
[Read the incident record](fixed-archive/fixed-concurrent-thread-backend-tune-trials-crash-cuda-graph-capture-cudaerr-88a35fdd.md).

### [FIXED] tune_nn study namespace keyed on raw FF_CUDA_GRAPH truthiness, not the actual capture decision
[Read the incident record](fixed-archive/fixed-tune-nn-study-namespace-keyed-on-raw-ff-cuda-graph-truthiness-not-the-8705fc38.md).

### [FIXED] Graphed thread-backend tunes resumed the eager `scheduler_v2` study (namespace 2×2 blind spot)
[Read the incident record](fixed-archive/fixed-graphed-thread-backend-tunes-resumed-the-eager-scheduler-v2-study-name-5e579002.md).

### [FIXED] refresh-splits verify gate false-positive recurrence: WR/TE `prior_season_mean_catch_rate` → S3 splits silently stale for 2 days
[Read the incident record](fixed-archive/fixed-refresh-splits-verify-gate-false-positive-recurrence-wr-te-prior-seaso-0598d954.md).

### [FIXED] MPS tune workers replayed identical TPE startup draws (fresh fixed-seed sampler per loop iteration)
[Read the incident record](fixed-archive/fixed-mps-tune-workers-replayed-identical-tpe-startup-draws-fresh-fixed-seed-3c08c0b5.md).

### [FIXED] Batch Spot queue stuck on g6-only capacity during us-east-1 g6 shortage
[Read the incident record](fixed-archive/fixed-batch-spot-queue-stuck-on-g6-only-capacity-during-us-east-1-g6-shortag-9b218ae9.md).

### [FIXED → REVERTED] Ridge collapsed every elite projection at Week 1 (season opener) on the upcoming-week board
[Read the incident record](fixed-archive/fixed-reverted-ridge-collapsed-every-elite-projection-at-week-1-season-opene-670680c8.md).

### [FIXED] Season Leaders expert columns were only partially live after cache recompute
[Read the incident record](fixed-archive/fixed-season-leaders-expert-columns-were-only-partially-live-after-cache-rec-49eb4d96.md).

### [FIXED] Season Leaders expert columns deploy rolled back because serving imported analysis-only code
[Read the incident record](fixed-archive/fixed-season-leaders-expert-columns-deploy-rolled-back-because-serving-impor-1e3c9ffc.md).

### [FIXED] refresh-splits.yml verify-before-publish ordering → train-batch fail-safe trained on STALE splits
[Read the incident record](fixed-archive/fixed-refresh-splits-yml-verify-before-publish-ordering-train-batch-fail-saf-994c7e5f.md).

### [FIXED] CUDA-graph capture fired on CPU-device trainers (FF_CUDA_GRAPH) → NaN / flaky NN tests on a GPU dev box
[Read the incident record](fixed-archive/fixed-cuda-graph-capture-fired-on-cpu-device-trainers-ff-cuda-graph-nan-flak-c5727b0d.md).

### [FIXED] GPU-resident dataloaders engaged on CPU-device trainers → flaky @integration regression tests on a GPU box
[Read the incident record](fixed-archive/fixed-gpu-resident-dataloaders-engaged-on-cpu-device-trainers-flaky-integrat-03e852a6.md).

### [FIXED] shap>=0.52 (requires-python >=3.12) broke all training/tuning workflows pinned to runner Python 3.11
[Read the incident record](fixed-archive/fixed-shap-0-52-requires-python-3-12-broke-all-training-tuning-workflows-pin-005f0093.md).

### [REMOVED] SOCI lazy-loading never worked on AWS Batch (ECS-EC2 unsupported)
[Read the incident record](fixed-archive/removed-soci-lazy-loading-never-worked-on-aws-batch-ecs-ec2-unsupported-cad86f95.md).

### [FIXED] Batch CE stuck on g4dn — `setup.sh` reconcile updated the launch template but never `instanceTypes`
[Read the incident record](fixed-archive/fixed-batch-ce-stuck-on-g4dn-setup-sh-reconcile-updated-the-launch-template-45665a93.md).

### [FIXED] Blocked Chart.js CDN took down the entire serving UI
[Read the incident record](fixed-archive/fixed-blocked-chart-js-cdn-took-down-the-entire-serving-ui-9ab73c1e.md).

### [FIXED] Attention batch/LR ablation applied to production defaults
[Read the incident record](fixed-archive/fixed-attention-batch-lr-ablation-applied-to-production-defaults-b6752d9a.md).

### [FIXED] Small-N attention batch audit superseded by paired batch/LR run
[Read the incident record](fixed-archive/fixed-small-n-attention-batch-audit-superseded-by-paired-batch-lr-run-17dd5bd3.md).

### [FIXED] Codex PR hooks stopped matching raw quoted command text
[Read the incident record](fixed-archive/fixed-codex-pr-hooks-stopped-matching-raw-quoted-command-text-40e5015f.md).

### [FIXED] Codex hooks compared unresolved paths and treated failed PR commands as successful
[Read the incident record](fixed-archive/codex-hook-path-and-result-validation-2026-09.md).

### [FIXED] Split promotion could write through a symlink in the parent checkout
[Read the incident record](fixed-archive/split-promotion-symlinks-2026-12.md).

### [FIXED] LGBM Optuna tuning now uses leased core pooling and 3-seed trial scoring
[Read the incident record](fixed-archive/fixed-lgbm-optuna-tuning-now-uses-leased-core-pooling-and-3-seed-trial-scori-1618e1d1.md).

### [FIXED] `benchmark --cv` consolidated into rolling-origin reporting
[Read the incident record](fixed-archive/fixed-benchmark-cv-consolidated-into-rolling-origin-reporting-68d312c0.md).

### [FIXED] Codex static model catalog verified for 1M WSL local context accounting
[Read the incident record](fixed-archive/fixed-codex-static-model-catalog-verified-for-1m-wsl-local-context-accountin-bf5aad43.md).

### [FIXED] QB rookie early-game calibration added as a phase-only static feature
[Read the incident record](fixed-archive/fixed-qb-rookie-early-game-calibration-added-as-a-phase-only-static-feature-cde70fe5.md).

### [FIXED] Claude-audit Tier B no-MAE remediation hardened orchestration and serving guards
[Read the incident record](fixed-archive/fixed-claude-audit-tier-b-no-mae-remediation-hardened-orchestration-and-serv-e47da44e.md).

### [FIXED] Claude-audit Tier A no-MAE remediation removed stale docs/tests and orphan helpers
[Read the incident record](fixed-archive/fixed-claude-audit-tier-a-no-mae-remediation-removed-stale-docs-tests-and-or-e654a9ce.md).

### [FIXED] Cohort/subgroup analysis scripts consolidated into one registry CLI
[Read the incident record](fixed-archive/fixed-cohort-subgroup-analysis-scripts-consolidated-into-one-registry-cli-740870fe.md).

### [FIXED] Literal RB ascension model undershoot measured on the 2025 test cohort
[Read the incident record](fixed-archive/fixed-literal-rb-ascension-model-undershoot-measured-on-the-2025-test-cohort-beb2ea80.md).

### [FIXED] CUDA graph GradScaler benchmarkability follow-up resolved
[Read the incident record](fixed-archive/fixed-cuda-graph-gradscaler-benchmarkability-follow-up-resolved-d043390c.md).

### [FIXED] core_pool lease release returned before the coordinator processed the release
[Read the incident record](fixed-archive/fixed-core-pool-lease-release-returned-before-the-coordinator-processed-the-bc4785f4.md).

### [FIXED] core_pool `AF_UNIX` coordinator crashed on macOS — `sun_path` guard hard-coded Linux's 108, not macOS's 104
[Read the incident record](fixed-archive/fixed-core-pool-af-unix-coordinator-crashed-on-macos-sun-path-guard-hard-cod-f126c87e.md).

### [FIXED] Train-only `MIN_GAMES_PER_SEASON=6` filter hurt cold-start prediction — relaxed to 1 per-position for RB/WR/TE
[Read the incident record](fixed-archive/fixed-train-only-min-games-per-season-6-filter-hurt-cold-start-prediction-re-92259ee5.md).

### [FIXED] Expert prediction-interval bands under-covered — hvpkod NFL.com archive backfills 2021–2023 "projections" with box scores; detect via near-exact fraction, not residual std
[Read the incident record](fixed-archive/fixed-expert-prediction-interval-bands-under-covered-hvpkod-nfl-com-archive-7d6bb295.md).

### [INVESTIGATED] Stale on-disk splits cause false "missing feature" reports in completeness analysis
[Read the incident record](fixed-archive/investigated-stale-on-disk-splits-cause-false-missing-feature-reports-in-com-be5dd416.md).

### [INVESTIGATED, BENIGN] `snap_pct` imputation groups by raw `(position, week)` (not season-aware) — but the median branch is dead code
[Read the incident record](fixed-archive/investigated-benign-snap-pct-imputation-groups-by-raw-position-week-not-seas-45ad2c23.md).

### [FIXED] Legacy (≤2024) `depth_chart_rank` was stale by a week — chart labeled week W reflected week W-1's lineup
[Read the incident record](fixed-archive/fixed-legacy-2024-depth-chart-rank-was-stale-by-a-week-chart-labeled-week-w-f7e41173.md).

### [FIXED] Attention NN over-predicted season openers (empty in-season history) — learned no-history embedding
[Read the incident record](fixed-archive/fixed-attention-nn-over-predicted-season-openers-empty-in-season-history-lea-d1e4eece.md).

### [FIXED] Kickers duplicated in serving — every kicker shown twice (real row + phantom actual≈0 / null-pred twin)
[Read the incident record](fixed-archive/fixed-kickers-duplicated-in-serving-every-kicker-shown-twice-real-row-phanto-032d8876.md).

### [INVESTIGATED, NOT A BUG] RB LightGBM "underprediction" vs Ridge/NN is correct tree-vs-linear conservatism
[Read the incident record](fixed-archive/investigated-not-a-bug-rb-lightgbm-underprediction-vs-ridge-nn-is-correct-tr-3bffdaad.md).

### [FIXED] `pre-pr.sh` tool-location assumed the Unix `.venv/bin/` layout — blocked `gh pr create` on Windows
[Read the incident record](fixed-archive/fixed-pre-pr-sh-tool-location-assumed-the-unix-venv-bin-layout-blocked-gh-pr-2689165e.md).

### [TESTED, REJECTED] Draft-capital / combine rookie cold-start features — benchmark-flat; benefit lands only in non-best models
[Read the incident record](fixed-archive/tested-rejected-draft-capital-combine-rookie-cold-start-features-benchmark-f-3be5bb00.md).

### [FIXED] `train-batch.yml` raced `refresh-splits.yml` → every data-affecting merge auto-retrained one commit behind
[Read the incident record](fixed-archive/fixed-train-batch-yml-raced-refresh-splits-yml-every-data-affecting-merge-au-9601b6f0.md).

### [FIXED] Leaked `model-refresh-poll` daemon polluted sibling tests' global `boto3.client` mocks (CI flake)
[Read the incident record](fixed-archive/fixed-leaked-model-refresh-poll-daemon-polluted-sibling-tests-global-boto3-c-1e0ba5d0.md).

### [FIXED] `benchmark --cv` KeyError'd: `best_cv_alpha` (singular) vs `best_cv_alphas` (per-target dict)
[Read the incident record](fixed-archive/fixed-benchmark-cv-keyerror-d-best-cv-alpha-singular-vs-best-cv-alphas-per-t-95656077.md).

### [FIXED] Unified the three CI `detect` jobs onto one shared `scope_positions.py` helper
[Read the incident record](fixed-archive/fixed-unified-the-three-ci-detect-jobs-onto-one-shared-scope-positions-py-he-a9ef0951.md).

### [FIXED] `fill_nans_safe` dead code (and its self-pinning `TestFillNansSafe`) removed
[Read the incident record](fixed-archive/fixed-fill-nans-safe-dead-code-and-its-self-pinning-testfillnanssafe-removed-ca024ce7.md).

### [FIXED] WR `benchmark_ridge_variants.py` R² table carried the `recv_fl`/`rush_fl`/`td_pts` mislabel M18 left unfixed
[Read the incident record](fixed-archive/fixed-wr-benchmark-ridge-variants-py-r-table-carried-the-recv-fl-rush-fl-td-68416aab.md).

### [FIXED] `depth_chart_rank` `-1` missing-sentinel regressed QB attention NN 6.5→8.0 (2025 season has zero depth-chart coverage)
[Read the incident record](fixed-archive/fixed-depth-chart-rank-1-missing-sentinel-regressed-qb-attention-nn-6-5-8-0-25a5a200.md).

### [FIXED] Optuna NN trials trained the full pipeline (Ridge / ENet / LGBM / base NN) for an objective that only read attention val loss
[Read the incident record](fixed-archive/fixed-optuna-nn-trials-trained-the-full-pipeline-ridge-enet-lgbm-base-nn-for-f7c38943.md).

### [FIXED] `refresh-splits.yml` never called `build_features()` — 8c46b59 trained on parquets with 150 engineered cols silently zero-filled
[Read the incident record](fixed-archive/fixed-refresh-splits-yml-never-called-build-features-8c46b59-trained-on-parq-053c446c.md).

### [FIXED] `ecs_refresh_sentinel` belt-and-suspenders removed after in-flight refresh proven live across 3 retrain cycles
[Read the incident record](fixed-archive/fixed-ecs-refresh-sentinel-belt-and-suspenders-removed-after-in-flight-refre-1131d133.md).

### [FIXED] `/health` returned 503 on partial per-model failure → ECS killed serving tasks (single-task service had no redundancy)
[Read the incident record](fixed-archive/fixed-health-returned-503-on-partial-per-model-failure-ecs-killed-serving-ta-1099ab38.md).

### [FIXED] Code-review remediation: 110 of 113 findings landed across 3 file-disjoint, risk-tiered PRs
[Read the incident record](fixed-archive/fixed-code-review-remediation-110-of-113-findings-landed-across-3-file-disjo-b9c7951c.md).

### [FIXED] `_GPUResidentBatcher` drew permutations from CUDA RNG, diverging the per-epoch batch order from the CPU/MPS DataLoader path
[Read the incident record](fixed-archive/fixed-gpuresidentbatcher-drew-permutations-from-cuda-rng-diverging-the-per-e-e4e4d3fa.md).

### [FIXED] train-batch dedup_check false-skipped PR #309 against PR #307's no-op success run
[Read the incident record](fixed-archive/fixed-train-batch-dedup-check-false-skipped-pr-309-against-pr-307-s-no-op-su-bdd85967.md).

### [FIXED] "Verify model artifact freshness" step pointed at deleted `models/{POS}/model.tar.gz` mirror
[Read the incident record](fixed-archive/fixed-verify-model-artifact-freshness-step-pointed-at-deleted-models-pos-mod-a6984b6c.md).

### [FIXED] BLAS thread oversubscription hung sklearn ridge_tune on T4 after PR #301 unmasked the parallel CPU branch
[Read the incident record](fixed-archive/fixed-blas-thread-oversubscription-hung-sklearn-ridge-tune-on-t4-after-pr-30-560ede2d.md).

### [FIXED] `[docs-only]` substring-match false-positived on commits that *described* the feature
[Read the incident record](fixed-archive/fixed-docs-only-substring-match-false-positived-on-commits-that-described-th-e7ba686c.md).

### [FIXED] `[docs-only]` scan over the PR merge commit's `base.sha..HEAD` false-skipped tests.yml's entire fan-out (false green)
[Read the incident record](fixed-archive/fixed-docs-only-scan-over-the-pr-merge-commit-s-base-sha-head-false-skipped-113467ea.md).

### [FIXED] Duplicate `train-batch.yml` runs for the same merge SHA wasted ~15 min CI per duplicate
[Read the incident record](fixed-archive/fixed-duplicate-train-batch-yml-runs-for-the-same-merge-sha-wasted-15-min-ci-1e94bf2c.md).

### [FIXED] PR #280 (tuner-only chore) triggered a full 6-position retrain via `^src/batch/` regex
[Read the incident record](fixed-archive/fixed-pr-280-tuner-only-chore-triggered-a-full-6-position-retrain-via-src-ba-421dff22.md).

### [FIXED] DST `spread_line` and `div_game` silently zeroed by `merge_schedule_features` name-collision
[Read the incident record](fixed-archive/fixed-dst-spread-line-and-div-game-silently-zeroed-by-merge-schedule-feature-4a93e24c.md).

### [FIXED] K `pred_*_total` columns inflated because `build_pipeline_config` skipped `aggregate_fn` for K
[Read the incident record](fixed-archive/fixed-k-pred-total-columns-inflated-because-build-pipeline-config-skipped-ag-d655f56d.md).

### [FIXED] "Refresh ECS service" wall-clock dominated by AWS-default ALB drain + module-level S3 sync under `--preload`
[Read the incident record](fixed-archive/fixed-refresh-ecs-service-wall-clock-dominated-by-aws-default-alb-drain-modu-6e82733c.md).

### [FIXED] Repo cleanup: archive design docs, delete dead backtest, drop committed demo video
[Read the incident record](fixed-archive/fixed-repo-cleanup-archive-design-docs-delete-dead-backtest-drop-committed-d-6c055606.md).

### [FIXED] Benchmark `git_hash` still used run-level `$GITHUB_SHA`, not the stable image SHA (audit-320 F40/F41)
[Read the incident record](fixed-archive/fixed-benchmark-git-hash-still-used-run-level-github-sha-not-the-stable-imag-aa7fef97.md).

### [FIXED] Benchmark `git_hash` recorded the wrong SHA on rapid back-to-back merges
[Read the incident record](fixed-archive/fixed-benchmark-git-hash-recorded-the-wrong-sha-on-rapid-back-to-back-merges-1f905fce.md).

### [FIXED] K XP-only games had NaN venue (roof/surface/is_dome) — diagnostic-flagged segments cleared
[Read the incident record](fixed-archive/fixed-k-xp-only-games-had-nan-venue-roof-surface-is-dome-diagnostic-flagged-404428e4.md).

### [FIXED] K weather features (`game_wind`/`game_temp`) zeroed by catch-all fillna, not train-mean-filled
[Read the incident record](fixed-archive/fixed-k-weather-features-game-wind-game-temp-zeroed-by-catch-all-fillna-not-aa93e550.md).

### [PARTIALLY SUPERSEDED] K is at the noise floor — feature engineering on existing inputs will not improve MAE
[Read the incident record](fixed-archive/partially-superseded-k-is-at-the-noise-floor-feature-engineering-on-existing-0ede0b2c.md).

### [FIXED] K underprojection: stale PBP cache survived `fg_yards_made` schema addition
[Read the incident record](fixed-archive/fixed-k-underprojection-stale-pbp-cache-survived-fg-yards-made-schema-additi-847929b7.md).

### [FIXED] First-request cold start: `/api/predictions` blocked 30–60s after every ECS task replacement
[Read the incident record](fixed-archive/fixed-first-request-cold-start-api-predictions-blocked-30-60s-after-every-ec-37e75a76.md).

### [TESTED, REJECTED] RB hurdle_poisson on sparse-count heads regressed FP MAE
[Read the incident record](fixed-archive/tested-rejected-rb-hurdle-poisson-on-sparse-count-heads-regressed-fp-mae-bb986b83.md).

### [FIXED] Push-to-`main` training was sequential across positions; one T4 capped full retrain at ~120 min
[Read the incident record](fixed-archive/fixed-push-to-main-training-was-sequential-across-positions-one-t4-capped-fu-796bb99a.md).

### [FIXED] Attention sequences were stripped to variable-length lists then re-padded per batch
[Read the incident record](fixed-archive/fixed-attention-sequences-were-stripped-to-variable-length-lists-then-re-pad-60e90235.md).

### [FIXED] `_prepare_position_data` re-ran feature engineering on every Optuna trial and CLI invocation
[Read the incident record](fixed-archive/fixed-prepare-position-data-re-ran-feature-engineering-on-every-optuna-trial-a9c8da95.md).

### [FIXED] K `ATTN_L1_FEATURES` violated the per-position attention-static convention
[Read the incident record](fixed-archive/fixed-k-attn-l1-features-violated-the-per-position-attention-static-conventi-d1371a56.md).

### [FIXED] LightGBM `n_jobs=-1` "perf win" test was confounded by a co-resident `torch.compile` regression
[Read the incident record](fixed-archive/fixed-lightgbm-n-jobs-1-perf-win-test-was-confounded-by-a-co-resident-torch-3e5cc4a1.md).

### [FIXED] `torch.compile` cost +32% wall time on T4 (sm_75) with variable-length history
[Read the incident record](fixed-archive/fixed-torch-compile-cost-32-wall-time-on-t4-sm-75-with-variable-length-histo-b11900ba.md).

### [FIXED] Train freshness check anchored on `now()` instead of train-start
[Read the incident record](fixed-archive/fixed-train-freshness-check-anchored-on-now-instead-of-train-start-48c7112c.md).

### [FIXED] Serving tab choice didn't survive a page refresh
[Read the incident record](fixed-archive/fixed-serving-tab-choice-didn-t-survive-a-page-refresh-43449ed1.md).

### [FIXED] Wiki tables overflowed the page on narrow viewports
[Read the incident record](fixed-archive/fixed-wiki-tables-overflowed-the-page-on-narrow-viewports-5cb80e1e.md).

### [FIXED] Multiple serving-path layout breakages after the `src/{POS}/` → `src/{pos}/` rename
[Read the incident record](fixed-archive/fixed-multiple-serving-path-layout-breakages-after-the-src-pos-src-pos-renam-49ebefcf.md).

### [FIXED] K attention scaler metadata was missing the full `attn_static_features` list
[Read the incident record](fixed-archive/fixed-k-attention-scaler-metadata-was-missing-the-full-attn-static-features-5ed48295.md).

### [FIXED] K/DST evaluation totals reported a nonsense aggregate `total_r2`
[Read the incident record](fixed-archive/fixed-k-dst-evaluation-totals-reported-a-nonsense-aggregate-total-r2-79d599ef.md).

### [FIXED] Gunicorn `--preload` pre-warm broke ALB health checks during task replacement
[Read the incident record](fixed-archive/fixed-gunicorn-preload-pre-warm-broke-alb-health-checks-during-task-replacem-23f552a5.md).

### [FIXED] ECS `services-stable` waiter timed out under AZ rebalancing + grace-period drift
[Read the incident record](fixed-archive/fixed-ecs-services-stable-waiter-timed-out-under-az-rebalancing-grace-period-7b45faa5.md).

### [FIXED] NN aux total-loss removed entirely (was whitelisted per-position)
[Read the incident record](fixed-archive/fixed-nn-aux-total-loss-removed-entirely-was-whitelisted-per-position-bfabcc0d.md).

### [FIXED] Total aux loss double-counted adjustments
[Read the incident record](fixed-archive/fixed-total-aux-loss-double-counted-adjustments-5ccf1550.md).

### [FIXED] Softplus floor inflated low-scoring predictions (twice)
[Read the incident record](fixed-archive/fixed-softplus-floor-inflated-low-scoring-predictions-twice-1515c024.md).

### [FIXED] No feature clipping after StandardScaler
[Read the incident record](fixed-archive/fixed-no-feature-clipping-after-standardscaler-3dbe8ff1.md).

### [FIXED] `kicker_week_split` does not exist — app.py crashed on import
[Read the incident record](fixed-archive/fixed-kicker-week-split-does-not-exist-app-py-crashed-on-import-62135831.md).

### [FIXED] DST `pts_allowed_bonus` clamped to >= 0, but target ranges from -4 to +10
[Read the incident record](fixed-archive/fixed-dst-pts-allowed-bonus-clamped-to-0-but-target-ranges-from-4-to-10-b4a8295c.md).

### [FIXED] Pipeline evaluation added adjustment to predictions but not to the total target
[Read the incident record](fixed-archive/fixed-pipeline-evaluation-added-adjustment-to-predictions-but-not-to-the-tot-8580c062.md).

### [FIXED] `run_cv_pipeline` missing `non_negative_targets` on MultiHeadNet
[Read the incident record](fixed-archive/fixed-run-cv-pipeline-missing-non-negative-targets-on-multiheadnet-85bc90bf.md).

### [FIXED] Dead `adj_val`/`adj_test` variables after adjustment removal
[Read the incident record](fixed-archive/fixed-dead-adj-val-adj-test-variables-after-adjustment-removal-7325a575.md).

### [FIXED] Weather/Vegas features missing at inference in `src/serving/app.py`
[Read the incident record](fixed-archive/fixed-weather-vegas-features-missing-at-inference-in-src-serving-app-py-5eeee095.md).

### [FIXED] ReDoS risk in `/api/predictions` search and `int(week)` crash
[Read the incident record](fixed-archive/fixed-redos-risk-in-api-predictions-search-and-int-week-crash-94cc7012.md).

### [FIXED] Predictions are always PPR but API serves multiple scoring formats
[Read the incident record](fixed-archive/fixed-predictions-are-always-ppr-but-api-serves-multiple-scoring-formats-13fb3cee.md).

### [FIXED] RB test fixture missing `receiving_epa` and `receiving_air_yards` columns
[Read the incident record](fixed-archive/fixed-rb-test-fixture-missing-receiving-epa-and-receiving-air-yards-columns-3d34215f.md).

### [FIXED] DST prior-season feature alignment used `.values`
[Read the incident record](fixed-archive/fixed-dst-prior-season-feature-alignment-used-values-a4c59521.md).

### [FIXED] Feature column filtering could silently drop features at inference
[Read the incident record](fixed-archive/fixed-feature-column-filtering-could-silently-drop-features-at-inference-2bbdbed5.md).

### [FIXED] No API error handling
[Read the incident record](fixed-archive/fixed-no-api-error-handling-db4a258d.md).

### [FIXED] Huber delta asymmetry across targets starved count heads
[Read the incident record](fixed-archive/fixed-huber-delta-asymmetry-across-targets-starved-count-heads-f28ba594.md).

### [FIXED] Live projections hid source outages, retained stale views and omitted current player metadata
[Read the incident record](fixed-archive/fixed-live-projection-freshness-and-coverage.md).
