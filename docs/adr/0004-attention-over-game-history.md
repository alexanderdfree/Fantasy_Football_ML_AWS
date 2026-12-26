# ADR-0004: Attention over game history (all positions)

**Status:** Accepted

**Decision.** All six positions set `POSITION_CONFIG.train_attention_nn=True`.
Each target combines its own learned attention over prior games with a shared
backbone for [static features](0006-explicit-per-position-feature-allowlist.md).
The game sequence contains up to 17 earlier games from the same season,
newest first, with padding masked on the right. The base NN, Ridge and
LightGBM keep their own tabular inputs.

**Context.** Rolling means lose order — "three good games then a bad one" looks identical to "one bad then three good." Attention over the last N games lets the model weight recent games higher, attend more to games pre-injury, and in principle learn role-change signals (backup becomes starter) that a fixed window can't capture.

**Score perspective and played games (2026-09-10).** The own-team and opponent-score history tokens must describe distinct sides of the same prior game. When joining on the opponent key, select the opponent's own score; selecting its already-relative opponent score would duplicate the player's own team score. Positive offensive participation also retains zero-stat games in the QB/RB/WR/TE sequence, with a valid history mask, before rolling/contextual features are built. No token contains the target game's outcome.

**Options considered.**

| Option | Signal captured | Trade-off |
|---|---|---|
| Rolling features alone | Fixed summaries of recent games | Low complexity, limited order information |
| LSTM / Transformer over history | Order and interactions | Overfitting risk in the original small-sample setting |
| Static features and attention over games (QB/RB/WR/TE/DST) | Current context and target-specific weights on earlier games | Depends on the history columns |
| Static features and nested attention (K) | Kick conditions within each game and recency across games | Depends on aligned game and kick observations |

**Chosen approach.** The outer game pool uses `d_model=32`, two attention heads
and learned positions for recency. K and DST originally used rolling features
alone. Their history inputs now preserve information that a rolling mean loses.

- **QB, RB, WR and TE** use the player's production, usage and game environment,
  including each prior game's final scores. RB pioneered this design. WR, QB
  and TE adopted game context and scores on 2026-06-05. QB omits team passing
  volume because it largely duplicates the QB's passing line. RB, WR and TE
  also condition their attention queries on static features. The separate
  opponent-defense stream is disabled for all four positions. See the June
  ablations in the [changelog](#changelog).
- **DST** uses two sequences. The defense's own token carries ten raw stats
  and `opp_qb_epa` from that game (`cc0c627`). Three redundant columns
  (`opp_scoring`, `opp_fumbles`, `opp_interceptions`) duplicated points allowed,
  fumble recoveries and interceptions and were dropped in #649. A separate
  pool reads the upcoming opponent's prior **offense** via
  [`opp_attn_history_stats`](../../src/dst/config.py). DST uses neither gated
  fusion nor a gated TD head.
- **K** pools up to ten kicks per game (`801b61a`), including kick distance,
  `fg_prob`, fourth-quarter status and wind. The model concatenates this
  summary with the same game's stats and context before pooling across games.
  This preserves the difference between three short makes in a dome and
  three long makes in high wind. PR #199 (`dff43fb`) removed the redundant
  `ATTN_L1_FEATURES` from the static branch.

**Empty history (2026-05-30).** With no prior games, the masked pool returns
zero and the history LayerNorm yields only its bias. The original season-opener
analysis found overprediction in this case. QB/RB/WR/TE/DST use a learned
per-target embedding when `history_mask.sum(dim=1)==0`. K uses its separate
nested path. The embedding starts at zero and adds no random draw. In the
recorded A/B, the deterministic Ridge, base NN and LightGBM results matched.
A separate embedding on the then-active opposing-defense stream was rejected.
Its empty weeks were already covered by the player opener signal in that test.

**Rejected.** The [LSTM proposal](../archive/design_lstm_multihead.md)
and a full Transformer would add substantial capacity for a small training
sample. The earlier rejection of attention for K and DST was reversed when
per-kick events and raw defensive game logs became available.

**References.** [Network definitions](../../src/shared/neural_net.py) include
`GatedHead`, `AttentionPool`, `MultiHeadNetWithHistory` and K's
`MultiHeadNetWithNestedHistory`. See the [game builder](../../src/features/engineer.py),
[kick builder](../../src/k/features.py), [K configuration](../../src/k/config.py)
and [DST configuration](../../src/dst/config.py). The implementation evolved
through `b31bdf7` → `c399c12` → `99d7086` → `cc0c627` → `801b61a`.
`PositionConfig.attn_no_history_embedding` controls `no_history_emb` in
`MultiHeadNetWithHistory`. The [empty-history analysis](../../src/analysis/rb_lgbm_disagreement_findings.md)
records the validation and rejected opponent-stream variant.

**K game-index contract.** The weekly observation frame defines the games in both nested-history branches. It includes observed games with no FG/PAT attempts: their game mask is true and every kick mask is false. Unused history slots have both masks false. Callers supply the complete in-season weekly history, and the builder selects strictly earlier games before joining kick records; an event-only table cannot define the outer slots. Existing weekly observations are preserved, and historical omissions are recovered only from actual special-teams participation by roster-designated kickers. This does not synthesize appearances from season rosters, byes, or inactive weeks. Per-game FG/PAT counts retain opportunity information alongside the pooled individual made/missed kicks.

## QB role reconstruction

Historical QB participation deliberately reconstructs unavailable or lagged
pregame role/injury information. This owner-approved proxy supplies
`is_top_available` and `inherited_opportunity` on historical rows. It is not a claim
that the archived feature was observable as of kickoff. Corrected player identities
and weekly roster-status semantics remain in force; a participating historical QB
cannot also contribute an unavailable role because of a conflicting absence record.

Rows marked `_is_upcoming=True` use the actual eligible roster population. Known
positive QB depth ranks choose the best available depth; prior expected opportunity
breaks ties and values the vacated role. If depth is unavailable, the prior-role
fallback is reported. Out/Doubtful and RES/INA exclusions apply before depth ranking.
Current/future game statistics never select an upcoming QB or enter its role history.
RB/WR/TE retain their roster-based availability behavior; K/DST are unaffected.

The live builder passes depth to feature engineering before role selection. Filling
the ordinary `depth_chart_rank` model feature afterward is insufficient: an active
backup with one high-opportunity appearance can otherwise outrank the expected
starter. Missing or stale role information remains a limitation, including planned
rest and late lineup changes.

Native historical benchmarks use the reconstructed proxy. Deployment-oriented
validation must separately replay prediction rows with pregame inputs while keeping
historical proxy training, common player-weeks, and scoring components fixed. The
[validation report](../../todo/qb-role-reconstruction-validation.md) distinguishes
these information regimes and records the production-pipeline evidence.

## Changelog

- 2026-12-26 · The [same constructor options](../../src/shared/position_config.py)
  drive training and pre-bundle reconstruction. Bundled models still use the
  recorded constructor. A single trainer consumes the ordered inputs of all
  three network types. Nested kick attention continues to skip graph capture.

- **2026-09-10** — Restore the intended historical QB participation proxy using
  corrected source data, and select upcoming QB roles with eligible pregame depth
  ranks before computing inheritance. Keep RB/WR/TE behavior unchanged and retain
  explicit fallback/coverage limits. (PR pending)

- **2026-09-10** — Normalize ESPN multi-slot WR ranks to legacy within-slot
  depth levels before filtering unidentified players. Compute availability
  over the same pregame roster population in training/live inference, including
  nonparticipants without fabricating history rows. Use weekly A01/I01
  descriptors for legacy pre-2016 rosters whose coarse status was overwritten
  by season data; use weekly NGS status thereafter. Unknown population coverage
  yields explicit neutral features. Cache historical K backfill PBP and isolate
  current-season overlays from the training release. (PR pending)

- **2026-09-10** — Correct the opponent-score lookup perspective and retain played offensive zero-stat observations in history. (PR pending)

- **2026-09-10** — **K empty-game history.** K's weekly game index now retains zero-FG/zero-PAT games already in the weekly feed and restores missing historical appearances from cached special-teams snaps, restricted to players designated K in the season roster. Identity resolution uses cached roster PFR/GSIS IDs and unique exact normalized roster aliases, with no live ID-feed dependency. Undefined no-attempt mean distance/probability stay NaN in both data eras so rolling means agree. Byes and inactive weeks are not synthesized from rosters. Both training and serving build the nested outer slots from the same weekly rows as their per-game aggregate branch: a real no-attempt game has a valid outer mask and an empty inner mask, while padding has both masks false. Made and missed kicks remain individual inner tokens; the existing 17-game/10-kick caps, same-season boundary, and four aggregate outputs remain unchanged. Empty games obtain venue/weather from schedules and contribute zero opportunity to subsequent rolling features. This changes K's training/evaluation population and requires retraining; it does not claim an architecture or accuracy improvement. (PR pending)

- **2026-06-20 (eager confirmation)** — **The condq production retrain (`ac3686f`) — the authoritative eager test — did NOT reproduce the stacked screen's wins.** Attention-NN Δ vs the pre-condq baseline `6502866` on the real FP16/graphed path: **RB flat** (MAE +0.045, RMSE +0.011), **TE flat** (+0.004 / +0.003), **WR regresses** (MAE −0.007, RMSE **+0.046**, corroborating the powered 24-seed screen). Ridge byte-identical across all six (condq is attention-only — the data-identity tell holds); QB/K/DST inert (K/DST byte-identical; QB's −0.021 MAE is #1197's training-skipped config baking in, not condq). **Kept ENABLED for RB/WR/TE anyway** as an owner forward-bet to stage the architecture for #1210 — **not** a measured production win. Serving verified healthy post-roll (all six positions finite `attn_nn`, `degraded_positions` empty, no NaN); `ecs_rollout` went red only on an `aws ecs wait services-stable` 10-min waiter timeout (the deployment completed in the background). **Lesson: stacked-FP32/LN screen ≠ eager-FP16 production — a stacked tail win need not transfer; the post-merge eager `benchmark_history` is authoritative (single-seed though, so itself noisy).**
- **2026-06-20** — **`condq` (context-conditioned attention queries, #121) ENABLED for RB.** A re-screen on **RMSE** (the prior round below judged MAE only — and the eager ablation extractor had been silently dropping RMSE, since fixed) found `condq` is MAE-flat but trims the boom/bust **tail**, and the effect is **position-specific** (Attention-NN Δ vs baseline, + = worse):

  | pos | regime | MAE Δ | RMSE Δ |
  |---|---|---|---|
  | **RB** | stacked N=24 | −0.002±0.024 | **−0.051±0.028** (better 24/24) |
  | TE | stacked N=24 | +0.029±0.012 | −0.073±0.033 (24/24) — tail-vs-median tradeoff, **not** taken |
  | K | eager 8-seed | −0.013±0.026 | −0.022±0.049 — within noise |
  | DST | eager 8-seed | −0.023±0.037 | +0.001±0.039 — within noise |
  | WR | stacked N=24 | +0.027±0.020 | +0.030±0.017 — regress |
  | QB | stacked N=24 | +0.093±0.272 | +0.135±0.385 — regress + destabilize |

  Runs `condq-screen-stacked-80494dd` (QB/RB/WR/TE N=24, same regime as `ab_attn_arch-…b5b46ea`) + `condq-screen-kdst-80494dd` (K/DST eager). **Mechanism:** `condq` projects the static feature vector into a per-row query delta, so each player retrieves the past games that resemble *this week's* matchup / role / game-script. That tail signal is strongly conditional for RB (workload / run-defense / game-script) — a player-side stand-in for the opp-defense branch disabled 2026-06-15 — but idiosyncratic for WR (coverage busts; only team-level pass-D is in the features) and overfit-prone for QB (largest `cond_proj` on a matchup-insensitive high-magnitude head). **Enabled for RB + WR + TE** via `PositionConfig.attn_condition_queries_on_static`, plumbed through `build_pipeline_config` **and** the `registry._{flat,nested}_attn_kwargs_static` served-kwargs path — it adds a `cond_proj` layer, so the trained and served architectures must match (contract-tested by `test_*_attn_kwargs_static_forwards_every_mapped_config_field`). RB on the clean win, TE for the tail (small median cost accepted), **WR as an owner forward-bet** — WR's screen regression is a *matchup-feature data gap* (CB-level/coverage signal absent from our features), not a broken mechanism, so the architecture is wired in now and re-screened when those features land (#1210); the eager `benchmark_history` is the authoritative WR test (revert if it regresses materially). QB stays OFF (overfit + destabilize); K/DST OFF (noise). Architecture-changing retrain (`ecs_rollout` reloads serving). PR #1198. See [todo/fixed-archive.md](../../todo/fixed-archive.md).
- **2026-06-19** — **Default-OFF attention-architecture extension ablation (MAE round): no winner on MAE.** The seven dormant `attn_*` flags (#109–121: learned-temperature, history-dropout, SwiGLU encoder, entropy, ALiBi[+`alibi_only`], self-attention encoder `selfattn`, context-conditioned queries) were finally benchmarked against the production AttentionPool. RB stacked N=24 (`ab_attn_arch-…b5b46ea`, L4/FP16) — every vmap-safe flag inside the 0.02 FP-MAE noise floor (best temp −0.0024 / condq −0.0021; alibi +0.0001; swiglu +0.0166). `selfattn` (vmap-incompatible, dropped from the stacked spec #1179) confirmed eagerly via the new `launch_ablate` Batch path (#1180): RB Δ +0.116±0.268 / QB Δ +0.076±0.078, worse on 14/16 seed-runs plus an RB seed blow-up — a regression, not a winner. **No winner on MAE** — but `condq` was later adopted for **RB** on an RMSE re-screen (entry above); the other six stay default-OFF. The attn-NN↔LightGBM gap is architecture, not these knobs. Ridge/base-MLP byte-identical across all arms (attention-only). See [todo/fixed-archive.md](../../todo/fixed-archive.md).
- **2026-06-15** — **Opponent-defense attention branch disabled for QB/RB/WR/TE.** The second `AttentionPool` over the opposing defense's per-game history (added 2026-04-23 #123 for QB/WR/TE, 2026-05-20 #214 for RB; activated by a non-empty `opp_attn_history_stats`) is set to `[]` in each `POSITION_CONFIG`, reverting the attention NN to its single-branch (pre-#123) shape. A 24-seed **stacked** Batch A/B on the production GPU metric path (`e7be5987e097:src/tuning/ab_opp_def.py`, run `ab_opp_def-20260615T061654Z`) measured the branch ON vs OFF and found it does **not** improve the attention NN: attn-NN MAE ON→OFF QB **−0.074** (and ON is 6× noisier — std 0.316 vs 0.050), RB **−0.027**, TE **−0.013**, WR **+0.009** (within ~1σ); the Q4 boom tier shows no systematic gain either. This **overturns #214's single-seed eager claim** (−0.164 RB) — the canonical "single-seed NN MAE is noise" failure mode. The branch only ever touched the attention NN (Ridge/NN/LGBM Δ=0.000 across all 192 cells), so disabling it is attention-only; the **static** `opp_def_*_L5` aggregates stay in `INCLUDE_FEATURES["defense"]` for Ridge/LightGBM. DST keeps its separate opp-**offense** branch (`opp_attn_kind="offense"`, untested here). Caveat: the A/B ran in the stacked LN/FP32/fixed-30-epoch regime (within-mode ON/OFF is the valid comparison); the post-merge eager retrain produces the authoritative `benchmark_history` numbers.
- **2026-06-05** — **Per-game game-script + final-score tokens for WR/QB/TE/K history.** The history sequence was *environment-blind* for WR/QB/TE (player stat line only) and carried only the Vegas implied total for K, so a 120-yard game in a 45-42 shootout looked identical to one in a 13-10 grind and the NN could not learn a player's conditional response to game script — the mechanism behind matchup booms/busts (predictions were "flat" across the season). Added the per-game game-script + realized-final-score tokens RB already carries to `attn_history_stats`: WR/TE gain `implied_team_total`, `implied_opp_total`, `is_home`, `days_rest`, `team_points_scored`, `opp_team_points_scored`, `team_pass_attempts`, `team_passing_yards`, `team_rush_attempts`; QB the same minus `team_pass_attempts`/`team_passing_yards` (collinear with its own attempts/passing_yards already in the sequence); K gains only `team_points_scored` (it sets `_schedule_merged` in [src/k/data.py](../../src/k/data.py), short-circuiting the schedule merge that produces `implied_opp_total`/`days_rest`; and its frame carries no schedule-matching `opponent_team`, so `opp_team_points_scored` would merge to a dead constant-zero column and is omitted). **Config-only** — every added column is already materialized at train time by `build_position_features` ([src/shared/feature_build.py](../../src/shared/feature_build.py): schedule + `team_box_score` merges) before `build_game_history_arrays` runs, so no splits regeneration / S3 re-upload. Leakage-safe (prior in-season games only; current-week counterparts stay on the static branch). Same eligible-reach discipline as D6 (per-game context on the history branch, not rolling features on the static branch). Benchmarked on the Batch retrain of WR/QB/TE/K — judged on per-target MAE *and* the `Var(pred)/Var(actual)` spread / matchup-extremity metric (the direct "are predictions still flat" check), since the overall-MAE delta is expected small (game-script is a minority of the week-to-week variance, most of which is irreducible).
- **2026-06-01** — Replaced stale module-level `{POS}_TRAIN_ATTENTION_NN` / `{POS}_ATTN_STATIC_FEATURES` wording with the current `POSITION_CONFIG` fields. Documentation-only.
- **2026-05-31** — **Newest-first history ordering.** The per-game attention sequences are now built most-recent-first (index 0 = last game, older games at higher indices, right-padded) instead of oldest-first. With the learned `attn_positional_encoding` (on for all six positions), the old oldest-first layout put the most-recent game at index `n_real-1` — a *different* absolute index per player depending on history length — so the positional embedding at any given index meant a different recency for everyone. Newest-first fixes each index to a constant "games ago", giving the embedding a consistent recency signal (recency dominates fantasy output). Applied uniformly across all three sequence builders: player game-history (`build_game_history_arrays`, all 6), opponent-defense (`build_opp_defense_history_arrays`, QB/RB/WR/TE/DST), and K's nested outer-game order (`build_nested_kick_history`). ALiBi (production-off; ablation-only) was kept recency-correct under the new convention: `games_ago == position index` (was `n_real-1-position`). Pure permutation of real games under a *learned* positional embedding, so not bit-inert — retrained and benchmarked.
- **2026-05-30** — D4 extended: **learned no-history embedding** for empty-history (season-opener) rows. A row with no prior in-season games (`n_prior_games==0`) has an all-padding history sequence → `AttentionPool` returns a zero vector → the per-target LayerNorm maps it to its constant bias, so the head fell back entirely on the hot static prior-season branch and over-predicted (RB opener bias **+1.13**, the worst non-Ridge model — the weak spot flagged in [src/analysis/rb_lgbm_disagreement_findings.md](../../src/analysis/rb_lgbm_disagreement_findings.md) Part 2). New `attn_no_history_embedding` `PositionConfig` knob (on for all five flat-attention positions QB/RB/WR/TE/DST; K's nested path excluded) swaps the dead vector for a per-target **learned** embedding, gated on `history_mask.sum(dim=1)==0`; zero-init + constructed last ⇒ draws no RNG ⇒ bit-identical to baseline at init ⇒ the flag OFF/ON A/B is exactly ceteris-paribus (Ridge/NN/LGBM MAE identical to 6 d.p.). Validated on the real pipeline: RB opener bias +1.13→+0.52, opener MAE 3.81→3.39 (seed 42, confirmed across a 2nd seed — direction robust, magnitude seed-sensitive since the baseline opener problem is itself seed-driven); QB/WR/TE/DST (seed 42) all non-negative — QB opener −0.245 MAE, DST overall −0.065, WR/TE flat-to-mild — no history-depth bucket regresses, overall MAE flat-to-slightly-better. **Rejected sub-variant:** mirroring the embedding onto the opp-defense branch — a defense's in-season history is empty iff week 1, and every week-1 player is also a season opener, so `opp-empty ⊆ player-empty` (99 ⊂ 159 RB rows); the opp embedding reaches no row the player embedding doesn't, double-counts the opener signal, and dilutes the player correction (degraded RB to opener bias +0.86 / overall 4.25). See [TODO.md](../../TODO.md) Fixed archive.
- **2026-04-21** — D2/D4/D6 reconciled with attention now running on all six positions (K nested per-kick + outer per-game; DST standard attention), DST target migration from 5 mixed-bucket heads to 10 raw stats, and the per-position `POSITION_CONFIG.attn_static_features` allowlist that blocks rolling features from leaking into the attention branch.
