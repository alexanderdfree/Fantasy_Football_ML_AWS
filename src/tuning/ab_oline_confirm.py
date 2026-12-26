"""E2 O-line continuity — RotoWire-slate rolling-origin confirm pass (expert-edge Phase 2b).

The E2 screen (src/tuning/ab_oline_continuity.py) was borderline-positive on 2025:
the ATTENTION head's deep-lineup regret improved consistently, landing on the
served ranker for TE (regret@12 −2.25, 3/3 seeds) and QB (−2.82, 2/3), MAE flat;
the served RB/WR rankers (LightGBM) did not benefit. This confirm pass tests
whether that attention-head regret gain (a) survives the RotoWire-COVERED slate
(a fair expert-comparison population, not the full slate the screen used) and
(b) replicates across ROLLING-ORIGIN test seasons 2022-2025 (each a fresh
deployment-mirror retrain: train [2013..T-2], val T-1, test T) rather than the
single 2025 season — the two limitations the screen's gate flagged.

Structure (ab_rolling_origin_rotowire.py pattern): origins × the E2 toggle are
ab-harness variants. Each variant's frame_injector re-slices the full featured
frame to origin T (rolling_origin_folds) and, for the `_e2` arms, additionally
injects the E2 continuity features (reusing the continuity screen)
with its static feature list. The harness's artifact isolation
keeps the rolling-origin retrains from clobbering served {pos}/outputs. metric_fn
reports attn_nn / lgbm / rotowire optimal-lineup regret + hit@12 + Spearman on the
single shared RotoWire-covered slate (identical rows per arm → comparable regret
ceilings). Aggregate e2-vs-base per origin: E2 confirms if it lowers the attention
head's regret in ≥3/4 origins (toward RotoWire's ceiling).

RotoWire slate: pre-built data/raw/rotowire_slate_ppr_2018_2025.parquet (Sleeper
projections × the rosters sleeper→gsis bridge; on S3, synced into the container),
read in metric_fn — no in-container crosswalk fetch.

This is a historical replay tool. The legacy slate's scoring-component and
capture-time provenance are not certified by this module. Its results do not
establish a fair effect under today's shared-component or model-selection
policy; verify the archive's basis before using a replay to justify activation.
All variants stay opt-in and run eagerly so their model/cohort outputs agree.

Fleet (rolling-origin RETRAINS need GPU; ADR-0020 branch flow):
    python -m src.tuning.launch_ab --spec src.tuning.ab_oline_confirm --dry-run
    # smoke ONE cell first:
    python -m src.tuning.launch_ab --spec src.tuning.ab_oline_confirm \
        --positions TE --only origin2025_e2 --seeds 42
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Launcher-safe module imports only (os/numpy/pandas/ab_harness + the launcher-safe
# ab_oline_continuity helpers). Data imports are deferred until a worker runs the injector or metric.
from src.tuning.ab_harness import Variant, ab_main
from src.tuning.ab_oline_continuity import FEATURE_COLS, _inject_oline
from src.tuning.team_week import LINEUP_N, add_static_features, lineup_regret

POSITIONS = ["QB", "RB", "TE"]  # where the E2 screen moved a head (WR flat, dropped)
SEEDS = [42]  # the 4 rolling origins provide the replication, not seeds
SUPPORTS_STACKED = False  # Preserve eager per-origin model fits and metrics.
_ORIGINS = (2022, 2023, 2024, 2025)
_MIN_TRAIN = 2013
_ROTOWIRE_SLATE = "rotowire_slate_ppr_2018_2025.parquet"  # under CACHE_DIR (data/raw), S3-synced


# --------------------------------------------------------------------------- #
# Composed frame injector: rolling-origin re-slice (+ optional E2 inject)
# --------------------------------------------------------------------------- #
def _make_injector(test_season: int, with_e2: bool):
    def _inject(train, val, test):
        from src.data.split import rolling_origin_folds

        full = pd.concat([train, val, test], ignore_index=True)
        _, tr, va, te = rolling_origin_folds(
            full, test_seasons=[test_season], min_train_season=_MIN_TRAIN
        )[0]
        if with_e2:
            tr, va, te = _inject_oline(tr, va, te)
        return tr, va, te

    return _inject


# --------------------------------------------------------------------------- #
# Metric — attn/lgbm/rotowire regret on the shared RotoWire-covered slate
# --------------------------------------------------------------------------- #
def metric_fn(result: dict, position: str) -> dict[str, dict[str, float]]:
    from src.config import CACHE_DIR
    from src.shared.evaluation import compute_ranking_metrics
    from src.shared.evaluation_cohorts import regular_season_rows
    from src.training.context import raw_data_dir

    df = regular_season_rows(result["test_df"]).copy()
    df = df[df["fantasy_points"].notna()].copy()
    df["player_id"] = df["player_id"].astype(str)
    if df.empty or df["season"].nunique() != 1:
        raise ValueError("O-line confirmation requires one nonempty regular-season origin")
    season = int(df["season"].iloc[0])
    n = LINEUP_N[position]

    rw = pd.read_parquet(f"{raw_data_dir(CACHE_DIR)}/{_ROTOWIRE_SLATE}")
    rw = rw[(rw["position"] == position) & (rw["season"] == season)][
        ["player_id", "season", "week", "rotowire_pred"]
    ].copy()
    rw["player_id"] = rw["player_id"].astype(str)
    df = df.merge(rw, on=["player_id", "season", "week"], how="left", validate="one_to_one")
    compared = ["fantasy_points", "pred_attn_nn_total", "pred_lgbm_total", "rotowire_pred"]
    df[compared] = df[compared].apply(pd.to_numeric, errors="coerce")
    slate = df.loc[np.isfinite(df[compared]).all(axis=1)].copy()

    # Ridge overall MAE (sentinel feed; not constrained here — origins differ, so
    # every variant's expect_ridge_identical is None).
    out: dict[str, dict[str, float]] = {
        "Ridge": {"mae": float((df["pred_ridge_total"] - df["fantasy_points"]).abs().mean())}
    }
    cands = {
        "attn_nn": "pred_attn_nn_total",
        "lgbm": "pred_lgbm_total",
        "rotowire": "rotowire_pred",
    }
    for name, col in cands.items():
        rank = compute_ranking_metrics(slate, pred_col=col, top_k=12) if len(slate) else {}
        out[name] = {
            "regret": lineup_regret(slate, col, n),
            "hit12": rank.get("season_avg_hit_rate", float("nan")),
            "spearman": rank.get("season_avg_spearman", float("nan")),
            "slate_n": float(len(slate)),
            "slate_available": float(bool(len(slate))),
            "season": float(season),
        }
    return out


# --------------------------------------------------------------------------- #
# Variants: 4 origins × {base, e2}
# --------------------------------------------------------------------------- #
VARIANTS = [
    Variant(
        f"origin{season}_{arm}",
        retrospective_origin=season,
        cfg_mutator=add_static_features(FEATURE_COLS) if arm == "e2" else None,
        frame_injector=_make_injector(season, with_e2=arm == "e2"),
        label=f"rolling origin {season}: {label}",
    )
    for arm, label in (("base", "baseline"), ("e2", "+ O-line continuity"))
    for season in _ORIGINS
]
BASELINE = "origin2025_base"  # production split; pairwise e2-vs-base done per origin in aggregation


if __name__ == "__main__":
    ab_main(__spec__.name)
