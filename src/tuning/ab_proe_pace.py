"""A/B screen: B2 team PROE / pace season-to-date features (expert-edge Phase 2).

The expert-gap investigation (todo/expert-gap-investigation-2026-06.md) left RB as
the one ordering lever plausibly closable from data we already carry; the
new-sources research (todo/new-sources-research-2026-06.md §B2) ranked team
Pass-Rate-Over-Expected + neutral pace as the highest-confidence ordering
re-sorter. This spec screens that bundle: four season-to-date team-week rates
(PROE, neutral pass rate, neutral seconds/play, plays/game) built from nflfastR
play-by-play, lagged through W-1, broadcast onto player rows, and whitelisted
into every model plus the attention static branch (season-to-date rates are
static-eligible — they are not windowed player stats).

Judge on RANK metrics, not MAE (the edge being chased is ordering): per-model
hit@12 + Spearman (src.shared.evaluation.compute_ranking_metrics), per-week
optimal-lineup regret at the position's lineup size and at 12, and the a-priori
elite_top24 slice (benchmark._elite_top24_mask). Custom metrics land in
summary.json (print_report echoes only "mae").

Local (grid smoke; PBP network not required for the baseline identity cell):
    python -m src.tuning.ab_proe_pace --positions RB --only baseline --seeds 42 \
        --no-stacked-seeds -j 1

Fleet (eager — the metric needs all four pred columns; ADR-0020 branch flow):
    python -m src.tuning.launch_ab --spec src.tuning.ab_proe_pace --dry-run
    # smoke ONE arm cell before fanning out (#1187→#1212 lesson):
    python -m src.tuning.launch_ab --spec src.tuning.ab_proe_pace \
        --positions RB --only proe_pace --seeds 42
Variant names are bare identifiers so the ab-batch.yml `only` input accepts them.
"""

from __future__ import annotations

import pandas as pd

from src.tuning.ab_harness import Variant, ab_main
from src.tuning.team_week import add_static_features, inject_team_weeks
from src.tuning.team_week import metric_fn as metric_fn

POSITIONS = ["QB", "RB", "WR", "TE"]  # frame injection is QB/RB/WR/TE-only
SEEDS = [42, 123, 7]
SUPPORTS_STACKED = False  # These metrics require eager per-model outputs and cohorts.

# nflfastR columns the builder needs; pbp_data() drops absent columns silently,
# so _build_team_week_table gates on them loudly instead.
_PBP_COLS = (
    "game_id",
    "season",
    "week",
    "posteam",
    "drive",
    "pass",
    "pass_oe",
    "wp",
    "game_seconds_remaining",
    "qb_kneel",
    "qb_spike",
)
_REQUIRED_PBP = frozenset(_PBP_COLS) - {"qb_kneel", "qb_spike"}  # kneel/spike optional

_NEUTRAL_WP = (0.2, 0.8)  # win-probability band for "neutral game script"
_MAX_SNAP_GAP_S = 45.0  # within-drive snap-to-snap gaps above this are breaks, not pace

FEATURE_COLS = (
    "team_proe_std",
    "team_neutral_pass_rate_std",
    "team_neutral_sec_per_play_std",
    "team_plays_pg_std",
)


def _aggregate_team_games(pbp: pd.DataFrame) -> pd.DataFrame:
    """Per (game_id, season, week, posteam) raw pace/tendency aggregates.

    Kneels/spikes are dropped when the columns exist (they are clock plays, not
    tendency); pass_oe is NaN off dropback-eligible plays and mean() skips it.
    """
    df = pbp[pbp["posteam"].notna()].copy()
    for col in ("qb_kneel", "qb_spike"):
        if col in df.columns:
            df = df[df[col].fillna(0) == 0]

    neutral = df[(df["wp"] >= _NEUTRAL_WP[0]) & (df["wp"] <= _NEUTRAL_WP[1])]

    keys = ["game_id", "season", "week", "posteam"]
    out = df.groupby(keys, as_index=False).agg(
        game_proe=("pass_oe", "mean"),
        game_plays=("pass", "size"),
    )
    npass = neutral.groupby(keys, as_index=False).agg(game_neutral_pass_rate=("pass", "mean"))

    # Neutral seconds/play: within-(game, offense, drive) snap-to-snap clock
    # deltas; gaps > _MAX_SNAP_GAP_S are possession/quarter breaks, not pace.
    n = neutral.sort_values(
        keys + ["drive", "game_seconds_remaining"], ascending=[True] * 5 + [False]
    )
    gaps = -n.groupby(keys + ["drive"])["game_seconds_remaining"].diff()
    n = n.assign(_gap=gaps)
    n = n[(n["_gap"] > 0) & (n["_gap"] <= _MAX_SNAP_GAP_S)]
    npace = n.groupby(keys, as_index=False).agg(game_neutral_sec_per_play=("_gap", "mean"))

    out = out.merge(npass, on=keys, how="left").merge(npace, on=keys, how="left")
    return out


def _season_to_date_shift(games: pd.DataFrame) -> pd.DataFrame:
    """Expanding means through W-1 within (posteam, season) — leakage-safe.

    Shift is by GAME row (a team's previous completed game), so bye weeks are
    handled naturally; season groups reset, so openers are NaN and production
    fill_nans imputes the train mean (0.0 would be out-of-distribution — the
    ab_opp_coverage_wr convention).
    """
    g = games.sort_values(["posteam", "season", "week"]).reset_index(drop=True)
    grp = g.groupby(["posteam", "season"], sort=False)
    pairs = {
        "team_proe_std": "game_proe",
        "team_neutral_pass_rate_std": "game_neutral_pass_rate",
        "team_neutral_sec_per_play_std": "game_neutral_sec_per_play",
        "team_plays_pg_std": "game_plays",
    }
    for out_col, src_col in pairs.items():
        g[out_col] = grp[src_col].transform(lambda s: s.expanding().mean().shift(1))
    tbl = g[["posteam", "season", "week", *FEATURE_COLS]].rename(columns={"posteam": "recent_team"})
    # PBP posteam and the weekly frame's recent_team are both nflverse-native
    # (LA/LV/WAS...), so no team-code normalization — the redzone_pbp precedent.
    return tbl


def _build_team_week_table(seasons):
    from src.data import nfl_source

    pbp = nfl_source.pbp_data(seasons, list(_PBP_COLS))
    missing = _REQUIRED_PBP - set(pbp.columns)
    if missing:
        raise RuntimeError(
            f"PBP feed is missing required columns {sorted(missing)} — pbp_data drops "
            "absent columns silently, so failing loud instead of zeroing the feature."
        )
    return _season_to_date_shift(_aggregate_team_games(pbp))


def _inject_proe(train, val, test):
    return inject_team_weeks(
        (train, val, test), "proe_pace_teamweek_v1", FEATURE_COLS, _build_team_week_table
    )


VARIANTS = [
    Variant("baseline"),
    Variant(
        "proe_pace",
        cfg_mutator=add_static_features(FEATURE_COLS),
        frame_injector=_inject_proe,
        expect_ridge_identical=False,  # a real feature must move Ridge (else it didn't take)
        label="B2 bundle: PROE + neutral pass rate + neutral pace + plays/game (season-to-date)",
    ),
]


if __name__ == "__main__":
    ab_main(__spec__.name)
