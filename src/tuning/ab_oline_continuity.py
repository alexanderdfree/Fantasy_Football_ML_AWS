"""A/B screen: E2 offensive-line continuity features (expert-edge Phase 2b).

B2 team PROE/pace (src/tuning/ab_proe_pace.py) was TESTED, REJECTED as the RB
ordering lever (benchmark-flat on the served heads). E2 is the runner-up from the
new-sources research (§E2, todo/new-sources-research-2026-06.md:109-121): O-line
*continuity* — starting-five stability — is orthogonal to team pass-volume and
the research's second-best in-house RB signal. Built from the PFR snap_counts the
repo already ingests (loader.py keeps only skill-player offense_pct and discards
the OL rows); this rebuilds from the raw table.

Three team-week features, all realized-through-W-1 (leakage-safe; describe the
line ENTERING week W, computable pre-kickoff), keyed to (recent_team, season,
week):
  - oline_distinct_starters_std : # distinct top-5-by-offense_pct OL who started
    any completed game this season BEFORE week W (5 = perfectly stable).
  - oline_prev_overlap_std      : overlap (0-5) of the top-5 in the two most
    recent completed games before W.
  - oline_stable_streak_std     : consecutive most-recent completed games before
    W with an unchanged top-5.

Judge on RANK metrics, not MAE (the edge chased is ordering). Same harness /
fleet / metric machinery as ab_proe_pace; only the source (snap_counts) and the
aggregation body differ. Team codes are normalized STL→LA / OAK→LV / SD→LAC via
schedule_team_code_normalization() (snap_counts carries legacy codes; the splits'
recent_team is modern — verified 100% join across all splits after the map).

Local (grid smoke; snap network not required for the baseline identity cell):
    python -m src.tuning.ab_oline_continuity --positions RB --only baseline \
        --seeds 42 --no-stacked-seeds -j 1

Fleet (eager; ADR-0020 branch flow):
    python -m src.tuning.launch_ab --spec src.tuning.ab_oline_continuity --dry-run
    # smoke ONE arm cell before fanning out (#1187→#1212 lesson):
    python -m src.tuning.launch_ab --spec src.tuning.ab_oline_continuity \
        --positions RB --only oline_continuity --seeds 42
Variant names are bare identifiers so the ab-batch.yml `only` input accepts them.
"""

from __future__ import annotations

import pandas as pd

from src.tuning.ab_harness import Variant, ab_main
from src.tuning.team_week import add_static_features, inject_team_weeks
from src.tuning.team_week import metric_fn as metric_fn

POSITIONS = ["QB", "RB", "WR", "TE"]  # RB primary + QB secondary (§E2); others measure spillover
SEEDS = [42, 123, 7]
SUPPORTS_STACKED = False  # These metrics require eager per-model outputs and cohorts.

# OL position tokens (snap_counts `position` splits on "/": e.g. "G/OT", "C/G").
# Token-intersection so combos count; no single non-OL code collides (verified
# against the 2013-2025 distinct-position set).
_OL_TOKENS = frozenset({"T", "G", "C", "OL", "OT", "OG"})

# Raw snap_counts columns the builder needs (nfl_source.snap_counts drops absent
# columns silently, so _build_team_week_table gates on them loudly).
_REQUIRED_SNAP = frozenset({"position", "team", "offense_pct", "pfr_player_id", "season", "week"})

_STARTERS = 5  # a starting offensive line

FEATURE_COLS = (
    "oline_distinct_starters_std",
    "oline_prev_overlap_std",
    "oline_stable_streak_std",
)


def _aggregate_oline_games(snaps: pd.DataFrame) -> pd.DataFrame:
    """Per (recent_team, season, week) frozenset of the top-5 OL by offense_pct.

    Legacy team codes (OAK/SD/STL) are normalized to the modern schedule-universe
    codes the splits use (LV/LAC/LA) before keying.
    """
    from src.data.identity import schedule_team_code_normalization

    tmap = schedule_team_code_normalization()
    df = snaps.copy()
    df["recent_team"] = df["team"].map(lambda c: tmap.get(c, c))
    is_ol = (
        df["position"].fillna("").str.split("/").apply(lambda toks: bool(set(toks) & _OL_TOKENS))
    )
    df = df[is_ol & df["offense_pct"].notna()].copy()
    # Top-5 by snap share within each team-game (one game per team-week).
    df["_rk"] = df.groupby(["recent_team", "season", "week"])["offense_pct"].rank(
        method="first", ascending=False
    )
    top = df[df["_rk"] <= _STARTERS]
    lines = (
        top.groupby(["recent_team", "season", "week"])["pfr_player_id"]
        .apply(frozenset)
        .reset_index(name="top5")
    )
    return lines


def _season_to_date_continuity(games: pd.DataFrame) -> pd.DataFrame:
    """Leakage-safe continuity features computed on games strictly BEFORE week W.

    Walks each (team, season) in week order: distinct-starters = |union of all
    prior lines|; prev-overlap = |line[W-1] ∩ line[W-2]|; stable-streak = run of
    identical lines ending at W-1. Openers (no prior game) are NaN → fill_nans.
    """
    g = games.sort_values(["recent_team", "season", "week"]).reset_index(drop=True)
    rows = []
    for (team, season), grp in g.groupby(["recent_team", "season"], sort=False):
        lines = list(grp["top5"])
        weeks = list(grp["week"])
        union: set = set()
        for i in range(len(lines)):
            if i == 0:
                distinct = overlap = streak = float("nan")
            else:
                distinct = float(len(union))  # union of lines[0..i-1]
                overlap = float(len(lines[i - 1] & lines[i - 2])) if i >= 2 else float("nan")
                s, j = 1, i - 1
                while j - 1 >= 0 and lines[j - 1] == lines[j]:
                    s += 1
                    j -= 1
                streak = float(s)
            rows.append((team, season, weeks[i], distinct, overlap, streak))
            union |= lines[i]
    return pd.DataFrame(rows, columns=["recent_team", "season", "week", *FEATURE_COLS])


def _build_team_week_table(seasons):
    from src.data import nfl_source

    snaps = nfl_source.snap_counts(seasons)
    missing = _REQUIRED_SNAP - set(snaps.columns)
    if missing:
        raise RuntimeError(
            f"snap_counts is missing required columns {sorted(missing)} — the loader drops "
            "absent columns silently, so failing loud instead of zeroing the feature."
        )
    return _season_to_date_continuity(_aggregate_oline_games(snaps))


def _inject_oline(train, val, test):
    return inject_team_weeks(
        (train, val, test), "oline_continuity_v1", FEATURE_COLS, _build_team_week_table
    )


VARIANTS = [
    Variant("baseline"),
    Variant(
        "oline_continuity",
        cfg_mutator=add_static_features(FEATURE_COLS),
        frame_injector=_inject_oline,
        expect_ridge_identical=False,  # a real feature must move Ridge (else it didn't take)
        label="E2 bundle: distinct starters + prev-game overlap + stable streak (season-to-date)",
    ),
]


if __name__ == "__main__":
    ab_main(__spec__.name)
