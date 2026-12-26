"""Coverage tests for ``src/data/loader.py``.

Mocks every ``nfl_source`` helper + HTTP parquet read so the whole loader
chain runs in-process without network traffic. Covers both the cache-hit
shortcuts (pre-written parquet) and the fresh-fetch branches.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import loader
from src.data.loader import (
    _is_espn_offense,
    _normalize_espn_depth,
    compute_all_scoring_formats,
    compute_fantasy_points,
    load_raw_data,
    load_team_week_stats,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("missing", [set(), {2022}, {2021, 2022, 2023}])
def test_team_stats_cache_only_complete_season_sets(tmp_path, monkeypatch, capsys, missing):
    """Partial seasons are usable for one call but cannot poison the full cache."""
    seasons = [2021, 2022, 2023]
    monkeypatch.setattr(loader, "SEASONS", seasons)

    def fetch(season):
        if season in missing:
            raise RuntimeError("404 missing")
        return pd.DataFrame({"team": ["KC"], "season": [season], "week": [1]})

    monkeypatch.setattr(loader.nfl_source, "team_week_stats_release", fetch)
    out = load_team_week_stats(cache_dir=str(tmp_path))
    assert len(out) == len(seasons) - len(missing)
    assert set(out.get("season", [])) == set(seasons) - missing
    assert (tmp_path / "team_stats_2021_2023.parquet").exists() == (not missing)
    warnings = capsys.readouterr().out
    for year in missing:
        assert f"team_stats fetch failed for {year}" in warnings
    if missing and not out.empty:
        assert "partial coverage" in warnings
    if not missing:
        monkeypatch.setattr(
            loader.nfl_source, "team_week_stats_release", lambda _: pytest.fail("cache miss")
        )
        pd.testing.assert_frame_equal(load_team_week_stats(seasons, cache_dir=str(tmp_path)), out)


def _mock_all_nfl_helpers(monkeypatch):
    """Stub every nfl.* helper load_raw_data calls. Returns the expected
    DataFrame shapes."""

    # weekly_data: old-style columns
    def _fake_weekly(seasons):
        rows = []
        for s in seasons:
            for pid in range(3):
                rows.append(
                    {
                        "player_id": f"P{pid:02d}",
                        "season": s,
                        "week": 1,
                        "position": "QB",
                        "recent_team": "KC",
                        "interceptions": 0,
                        "sacks": 0,
                        "sack_yards": 0,
                    }
                )
        return pd.DataFrame(rows)

    # rosters: player_id/season/position/plus an extra object col with mixed dtype
    def _fake_rosters(seasons):
        return pd.DataFrame(
            {
                "player_id": [f"P{i:02d}" for i in range(3)],
                "season": [seasons[0]] * 3,
                "position": ["QB", "WR", "RB"],
                "jersey_number": ["12", "88", "21"],  # object dtype
            }
        )

    def _fake_schedules(seasons):
        return pd.DataFrame(
            {"season": seasons, "week": [1] * len(seasons), "home_team": ["KC"] * len(seasons)}
        )

    def _fake_snap_counts(seasons):
        return pd.DataFrame(
            {
                "pfr_player_id": ["pfr1"],
                "season": [seasons[0]],
                "week": [1],
                "offense_pct": [0.95],
            }
        )

    def _fake_ids():
        return pd.DataFrame(
            {
                "pfr_id": ["pfr1"],
                "gsis_id": ["P00"],
            }
        )

    def _fake_injuries(seasons):
        return pd.DataFrame(
            {
                "gsis_id": ["P00"],
                "season": [seasons[0]],
                "week": [1],
                "practice_status": ["Full Participation in Practice"],
                "report_status": ["Questionable"],
            }
        )

    def _fake_depth_charts(seasons):
        # game_type + week=2: the legacy loader realigns charts by ``week -= 1`` (NFL
        # Data Exchange charts are stale by one game — see
        # src/analysis/audit_depth_alignment.py), so a week-2 chart is the one that
        # lands on these week-1 player rows after the shift.
        return pd.DataFrame(
            {
                "gsis_id": ["P00"] * 2,
                "season": [seasons[0]] * 2,
                "week": [2] * 2,
                "game_type": ["REG"] * 2,
                "formation": ["Offense", "Defense"],
                "depth_team": ["1", "1"],
            }
        )

    # Empty-but-typed PBP frame so reconstruct_redzone_from_pbp (newly invoked
    # by load_raw_data) doesn't hit the network. Aggregator references these
    # columns by name; an empty frame with the right schema yields an empty
    # red-zone result, which the loader gracefully treats as "all zeros".
    def _fake_pbp(seasons, cols):
        return pd.DataFrame(
            {
                "season": pd.Series([], dtype="int64"),
                "season_type": pd.Series([], dtype="object"),
                "week": pd.Series([], dtype="int64"),
                "posteam": pd.Series([], dtype="object"),
                "rusher_player_id": pd.Series([], dtype="object"),
                "receiver_player_id": pd.Series([], dtype="object"),
                "pass_attempt": pd.Series([], dtype="int64"),
                "two_point_attempt": pd.Series([], dtype="int64"),
                "play_type": pd.Series([], dtype="object"),
                "yardline_100": pd.Series([], dtype="float64"),
            }
        )

    monkeypatch.setattr(loader.nfl_source, "weekly_data", _fake_weekly)
    monkeypatch.setattr(loader.nfl_source, "rosters", _fake_rosters)
    monkeypatch.setattr(loader.nfl_source, "rosters_weekly", _fake_rosters)
    monkeypatch.setattr(loader.nfl_source, "schedules", _fake_schedules)
    monkeypatch.setattr(loader.nfl_source, "snap_counts", _fake_snap_counts)
    monkeypatch.setattr(loader.nfl_source, "player_ids", _fake_ids)
    monkeypatch.setattr(loader.nfl_source, "injuries", _fake_injuries)
    monkeypatch.setattr(loader.nfl_source, "depth_charts", _fake_depth_charts)
    monkeypatch.setattr(loader.nfl_source, "pbp_data", _fake_pbp)
    # Simulate missing optional sources. The merged frame still needs the
    # signal columns and the right default for each one.
    for name in ("load_ff_opportunity", "load_qbr_weekly", "load_contracts"):
        monkeypatch.setattr(loader, name, lambda seasons, cache_dir=None: pd.DataFrame())


def test_load_raw_data_fresh_fetch_old_seasons_only(tmp_path, monkeypatch):
    """A clean build captures provider responses inside the loader's worker threads."""
    from src.data.providers.snapshot import capture_provider_sources, snapshot_source

    _mock_all_nfl_helpers(monkeypatch)
    monkeypatch.setattr("src.config.CACHE_DIR", str(tmp_path))
    provider = loader.nfl_source
    monkeypatch.setattr(provider, "injuries", snapshot_source(provider.injuries))
    captures = tmp_path / "provider_sources"
    with capture_provider_sources(captures):
        df = loader.load_raw_data([2022, 2023], cache_dir=str(tmp_path))
    (captured,) = captures.glob("*.parquet")
    pd.testing.assert_frame_equal(
        pd.read_parquet(captured), pd.read_parquet(tmp_path / "injuries_2022_2023.parquet")
    )
    # Merge chain must end with these enrichment columns:
    assert "snap_pct" in df.columns
    assert "practice_status" in df.columns
    assert "game_status" in df.columns
    assert "depth_chart_rank" in df.columns
    assert df[list(loader.QBR_FEATURE_COLUMNS)].isna().all().all()
    for columns in (
        loader.FF_OPP_FEATURE_COLUMNS,
        loader.CONTRACT_FEATURE_COLUMNS,
        loader.RZ_PBP_FEATURE_COLUMNS,
    ):
        assert df[list(columns)].eq(0.0).all().all()
    # Every parquet cache exists. Schedules are persisted to disk for
    # downstream consumers (src/k/data.py::load_data,
    # src/shared/weather_features.py::_load_schedules) — not attached via
    # df.attrs, which doesn't survive to_parquet.
    for name in ("weekly", "rosters", "rosters_weekly", "schedules", "snap_counts", "injuries"):
        assert (tmp_path / f"{name}_2022_2023.parquet").exists()
    # Depth cache carries the _v3 version sentinel so a pre-#595 stale cache is
    # unreachable and the week-=1 realignment always reruns (#616).
    assert (tmp_path / "depth_charts_v3_2022_2023.parquet").exists()


def test_load_raw_data_espn_depth_404_partial_not_cached(tmp_path, monkeypatch, capsys):
    """#1215: a mid-season ESPN depth-chart 404 must not poison the depth cache.
    The cache key encodes only the requested season range, so persisting a
    partial frame would let every subsequent cache-hit serve the incomplete
    coverage forever — each player-week in the missing season riding the -1
    sentinel into training. Mirrors ``load_team_week_stats``' #807 guard."""

    _mock_all_nfl_helpers(monkeypatch)

    real_read_parquet = loader.pd.read_parquet

    def _url_404(path, *args, **kwargs):
        if isinstance(path, str) and path.startswith("https://"):
            raise RuntimeError("404 mid-season")
        return real_read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(loader.pd, "read_parquet", _url_404)

    df = loader.load_raw_data([2024, 2025], cache_dir=str(tmp_path))
    # The run completes on the legacy (2024) coverage alone.
    assert "depth_chart_rank" in df.columns
    # The missing season's player-week rows survive the merge and ride the -1
    # sentinel — the safety net the guard's comment cites (an inner depth merge
    # or a dropped fillna(-1) must fail here, not stay silently green).
    rows_2025 = df[df["season"] == 2025]
    assert len(rows_2025) > 0
    assert (rows_2025["depth_chart_rank"] == -1).all()
    # Partial coverage → the depth cache is NOT written; the next call retries
    # the missing ESPN season instead of serving the partial frame from cache.
    assert not (tmp_path / "depth_charts_v3_2024_2025.parquet").exists()
    out = capsys.readouterr().out
    assert "ESPN depth_charts fetch failed for 2025" in out
    assert "depth_charts partial coverage (skipped seasons [2025]); not caching" in out


@pytest.mark.parametrize("depth_order", [["1", "3"], ["3", "1"]])
def test_load_raw_data_depth_chart_rank_picks_min_deterministically(
    tmp_path, monkeypatch, depth_order
):
    """When a player has multiple Offense-formation rows in the same week with
    different ``depth_team`` values, the merged ``depth_chart_rank`` must be
    the minimum (best rank) regardless of input row order — guards against
    the ``agg('last')`` non-determinism the previous loader had."""

    _mock_all_nfl_helpers(monkeypatch)

    # Override depth charts: two Offense rows for the same player-week with
    # different depth_team values. The parametrize swaps row order so we
    # exercise both possible "last" answers under the old code.
    def _two_row_depth_charts(seasons):
        return pd.DataFrame(
            {
                "gsis_id": ["P00", "P00"],
                "season": [seasons[0]] * 2,
                # week-2 chart -> week-1 player rows after the loader's week-=1 realign.
                "week": [2] * 2,
                "game_type": ["REG", "REG"],
                "formation": ["Offense", "Offense"],
                "depth_team": depth_order,
            }
        )

    monkeypatch.setattr(loader.nfl_source, "depth_charts", _two_row_depth_charts)

    df = loader.load_raw_data([2022, 2023], cache_dir=str(tmp_path))
    p00_row = df[df["player_id"] == "P00"].iloc[0]
    assert p00_row["depth_chart_rank"] == 1.0, (
        f"depth_chart_rank should be 1 (best rank held that week) regardless "
        f"of input row order; got {p00_row['depth_chart_rank']} for input "
        f"order {depth_order}"
    )


@pytest.mark.parametrize(
    "pos_grp,expected",
    [
        ("3WR 1TE", True),
        ("2WR 2TE", True),  # unseen offensive personnel label — must survive
        ("Empty", True),
        ("Base 4-3 D", False),
        ("Base 3-4 D", False),
        ("Special Teams", False),
    ],
)
def test_is_espn_offense_selects_offense_negatively(pos_grp, expected):
    """_is_espn_offense excludes defensive fronts (' D') and 'Special Teams';
    everything else (including unseen offensive personnel labels) is offense."""
    mask = _is_espn_offense(pd.Series([pos_grp]))
    assert bool(mask.iloc[0]) is expected


def test_normalize_espn_depth_asof_maps_snapshots_to_weeks():
    """The daily ESPN feed (no week column) collapses to one row per
    (player, week) using the latest snapshot at/before that week's kickoff:
    a preseason snapshot feeds week 1; a mid-season snapshot supersedes it for
    later weeks. Defensive rows are dropped; depth_team is the str rank."""
    espn = pd.DataFrame(
        {
            "dt": [
                "2025-08-20T10:00:00Z",  # preseason → latest ≤ wk1 kickoff
                "2025-09-10T10:00:00Z",  # between wk1 and wk2 → applies to wk2
                "2025-08-20T10:00:00Z",  # defense — must be excluded
            ],
            "team": ["KC", "KC", "KC"],
            "gsis_id": ["P00", "P00", "D99"],
            "pos_grp": ["3WR 1TE", "3WR 1TE", "Base 4-3 D"],
            "pos_slot": [9, 9, 1],
            "pos_rank": [2, 1, 1],
        }
    )
    schedules = pd.DataFrame(
        {
            "season": [2025, 2025],
            "week": [1, 2],
            "game_type": ["REG", "REG"],
            "gameday": ["2025-09-07", "2025-09-14"],
            "home_team": ["KC", "KC"],
            "away_team": ["LV", "DEN"],
        }
    )

    out = _normalize_espn_depth(espn, schedules, 2025).sort_values("week")

    assert list(out.columns) == ["gsis_id", "season", "week", "formation", "depth_team"]
    assert "D99" not in out["gsis_id"].values  # defense excluded
    assert out[out["week"] == 1].iloc[0]["depth_team"] == "2"  # preseason rank carries to wk1
    assert out[out["week"] == 2].iloc[0]["depth_team"] == "1"  # 09-10 snapshot applies to wk2
    assert (out["formation"] == "Offense").all()
    # str rank survives the legacy pd.to_numeric coercion the loader merge applies.
    assert pd.to_numeric(out["depth_team"]).tolist() == [2, 1]


def test_normalize_espn_depth_empty_when_schedule_incomplete():
    """If the schedule lacks columns the as-of join needs, normalization returns
    an empty (but correctly-typed) frame so the loader's -1 sentinel +
    consumer-side impute cover the gap rather than crashing."""
    espn = pd.DataFrame(
        {
            "dt": ["2025-09-04T10:00:00Z"],
            "team": ["KC"],
            "gsis_id": ["P00"],
            "pos_grp": ["3WR 1TE"],
            "pos_slot": [9],
            "pos_rank": [1],
        }
    )
    bad_sched = pd.DataFrame({"season": [2025], "week": [1], "home_team": ["KC"]})
    out = _normalize_espn_depth(espn, bad_sched, 2025)
    assert out.empty
    assert list(out.columns) == ["gsis_id", "season", "week", "formation", "depth_team"]


@pytest.mark.parametrize("seasons", [[2025], [2024, 2025]])
def test_load_raw_data_espn_depth_lands_real_rank(tmp_path, monkeypatch, seasons):
    """End-to-end: a 2025 season fetches the ESPN depth feed via URL, as-of
    joins it onto the schedule, and lands a REAL depth_chart_rank (not the -1
    sentinel) on the merged frame — the data the -1 consumer impute stood in for."""

    _mock_all_nfl_helpers(monkeypatch)

    # Complete schedule so the as-of join produces rows (the shared mock's
    # _fake_schedules omits gameday/game_type).
    def _full_schedules(seasons):
        return pd.DataFrame(
            {
                "season": [2025],
                "week": [1],
                "game_type": ["REG"],
                "gameday": ["2025-09-07"],
                "home_team": ["KC"],
                "away_team": ["LV"],
            }
        )

    monkeypatch.setattr(loader.nfl_source, "schedules", _full_schedules)

    url_calls = []
    read_parquet = pd.read_parquet

    def _fake_url_read_parquet(path, *args, **kwargs):
        s = str(path)
        if "depth_charts_2025" in s:
            url_calls.append(s)
            return pd.DataFrame(
                {
                    "dt": ["2025-09-04T10:00:00Z"],  # ≤ wk1 kickoff 2025-09-07
                    "team": ["KC"],
                    "gsis_id": ["P00"],
                    "pos_grp": ["3WR 1TE"],
                    "pos_slot": [9],
                    "pos_rank": [1],
                }
            )
        return read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(loader.pd, "read_parquet", _fake_url_read_parquet)

    df = loader.load_raw_data(seasons, cache_dir=str(tmp_path))
    assert set(df["season"]) == set(seasons)
    assert "recent_team" in df
    assert any("depth_charts_2025" in u for u in url_calls), "ESPN depth URL was not read"
    p00 = df[(df["player_id"] == "P00") & (df["season"] == 2025)]
    assert len(p00) == 1
    assert p00.iloc[0]["depth_chart_rank"] == 1.0  # real ESPN rank, not the -1 sentinel


def test_load_raw_data_cache_hit_short_circuit(tmp_path, monkeypatch):
    """Build real caches, then replay without fetching anything but an uncached ID bridge."""
    from src.data import external_sources as external

    seasons = [2022, 2023]
    with monkeypatch.context() as cold:
        _mock_all_nfl_helpers(cold)
        expected = load_raw_data(seasons, cache_dir=str(tmp_path))
    (tmp_path / "player_id_bridge_v2.parquet").unlink()
    # Mutable empty caches trigger recovery. Use observed values for the
    # optional sources so the replay tests their actual join and fill policy.
    keys = {"player_id": "P00", "season": 2022}
    for source, columns, extra in (
        ("ff_opportunity", loader.FF_OPP_FEATURE_COLUMNS, {"week": 1, "_ff_opportunity_v2": True}),
        ("qbr_weekly_v2", loader.QBR_FEATURE_COLUMNS, {"week": 1}),
        (
            "contracts",
            loader.CONTRACT_FEATURE_COLUMNS,
            {external._CONTRACT_TIEBREAK_SENTINEL: True},
        ),
    ):
        pd.DataFrame([{**keys, **extra, **dict.fromkeys(columns, 3.0)}]).to_parquet(
            tmp_path / f"{source}_2022_2023.parquet"
        )

    for name in (
        "weekly_data",
        "rosters",
        "rosters_weekly",
        "schedules",
        "snap_counts",
        "injuries",
        "depth_charts",
        "pbp_data",
        "ff_opportunity",
        "qbr_weekly",
        "contracts",
    ):
        monkeypatch.setattr(
            loader.nfl_source, name, lambda *args, name=name: pytest.fail(f"cache miss: {name}")
        )
    calls = []

    def ids():
        calls.append("player_ids")
        return pd.DataFrame({"pfr_id": ["pfr1"], "gsis_id": ["P00"]})

    monkeypatch.setattr(loader.nfl_source, "player_ids", ids)
    out = load_raw_data(seasons, cache_dir=str(tmp_path))
    assert calls == ["player_ids"]
    cols = ["player_id", "season", "week", "snap_pct", "depth_chart_rank", "game_status"]
    pd.testing.assert_frame_equal(out[cols], expected[cols])
    projected = out.loc[out["player_id"].eq("P00")].set_index("season")
    assert (
        projected.loc[2022, ["total_fantasy_points_exp", "qbr_total", "contract_apy_cap_pct"]]
        .eq(3.0)
        .all()
    )
    assert pd.isna(projected.loc[2023, "qbr_total"])
    assert projected.loc[2023, ["total_fantasy_points_exp", "contract_apy_cap_pct"]].eq(0.0).all()


def test_load_raw_data_snap_merge_exception_falls_back_to_nan(tmp_path, monkeypatch, capsys):
    """If import_ids raises, snap_pct defaults to NaN (except-branch coverage)."""

    _mock_all_nfl_helpers(monkeypatch)

    def _bad_ids():
        raise RuntimeError("nflverse id-map missing")

    monkeypatch.setattr(loader.nfl_source, "player_ids", _bad_ids)

    df = loader.load_raw_data([2023], cache_dir=str(tmp_path))
    assert "snap_pct" in df.columns
    assert df["snap_pct"].isna().all()
    assert "player crosswalk unavailable" in capsys.readouterr().out


def test_load_raw_data_no_snap_seasons_returns_empty_snap_df(tmp_path, monkeypatch):
    """When seasons are all < 2012, snap_counts ends up empty — the loader
    must still finish (empty-frame merge branch)."""

    _mock_all_nfl_helpers(monkeypatch)
    monkeypatch.setattr(loader.nfl_source, "snap_counts", lambda _: pytest.fail("pre-2012 fetch"))
    df = loader.load_raw_data([2010, 2011], cache_dir=str(tmp_path))
    assert "snap_pct" in df.columns


# --------------------------------------------------------------------------
# compute_fantasy_points / compute_all_scoring_formats
# --------------------------------------------------------------------------


def test_compute_fantasy_points_default_scoring():
    """No scoring dict → uses SCORING (full PPR)."""
    df = pd.DataFrame(
        {
            "passing_yards": [300.0],
            "passing_tds": [2],
            "interceptions": [1],
            "rushing_yards": [20.0],
            "rushing_tds": [0],
            "receptions": [0],
            "receiving_yards": [0.0],
            "receiving_tds": [0],
            "sack_fumbles_lost": [1],
            "rushing_fumbles_lost": [0],
            "receiving_fumbles_lost": [0],
        }
    )
    pts = compute_fantasy_points(df)
    # 300*0.04 + 2*4 + 1*-2 + 20*0.1 + 0 + 1*-2 = 12 + 8 - 2 + 2 - 2 = 18
    assert pts.iloc[0] == pytest.approx(18.0)


def test_compute_all_scoring_formats_adds_three_columns():
    df = pd.DataFrame(
        {
            "passing_yards": [0.0],
            "passing_tds": [0],
            "interceptions": [0],
            "rushing_yards": [0.0],
            "rushing_tds": [0],
            "receptions": [3],
            "receiving_yards": [30.0],
            "receiving_tds": [0],
            "sack_fumbles_lost": [0],
            "rushing_fumbles_lost": [0],
            "receiving_fumbles_lost": [0],
        }
    )
    out = compute_all_scoring_formats(df)
    assert "fantasy_points_standard" in out.columns
    assert "fantasy_points_half_ppr" in out.columns
    assert "fantasy_points" in out.columns
    # PPR > half_PPR > standard because of the 3 receptions.
    assert out["fantasy_points"].iloc[0] > out["fantasy_points_half_ppr"].iloc[0]
    assert out["fantasy_points_half_ppr"].iloc[0] > out["fantasy_points_standard"].iloc[0]
