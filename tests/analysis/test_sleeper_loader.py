"""Unit tests for src/data/expert_sources.py.

The real loader hits Sleeper's API + nflverse — out of scope for unit tests.
These inject a stub ``reader`` (returns synthetic JSON records) and a stub
``player_ids`` crosswalk so the column mapping, the sleeper_id→gsis_id join, the
cache round-trip, the offense and DST filters, and the 2018-floor guard are all
exercised without network.
"""

from __future__ import annotations

import re
from threading import Barrier

import pandas as pd
import pytest

from src.data import expert_sources as mod
from src.data.release import DataReleaseError, require_cached_sources

pytestmark = pytest.mark.unit


def test_weeks_fetch_concurrently_and_keep_the_same_rows(tmp_path):
    both_started = Barrier(2, timeout=5)

    def reader(url):
        both_started.wait()
        return _fake_reader(url)

    frame = mod.load_sleeper_projections([2025], str(tmp_path), weeks=[2, 1], reader=reader)
    assert frame.week.is_monotonic_increasing
    assert set(frame.week) == {1, 2}
    assert frame.attrs[mod._FETCH_COMPLETE_ATTR] is True


@pytest.mark.parametrize("failure", ["http", "url", "timeout"])
def test_partial_transient_fetch_recovers_without_force(tmp_path, monkeypatch, failure):
    from urllib.error import HTTPError, URLError

    failing = True

    def reader(url):
        if failing and "/2025/2?" in url:
            if failure == "http":
                raise HTTPError(url, 503, "temporary outage", {}, None)
            if failure == "url":
                raise URLError("connection reset")
            raise TimeoutError("timeout")
        return _fake_reader(url)

    monkeypatch.setattr(mod.time, "sleep", lambda _: None)
    first = mod.load_sleeper_with_gsis_id(
        [2025],
        str(tmp_path),
        weeks=[1, 2],
        reader=reader,
        player_ids_loader=_fake_player_ids,
    )
    assert set(first.week) == {1}
    assert first.attrs[mod._FETCH_COMPLETE_ATTR] is False
    assert not list(tmp_path.glob("*.parquet"))
    failing = False
    healed = mod.load_sleeper_with_gsis_id(
        [2025],
        str(tmp_path),
        weeks=[1, 2],
        reader=reader,
        player_ids_loader=_fake_player_ids,
    )
    assert set(healed.week) == {1, 2}
    assert healed.attrs[mod._FETCH_COMPLETE_ATTR] is True
    cached = mod.load_sleeper_projections(
        [2025],
        str(tmp_path),
        weeks=[1, 2],
        reader=lambda _: pytest.fail("complete cache should be reused"),
    )
    assert set(cached.week) == {1, 2}


def test_legacy_partial_sleeper_cache_is_refetched(tmp_path):
    full = mod.load_sleeper_projections([2025], str(tmp_path), weeks=[1, 2], reader=_fake_reader)
    path = next(tmp_path.glob("*.parquet"))
    legacy = full.loc[full.week.eq(1)].copy()
    legacy.attrs.clear()
    legacy.to_parquet(path)
    healed = mod.load_sleeper_projections([2025], str(tmp_path), weeks=[1, 2], reader=_fake_reader)
    assert set(healed.week) == {1, 2}


def test_sleeper_404_is_cacheable_and_failed_refresh_preserves_good_cache(tmp_path, monkeypatch):
    from urllib.error import HTTPError

    status = 404

    def reader(url):
        if "/2025/2?" in url:
            raise HTTPError(url, status, "source status", {}, None)
        return _fake_reader(url)

    monkeypatch.setattr(mod.time, "sleep", lambda _: None)
    known = mod.load_sleeper_projections([2025], str(tmp_path), weeks=[1, 2], reader=reader)
    assert known.attrs[mod._FETCH_COMPLETE_ATTR] is True
    path = next(tmp_path.glob("*.parquet"))
    original = path.read_bytes()
    status = 503
    partial = mod.load_sleeper_projections([2025], str(tmp_path), True, weeks=[1, 2], reader=reader)
    assert partial.attrs[mod._FETCH_COMPLETE_ATTR] is False
    assert path.read_bytes() == original


def _fake_reader(url: str) -> list:
    """Mimic Sleeper's /projections/nfl/{season}/{week} payload (per-record shape)."""
    m = re.search(r"/nfl/(\d+)/(\d+)\?", url)
    season, week = int(m.group(1)), int(m.group(2))
    return [
        {
            "player_id": "4881",
            "season": season,
            "week": week,
            "company": "rotowire",
            "player": {
                "position": "QB",
                "first_name": "Lamar",
                "last_name": "Jackson",
                "team_abbr": "BAL",
            },
            "stats": {
                "pass_yd": 210.0,
                "pass_td": 1.5,
                "pass_int": 0.6,
                "rush_yd": 50.0,
                "rush_td": 0.3,
                "fum_lost": 0.2,
                "pts_ppr": 22.0,
            },
        },
        {
            "player_id": "6904",
            "season": season,
            "week": week,
            "company": "rotowire",
            "player": {
                "position": "RB",
                "first_name": "Bijan",
                "last_name": "Robinson",
                "team_abbr": "ATL",
            },
            "stats": {
                "rush_yd": 75.0,
                "rush_td": 0.5,
                "rec": 4.0,
                "rec_yd": 35.0,
                "rec_td": 0.2,
                "fum_lost": 0.1,
                "pts_ppr": 17.0,
            },
        },
        {
            # DST record — ingested (team-keyed). "LAR" exercises the LAR->LA fixup;
            # player.team_abbr is null (the team is at the record top level).
            "player_id": "LAR",
            "season": season,
            "week": week,
            "company": "rotowire",
            "team": "LAR",
            "player": {"position": "DEF", "first_name": "", "last_name": "", "team_abbr": None},
            "stats": {
                "sack": 2.5,
                "int": 0.8,
                "fum_rec": 0.5,
                "ff": 0.7,
                "safe": 0.02,
                "def_td": 0.1,
                "blk_kick": 0.05,
                "st_td": 0.04,
                "pts_allow": 21.0,
                "yds_allow": 340.0,
                "pts_ppr": 7.0,
            },
        },
        {
            # Unprojected roster placeholder (no pts_ppr, no mapped stat) — must
            # be dropped so it isn't ingested as a confident 0.0 projection.
            "player_id": "99999",
            "season": season,
            "week": week,
            "company": "rotowire",
            "player": {
                "position": "QB",
                "first_name": "Bench",
                "last_name": "Qb",
                "team_abbr": "NYJ",
            },
            "stats": {"adp_dd_ppr": 999.0},
        },
    ]


def _fake_player_ids() -> pd.DataFrame:
    """Crosswalk subset: sleeper_id is float (as in ff_playerids); one NaN row."""
    return pd.DataFrame(
        {
            "sleeper_id": [4881.0, 6904.0, float("nan")],
            "gsis_id": ["00-0034796", "00-0038542", "00-0000000"],
            "name": ["Lamar Jackson", "Bijan Robinson", "Nobody"],
        }
    )


def test_offense_mapping_and_placeholder_filter(tmp_path) -> None:
    df = mod.load_sleeper_projections(
        [2024], cache_dir=str(tmp_path), weeks=[1, 2], reader=_fake_reader
    )
    # Per week: QB + RB + DST (the unprojected QB placeholder is dropped) -> 6 rows.
    assert len(df) == 6
    assert set(df["position"]) == {"QB", "RB", "DST"}
    assert "99999" not in set(df["sleeper_player_id"])  # placeholder excluded
    qb = df[(df["position"] == "QB") & (df["week"] == 1)].iloc[0]
    assert qb["passing_yards"] == 210.0
    assert qb["passing_tds"] == 1.5
    assert qb["interceptions"] == 0.6
    assert qb["sleeper_player_id"] == "4881"
    # Cross-position stats are 0-filled (QB carries no receiving / DST stats here).
    assert qb["receiving_yards"] == 0.0
    assert qb["def_sacks"] == 0.0


def test_dst_mapping_and_team_fixup(tmp_path) -> None:
    df = mod.load_sleeper_projections(
        [2024], cache_dir=str(tmp_path), weeks=[1], reader=_fake_reader
    )
    dst = df[df["position"] == "DST"]
    assert len(dst) == 1
    row = dst.iloc[0]
    assert row["sleeper_player_id"] == "LA"  # LAR -> LA fixup (nflverse convention)
    assert row["team"] == "LA"
    assert row["def_sacks"] == 2.5
    assert row["def_ints"] == 0.8
    assert row["special_teams_tds"] == 0.04  # st_td -> special_teams_tds
    assert row["points_allowed"] == 21.0
    assert row["yards_allowed"] == 340.0
    assert row["passing_yards"] == 0.0  # offense targets 0-filled on a DST row


def test_dst_team_keyed_offense_gsis(tmp_path) -> None:
    df = mod.load_sleeper_with_gsis_id(
        [2024],
        cache_dir=str(tmp_path),
        weeks=[1],
        reader=_fake_reader,
        player_ids_loader=_fake_player_ids,
    )
    assert df[df["position"] == "DST"].iloc[0]["player_id"] == "LA"  # team-keyed, no gsis
    assert df[df["position"] == "QB"].iloc[0]["player_id"] == "00-0034796"  # offense gsis-bridged


def test_gsis_join(tmp_path) -> None:
    df = mod.load_sleeper_with_gsis_id(
        [2024],
        cache_dir=str(tmp_path),
        weeks=[1],
        reader=_fake_reader,
        player_ids_loader=_fake_player_ids,
    )
    by_sleeper = df.set_index("sleeper_player_id")
    assert by_sleeper.loc["4881", "player_id"] == "00-0034796"  # Lamar
    assert by_sleeper.loc["6904", "player_id"] == "00-0038542"  # Bijan


def test_pre_2018_seasons_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="2018"):
        mod.load_sleeper_projections([2017], cache_dir=str(tmp_path), reader=_fake_reader)


def test_cache_round_trip(tmp_path) -> None:
    df1 = mod.load_sleeper_projections(
        [2024], cache_dir=str(tmp_path), weeks=[1], reader=_fake_reader
    )

    def _boom(url):  # would fail if the network were hit again
        raise AssertionError("reader should not be called on a cache hit")

    df2 = mod.load_sleeper_projections([2024], cache_dir=str(tmp_path), weeks=[1], reader=_boom)
    pd.testing.assert_frame_equal(df1, df2)


@pytest.mark.parametrize(
    ("first_seasons", "second_seasons"),
    [([2023, 2025], [2023, 2024, 2025]), ([2023, 2024, 2025], [2023, 2025])],
)
def test_cache_distinguishes_full_season_sets(tmp_path, first_seasons, second_seasons):
    mod.load_sleeper_projections(
        first_seasons, cache_dir=str(tmp_path), weeks=[1], reader=_fake_reader
    )
    second = mod.load_sleeper_projections(
        second_seasons, cache_dir=str(tmp_path), weeks=[1], reader=_fake_reader
    )
    assert set(second["season"]) == set(second_seasons)

    def no_fetch(url):
        raise AssertionError("permuted season set should reuse the same cache")

    cached = mod.load_sleeper_projections(
        [*reversed(second_seasons), second_seasons[0]],
        cache_dir=str(tmp_path),
        weeks=[1],
        reader=no_fetch,
    )
    pd.testing.assert_frame_equal(second, cached)


def test_cache_does_not_reuse_ambiguous_legacy_season_key(tmp_path):
    poisoned = pd.DataFrame({"season": [2023, 2024, 2025]})
    positions = "-".join(sorted(mod.SLEEPER_FETCH_POSITIONS))
    legacy = (
        tmp_path / f"sleeper_projections_{mod._CACHE_VERSION}_2023_2025_w1-1_{positions}.parquet"
    )
    poisoned.to_parquet(legacy)
    actual = mod.load_sleeper_projections(
        [2023, 2025], cache_dir=str(tmp_path), weeks=[1], reader=_fake_reader
    )
    assert set(actual["season"]) == {2023, 2025}


def test_multiple_seasons_replay_complete_singletons_without_fetch_or_write(tmp_path):
    years = [2022, 2023, 2024, 2025]
    frames = [
        mod.load_sleeper_projections([year], str(tmp_path), weeks=[3, 1], reader=_fake_reader)
        for year in years
    ]
    # Differing provider metadata must not erase the common completeness flag.
    one = next(tmp_path.glob("*_s2022_*.parquet"))
    frames[0].attrs["probe"] = "first"
    frames[0].to_parquet(one)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with require_cached_sources(tmp_path):
        replay = mod.load_sleeper_projections(
            [2025, 2023, 2024, 2023, 2022],
            str(tmp_path),
            weeks=[1, 3],
            positions=tuple(reversed(mod.SLEEPER_FETCH_POSITIONS)),
            reader=lambda _: pytest.fail("replay reached the provider"),
        )
    pd.testing.assert_frame_equal(replay, pd.concat(frames, ignore_index=True))
    assert replay.attrs[mod._FETCH_COMPLETE_ATTR] is True
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize(
    "case", ["missing", "partial", "legacy", "wrong_year", "weeks", "positions", "force"]
)
def test_pinned_replay_rejects_nonmatching_singletons_without_fetching(tmp_path, case):
    kwargs = {"weeks": [1, 3]}
    for year in [2024, 2025]:
        if year == 2025 and case == "missing":
            continue
        frame = mod.load_sleeper_projections([year], str(tmp_path), reader=_fake_reader, **kwargs)
    if case in {"partial", "legacy", "wrong_year"}:
        if case == "partial":
            frame.attrs[mod._FETCH_COMPLETE_ATTR] = False
        elif case == "legacy":
            frame.attrs.clear()
        else:
            frame["season"] = 2024
        frame.to_parquet(next(tmp_path.glob("*_s2025_*.parquet")))
    elif case == "weeks":
        kwargs["weeks"] = [1, 2, 3]
    elif case == "positions":
        kwargs["positions"] = ["QB"]
    (tmp_path / ".release.json").write_text("{}")
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(DataReleaseError, match="requires cache"):
        mod.load_sleeper_projections(
            [2024, 2025],
            str(tmp_path),
            force_refresh=case == "force",
            reader=lambda _: pytest.fail("pinned miss reached the provider"),
            **kwargs,
        )
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_explicit_refresh_bypasses_singletons_and_exact_combined_cache_wins(tmp_path):
    for year in [2024, 2025]:
        mod.load_sleeper_projections([year], str(tmp_path), weeks=[1], reader=_fake_reader)

    def refreshed(url):
        records = _fake_reader(url)
        records[0]["stats"]["pass_yd"] = 301
        return records

    expected = mod.load_sleeper_projections(
        [2025, 2024], str(tmp_path), True, weeks=[1], reader=refreshed
    )
    assert expected.loc[expected.position.eq("QB"), "passing_yards"].tolist() == [301, 301]
    with require_cached_sources(tmp_path):
        actual = mod.load_sleeper_projections(
            [2024, 2025], str(tmp_path), weeks=[1], reader=lambda _: pytest.fail("cache miss")
        )
    pd.testing.assert_frame_equal(actual, expected)


def test_wholly_empty_provider_raises_specific_no_rows_outcome(tmp_path):
    with pytest.raises(mod.NoProjectionRows, match="No Sleeper projection rows fetched"):
        mod.load_sleeper_projections([2024], str(tmp_path), weeks=[1], reader=lambda _: [])
    assert not list(tmp_path.iterdir())
