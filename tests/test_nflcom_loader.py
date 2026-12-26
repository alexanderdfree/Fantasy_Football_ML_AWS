"""Unit tests for src.data.nflcom_loader.

All tests run offline — the upstream NFL.com fetch is mocked via the loader's
injectable ``reader=`` kwarg, and ``import_seasonal_rosters`` is bypassed by
passing ``rosters=`` directly to ``load_nflcom_with_gsis_id``.
"""

from __future__ import annotations

from pathlib import Path
from urllib.error import HTTPError

import pandas as pd
import pytest

from src.data.expert_sources import ProjectionFetchUnavailable, _build_roster_lookup
from src.data.identity import (
    normalize_player_name,
    normalize_team_code,
    schedule_team_code_normalization,
)
from src.data.nflcom_loader import (
    _CACHE_VERSION,
    _FUM_LOST_RATIO,
    NFLCOM_DEFAULT_WEEKS,
    NFLCOM_POSITIONS,
    _read_one_projection,
    load_nflcom_projections,
    load_nflcom_with_gsis_id,
)

FIXTURE_QB = Path(__file__).parent / "fixtures" / "nflcom_QB_projected_sample.csv"

pytestmark = pytest.mark.unit


# ---------- Pure-function tests --------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Josh Allen", "josh allen"),
        ("Patrick Mahomes II", "patrick mahomes"),
        ("Marvin Harrison Jr.", "marvin harrison"),
        ("Robert Griffin III", "robert griffin"),
        ("Ja'Marr Chase", "jamarr chase"),
        ("A.J. Brown", "aj brown"),
        ("A.J. Brown Jr.", "aj brown"),
        ("D.J. Moore", "dj moore"),
        ("DK Metcalf", "dk metcalf"),
        ("Foo  Bar", "foo bar"),  # double-space collapsed
        ("  Spaced  ", "spaced"),
        ("", ""),
        (None, ""),
        (float("nan"), ""),
    ],
)
def test_normalize_player_name(raw, expected):
    assert normalize_player_name(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("OAK", "LV"),
        ("SD", "LAC"),
        ("STL", "LAR"),
        ("@STL", "LAR"),
        ("WSH", "WAS"),
        ("WAS", "WAS"),
        ("JAX", "JAX"),
        ("JAC", "JAX"),
        ("LA", "LAR"),
        ("@KC", "KC"),  # opponent prefix stripped
        ("kc", "KC"),  # case-normalized
        ("", ""),
        (None, ""),
    ],
)
def test_team_abbr_normalize(raw, expected):
    assert normalize_team_code(raw) == expected


def test_schedule_team_code_normalization_is_nflverse_variant():
    """F104: the schedule-join variant is derived from the canonical base map
    but uses the Rams' nflverse code (STL -> LA, not LAR), and leaves the
    modern ``LA`` untouched (no LA -> LAR rewrite that would break the join)."""
    sched_map = schedule_team_code_normalization()
    # Exactly the three relocated franchises, with the nflverse Rams code.
    assert sched_map == {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    # The base NFL.com/roster map keeps STL -> LAR and rewrites LA -> LAR;
    # the schedule variant must NOT, or the Rams join against player rows
    # (which carry "LA") silently misses.
    assert "LA" not in sched_map


# ---------- Loader (parser) tests -----------------------------------------------


def _fixture_reader_qb_only(url: str) -> pd.DataFrame:
    """Reader that returns the QB fixture for a specific URL only.

    Any other URL (other positions, other weeks) raises 404, simulating the
    upstream where most (year, week, pos) combos don't have data.
    """
    if "/2024/1/projected/QB_projected.csv" in url:
        return pd.read_csv(FIXTURE_QB)
    raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)


def test_normalize_one_position_handles_nan_team():
    """A NaN Team or PlayerOpponent must normalize to '' (empty), not the literal
    string 'NAN' (which would happen if we cast to str before normalizing)."""
    from src.data.nflcom_loader import _normalize_one_position

    raw = pd.DataFrame(
        [
            {
                "PlayerName": "Test",
                "PlayerId": 999,
                "Pos": "QB",
                "Team": float("nan"),
                "PlayerOpponent": float("nan"),
                "PassingYDS": 200.0,
                "PassingTD": 1.0,
                "PassingInt": 0.0,
                "RushingYDS": 0.0,
                "RushingTD": 0.0,
                "Fum": 0.0,
                "PlayerWeekProjectedPts": 8.0,
                "ProjectedRank": 1,
                "season": 2025,
                "week": 1,
                "position": "QB",
            }
        ]
    )
    out = _normalize_one_position(raw, "QB")
    assert out["team"].iloc[0] == ""
    assert out["opponent"].iloc[0] == ""


def test_load_projections_parses_fixture_schema(tmp_path):
    df = load_nflcom_projections(
        seasons=[2024],
        weeks=[1],
        cache_dir=str(tmp_path),
        reader=_fixture_reader_qb_only,
    )
    # All target columns present and numeric.
    expected_cols = {
        "season",
        "week",
        "position",
        "nflcom_player_id",
        "player_name",
        "team",
        "opponent",
        "nflcom_projected_pts",
        "nflcom_projected_rank",
        "passing_yards",
        "passing_tds",
        "interceptions",
        "rushing_yards",
        "rushing_tds",
        "receiving_yards",
        "receiving_tds",
        "receptions",
        "fumbles_lost",
    }
    assert expected_cols.issubset(df.columns)
    # Five fixture rows, all QB.
    assert len(df) == 5
    assert (df["position"] == "QB").all()
    # Spot-check Josh Allen's mapped values.
    allen = df[df["player_name"] == "Josh Allen"].iloc[0]
    assert allen["passing_yards"] == pytest.approx(256.85)
    assert allen["passing_tds"] == pytest.approx(1.72)
    assert allen["interceptions"] == pytest.approx(0.89)
    assert allen["rushing_yards"] == pytest.approx(34.9)
    assert allen["rushing_tds"] == pytest.approx(0.57)
    # Fum=0.57 → fumbles_lost = 0.57 × 0.5 = 0.285
    assert allen["fumbles_lost"] == pytest.approx(0.57 * _FUM_LOST_RATIO)
    # PlayerWeekProjectedPts preserved.
    assert allen["nflcom_projected_pts"] == pytest.approx(21.14)
    # QB rows have receiving_* = 0.
    assert (df["receiving_yards"] == 0).all()
    assert (df["receptions"] == 0).all()


def test_load_projections_handles_404_gracefully(tmp_path):
    """Reader that raises 404 on every position; loader should fail loud only
    when *no* rows are fetched (else degrade to whatever subset succeeded)."""

    def stub(url: str):
        # Succeed only for QB week 1; 404 everything else.
        if "/2024/1/projected/QB_projected.csv" in url:
            return pd.read_csv(FIXTURE_QB)
        raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)

    df = load_nflcom_projections(
        seasons=[2024],
        weeks=[1, 2],
        cache_dir=str(tmp_path),
        reader=stub,
    )
    # Only the QB-week-1 stub succeeded; 404s were logged + skipped.
    assert len(df) == 5
    assert df["week"].unique().tolist() == [1]
    assert df["position"].unique().tolist() == ["QB"]


def test_load_projections_raises_when_zero_rows(tmp_path):
    """If every fetch 404s, raise so the caller doesn't silently get an empty frame."""

    def all_404(url: str):
        raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)

    with pytest.raises(RuntimeError, match="No NFL.com projection rows"):
        load_nflcom_projections(seasons=[2024], weeks=[1], cache_dir=str(tmp_path), reader=all_404)


def test_load_projections_uses_cache(tmp_path):
    # First call: write cache.
    load_nflcom_projections(
        seasons=[2024], weeks=[1], cache_dir=str(tmp_path), reader=_fixture_reader_qb_only
    )
    # Cache key includes a weeks signature (F73): weeks=[1] -> "w1-1".
    cache_file = tmp_path / f"nflcom_projections_{_CACHE_VERSION}_2024_2024_w1-1.parquet"
    assert cache_file.exists()

    # Second call: reader raises if invoked. Cache hit must skip it entirely.
    def boom(url: str):
        raise AssertionError(f"reader should not be called on cache hit; got {url}")

    df = load_nflcom_projections(seasons=[2024], weeks=[1], cache_dir=str(tmp_path), reader=boom)
    assert len(df) == 5


def test_load_projections_cache_key_varies_with_weeks(tmp_path):
    """F73: a different ``weeks`` range must not collide on the earlier cache.

    A first call for weeks=[1] then a second for weeks=[1, 2] must write
    distinct cache files (keyed by the weeks signature) so the second call
    re-fetches rather than silently returning the narrower frame's coverage.
    """
    load_nflcom_projections(
        seasons=[2024], weeks=[1], cache_dir=str(tmp_path), reader=_fixture_reader_qb_only
    )
    # Distinct week range -> distinct cache key, so the reader is consulted
    # again (a stale-key collision would instead boom-skip the network).
    load_nflcom_projections(
        seasons=[2024], weeks=[1, 2], cache_dir=str(tmp_path), reader=_fixture_reader_qb_only
    )
    files = sorted(p.name for p in tmp_path.glob(f"nflcom_projections_{_CACHE_VERSION}_*.parquet"))
    assert files == [
        f"nflcom_projections_{_CACHE_VERSION}_2024_2024_w1-1.parquet",
        f"nflcom_projections_{_CACHE_VERSION}_2024_2024_w1-2.parquet",
    ], files


def test_load_projections_cache_key_disambiguates_sparse_seasons(tmp_path):
    """#1398: a sparse season list must not collide on the contiguous
    superset's cache file (the #488 defect class). ``[2023, 2025]`` and the
    contiguous ``[2023, 2024, 2025]`` share min/max but must write distinct
    cache files — otherwise a later full-range call silently returns the
    2-season partial frame.
    """

    def sparse_reader(url: str) -> pd.DataFrame:
        # Serve the QB fixture for week 1 of any of the three seasons; 404 else.
        if "/1/projected/QB_projected.csv" in url and any(
            f"/{y}/1/" in url for y in (2023, 2024, 2025)
        ):
            return pd.read_csv(FIXTURE_QB)
        raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)

    # Sparse [2023, 2025] -> hashed signature (NOT the bare 2023_2025).
    load_nflcom_projections(
        seasons=[2023, 2025], weeks=[1], cache_dir=str(tmp_path), reader=sparse_reader
    )
    # Contiguous superset [2023, 2024, 2025] -> plain 2023_2025 signature.
    load_nflcom_projections(
        seasons=[2023, 2024, 2025], weeks=[1], cache_dir=str(tmp_path), reader=sparse_reader
    )
    files = sorted(p.name for p in tmp_path.glob(f"nflcom_projections_{_CACHE_VERSION}_*.parquet"))
    # Two distinct files: the contiguous key is the legacy {min}_{max}; the
    # sparse key carries the disambiguating {len}_{hash} suffix.
    assert len(files) == 2, files
    assert f"nflcom_projections_{_CACHE_VERSION}_2023_2025_w1-1.parquet" in files
    sparse = [f for f in files if f.startswith(f"nflcom_projections_{_CACHE_VERSION}_2023_2025_2_")]
    assert len(sparse) == 1, files


def test_load_projections_contiguous_cache_key_is_legacy_min_max(tmp_path):
    """#1398: the contiguous-range fix must be byte-identical to the legacy
    ``{min}_{max}`` key so existing caches (and the filename pins below) stay
    valid — the fix only *adds* a suffix for sparse lists."""
    load_nflcom_projections(
        seasons=[2024], weeks=[1], cache_dir=str(tmp_path), reader=_fixture_reader_qb_only
    )
    assert (tmp_path / f"nflcom_projections_{_CACHE_VERSION}_2024_2024_w1-1.parquet").exists()


def test_load_projections_force_refresh_bypasses_cache(tmp_path):
    load_nflcom_projections(
        seasons=[2024], weeks=[1], cache_dir=str(tmp_path), reader=_fixture_reader_qb_only
    )
    # Thread-safe counter — the loader fan-outs fetches across a thread pool.
    import threading

    lock = threading.Lock()
    counter = {"n": 0}

    def counting_reader(url: str):
        with lock:
            counter["n"] += 1
        return _fixture_reader_qb_only(url)

    load_nflcom_projections(
        seasons=[2024],
        weeks=[1],
        cache_dir=str(tmp_path),
        reader=counting_reader,
        force_refresh=True,
    )
    # Reader was called once per (year, week, position) attempt = 1 × 1 × 5 positions.
    assert counter["n"] == len(NFLCOM_POSITIONS)


@pytest.mark.parametrize(
    "statuses,expected",
    [([503, 200], "recovered"), ([404], "absent"), ([503, 503], "unavailable")],
)
def test_read_one_projection_retries_only_transient_failures(statuses, expected):
    attempts = iter(statuses)

    def stub(url):
        status = next(attempts)
        if status == 200:
            return pd.read_csv(FIXTURE_QB)
        raise HTTPError(url, status, "fetch failed", hdrs=None, fp=None)

    if expected == "unavailable":
        with pytest.raises(ProjectionFetchUnavailable):
            _read_one_projection(2024, 1, "QB", reader=stub, backoff_s=0)
    else:
        frame = _read_one_projection(2024, 1, "QB", reader=stub, backoff_s=0)
        assert frame is None if expected == "absent" else len(frame) == 5
    assert list(attempts) == []


def test_load_projections_empty_seasons_raises():
    with pytest.raises(ValueError, match="non-empty"):
        load_nflcom_projections(seasons=[])


def test_default_weeks_cover_full_regular_season():
    # NFL regular season is 18 weeks since 2021.
    assert tuple(range(1, 19)) == NFLCOM_DEFAULT_WEEKS


# ---------- Roster lookup + gsis_id join tests ----------------------------------


@pytest.fixture
def qb_rosters():
    return pd.DataFrame(
        [
            ("00-AALLEN", "Josh Allen", "BUF"),
            ("00-MAHOMES", "Patrick Mahomes II", "KC"),
            ("00-LAMAR", "Lamar Jackson", "BAL"),
            ("00-AJM", "AJ McCarron", "CIN"),
            ("00-WINSTON", "Jameis Winston", "CLE"),
        ],
        columns=["player_id", "player_name", "team"],
    ).assign(position="QB", season=2024)


def test_build_roster_lookup_normalizes_team_and_deduplicates(qb_rosters):
    rosters = pd.concat([qb_rosters, qb_rosters.iloc[:1]]).rename(columns={"team": "team_abbr"})
    lookup = _build_roster_lookup(rosters).set_index("norm_name")
    assert len(lookup) == 5
    assert lookup.loc["patrick mahomes", "player_id"] == "00-MAHOMES"
    assert lookup.loc["josh allen", "team"] == "BUF"


@pytest.mark.parametrize("missing", ["", None, "nan", "  null ", "<NA>"])
def test_build_roster_lookup_drops_blank_names_and_ids(qb_rosters, missing):
    qb_rosters.loc[0, "player_name"] = ""
    qb_rosters.loc[1, "player_id"] = missing
    lookup = _build_roster_lookup(qb_rosters)
    assert set(lookup["player_id"]) == {"00-LAMAR", "00-AJM", "00-WINSTON"}


@pytest.mark.parametrize(
    "teams,expected",
    [
        (["BUF"], "00-AALLEN"),
        (["KC"], "00-AALLEN"),  # trade
        (["JAX", "TEN"], None),  # ambiguous name
        (["BUF", "TEN"], "00-AALLEN"),  # exact team wins even for ambiguous names
    ],
)
def test_projection_roster_join(tmp_path, qb_rosters, teams, expected):
    qb_rosters.loc[0, "team"] = teams[0]
    if len(teams) > 1:
        other = qb_rosters.iloc[:1].assign(player_id="00-OTHER", team=teams[1])
        qb_rosters = pd.concat([qb_rosters, other])
    frame = load_nflcom_with_gsis_id(
        [2024],
        cache_dir=str(tmp_path),
        weeks=[1],
        rosters=qb_rosters,
        reader=_fixture_reader_qb_only,
        min_match_rate=0.8,
    )
    ids = frame.set_index("player_name")["player_id"]
    assert len(ids) == 5
    assert ids["Patrick Mahomes II"] == "00-MAHOMES"
    assert ids["A.J. McCarron"] == "00-AJM"
    if expected is None:
        assert pd.isna(ids["Josh Allen"])
    else:
        assert ids["Josh Allen"] == expected
    assert ids.notna().sum() == (4 if expected is None else 5)


def test_load_with_gsis_id_below_threshold_raises(tmp_path, qb_rosters):
    with pytest.raises(RuntimeError, match="match rate"):
        load_nflcom_with_gsis_id(
            [2024],
            cache_dir=str(tmp_path),
            weeks=[1],
            rosters=qb_rosters.iloc[:1],
            reader=_fixture_reader_qb_only,
        )


def test_load_with_gsis_id_writes_cache(tmp_path, monkeypatch, qb_rosters):
    monkeypatch.setattr("src.data.nflcom_loader.nfl_source.rosters", lambda _: qb_rosters)
    load_nflcom_with_gsis_id(
        seasons=[2024],
        cache_dir=str(tmp_path),
        rosters=None,
        reader=_fixture_reader_qb_only,
    )
    # Joined cache key includes min_match_rate (F105): default 0.90 -> "mr90".
    joined_path = tmp_path / f"nflcom_projections_joined_{_CACHE_VERSION}_2024_2024_mr90.parquet"
    assert joined_path.exists()

    # Second call hits the joined cache; reader / rosters not consulted.
    def boom(url):
        raise AssertionError("should not be called")

    df = load_nflcom_with_gsis_id(
        seasons=[2024],
        cache_dir=str(tmp_path),
        rosters=None,  # would normally call nfl_data_py — but cache short-circuits
        reader=boom,
    )
    assert len(df) == 5


def test_load_with_gsis_id_cache_key_varies_with_min_match_rate(tmp_path, monkeypatch, qb_rosters):
    monkeypatch.setattr("src.data.nflcom_loader.nfl_source.rosters", lambda _: qb_rosters)
    for threshold in (0.80, 0.99):
        load_nflcom_with_gsis_id(
            seasons=[2024],
            cache_dir=str(tmp_path),
            reader=_fixture_reader_qb_only,
            min_match_rate=threshold,
        )
    files = sorted(
        p.name for p in tmp_path.glob(f"nflcom_projections_joined_{_CACHE_VERSION}_*.parquet")
    )
    assert files == [
        f"nflcom_projections_joined_{_CACHE_VERSION}_2024_2024_mr80.parquet",
        f"nflcom_projections_joined_{_CACHE_VERSION}_2024_2024_mr99.parquet",
    ], files


def test_normalize_one_position_missing_optional_columns_no_crash():
    """F27: a CSV missing the projected-pts / rank / stat columns must degrade
    to NaN/0 columns rather than crashing on a scalar-NaN ``.fillna()``."""
    from src.data.nflcom_loader import _normalize_one_position

    # Minimal frame with only the always-required identity columns.
    df = pd.DataFrame(
        {
            "season": [2024, 2024],
            "week": [1, 1],
            "position": ["QB", "QB"],
            "PlayerId": ["1", "2"],
            "PlayerName": ["Josh Allen", "Patrick Mahomes"],
            "Team": ["BUF", "KC"],
            "PlayerOpponent": ["MIA", "DEN"],
        }
    )
    out = _normalize_one_position(df, "QB")
    # Missing PlayerWeekProjectedPts -> 0.0 (NaN coerced by the .fillna chain).
    assert list(out["nflcom_projected_pts"]) == [0.0, 0.0]
    # Missing ProjectedRank -> all NaN (no fillna applied to rank).
    assert out["nflcom_projected_rank"].isna().all()
    # Missing QB stat columns (PassingYDS, ...) -> 0.0.
    assert list(out["passing_yards"]) == [0.0, 0.0]
