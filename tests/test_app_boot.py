"""Load skill parquets and synthetic K/DST inputs through the production boot path."""

from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.artifacts import snapshot_runtime
from src.artifacts.snapshot_state import DEFAULT_STATE, current_cache
from src.serving.app import app
from src.serving.state import core

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Synthetic split builders. Schemas mirror what the real ``data/splits/*.parquet``
# files produced by ``src/data/split.py`` contain - enough columns for
# ``_compute_scoring_formats`` (via ``compute_fantasy_points``) to run without
# KeyError. Sizes are intentionally tiny so the test runs in well under a second.
# ---------------------------------------------------------------------------


def _make_skill_position_frame(seed: int, season: int, n_players: int = 5) -> pd.DataFrame:
    """Build a skill-position weekly frame mirroring the train/val/test parquet shape.

    Includes the columns ``_compute_scoring_formats`` reads (it sums weighted
    raw stats into ``fantasy_points_standard`` / ``fantasy_points_half_ppr``)
    and the identifier columns ``_load_base_data_locked`` lifts into
    ``results``. Provides ``season_type`` rows of both ``REG`` and ``POST`` so
    the ``_load_reg`` filter has something to drop - this catches the silent
    "all rows are POST" regression class.
    """
    rng = np.random.default_rng(seed)
    positions = ["QB", "RB", "WR", "TE"]
    rows = []
    for pos in positions:
        for i in range(n_players):
            for week in (1, 2, 3):
                # 1 in 6 rows is POST so we can assert the season_type filter
                # actually drops something.
                season_type = "POST" if (week == 3 and i == 0 and pos == "QB") else "REG"
                rows.append(
                    {
                        "player_id": f"{pos}{i:03d}",
                        "player_display_name": f"{pos} Player {i}",
                        "position": pos,
                        "recent_team": "KC",
                        "season": season,
                        "week": week,
                        "season_type": season_type,
                        "headshot_url": f"https://example.com/{pos}{i}.png",
                        # Raw stats needed by compute_fantasy_points
                        "passing_yards": float(rng.uniform(0, 300) if pos == "QB" else 0.0),
                        "passing_tds": float(rng.integers(0, 3) if pos == "QB" else 0),
                        "interceptions": float(rng.integers(0, 2) if pos == "QB" else 0),
                        "rushing_yards": float(rng.uniform(0, 80)),
                        "rushing_tds": float(rng.integers(0, 2)),
                        "receiving_yards": float(rng.uniform(0, 80)) if pos != "QB" else 0.0,
                        "receiving_tds": float(rng.integers(0, 2)) if pos != "QB" else 0.0,
                        "receptions": float(rng.integers(0, 6)) if pos != "QB" else 0.0,
                        # Fumble components - compute_fantasy_points sums these three
                        "sack_fumbles_lost": 0.0,
                        "rushing_fumbles_lost": 0.0,
                        "receiving_fumbles_lost": 0.0,
                        # PPR fantasy_points - the canonical actual; the other two
                        # formats are computed by _compute_scoring_formats
                        "fantasy_points": float(rng.uniform(5, 25)),
                    }
                )
    # Kickers ALSO appear in the offensive player-week table (with ~0 offensive
    # fantasy points), so the real ``data/splits/test.parquet`` carries K rows.
    # ``_load_base_data_locked`` must NOT copy them into ``results`` — K is
    # appended separately from ``_load_k_splits``. Mirror that here with the SAME
    # player_id/week as the appended K split (``_make_k_split`` default:
    # K000-K002, weeks 1-2) so the duplication regression actually reproduces:
    # without the position filter each kicker appears twice (a phantom actual≈0 /
    # null-pred twin). Offensive raw stats are 0 to mirror a kicker's stat line.
    for i in range(3):
        for week in (1, 2):
            rows.append(
                {
                    "player_id": f"K{i:03d}",
                    "player_display_name": f"Kicker {i}",
                    "position": "K",
                    "recent_team": "KC",
                    "season": season,
                    "week": week,
                    "season_type": "REG",
                    "headshot_url": f"https://example.com/K{i}.png",
                    "passing_yards": 0.0,
                    "passing_tds": 0.0,
                    "interceptions": 0.0,
                    "rushing_yards": 0.0,
                    "rushing_tds": 0.0,
                    "receiving_yards": 0.0,
                    "receiving_tds": 0.0,
                    "receptions": 0.0,
                    "sack_fumbles_lost": 0.0,
                    "rushing_fumbles_lost": 0.0,
                    "receiving_fumbles_lost": 0.0,
                    "fantasy_points": 0.0,
                }
            )
    return pd.DataFrame(rows)


def _make_k_split(seed: int, season: int, n_kickers: int = 3) -> pd.DataFrame:
    """K test split - shape matches what ``_load_k_splits`` would return.

    ``_load_base_data_locked`` only copies the ``keep_cols`` it finds, falls
    back to ``fantasy_points`` for the half-ppr / standard cells, and ignores
    everything else, so we only need the identifier columns and ``fantasy_points``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_kickers):
        for week in (1, 2):
            rows.append(
                {
                    "player_id": f"K{i:03d}",
                    "player_display_name": f"Kicker {i}",
                    "position": "K",
                    "recent_team": "KC",
                    "season": season,
                    "week": week,
                    "fantasy_points": float(rng.uniform(5, 15)),
                }
            )
    return pd.DataFrame(rows)


def _make_dst_split(seed: int, season: int, n_teams: int = 3) -> pd.DataFrame:
    """DST test split - schema mirrors what ``_load_dst_splits`` returns.

    Same minimal-columns approach as the K builder; the cache assembly only
    reads identifier columns + ``fantasy_points``.
    """
    rng = np.random.default_rng(seed)
    teams = ["KC", "SF", "BUF"][:n_teams]
    rows = []
    for team in teams:
        for week in (1, 2):
            rows.append(
                {
                    "player_id": team,
                    "player_display_name": f"{team} D/ST",
                    "position": "DST",
                    "recent_team": team,
                    "season": season,
                    "week": week,
                    "fantasy_points": float(rng.uniform(5, 20)),
                }
            )
    return pd.DataFrame(rows)


def _make_k_kicks(n: int = 10) -> pd.DataFrame:
    """Per-kick records dataframe - the fourth return value of ``_load_k_splits``.

    Required by the K nested-attention inference path (see
    ``_apply_position_models`` and the ``"K nested attention requires
    kicks_df"`` runtime guard). Shape matches ``src/k/data.py::_KICKS_SCHEMA``.
    """
    return pd.DataFrame(
        {
            "player_id": [f"K{i % 3:03d}" for i in range(n)],
            "season": [2025] * n,
            "week": [(i % 2) + 1 for i in range(n)],
            "play_id": list(range(n)),
            "is_fg": [1] * n,
            "is_xp": [0] * n,
            "kick_distance": [35.0] * n,
            "kick_made": [1] * n,
            "fg_prob": [0.8] * n,
            "is_q4": [0] * n,
            "score_diff": [0.0] * n,
            "game_wind": [0.0] * n,
        }
    )


# ---------------------------------------------------------------------------
# Fixture: build the on-disk splits + monkeypatch the K/DST loaders.
# ---------------------------------------------------------------------------


@pytest.fixture
def boot_env(tmp_path, monkeypatch):
    """Write synthetic parquets under ``tmp_path/data/splits/`` + stub K/DST loaders.

    Return the temporary inputs so each test can assert on the cache and
    the temp dir. ``os.chdir`` is restored in teardown so a failing assertion
    doesn't poison neighbouring tests' working directory.
    """

    splits_dir = tmp_path / "data" / "splits"
    splits_dir.mkdir(parents=True)

    train_df = _make_skill_position_frame(seed=42, season=2023)
    val_df = _make_skill_position_frame(seed=43, season=2024)
    test_df = _make_skill_position_frame(seed=44, season=2025)

    train_df.to_parquet(splits_dir / "train.parquet", index=False)
    val_df.to_parquet(splits_dir / "val.parquet", index=False)
    test_df.to_parquet(splits_dir / "test.parquet", index=False)

    # Stash row counts pre-filter so a test can assert the season_type filter
    # actually fires (POST rows must be dropped from the cached splits).
    n_test_rows_raw = len(test_df)
    n_test_post = int((test_df["season_type"] == "POST").sum())
    # The skill test.parquet now carries kicker rows (mirrors production). The
    # base copy in _load_base_data_locked drops the separately-appended positions
    # (K/DST) from it, so the shape assertion must subtract the REG K/DST rows
    # present in the skill frame.
    _reg_test = test_df[test_df["season_type"] == "REG"]
    n_test_skill_appended = int(_reg_test["position"].isin(("K", "DST")).sum())

    # K + DST loaders fan out into nfl_data_py and the PBP cache; stub them to
    # return synthetic DataFrames so the test stays hermetic. The integration
    # of these loaders with the rest of the pipeline is covered by tests/k/ and
    # tests/dst/.
    k_test = _make_k_split(seed=45, season=2025)
    dst_test = _make_dst_split(seed=46, season=2025)
    k_kicks = _make_k_kicks()

    monkeypatch.setattr(
        core,
        "_load_k_splits",
        lambda: (
            _make_k_split(seed=10, season=2023),
            _make_k_split(seed=11, season=2024),
            k_test,
            k_kicks,
        ),
    )
    monkeypatch.setattr(
        core,
        "_load_dst_splits",
        lambda: (
            _make_dst_split(seed=20, season=2023),
            _make_dst_split(seed=21, season=2024),
            dst_test,
        ),
    )
    monkeypatch.setattr(core, "load_nflcom_with_gsis_id", lambda seasons: pd.DataFrame())
    monkeypatch.setattr(core, "load_sleeper_with_gsis_id", lambda seasons: pd.DataFrame())
    monkeypatch.setattr(core, "load_espn_with_gsis_id", lambda seasons: pd.DataFrame())

    # Reset the module cache so _load_base_data_locked actually runs (the
    # early-return on _cache["base_loaded"] would otherwise skip everything).
    monkeypatch.setattr(DEFAULT_STATE, "cache", {})

    # Hardcoded "data/splits/*.parquet" literals in _load_base_data_locked
    # mean we have to point the process's cwd at tmp_path. monkeypatch.chdir
    # restores the original cwd at teardown.
    monkeypatch.chdir(tmp_path)

    return {
        "tmp_path": tmp_path,
        "n_test_rows_raw": n_test_rows_raw,
        "n_test_post": n_test_post,
        "n_test_skill_appended": n_test_skill_appended,
        "n_k_test": len(k_test),
        "n_dst_test": len(dst_test),
        "n_k_kicks": len(k_kicks),
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSharedInitializationHealth:
    @pytest.mark.parametrize("failure", ["missing_split", "k", "dst"])
    def test_failure_is_unhealthy_until_real_loader_succeeds(self, boot_env, monkeypatch, failure):
        """Real boot/API path distinguishes unattempted, failed and recovered.

        Only external K/DST inputs and model inference are stubbed. The missing
        split case fails the real parquet read, then retries the restored file.
        """
        monkeypatch.setattr(
            snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(boot_env["tmp_path"] / "cache")
        )
        monkeypatch.setattr(core, "_compute_models_fingerprint", lambda: ("fixture", []))
        monkeypatch.setattr(core, "_persist_cache_to_disk", lambda: None)
        monkeypatch.setattr(core, "refresh_sentinel_mtime", lambda pos: 0.0)
        monkeypatch.setattr(core, "_apply_position_models", lambda *args: None)

        split = boot_env["tmp_path"] / "data/splits/train.parquet"
        if failure == "missing_split":
            split_bytes = split.read_bytes()
            split.unlink()
        else:
            loader_name = f"_load_{failure}_splits"
            original_loader = getattr(core, loader_name)

            def fail_load():
                raise RuntimeError("private/path/credentials must never appear in health")

            monkeypatch.setattr(core, loader_name, fail_load)

        with app.test_client() as client:
            cold_health = client.get("/health")
            assert cold_health.status_code == 200
            assert cold_health.get_json() == {"status": "ok"}
            assert client.get("/api/predictions").status_code == 500
            unhealthy = client.get("/health")
            assert unhealthy.status_code == 503
            assert unhealthy.get_json() == {
                "status": "unhealthy",
                "base_load_error": "Shared data initialization failed",
                "position_load_errors": {},
            }
            assert not current_cache().get("base_loaded")

            if failure == "missing_split":
                split.write_bytes(split_bytes)
            else:
                monkeypatch.setattr(core, loader_name, original_loader)

            predictions = client.get("/api/predictions")
            assert predictions.status_code == 200
            assert {row["position"] for row in predictions.get_json()["players"]} == set(
                core._ALL_POSITIONS
            )
            assert current_cache()["base_loaded"] is True
            assert "base_load_error" not in current_cache()
            recovered_health = client.get("/health")
            assert recovered_health.status_code == 200
            assert recovered_health.get_json() == {"status": "ok"}


class TestLoadBaseDataLocked:
    """End-to-end exercise of ``_load_base_data_locked`` with on-disk parquets."""

    def test_results_frame_non_empty_and_has_expected_columns(self, boot_env):
        """The cached ``results`` frame must carry the identifier columns
        ``_records_to_player_rows`` reads plus every per-model per-format
        pred column the API endpoints touch."""
        core._load_base_data_locked()

        results = current_cache()["results"]
        assert isinstance(results, pd.DataFrame)
        assert len(results) > 0

        # Identifier + actual columns lifted from the test split + K/DST appendix
        required_identifier_cols = {
            "player_id",
            "player_display_name",
            "position",
            "recent_team",
            "season",
            "week",
            "headshot_url",
            "fantasy_points",
            "fantasy_points_half_ppr",
            "fantasy_points_standard",
        }
        assert required_identifier_cols.issubset(results.columns), (
            f"missing identifier cols: {required_identifier_cols - set(results.columns)}"
        )

        for source in ("ridge", "nn", "attn_nn", "lgbm", "nflcom", "rotowire", "espn"):
            assert f"{source}_pred" not in results
            for fmt in ("ppr", "half_ppr", "standard"):
                assert results[f"{source}_pred_{fmt}"].isna().all()
        assert current_cache()["base_loaded"] is True
        assert current_cache()["positions_loaded"] == set()

    def test_splits_dict_keys_cover_all_six_positions(self, boot_env):
        """``_cache["splits"]`` is keyed by every position; each value is a
        ``(train, val, test)`` 3-tuple. ``_apply_position_models`` reads
        ``_cache["splits"][pos]`` so a missing key would crash inference."""
        core._load_base_data_locked()

        splits = current_cache()["splits"]
        assert set(splits.keys()) == {"QB", "RB", "WR", "TE", "K", "DST"}

        for pos, val in splits.items():
            assert isinstance(val, tuple) and len(val) == 3, (
                f"splits[{pos}] not a 3-tuple: {type(val)}"
            )
            train, va, test = val
            assert isinstance(train, pd.DataFrame)
            assert isinstance(va, pd.DataFrame)
            assert isinstance(test, pd.DataFrame)

    def test_k_dst_rows_appended_with_position_set(self, boot_env):
        """All six positions must appear in ``results["position"]`` after the
        K/DST concat. The TODO archive's ``kicker_week_split`` bug would
        manifest as K rows missing entirely (the import crashed before any K
        data landed in results)."""
        core._load_base_data_locked()

        results = current_cache()["results"]
        positions_seen = set(results["position"].dropna().unique())
        assert positions_seen == {"QB", "RB", "WR", "TE", "K", "DST"}, (
            f"missing positions in results: {positions_seen}"
        )

    def test_concat_shape_matches_sum_of_test_splits(self, boot_env):
        """``results`` length should equal the skill-position test row count
        (minus POST-filtered rows, minus the K/DST rows the skill parquet also
        carries — those are dropped by the base copy because K/DST are appended
        from their own splits) plus the K/DST test row counts."""
        core._load_base_data_locked()

        results = current_cache()["results"]
        expected = (
            boot_env["n_test_rows_raw"]
            - boot_env["n_test_post"]
            - boot_env["n_test_skill_appended"]
            + boot_env["n_k_test"]
            + boot_env["n_dst_test"]
        )
        assert len(results) == expected, (
            f"results has {len(results)} rows, expected {expected} "
            f"(skill_test={boot_env['n_test_rows_raw']} - post={boot_env['n_test_post']} "
            f"- skill_appended={boot_env['n_test_skill_appended']} "
            f"+ k={boot_env['n_k_test']} + dst={boot_env['n_dst_test']})"
        )

    def test_no_phantom_duplicate_kicker_rows(self, boot_env):
        """Regression (production): the skill ``test.parquet`` carries kicker
        player-weeks with ~0 offensive fantasy_points, and K is ALSO appended
        from its dedicated split. Copying the skill-frame kickers into
        ``results`` doubled every kicker — a phantom twin with actual≈0 and null
        predictions — so half the kicker leaderboard rendered blank. Assert each
        kicker (player_id, week) appears exactly once and the K-row count equals
        the appended K split (the phantom rows are filtered out)."""
        core._load_base_data_locked()

        results = current_cache()["results"]
        k_rows = results[results["position"] == "K"]
        dup_mask = k_rows.duplicated(subset=["player_id", "week"], keep=False)
        assert not dup_mask.any(), (
            f"{int(dup_mask.sum())} duplicate kicker (player_id, week) rows in "
            "results — the skill-frame kicker phantoms were not filtered out"
        )
        _, _, k_test = current_cache()["splits"]["K"]
        assert len(k_rows) == len(k_test), (
            f"results has {len(k_rows)} K rows, expected {len(k_test)} "
            "(only the appended K split, no skill-frame phantoms)"
        )

    def test_season_type_filter_drops_post_rows(self, boot_env):
        """``_load_reg`` strips out playoff rows before concat. The fixture
        plants exactly one POST row in the skill-position test split; assert
        no row with the matching player_id + week survives."""
        core._load_base_data_locked()

        # Fixture plants POST at: position=QB, player_id=QB000, week=3
        post_match = current_cache()["results"].query(
            "position == 'QB' and player_id == 'QB000' and week == 3"
        )
        assert post_match.empty, "POST row leaked into results - season_type filter regressed"

    def test_k_kicks_df_populated(self, boot_env):
        """``k_kicks_df`` is cached so the K attention NN can build nested
        kick history at inference. Required by the runtime guard in
        ``_apply_position_models`` line 706-708."""
        core._load_base_data_locked()

        kicks_df = current_cache().get("k_kicks_df")
        assert kicks_df is not None
        assert isinstance(kicks_df, pd.DataFrame)
        assert len(kicks_df) == boot_env["n_k_kicks"]

    def test_k_dst_index_offset_no_collision_with_skill_rows(self, boot_env):
        """K and DST rows are appended with ``offset = results.index.max() + 1``
        before each concat. Assert the resulting indexes are unique - an off-by-
        one in the offset calculation would mean duplicate index values, which
        breaks ``results.loc[pos_index, col] = ...`` writes in
        ``_apply_position_models``."""
        core._load_base_data_locked()

        results = current_cache()["results"]
        assert results.index.is_unique, "results.index has duplicate values"

        # Specifically: the K split's index should match indices in results
        # where position == "K".
        k_train, k_val, k_test = current_cache()["splits"]["K"]
        k_indices_in_results = set(results.index[results["position"] == "K"])
        assert set(k_test.index) == k_indices_in_results, (
            "K test-split index does not align with results K-row indices"
        )

    def test_half_ppr_and_standard_fantasy_points_populated_for_skill_positions(self, boot_env):
        """``_compute_scoring_formats`` injects ``fantasy_points_standard`` and
        ``fantasy_points_half_ppr`` into the skill-position frames before they
        are lifted into ``results``. K/DST rows fall back to ``fantasy_points``
        (their scoring is format-invariant), so the value should still be
        finite for every skill-position row."""
        core._load_base_data_locked()

        results = current_cache()["results"]
        skill_mask = results["position"].isin(["QB", "RB", "WR", "TE"])
        assert skill_mask.any()
        assert results.loc[skill_mask, "fantasy_points_half_ppr"].notna().all()
        assert results.loc[skill_mask, "fantasy_points_standard"].notna().all()

    def test_ensure_base_data_only_runs_once(self, boot_env):
        """``_ensure_base_data`` short-circuits on the ``base_loaded`` flag so
        Flask's per-request handler doesn't re-read parquets every call. This
        catches a regression of the ``base_loaded`` flag not being set after
        ``_load_base_data_locked`` returns."""
        with mock.patch.object(
            core, "_load_base_data_locked", wraps=core._load_base_data_locked
        ) as load:
            core._ensure_base_data()
            core._ensure_base_data()
        load.assert_called_once_with()

    def test_k_split_missing_headshot_and_team_falls_back_correctly(self, boot_env, monkeypatch):
        """Kicker PBP rows can lack display columns, including headshots and team."""
        train, val, test, kicks = core._load_k_splits()
        monkeypatch.setattr(
            core,
            "_load_k_splits",
            lambda: (train, val, test.drop(columns="recent_team"), kicks),
        )
        core._load_base_data_locked()
        results = current_cache()["results"]
        k_rows = results[results["position"] == "K"]
        assert len(k_rows) == len(test)
        assert (k_rows["headshot_url"] == "").all()
        assert k_rows["recent_team"].isna().all()


@pytest.mark.parametrize(
    "value, expected",
    [(None, None), ("not a number", None), (np.nan, None), (np.inf, None), (1.23456, 1.23)],
)
def test_round_or_none(value, expected):
    from src.contracts.serialization import _round_or_none

    assert _round_or_none(value) == expected
