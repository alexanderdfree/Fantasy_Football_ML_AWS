"""Flask API contract tests for /api/benchmark_history.

Mirrors the marker convention in tests/test_app.py and tests/test_wiki.py:
these cross the Flask boundary via test_client() and so are tagged
``integration``.

The endpoint reads benchmark_history/*.json off disk — we monkeypatch the
dir-resolution helper so each test exercises a self-contained fixture tree
in tmp_path, never the repo's real history.
"""

from __future__ import annotations

import json

import pytest

import src.serving.benchmark_history as benchmark_history

pytestmark = pytest.mark.integration


def _write_run(history_dir, *, results, ts="2026-05-19T22:47:20", sha="abc1234", pr=None):
    entry = {"run_id": f"{ts}_{sha}", "timestamp": ts, "git_hash": sha, "results": results}
    if pr is not None:
        entry["pr_number"] = pr
    (history_dir / f"{ts.replace(':', '-')}_{sha}.json").write_text(json.dumps(entry))


@pytest.fixture
def history_client(client, tmp_path, monkeypatch):
    history_dir = tmp_path / "benchmark_history"
    history_dir.mkdir()
    monkeypatch.setattr(benchmark_history, "_benchmark_history_dir", lambda: str(history_dir))
    monkeypatch.setattr(benchmark_history, "_BENCHMARK_HISTORY_CACHE", None)
    return client, history_dir


@pytest.mark.parametrize("missing", [False, True])
def test_empty_history(history_client, missing):
    client, history_dir = history_client
    if missing:
        history_dir.rmdir()
    response = client.get("/api/benchmark_history")
    assert response.status_code == 200
    body = response.get_json()
    assert body["rows"] == []
    assert body["repo_slug"]


def test_accepted_retry_replaces_only_its_failed_run_presentation(history_client, monkeypatch):
    client, history_dir = history_client

    def write(name, run_id, accepted, value, timestamp):
        (history_dir / name).write_text(
            json.dumps(
                {
                    "run_id": name,
                    "training_run_id": run_id,
                    "timestamp": timestamp,
                    "git_hash": "abcdef0",
                    "accepted_positions": ["QB"] if accepted else [],
                    "validation_status": "accepted" if accepted else "validation_failed",
                    "results": [{"position": "QB", "ridge_mae": value}],
                }
            )
        )
        monkeypatch.setattr(benchmark_history, "_BENCHMARK_HISTORY_CACHE", None)

    write("failed.json", "same-run", False, 9, "2026-09-10T01:00:00")
    rows = client.get("/api/benchmark_history").get_json()["rows"]
    assert rows[0]["validation_status"] == "validation_failed"
    write("accepted.json", "same-run", True, 1, "2026-09-10T01:00:00")
    write("other-seed.json", "different-run", True, 2, "2026-09-10T01:00:00")
    write("late-failure.json", "same-run", False, 99, "2026-09-12T01:00:00")
    rows = client.get("/api/benchmark_history").get_json()["rows"]
    assert len(rows) == 2
    same = next(row for row in rows if row["training_run_id"] == "same-run")
    assert same["validation_status"] == "accepted"
    assert same["ridge"][0]["mae"] == 1
    assert (history_dir / "failed.json").exists()


class TestRowShape:
    def test_one_row_per_file_newest_first(self, history_client):
        client, history_dir = history_client
        _write_run(
            history_dir,
            ts="2026-04-01T12:00:00",
            sha="aaa1111",
            pr=190,
            results=[{"position": "QB", "ridge_mae": 5.0, "elapsed_sec": 30.0}],
        )
        _write_run(
            history_dir,
            ts="2026-05-19T22:47:20",
            sha="dff43fb",
            pr=199,
            results=[{"position": "K", "ridge_mae": 6.668, "elapsed_sec": 84.0}],
        )
        rows = client.get("/api/benchmark_history").get_json()["rows"]
        assert len(rows) == 2
        assert rows[0]["timestamp"] == "2026-05-19T22:47:20"
        assert rows[0]["pr_number"] == 199
        assert rows[1]["timestamp"] == "2026-04-01T12:00:00"

    @pytest.mark.parametrize(
        "results, elapsed",
        [
            (
                [
                    {
                        "position": "K",
                        "ridge_mae": 6.668,
                        "nn_mae": 7.133,
                        "attn_nn_mae": 7.12,
                        "lgbm_mae": 7.188,
                        "elapsed_sec": 84.0,
                    }
                ],
                84.0,
            ),
            (
                [
                    {"position": "QB", "ridge_mae": 4.1, "nn_mae": 3.9, "elapsed_sec": 50.0},
                    {"position": "RB", "ridge_mae": 5.2, "nn_mae": 4.8, "elapsed_sec": 70.0},
                ],
                120.0,
            ),
            ([{"position": "K", "ridge_mae": 6.5}], 0.0),
        ],
    )
    def test_partial_runs_keep_six_positions_for_each_model(self, history_client, results, elapsed):
        client, history_dir = history_client
        _write_run(history_dir, results=results)
        row = client.get("/api/benchmark_history").get_json()["rows"][0]
        trained = {r["position"]: r for r in results}
        for model in ("ridge", "nn", "attn_nn", "lgbm"):
            assert row[model] == [
                {"position": p, "mae": trained.get(p, {}).get(f"{model}_mae")}
                for p in ("QB", "RB", "WR", "TE", "K", "DST")
            ]
        assert row["positions"] == list(trained)
        assert row["total_elapsed_sec"] == elapsed
        assert row["training_skipped"] is False
        # Old imports without a PR link back to the commit.
        assert row["pr_number"] is None and row["git_hash"] == "abc1234"


@pytest.mark.parametrize("flags", [{}, {"training_skipped": True}])
def test_empty_runs_are_skipped(history_client, flags):
    client, history_dir = history_client
    (history_dir / "sentinel.json").write_text(json.dumps({"results": [], **flags}))
    row = client.get("/api/benchmark_history").get_json()["rows"][0]
    assert row["training_skipped"] is True
    assert row["positions"] == []
    for model in ("ridge", "nn", "attn_nn", "lgbm"):
        assert row[model] == [
            {"position": p, "mae": None} for p in ("QB", "RB", "WR", "TE", "K", "DST")
        ]
    assert row["total_elapsed_sec"] == 0.0


def test_malformed_and_non_json_files_ignored(history_client):
    client, history_dir = history_client
    (history_dir / "bad.json").write_text("{ not valid json")
    (history_dir / "notes.txt").write_text("ignore me")
    (history_dir / "scratch.json.tmp").write_text("{}")
    _write_run(history_dir, results=[{"position": "K", "ridge_mae": 6.5}])
    rows = client.get("/api/benchmark_history").get_json()["rows"]
    assert len(rows) == 1
    assert rows[0]["git_hash"] == "abc1234"


class TestRepoSlugResolution:
    """``_resolve_repo_slug`` guards the env-overridable repo slug. The slug
    is interpolated into an ``href`` in the frontend, so we reject anything
    that doesn't look like ``owner/repo`` and fall back to the default.

    Hostile env vars are above the user-input threat model, but a typo'd
    BENCHMARK_REPO_SLUG would otherwise silently break every History row's
    link without a log line; the warning surfaces that to the operator."""

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_missing_slug_falls_back(self, value):
        assert (
            benchmark_history._resolve_repo_slug(value)
            == benchmark_history._BENCHMARK_REPO_SLUG_DEFAULT
        )

    def test_well_formed_slug_passes_through(self):
        assert benchmark_history._resolve_repo_slug("alice/foo-bar") == "alice/foo-bar"
        assert benchmark_history._resolve_repo_slug("Org_42/repo.name") == "Org_42/repo.name"
        # Whitespace is stripped before matching.
        assert benchmark_history._resolve_repo_slug("  alice/foo  ") == "alice/foo"

    @pytest.mark.parametrize(
        "hostile",
        [
            'evil.com" onclick="x',  # HTML-attribute breakout attempt
            "owner/repo with space",  # whitespace mid-value
            "owner/repo>",  # closing-bracket
            "owner",  # missing /repo
            "owner/repo/extra",  # too many segments
            "/owner/repo",  # leading slash
            "owner//repo",  # double slash
            "javascript:alert(1)",  # scheme injection attempt
        ],
    )
    def test_malformed_slug_falls_back_with_warning(self, hostile, caplog):
        with caplog.at_level("WARNING", logger="src.serving.app"):
            resolved = benchmark_history._resolve_repo_slug(hostile)
        assert resolved == benchmark_history._BENCHMARK_REPO_SLUG_DEFAULT
        assert any("BENCHMARK_REPO_SLUG" in rec.message for rec in caplog.records)


class TestCaching:
    def test_repeat_calls_reuse_cache_until_dir_changes(self, history_client, monkeypatch):
        """Two consecutive GETs over an unchanged dir must hit the cache —
        no re-parse. We assert this by patching json.load to crash on the
        second call; if the cache works, that load never happens."""

        client, history_dir = history_client
        _write_run(
            history_dir,
            ts="2026-05-19T22:47:20",
            sha="abc1234",
            pr=199,
            results=[{"position": "K", "ridge_mae": 6.5, "elapsed_sec": 80.0}],
        )
        # Warm the cache.
        first = client.get("/api/benchmark_history").get_json()
        assert len(first["rows"]) == 1

        # Second call: poison json.load so any re-parse would explode.
        def _boom(*args, **kwargs):
            raise AssertionError("cache miss — json.load should not be called")

        monkeypatch.setattr(benchmark_history.json, "load", _boom)
        second = client.get("/api/benchmark_history").get_json()
        assert second == first

    @pytest.mark.parametrize("arrival_ts", ["2026-05-19T22:47:20", "2026-04-19T22:47:20"])
    def test_cache_invalidates_when_new_file_lands(self, history_client, arrival_ts):
        """A new file in the dir bumps the directory mtime, which is the
        cache key — the next request reparses and returns the new row."""
        import os
        import time as _time

        client, history_dir = history_client
        _write_run(
            history_dir,
            ts="2026-05-01T10:00:00",
            sha="aaa1111",
            pr=180,
            results=[{"position": "QB", "ridge_mae": 4.1, "elapsed_sec": 50.0}],
        )
        first = client.get("/api/benchmark_history").get_json()
        assert {r["git_hash"] for r in first["rows"]} == {"aaa1111"}

        # Ensure mtime granularity (HFS+/APFS can have second-level
        # resolution); bump it explicitly so the cache key changes.
        _time.sleep(0.01)
        os.utime(history_dir, None)
        _write_run(
            history_dir,
            ts=arrival_ts,
            sha="bbb2222",
            pr=199,
            results=[{"position": "K", "ridge_mae": 6.5, "elapsed_sec": 80.0}],
        )
        second = client.get("/api/benchmark_history").get_json()
        assert {r["git_hash"] for r in second["rows"]} == {"aaa1111", "bbb2222"}
        assert [r["timestamp"] for r in second["rows"]] == sorted(
            ["2026-05-01T10:00:00", arrival_ts], reverse=True
        )


@pytest.mark.parametrize(
    "metrics, expected",
    [
        ({}, {}),
        ({"ridge_per_target": {}}, {}),
        ({"ridge_rmse": 8.1}, {"rmse": 8.1}),
        ({"ridge_rmse": float("nan")}, {}),
        (
            {
                "ridge_per_target": {
                    "passing_yards": {"mae": 67.6182, "r2": 0.352},
                    "passing_tds": {"mae": 0.86, "r2": 0.091},
                    "rushing_tds": {"mae": float("nan")},
                    "fumbles_lost": {"mae": None},
                }
            },
            {"per_target": {"passing_yards": 67.618, "passing_tds": 0.86}},
        ),
        (
            {
                "ridge_rmse": 8.1,
                "ridge_per_target": {
                    "passing_yards": {"mae": 67.6, "rmse": 88.2, "r2": 0.35},
                    "passing_tds": {"mae": 0.86, "rmse": 1.1},
                    "fumbles_lost": {"rmse": float("nan")},
                },
            },
            {
                "rmse": 8.1,
                "per_target": {"passing_yards": 67.6, "passing_tds": 0.86},
                "per_target_rmse": {"passing_yards": 88.2, "passing_tds": 1.1},
            },
        ),
    ],
)
def test_metric_maps_preserve_only_available_values(history_client, metrics, expected):
    """Older runs can omit RMSE or all detail. Missing totals still occupy a position."""
    client, history_dir = history_client
    _write_run(
        history_dir,
        results=[
            {
                "position": "QB",
                "ridge_mae": 6.5,
                "nn_mae": None,
                "attn_nn_mae": float("nan"),
                **metrics,
            }
        ],
    )
    row = client.get("/api/benchmark_history").get_json()["rows"][0]
    assert row["ridge"][0] == {"position": "QB", "mae": 6.5, **expected}
    for model in ("nn", "attn_nn", "lgbm"):
        assert row[model][0] == {"position": "QB", "mae": None}
    for model in ("ridge", "nn", "attn_nn", "lgbm"):
        assert row[model][4] == {"position": "K", "mae": None}


class TestTargetMaps:
    """The endpoint serves static {target_key: label} and {target_key: unit}
    lookups so detailed mode can render 'Passing Yards … yds' without a second
    /api/position_details fetch. They're present regardless of how many runs
    exist (built from POSITION_INFO / TARGET_UNITS)."""

    def test_target_labels_and_units_in_response(self, history_client):
        client, _ = history_client
        body = client.get("/api/benchmark_history").get_json()
        assert body["target_labels"]["passing_yards"] == "Passing Yards"
        # K targets now carry a unit too (added so the breakdown drill-down AND
        # the History tab render kicker stats with a suffix instead of bare
        # numbers — see TODO.md Fixed archive). fg_yard_points is a point value;
        # fg_misses is a raw miss count.
        assert body["target_labels"]["fg_yard_points"] == "FG Yard Points"
        assert body["target_units"]["fg_yard_points"] == "pts"
        assert body["target_units"]["fg_misses"] == "misses"
        assert body["target_units"]["passing_yards"] == "yds"
        assert body["target_units"]["receptions"] == "rec"
