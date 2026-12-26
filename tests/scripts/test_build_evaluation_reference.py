"""Reference artifacts contain a complete pregame slate, never outcome-selected rows."""

import json
import sys

import pandas as pd
import pytest

from src.scripts import build_evaluation_reference as builder
from src.shared.evaluation_cohorts import REFERENCE_VERSION

pytestmark = pytest.mark.unit


def rows():
    return pd.DataFrame(
        {
            "player_id": ["b", "a", "c"],
            "season": 2025,
            "week": 1,
            "position": "WR",
            "receiving_yards": [200, 200, 100],
            "receiving_tds": 0,
            "fumbles_lost": 0,
            "receptions": 0,
        }
    )


def fake_sources(monkeypatch, rw):
    monkeypatch.setattr(builder, "load_sleeper_with_gsis_id", lambda seasons: rw)
    monkeypatch.setattr(builder, "load_espn_with_gsis_id", lambda seasons: pd.DataFrame())


def test_reference_uses_one_provider_per_position_and_deterministic_ties():
    rw = rows().assign(receiving_yards=[200, 200, 400])
    kickers = rows().assign(
        position="K", fg_yard_points=[5, 7, 9], pat_points=0, fg_misses=0, xp_misses=0
    )
    ref = builder.build_reference(
        [2025], rotowire_loader=lambda _: rw, espn_loader=lambda _: pd.concat([kickers, rows()])
    )
    assert set(ref.position) == {"WR", "K"}
    for pos, provider, points in [("WR", "rotowire", [40, 20, 20]), ("K", "espn", [9, 7, 5])]:
        group = ref[ref.position.eq(pos)]
        assert group.player_id.tolist() == ["c", "a", "b"]
        assert group.reference_rank.tolist() == [1, 2, 3]
        assert group.reference_pred.tolist() == points
        assert set(group.reference_source) == {provider}
    assert set(ref.reference_version) == {REFERENCE_VERSION}
    assert "fantasy_points" not in ref


def test_missing_provider_does_not_change_reference_recipe():
    ref = builder.build_reference(
        [2025], rotowire_loader=lambda _: None, espn_loader=lambda _: rows()
    )
    assert ref.empty


def test_duplicate_player_week_rejected(monkeypatch):
    fake_sources(monkeypatch, pd.concat([rows(), rows()]))
    with pytest.raises(ValueError, match="Duplicate rotowire"):
        builder.build_reference([2025])


def test_publication_preserves_other_seasons_and_rejects_empty_replacement(tmp_path, monkeypatch):
    path = tmp_path / "reference.parquet"
    old = rows().assign(season=2024, reference_version=REFERENCE_VERSION)
    old.to_parquet(path)
    monkeypatch.setattr(builder, "reference_path", lambda: path)
    monkeypatch.setattr(
        builder,
        "build_reference",
        lambda *a, **k: rows().assign(reference_version=REFERENCE_VERSION),
    )
    builder.write_reference([2025])
    assert set(pd.read_parquet(path).season) == {2024, 2025}
    before = path.read_bytes()
    monkeypatch.setattr(builder, "build_reference", lambda *a, **k: pd.DataFrame())
    with pytest.raises(ValueError, match="existing artifact retained"):
        builder.write_reference([2025])
    assert path.read_bytes() == before


def test_publication_preserves_other_recipe_versions(tmp_path, monkeypatch):
    path = tmp_path / "reference.parquet"
    other = rows().assign(reference_version="another_recipe")
    other.to_parquet(path)
    monkeypatch.setattr(builder, "reference_path", lambda: path)
    monkeypatch.setattr(
        builder,
        "build_reference",
        lambda *a, **k: rows().assign(reference_version=REFERENCE_VERSION),
    )
    builder.write_reference([2025])
    saved = pd.read_parquet(path)
    pd.testing.assert_frame_equal(
        saved[saved.reference_version.eq("another_recipe")].reset_index(drop=True), other
    )
    assert len(saved[saved.reference_version.eq(REFERENCE_VERSION)]) == 3


def test_refresh_with_superset_loader_cache_does_not_duplicate_other_seasons(tmp_path, monkeypatch):
    cached = pd.concat([rows().assign(season=2024), rows()], ignore_index=True)
    fake_sources(monkeypatch, cached)
    path = tmp_path / "reference.parquet"
    monkeypatch.setattr(builder, "reference_path", lambda: path)
    builder.write_reference([2024, 2025])
    builder.write_reference([2025])
    saved = pd.read_parquet(path)
    assert len(saved) == 6
    assert not saved.duplicated(
        ["position", "player_id", "season", "week", "reference_version"]
    ).any()


def test_partial_refresh_cannot_erase_archived_weeks(tmp_path, monkeypatch):
    complete = pd.concat([rows(), rows().assign(week=2)], ignore_index=True)
    fake_sources(monkeypatch, complete)
    path = tmp_path / "reference.parquet"
    monkeypatch.setattr(builder, "reference_path", lambda: path)
    builder.write_reference([2025])
    before = path.read_bytes()
    fake_sources(monkeypatch, rows())
    with pytest.raises(ValueError, match="loses archived forecast coverage"):
        builder.write_reference([2025])
    assert path.read_bytes() == before


def test_incomplete_provider_fetch_cannot_thin_the_reference(monkeypatch):
    partial = rows()
    partial.attrs["rotowire_fetch_complete_v1"] = False
    fake_sources(monkeypatch, partial)
    assert builder.build_reference([2025]).empty


def test_loaders_receive_only_supported_seasons():
    calls = []

    def load(seasons):
        calls.append(seasons)
        return rows()

    result = builder.build_reference([2017, 2025], rotowire_loader=load, espn_loader=load)
    assert calls == [[2025], [2025]]
    assert set(result.season) == {2025}
    calls.clear()
    assert builder.build_reference([2012], rotowire_loader=load, espn_loader=load).empty
    assert calls == []


def test_preflight_is_read_only_and_checks_each_season_and_recipe(tmp_path, monkeypatch, capsys):
    from src.shared import evaluation_cohorts as cohorts

    monkeypatch.setattr(cohorts, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(builder, "write_reference", lambda *a, **kw: pytest.fail("preflight wrote"))
    rows = pd.DataFrame(
        {
            "season": 2023,
            "position": "WR",
            "reference_rank": list(range(1, 25)) * 18,
            "reference_version": REFERENCE_VERSION,
            "player_id": [str(i) for i in range(24)] * 18,
            "week": [week for week in range(1, 19) for _ in range(24)],
        }
    )
    pd.concat(
        [
            rows.assign(season=2022, reference_version="earlier_recipe"),
            rows,
            rows.iloc[:-25].assign(season=2024),
        ]
    ).to_parquet(cohorts.reference_path())
    args = ["builder", "--preflight", "--positions", "WR", "--seasons"]
    monkeypatch.setattr(sys, "argv", [*args, "2022", "2023", "2024", "2025"])
    with pytest.raises(SystemExit) as exc:
        builder.main()
    assert exc.value.code == 1
    wrong, valid, partial, absent = json.loads(capsys.readouterr().out)
    assert wrong["reason"] == "reference_version_mismatch"
    assert wrong["available_versions"] == ["earlier_recipe"]
    assert valid["status"] == "available" and valid["reference_n"] == 24 * 18
    assert partial["status"] == "partial"
    assert partial["missing_weeks"] == [[2024, 18]]
    assert partial["short_slates"] == [[2024, 17]]
    assert absent["reason"] == "no_reference_for_evaluation_seasons"
    monkeypatch.setattr(sys, "argv", [*args, "2023"])
    builder.main()
    assert json.loads(capsys.readouterr().out) == [valid]
