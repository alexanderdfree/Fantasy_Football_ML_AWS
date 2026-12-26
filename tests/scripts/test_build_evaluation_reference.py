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


def test_diagnostic_can_recover_other_source_years_when_one_has_no_pages(tmp_path):
    from src.data.expert_sources import load_sleeper_projections
    from src.data.release import DataReleaseError

    def rotowire(years):
        if years == [2024]:
            return load_sleeper_projections(years, tmp_path, weeks=[1], reader=lambda _: [])
        return rows()

    def espn(years):
        return rows().assign(
            season=years[0], position="K", fg_yard_points=5, pat_points=2, fg_misses=0, xp_misses=0
        )

    providers = {"rotowire_loader": rotowire, "espn_loader": espn}
    result = builder.build_reference([2024, 2025], **providers)
    assert result.groupby(["season", "position"]).size().to_dict() == {
        (2024, "K"): 3,
        (2025, "K"): 3,
        (2025, "WR"): 3,
    }
    with pytest.raises(DataReleaseError, match="Incomplete rotowire fetch for 2024"):
        builder.build_reference([2024, 2025], require_coverage=True, **providers)

    def broken(years):
        raise RuntimeError("malformed cache")

    with pytest.raises(RuntimeError, match="malformed cache"):
        builder.build_reference([2024], rotowire_loader=broken, espn_loader=espn)


@pytest.mark.parametrize("failure", ["missing", "partial", "wrong_year", "missing_week"])
def test_known_2022_kicker_gap_does_not_hide_failed_espn_fetch(failure):
    from src.data.release import DataReleaseError

    year = pd.concat([rows().assign(season=2022, week=w) for w in range(1, 19)])
    espn = year.copy()
    if failure == "missing":
        espn = None
    elif failure == "partial":
        espn.attrs["espn_fetch_complete_v1"] = False
    elif failure == "wrong_year":
        espn = espn.assign(season=2023)
    else:
        espn = espn[espn.week.ne(4)]
    with pytest.raises(DataReleaseError, match="Incomplete espn fetch for 2022"):
        builder.build_reference(
            [2022],
            rotowire_loader=lambda _: year,
            espn_loader=lambda _: espn,
            require_coverage=True,
        )


def test_selective_upload_requires_full_merged_archive(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import boto3

    from src.data.release import DataReleaseError

    path = tmp_path / "reference.parquet"
    monkeypatch.setattr(builder, "reference_path", lambda: path)
    monkeypatch.setattr(builder, "POSITIONS", ["WR"])
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "test-bucket")
    uploads = []
    monkeypatch.setattr(
        boto3, "client", lambda _: SimpleNamespace(upload_file=lambda *args: uploads.append(args))
    )
    ranked = pd.MultiIndex.from_product(
        [range(2022, 2026), range(1, 19), range(1, 25)],
        names=["season", "week", "reference_rank"],
    ).to_frame(index=False)
    ranked = ranked.assign(
        position="WR",
        reference_version=REFERENCE_VERSION,
        player_id=ranked.reference_rank.astype(str),
    )
    monkeypatch.setattr(
        builder, "build_reference", lambda years, **kwargs: ranked[ranked.season.isin(years)]
    )
    with pytest.raises(DataReleaseError, match="Evaluation reference unavailable"):
        builder.write_reference([2024], upload=True)
    assert not path.exists() and not uploads
    ranked[ranked.season.ne(2024)].to_parquet(path)
    saved = builder.write_reference([2024], upload=True)
    assert len(saved) == len(ranked)
    assert uploads == [(str(path), "test-bucket", f"data/raw/{builder.REFERENCE_FILENAME}")]


def test_selective_upload_rejects_excluded_kicker_week_even_with_27_ranks(tmp_path, monkeypatch):
    from src.data.release import DataReleaseError

    path = tmp_path / "reference.parquet"
    monkeypatch.setattr(builder, "reference_path", lambda: path)
    monkeypatch.setattr(builder, "POSITIONS", ["K"])
    monkeypatch.setattr(builder, "ROLLING_ORIGIN_TEST_SEASONS", [2023, 2024])
    slate = pd.MultiIndex.from_product(
        [range(1, 19), range(1, 28)], names=["week", "reference_rank"]
    ).to_frame(index=False)
    slate = slate.assign(
        player_id=slate.reference_rank.astype(str),
        position="K",
        reference_version=REFERENCE_VERSION,
    )
    slate.assign(season=2023).to_parquet(path)
    before = path.read_bytes()
    monkeypatch.setattr(builder, "build_reference", lambda *a, **k: slate.assign(season=2024))
    with pytest.raises(DataReleaseError, match="excluded ESPN K 2023 W1"):
        builder.write_reference([2024], upload=True)
    assert path.read_bytes() == before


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


def test_per_year_loaders_isolate_incomplete_fetch_and_filter_superset_caches():
    # A cache can return a superset of the request. One failed source-year
    # must neither borrow those rows nor suppress unrelated complete slates.
    calls = {"rotowire": [], "espn": []}
    years = [2022, 2023, 2024, 2025]
    receivers = pd.concat([rows().assign(season=year) for year in years], ignore_index=True)
    kickers = receivers[receivers.season.ge(2023)].assign(
        position="K", week=2, fg_yard_points=6.0, pat_points=2.0, fg_misses=0.2, xp_misses=0.1
    )

    def load(source, seasons, cached):
        calls[source].append(seasons)
        frame = cached.copy()
        frame.attrs[f"{source}_fetch_complete_v1"] = (source, seasons) != ("rotowire", [2023])
        return frame

    ref = builder.build_reference(
        [2025, 2022, 2017, 2023, 2024, 2025],
        rotowire_loader=lambda seasons: load("rotowire", seasons, receivers),
        espn_loader=lambda seasons: load("espn", seasons, kickers),
    )
    for requests in calls.values():
        assert sorted(requests) == [[year] for year in years]
    assert ref.groupby(["position", "season"]).size().to_dict() == {
        ("WR", 2022): 3,
        ("WR", 2024): 3,
        ("WR", 2025): 3,
        ("K", 2023): 3,
        ("K", 2024): 3,
        ("K", 2025): 3,
    }


@pytest.mark.parametrize(
    ("arguments", "expected", "upload", "require_coverage"),
    [
        ([], [2022, 2023, 2024, 2025], False, True),
        (["--seasons", "2022", "2024"], [2022, 2024], False, False),
        (["--seasons", "2024", "--upload"], [2024], True, True),
    ],
)
def test_reference_cli_defaults_to_all_origins_and_honors_explicit_seasons(
    monkeypatch, arguments, expected, upload, require_coverage
):
    calls = []

    def write(seasons, *, upload, require_coverage):
        calls.append((seasons, upload, require_coverage))
        return rows()

    monkeypatch.setattr(builder, "write_reference", write)
    monkeypatch.setattr(sys, "argv", ["builder", *arguments])
    builder.main()
    assert calls == [(expected, upload, require_coverage)]


@pytest.mark.parametrize(("season", "week"), [(2022, 1), (2023, 1)])
def test_missing_kicker_week_exception_never_accepts_a_short_slate(monkeypatch, season, week):
    from src.data.release import DataReleaseError

    # Known absences in a release still have unavailable/partial grading.
    # A stray incomplete slate from another cache is a different failure.
    monkeypatch.setattr(builder, "POSITIONS", ["K"])
    data = pd.MultiIndex.from_product(
        [range(2, 19), range(1, 25)], names=["week", "reference_rank"]
    ).to_frame(index=False)
    data = data.assign(
        position="K",
        season=season,
        player_id=data.reference_rank.astype(str),
        reference_version=REFERENCE_VERSION,
    )
    if season == 2022:
        data = data.iloc[:0]
    builder._validate_coverage(data, [season])
    check = builder.reference_coverage("K", season, reference=data)
    assert check["status"] == ("unavailable" if season == 2022 else "partial")
    short = pd.DataFrame(
        {
            "position": "K",
            "season": season,
            "week": week,
            "reference_rank": [1],
            "player_id": "1",
            "reference_version": REFERENCE_VERSION,
        }
    )
    with pytest.raises(DataReleaseError, match="Evaluation reference"):
        builder._validate_coverage(pd.concat([data, short]), [season])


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
