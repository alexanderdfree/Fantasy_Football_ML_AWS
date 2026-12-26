"""Coverage tests for ``src/shared/benchmark_utils.py``.

The file wires together summary-row construction, comparison-table
rendering, git-hash capture, and history append. These tests exercise
every branch (attention/lgbm/cv variants present or not) on
synthetic pipeline result dicts — no real training required.
"""

from __future__ import annotations

import json
import subprocess
from copy import deepcopy

import pytest

from src.shared.benchmark_utils import (
    _json_default,
    _per_target,
    append_to_history,
    get_git_hash,
    print_comparison_table,
    print_history_comparison,
    summarize_pipeline_result,
    utc_now_iso,
)

# --------------------------------------------------------------------------
# get_git_hash
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_get_git_hash_returns_string_in_repo():
    """In a git repo, ``get_git_hash`` returns a non-empty short-hash string."""
    h = get_git_hash()
    assert isinstance(h, str)
    # Either a real 7-char hex hash or the fallback
    assert h == "unknown" or (len(h) >= 6 and all(c in "0123456789abcdef" for c in h))


@pytest.mark.unit
def test_get_git_hash_returns_unknown_when_git_missing(monkeypatch):
    """If subprocess raises FileNotFoundError (git not installed), returns
    ``unknown``."""

    def _boom(*args, **kwargs):
        raise FileNotFoundError("no git")

    monkeypatch.setattr(subprocess, "check_output", _boom)
    assert get_git_hash() == "unknown"


@pytest.mark.unit
def test_get_git_hash_returns_unknown_on_called_process_error(monkeypatch):
    """``CalledProcessError`` (non-zero exit) also falls through to unknown."""

    def _fail(*args, **kwargs):
        raise subprocess.CalledProcessError(returncode=128, cmd=args[0])

    monkeypatch.setattr(subprocess, "check_output", _fail)
    assert get_git_hash() == "unknown"


# --------------------------------------------------------------------------
# utc_now_iso
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_utc_now_iso_returns_seconds_precision_naive_iso():
    """The string is fixed-length ISO8601 with seconds precision and no tz
    marker (so filenames sort identically to migrated entries) — and the
    value is in UTC, so local benchmarks and CI runs sort consistently
    regardless of the operator's timezone."""
    import datetime as _dt

    s = utc_now_iso()
    # Format: 2026-04-27T12:34:56 — 19 chars, no offset suffix.
    assert len(s) == 19
    parsed = _dt.datetime.fromisoformat(s)
    assert parsed.tzinfo is None
    # Compare against UTC now to confirm the helper is UTC-based, not local.
    delta = abs((_dt.datetime.now(_dt.UTC).replace(tzinfo=None) - parsed).total_seconds())
    assert delta < 5  # generous bound for slow CI


# --------------------------------------------------------------------------
# append_to_history
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_append_to_history_creates_new_file_and_dir(tmp_path, capsys):
    """First write creates the directory and a single ``{run_id}.json`` file,
    and returns the path so callers can hand it to ``print_history_comparison``."""
    history_dir = tmp_path / "history"
    written = append_to_history(str(history_dir), {"run_id": "r1"})
    expected = history_dir / "r1.json"
    assert expected.exists()
    assert json.loads(expected.read_text()) == {"run_id": "r1"}
    assert written == str(expected)
    assert "written" in capsys.readouterr().out.lower()


@pytest.mark.unit
def test_append_to_history_writes_separate_files_per_run(tmp_path):
    """Two writes produce two distinct files; existing files are preserved."""
    history_dir = tmp_path / "history"
    append_to_history(str(history_dir), {"run_id": "r1"})
    append_to_history(str(history_dir), {"run_id": "r2"})
    files = sorted(p.name for p in history_dir.glob("*.json"))
    assert files == ["r1.json", "r2.json"]
    assert json.loads((history_dir / "r1.json").read_text()) == {"run_id": "r1"}
    assert json.loads((history_dir / "r2.json").read_text()) == {"run_id": "r2"}


@pytest.mark.unit
def test_append_to_history_sanitizes_colons_in_filename(tmp_path):
    """ISO timestamps in run_id contain colons; the filename strips them."""
    history_dir = tmp_path / "history"
    run_id = "2026-04-27T00:06:33_abc1234"
    append_to_history(str(history_dir), {"run_id": run_id})
    files = list(history_dir.glob("*.json"))
    assert len(files) == 1
    assert ":" not in files[0].name
    assert files[0].name == "2026-04-27T00-06-33_abc1234.json"
    # run_id field inside the JSON body is preserved unchanged
    assert json.loads(files[0].read_text())["run_id"] == run_id


@pytest.mark.unit
def test_append_to_history_falls_back_to_timestamp_when_run_id_missing(tmp_path):
    """Older ablation-style entries had only ``timestamp`` — filename derives
    from that."""
    history_dir = tmp_path / "history"
    append_to_history(str(history_dir), {"timestamp": "2026-04-27T00:06:33Z"})
    files = list(history_dir.glob("*.json"))
    assert len(files) == 1
    assert files[0].name == "2026-04-27T00-06-33Z.json"


@pytest.mark.unit
def test_append_to_history_records_pr_number_when_provided(tmp_path):
    """CI passes ``pr_number=<int>`` so the serving UI can deep-link rows
    to the PR. The kwarg is additive: the original entry dict isn't mutated."""
    history_dir = tmp_path / "history"
    entry = {"run_id": "r1", "timestamp": "2026-05-19T22:47:20"}
    append_to_history(str(history_dir), entry, pr_number=199)
    written = json.loads((history_dir / "r1.json").read_text())
    assert written["pr_number"] == 199
    # Caller's dict not mutated — the kwarg should only show up in the file.
    assert "pr_number" not in entry


@pytest.mark.unit
def test_append_to_history_omits_pr_number_when_none(tmp_path):
    """Default (``pr_number=None``) preserves the legacy schema — no
    ``pr_number`` key is written. Old readers must not see a null they
    weren't expecting."""
    history_dir = tmp_path / "history"
    append_to_history(str(history_dir), {"run_id": "r1"})
    written = json.loads((history_dir / "r1.json").read_text())
    assert "pr_number" not in written


@pytest.mark.unit
def test_append_to_history_coerces_pr_number_to_int(tmp_path):
    """gh api returns the number as a string in some shells; the writer
    coerces so the JSON stays int-typed for the frontend."""
    history_dir = tmp_path / "history"
    append_to_history(str(history_dir), {"run_id": "r1"}, pr_number="42")
    written = json.loads((history_dir / "r1.json").read_text())
    assert written["pr_number"] == 42
    assert isinstance(written["pr_number"], int)


@pytest.mark.unit
def test_append_to_history_serializes_sets_via_json_default(tmp_path):
    """``_json_default`` is wired in; sets become sorted lists in the JSON."""
    history_dir = tmp_path / "history"
    append_to_history(
        str(history_dir),
        {"run_id": "r1", "positions": {"QB", "RB", "WR"}},
    )
    payload = json.loads((history_dir / "r1.json").read_text())
    assert payload["positions"] == ["QB", "RB", "WR"]


@pytest.mark.unit
def test_json_default_raises_on_unknown_type():
    with pytest.raises(TypeError, match="not JSON serializable"):
        _json_default(object())


# --------------------------------------------------------------------------
# _per_target
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_per_target_excludes_total_and_rounds():
    metrics = {
        "passing_yards": {"mae": 24.56789, "r2": 0.7123},
        "passing_tds": {"mae": 0.66666, "r2": 0.3456},
        "total": {"mae": 99.9, "r2": 0.1},
    }
    out = _per_target(metrics)
    assert "total" not in out
    # No rmse in the source → entry stays {mae, r2} (additive-omit contract).
    assert out["passing_yards"] == {"mae": 24.568, "r2": 0.712}
    assert "rmse" not in out["passing_yards"]


@pytest.mark.unit
def test_per_target_includes_rmse_when_present():
    """Real pipeline metrics (compute_metrics) carry rmse; _per_target surfaces
    it rounded so the History tab's RMSE toggle has per-target detail."""
    metrics = {
        "passing_yards": {"mae": 24.56789, "rmse": 31.23456, "r2": 0.7123},
        "total": {"mae": 99.9, "rmse": 120.0, "r2": 0.1},
    }
    out = _per_target(metrics)
    assert out["passing_yards"] == {"mae": 24.568, "rmse": 31.235, "r2": 0.712}


# --------------------------------------------------------------------------
# summarize_pipeline_result
# --------------------------------------------------------------------------


def _basic_result() -> dict:
    """Minimal pipeline-result dict with only Ridge + NN + rankings."""
    return {
        "ridge_metrics": {
            "total": {"mae": 5.0, "r2": 0.3},
            "yards": {"mae": 20.0, "r2": 0.25},
        },
        "nn_metrics": {
            "total": {"mae": 4.5, "r2": 0.35},
            "yards": {"mae": 18.0, "r2": 0.3},
        },
        "ridge_ranking": {"season_avg_hit_rate": 0.42},
        "nn_ranking": {"season_avg_hit_rate": 0.48},
    }


def _result_with_rmse() -> dict:
    """Like ``_basic_result`` but the metrics carry rmse (matches the real
    ``compute_metrics`` shape) so the summary gains ``{model}_rmse`` fields."""
    return {
        "ridge_metrics": {
            "total": {"mae": 5.0, "rmse": 6.4, "r2": 0.3},
            "yards": {"mae": 20.0, "rmse": 27.0, "r2": 0.25},
        },
        "nn_metrics": {
            "total": {"mae": 4.5, "rmse": 5.9, "r2": 0.35},
            "yards": {"mae": 18.0, "rmse": 24.0, "r2": 0.3},
        },
        "ridge_ranking": {"season_avg_hit_rate": 0.42},
        "nn_ranking": {"season_avg_hit_rate": 0.48},
    }


@pytest.mark.unit
def test_summarize_minimal_ridge_plus_nn():
    r = _basic_result()
    s = summarize_pipeline_result("QB", r)
    assert s["position"] == "QB"
    assert s["ridge_mae"] == 5.0
    assert s["nn_mae"] == 4.5
    assert s["nn_wins_mae"] is True
    assert "nn_wins_rmse" not in s
    assert "yards" in s["nn_per_target"]
    assert s["nn_top12"] == 0.48
    assert s["nn_n"] is None
    assert s["nn_shared_bias"] is None
    assert s["nn_top24_lineup_regret"] is None


@pytest.mark.unit
def test_summarize_uses_serialized_shared_component_cohorts_for_counts_and_bias():
    result = _result_with_rmse()
    result["cohorts"] = {
        "all": {
            "n": 51,
            "models": {
                "Ridge": {"n": 50, "n_weeks": 2, "missing": 1, "bias": -0.25},
                "NN": {"n": 51, "n_weeks": 2, "missing": 0, "bias": 0.0},
            },
        },
        "weekly_actual_top24": {"models": {"NN": {"lineup_regret": 4.2}}},
    }
    summary = summarize_pipeline_result("K", json.loads(json.dumps(result)))
    assert summary["served_model"] == "ridge"
    assert summary["ridge_n"] == 50
    assert summary["ridge_n_weeks"] == 2
    assert summary["ridge_missing"] == 1
    assert summary["ridge_shared_bias"] == -0.25
    assert summary["nn_shared_bias"] == 0.0
    assert summary["nn_top24_lineup_regret"] == 4.2


@pytest.mark.unit
@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE", "K", "DST"])
def test_selection_metadata_does_not_change_metrics_or_input(position):
    result = _result_with_rmse()
    legacy = summarize_pipeline_result(position, result)
    result["history"] = {"checkpoint_selection": {"metric": "weighted_mae", "epoch": 7}}
    result["ridge_selection"] = {"metric": "per_target_cv", "alphas": {"yards": 2.0}}
    original = deepcopy(result)
    summary = summarize_pipeline_result(position, result)
    assert summary.pop("nn_selection") == result["history"]["checkpoint_selection"]
    assert summary.pop("ridge_selection") == result["ridge_selection"]
    assert summary == legacy
    assert result == original


@pytest.mark.unit
def test_serialized_selection_takes_precedence_over_history_even_when_empty():
    result = _basic_result()
    result["nn_selection"] = {}
    result["history"] = {"checkpoint_selection": {"epoch": 8}}
    assert summarize_pipeline_result("WR", result)["nn_selection"] == {}


@pytest.mark.unit
def test_summarize_includes_attention_and_lgbm():
    r = _basic_result()
    r["attn_nn_metrics"] = {
        "total": {"mae": 4.3, "r2": 0.4},
        "yards": {"mae": 17.0, "r2": 0.33},
    }
    r["attn_nn_ranking"] = {"season_avg_hit_rate": 0.5}
    r["lgbm_metrics"] = {
        "total": {"mae": 4.6, "r2": 0.34},
        "yards": {"mae": 18.5, "r2": 0.29},
    }
    r["lgbm_ranking"] = {"season_avg_hit_rate": 0.47}
    s = summarize_pipeline_result("WR", r)
    assert s["attn_nn_mae"] == 4.3
    assert s["lgbm_mae"] == 4.6
    assert "yards" in s["attn_nn_per_target"]
    assert "yards" in s["lgbm_per_target"]


@pytest.mark.unit
def test_summarize_includes_cv_block():
    r = _basic_result()
    r["cv_metrics"] = {
        "ridge": {"total": {"mae_mean": 5.1, "mae_std": 0.25}},
        "nn": {"total": {"mae_mean": 4.6, "mae_std": 0.3}},
    }
    # run_cv_pipeline returns per-target alphas under best_cv_alphas (plural dict).
    # The old code read a scalar best_cv_alpha that never existed post-rename, so
    # `benchmark --cv` KeyError'd here; assert the corrected key/shape.
    r["best_cv_alphas"] = {"passing_yards": 10.0, "passing_tds": 1.0}
    s = summarize_pipeline_result("TE", r)
    assert s["cv_ridge_mae_mean"] == 5.1
    assert s["cv_ridge_mae_std"] == 0.25
    assert s["cv_nn_mae_mean"] == 4.6
    assert "cv_ridge_rmse_mean" not in s
    assert s["best_cv_alphas"] == {"passing_yards": 10.0, "passing_tds": 1.0}


@pytest.mark.unit
def test_summarize_includes_rmse_when_metrics_carry_it():
    """Production metrics carry rmse → summary gains ``{model}_rmse`` (total) and
    a per-target rmse, feeding the History tab's MAE/RMSE toggle."""
    s = summarize_pipeline_result("QB", _result_with_rmse())
    assert s["ridge_rmse"] == 6.4
    assert s["nn_rmse"] == 5.9
    assert s["ridge_per_target"]["yards"]["rmse"] == 27.0
    assert s["nn_per_target"]["yards"]["rmse"] == 24.0


@pytest.mark.unit
def test_summarize_omits_rmse_when_metrics_lack_it():
    """Synthetic / dry-run results have no rmse — the summary must not invent the
    key (the frontend renders those rows' RMSE view as ``--``)."""
    s = summarize_pipeline_result("QB", _basic_result())
    assert "ridge_rmse" not in s
    assert "nn_rmse" not in s
    assert "rmse" not in s["ridge_per_target"]["yards"]


@pytest.mark.unit
def test_summarize_unavailable_rmse_keeps_independent_mae():
    result = _result_with_rmse()
    result["nn_metrics"]["total"]["rmse"] = float("nan")
    summary = summarize_pipeline_result("QB", result)
    assert "nn_rmse" not in summary
    assert "nn_wins_rmse" not in summary
    assert summary["nn_wins_mae"] is True


@pytest.mark.unit
def test_summarize_rmse_covers_all_optional_models():
    """Real optional metrics carry RMSE alongside MAE and R-squared."""
    r = _result_with_rmse()
    r["attn_nn_metrics"] = {
        "total": {"mae": 4.3, "rmse": 5.6, "r2": 0.4},
        "yards": {"mae": 17.0, "rmse": 22.0, "r2": 0.33},
    }
    r["attn_nn_ranking"] = {"season_avg_hit_rate": 0.5}
    r["lgbm_metrics"] = {
        "total": {"mae": 4.6, "rmse": 6.0, "r2": 0.34},
        "yards": {"mae": 18.5, "rmse": 24.5, "r2": 0.29},
    }
    r["lgbm_ranking"] = {"season_avg_hit_rate": 0.47}
    s = summarize_pipeline_result("WR", r)
    assert s["attn_nn_rmse"] == 5.6
    assert s["lgbm_rmse"] == 6.0


@pytest.mark.unit
def test_summarize_passes_through_elapsed_and_phases():
    r = _basic_result()
    r["elapsed_sec"] = 123
    r["phase_seconds"] = {"train": 60, "eval": 10}
    s = summarize_pipeline_result("K", r)
    assert s["elapsed_sec"] == 123
    assert s["phase_seconds"] == {"train": 60, "eval": 10}


@pytest.mark.unit
def test_summarize_missing_ranking_surfaces_none_not_zero():
    """A result with metrics but no ``*_ranking`` blocks — the shape every
    Batch split branch produced from the 2026-06-11 BATCH_SPLIT_ACTIVE flip
    (ADR-0019) until the pipeline-side ranking attach — must surface top12 as
    ``None`` (JSON null), never the old silent ``0`` that read as a real
    0.000 hit rate for a month of history rows."""
    r = _basic_result()
    del r["ridge_ranking"]
    del r["nn_ranking"]
    r["attn_nn_metrics"] = {"total": {"mae": 4.3, "r2": 0.4}}
    r["lgbm_metrics"] = {"total": {"mae": 4.6, "r2": 0.34}}
    s = summarize_pipeline_result("QB", r)
    for key in ("ridge_top12", "nn_top12", "attn_nn_top12", "lgbm_top12"):
        assert key in s, key
        assert s[key] is None, f"{key} must be None when ranking is absent, got {s[key]!r}"


# --------------------------------------------------------------------------
# print_comparison_table
# --------------------------------------------------------------------------


def _canned_summary(pos: str, **extras) -> dict:
    base = {
        "position": pos,
        "ridge_mae": 5.0,
        "ridge_r2": 0.3,
        "nn_mae": 4.5,
        "nn_r2": 0.35,
        "nn_wins_mae": True,
        "ridge_top12": 0.42,
        "nn_top12": 0.48,
        "ridge_per_target": {"yards": {"mae": 20.0, "r2": 0.25}},
        "nn_per_target": {"yards": {"mae": 18.0, "r2": 0.3}},
    }
    base.update(extras)
    return base


@pytest.mark.unit
def test_print_comparison_ridge_only(capsys):
    """Basic Ridge+NN table (no attn/lgbm/cv)."""
    s = _canned_summary("QB")
    s["elapsed_sec"] = 42
    print_comparison_table([s], header="Smoke", show_time=True)
    out = capsys.readouterr().out
    assert "Smoke" in out
    assert "QB" in out
    assert next(line for line in out.splitlines() if line.startswith("QB")).split()[-2] == "NN"
    assert "R-squared" in out
    assert "Top-12" in out
    assert "Per-Target MAE" in out
    assert "Per-Target R" in out  # unicode R²


@pytest.mark.unit
def test_print_comparison_leads_with_lower_rmse_and_keeps_mae(capsys):
    result = _result_with_rmse()
    result["nn_metrics"]["total"]["rmse"] = 7.2
    result["nn_metrics"]["yards"]["rmse"] = 30.0
    result["cv_metrics"] = {
        "ridge": {"total": {"rmse_mean": 6.45, "rmse_std": 0.2, "mae_mean": 5.1, "mae_std": 0.25}},
        "nn": {"total": {"rmse_mean": 7.25, "rmse_std": 0.4, "mae_mean": 4.6, "mae_std": 0.3}},
        "lgbm": {"total": {"rmse_mean": 6.55, "rmse_std": 0.1, "mae_mean": 4.7, "mae_std": 0.2}},
    }
    result["best_cv_alphas"] = {"yards": 1.0}
    row = summarize_pipeline_result("QB", result)
    assert row["nn_wins_rmse"] is False
    assert row["nn_wins_mae"] is True
    assert row["cv_ridge_rmse_mean"] == 6.45
    assert row["cv_nn_rmse_std"] == 0.4
    assert row["cv_lgbm_rmse_mean"] == 6.55
    print_comparison_table([row], header="Errors", show_time=False)
    out = capsys.readouterr().out
    totals = [line.split() for line in out.splitlines() if line.startswith("QB")]
    assert totals[0] == ["QB", "6.400", "7.200", "Ridge"]
    assert totals[1] == ["QB", "5.000", "4.500", "NN"]
    targets = [line.split() for line in out.splitlines() if line.startswith("  yards")]
    assert targets[0] == ["yards", "27.000", "30.000", "Ridge"]
    assert targets[1] == ["yards", "20.000", "18.000", "NN"]
    assert out.index("Ridge RMSE") < out.index("Ridge MAE")
    assert out.index("LGBM RMSE") < out.index("LGBM MAE")
    assert out.index("6.450") < out.index("5.100")


@pytest.mark.unit
def test_print_comparison_with_all_variants(capsys):
    """With attention + lgbm + CV, the extra columns + CV block fire."""
    s = _canned_summary(
        "WR",
        attn_nn_mae=4.3,
        attn_nn_r2=0.4,
        attn_nn_top12=0.5,
        attn_nn_per_target={"yards": {"mae": 17.0, "r2": 0.33}},
        lgbm_mae=4.6,
        lgbm_r2=0.34,
        lgbm_top12=0.47,
        lgbm_per_target={"yards": {"mae": 18.5, "r2": 0.29}},
        cv_ridge_mae_mean=5.1,
        cv_ridge_mae_std=0.25,
        cv_nn_mae_mean=4.6,
        cv_nn_mae_std=0.3,
        best_cv_alphas={"yards": 10.0},
    )
    print_comparison_table([s], header="AllModels", show_time=False)
    out = capsys.readouterr().out
    assert next(line for line in out.splitlines() if line.startswith("WR")).split()[-1] == "Attn"
    assert "LGBM" in out
    assert "Cross-Validation Metrics" in out


@pytest.mark.unit
def test_print_comparison_renders_none_top12_as_dash(capsys):
    """``None`` top12 values (rows whose run recorded no ranking block, e.g.
    pre-fix split-path artifacts) render as an em-dash — the table must not
    crash on the None and must not print a fake 0.000. A remaining numeric
    model still wins the Best column."""
    s = _canned_summary("QB")
    s["nn_top12"] = None  # ridge keeps 0.42
    print_comparison_table([s], header="NoneTop12", show_time=False)
    out = capsys.readouterr().out
    # Scope to the Top-12 section — per-target tables legitimately contain
    # substrings like "20.000" that a whole-output check would false-positive on.
    top12_section = out.split("Top-12 Hit Rate")[1].split("Per-Target")[0]
    assert "—" in top12_section
    assert "0.420" in top12_section  # the numeric model still renders
    assert "0.000" not in top12_section


@pytest.mark.unit
def test_print_comparison_all_none_top12_does_not_crash(capsys):
    """Every model's top12 None (a fully ranking-less run): the Top-12 section
    renders dashes and skips the best-model pick instead of raising on
    ``max()`` over Nones."""
    s = _canned_summary("QB")
    s["ridge_top12"] = None
    s["nn_top12"] = None
    print_comparison_table([s], header="AllNone", show_time=False)
    out = capsys.readouterr().out
    assert "Top-12" in out
    assert "—" in out


# --------------------------------------------------------------------------
# print_history_comparison
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_history_comparison_missing_dir_noop(tmp_path, capsys):
    print_history_comparison(str(tmp_path / "nope"), [_canned_summary("QB")])
    assert capsys.readouterr().out == ""


@pytest.mark.unit
def test_history_comparison_corrupt_file_prints_warning(tmp_path, capsys):
    """A malformed file in the dir is reported but the rest of the dir
    still renders. This run is the only file, so comparison has no rows
    but still emits the warning."""
    history_dir = tmp_path / "history"
    history_dir.mkdir()
    (history_dir / "2026-04-01_run.json").write_text("{not valid json")
    print_history_comparison(str(history_dir), [_canned_summary("QB")])
    assert "could not read" in capsys.readouterr().out


@pytest.mark.unit
def test_history_comparison_prints_per_position_tables(tmp_path, capsys):
    """Historical run shows up; the just-written run (passed as
    ``exclude_path``) is dropped so ``> NEW`` doesn't double up."""
    history_dir = tmp_path / "history"
    history_dir.mkdir()
    # Historical entry — appears as a history row.
    (history_dir / "2026-03-01T12-00-00_abc1234.json").write_text(
        json.dumps(
            {
                "run_id": "2026-03-01T12:00:00_abc1234",
                "timestamp": "2026-03-01T12:00:00",
                "git_hash": "abc1234",
                "note": "prior run",
                "results": [{"position": "QB", "ridge_mae": 6.0, "nn_mae": 5.5, "nn_top12": 0.4}],
            }
        )
    )
    # The just-written run — excluded explicitly via exclude_path.
    new_path = history_dir / "2026-04-01T12-00-00_def5678.json"
    new_path.write_text(
        json.dumps(
            {
                "run_id": "2026-04-01T12:00:00_def5678",
                "timestamp": "2026-04-01T12:00:00",
                "git_hash": "def5678",
                "note": "new",
                "results": [{"position": "QB", "ridge_mae": 5.0}],
            }
        )
    )

    new = _canned_summary("QB", ridge_rmse=6.4, attn_nn_mae=4.3, lgbm_mae=4.6)
    print_history_comparison(str(history_dir), [new], exclude_path=str(new_path), last_n=5)
    out = capsys.readouterr().out
    assert "QB history" in out
    assert "prior run" in out
    assert "Ridge RMSE/MAE" in out
    assert "—" in next(line for line in out.splitlines() if "prior run" in line)
    assert "6.400/ 5.000" in " ".join(out.split())
    assert "> NEW" in out
    # The excluded run's note must not appear as a historical row.
    assert "new" not in out.replace("> NEW", "")


@pytest.mark.unit
def test_history_comparison_no_exclude_path_includes_all_files(tmp_path, capsys):
    """With ``exclude_path=None`` (the default), every top-level file shows
    up as a historical row — no filename-based skipping."""
    history_dir = tmp_path / "history"
    history_dir.mkdir()
    for ts, h, note in [
        ("2026-03-01T12-00-00_a.json", "aaa1111", "first"),
        ("2026-04-01T12-00-00_b.json", "bbb2222", "second"),
    ]:
        # File names use ``-`` as the time separator (filesystem-safe), but the
        # JSON ``timestamp`` field stores standard ISO with ``:`` separators
        # (matches what utc_now_iso() writes). Convert the time portion only.
        iso_ts = f"{ts[:10]}T{ts[11:19].replace('-', ':')}"
        (history_dir / ts).write_text(
            json.dumps(
                {
                    "timestamp": iso_ts,
                    "git_hash": h,
                    "note": note,
                    "results": [{"position": "QB", "ridge_mae": 5.0, "nn_mae": 4.5}],
                }
            )
        )

    print_history_comparison(str(history_dir), [_canned_summary("QB")], last_n=5)
    out = capsys.readouterr().out
    # Both files appear in the historical rows since nothing is excluded.
    assert "first" in out
    assert "second" in out


@pytest.mark.unit
def test_history_comparison_exclude_path_basename_only(tmp_path, capsys):
    """``exclude_path`` is matched by basename, so callers can pass either a
    full path or just the filename and the right run is dropped."""
    history_dir = tmp_path / "history"
    history_dir.mkdir()
    (history_dir / "keep.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-03-01T12:00:00",
                "git_hash": "keep",
                "note": "keep-me",
                "results": [{"position": "QB", "ridge_mae": 6.0, "nn_mae": 5.5}],
            }
        )
    )
    drop_path = history_dir / "drop.json"
    drop_path.write_text(
        json.dumps(
            {
                "timestamp": "2026-04-01T12:00:00",
                "git_hash": "drop",
                "note": "drop-me",
                "results": [{"position": "QB", "ridge_mae": 5.0}],
            }
        )
    )

    print_history_comparison(str(history_dir), [_canned_summary("QB")], exclude_path=str(drop_path))
    out = capsys.readouterr().out
    assert "keep-me" in out
    assert "drop-me" not in out


@pytest.mark.unit
def test_history_comparison_ignores_ablations_subdir(tmp_path, capsys):
    """Files under ``benchmark_history/ablations/`` must not appear in the
    main per-position comparison."""
    history_dir = tmp_path / "history"
    ablations = history_dir / "ablations"
    ablations.mkdir(parents=True)
    # Top-level: one historical run + one new run.
    (history_dir / "2026-03-01T12-00-00_abc.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-03-01T12:00:00",
                "git_hash": "abc1234",
                "note": "prior",
                "results": [{"position": "QB", "ridge_mae": 6.0, "nn_mae": 5.5}],
            }
        )
    )
    (history_dir / "2026-04-01T12-00-00_def.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-04-01T12:00:00",
                "git_hash": "def5678",
                "note": "new",
                "results": [{"position": "QB", "ridge_mae": 5.0}],
            }
        )
    )
    # An ablation file that should be ignored — has a position in `variants`,
    # but no `results` key, and lives in a subdir the listdir won't recurse into.
    (ablations / "2026-03-15T12-00-00_xyz_rb_td_gate.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-03-15T12:00:00",
                "kind": "ablation",
                "name": "rb_td_gate",
                "variants": [{"variant": "A"}],
            }
        )
    )

    print_history_comparison(str(history_dir), [_canned_summary("QB")])
    out = capsys.readouterr().out
    assert "prior" in out  # historical run rendered
    assert "rb_td_gate" not in out  # ablation kept out of the comparison
