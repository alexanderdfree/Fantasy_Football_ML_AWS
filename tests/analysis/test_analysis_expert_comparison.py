"""Unit + smoke tests for src/analysis/analysis_expert_comparison.py.

The default loaders train the pipeline / hit the network — out of scope for unit
tests. These inject stub model + ESPN + Sleeper loaders so the per-expert join,
same-sample intersection, significance wiring, position skips, and nested JSON
output are all exercised on synthetic frames. Also an import smoke so a signature
break fails the unit shard rather than only at PR-review time.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.analysis import analysis_expert_comparison as mod
from src.shared.aggregate_targets import DST_TARGETS

pytestmark = pytest.mark.unit


def _qb_stats(i: int, wk: int) -> dict:
    """Varied raw QB stats so aggregated totals differ row-to-row (keeps DM /
    Wilcoxon non-degenerate)."""
    return {
        "passing_yards": 220.0 + 5 * i + wk,
        "rushing_yards": 10.0 + i,
        "passing_tds": 1.0 + (i % 3),
        "rushing_tds": float(i % 2),
        "interceptions": float((i + wk) % 2),
        "fumbles_lost": 0.0,
    }


def _model_df_qb() -> pd.DataFrame:
    """Model held-out test_df: players P1..P6 over weeks 1-2, season 2025."""
    rows = []
    for wk in (1, 2):
        for i in range(1, 7):
            actual = 10.0 + i + wk
            rows.append(
                {
                    "player_id": f"P{i}",
                    "season": 2025,
                    "week": wk,
                    "fantasy_points": actual,
                    "passing_yards": actual * 25,
                    "passing_tds": 0.0,
                    "rushing_yards": 0.0,
                    "rushing_tds": 0.0,
                    "interceptions": 0.0,
                    "fumbles_lost": 0.0,
                    "pred_attn_nn_total": actual + (0.5 if i % 2 else -0.7),
                }
            )
    return pd.DataFrame(rows)


def _sleeper_qb() -> pd.DataFrame:
    """Gsis-joined Sleeper frame for players P3..P8 over weeks 1-2 (overlap w/ model
    = P3,P4,P5,P6). Shape mirrors ``load_sleeper_with_gsis_id`` output: player_id is
    the gsis-bridged id, plus position + target columns."""
    rows = []
    for wk in (1, 2):
        for i in range(3, 9):
            row = {"position": "QB", "player_id": f"P{i}", "season": 2025, "week": wk}
            row.update(_qb_stats(i + 1, wk))
            rows.append(row)
    return pd.DataFrame(rows)


def _model_df_dst() -> pd.DataFrame:
    """Model DST test_df: teams T1..T6 over weeks 1-2 (player_id = team abbrev)."""
    rows = []
    for wk in (1, 2):
        for i in range(1, 7):
            actual = 6.0 + i + wk
            rows.append(
                {
                    "player_id": f"T{i}",
                    "season": 2025,
                    "week": wk,
                    "fantasy_points": actual,
                    **dict.fromkeys(DST_TARGETS, 0.0),
                    "def_sacks": actual,
                    "points_allowed": 21.0,
                    "yards_allowed": 350.0,
                    "pred_attn_nn_total": actual + (0.5 if i % 2 else -0.7),
                    **dict.fromkeys((f"pred_attn_nn_{t}" for t in DST_TARGETS), 0.0),
                    "pred_attn_nn_def_sacks": actual + (0.5 if i % 2 else -0.7) + 1.0,
                    "pred_attn_nn_yards_allowed": 350.0,
                    "pred_attn_nn_points_allowed": 21.0,
                }
            )
    return pd.DataFrame(rows)


def _sleeper_dst() -> pd.DataFrame:
    """Sleeper DST frame: teams T3..T8 (overlap w/ model = T3,T4,T5,T6). Team-keyed
    player_id + the 10 DST target columns (varied so totals differ row-to-row)."""
    rows = []
    for wk in (1, 2):
        for i in range(3, 9):
            row = {"position": "DST", "player_id": f"T{i}", "season": 2025, "week": wk}
            for j, t in enumerate(DST_TARGETS):
                row[t] = float((i + j + wk) % 3)
            row["points_allowed"] = 14.0 + i
            row["yards_allowed"] = 300.0 + 10.0 * i
            rows.append(row)
    return pd.DataFrame(rows)


def _stub_model_loader(pos, eval_seasons, scoring_format):
    return _model_df_dst() if pos == "DST" else _model_df_qb()


def _stub_sleeper_loader(seasons):
    # Both offense (QB) and DST rows, mirroring the real loader's combined frame.
    return pd.concat([_sleeper_qb(), _sleeper_dst()], ignore_index=True)


def _stub_fftoday_loader(seasons):
    # FFToday is offense-only (no K/DST); reuse the offense QB frame.
    return _sleeper_qb()


def _stub_espn_loader(seasons):
    return _stub_sleeper_loader(seasons).iloc[1:].copy()


def _run(tmp_path, **kw):
    """main() with all loaders stubbed (no network/training)."""
    defaults = dict(
        eval_seasons=(2025,),
        output_dir=str(tmp_path),
        n_boot=50,
        seed=0,
        model_preds_loader=_stub_model_loader,
        sleeper_loader=_stub_sleeper_loader,
        fftoday_loader=_stub_fftoday_loader,
        espn_loader=_stub_espn_loader,
    )
    defaults.update(kw)
    return mod.main(**defaults)


def test_experts_each_same_sample_and_significance(tmp_path, capsys) -> None:
    result = _run(tmp_path, positions=("QB", "DST"))
    qb_rows = [
        line.split() for line in capsys.readouterr().out.splitlines() if line.startswith("QB ")
    ]
    assert [row[2] for row in qb_rows[:2]] == ["RMSE", "MAE"]

    assert set(result["experts"]) == {"sleeper", "fftoday", "espn"}
    assert result["experts"]["espn"]["positions"]["DST"]["n_matched"] == 8
    espn_qb = result["experts"]["espn"]["positions"]["QB"]
    sleeper_qb = result["experts"]["sleeper"]["positions"]["QB"]
    # FFToday is offense-only: QB scored (same offense frame as Sleeper), DST skipped.
    assert result["experts"]["fftoday"]["positions"]["QB"]["n_matched"] == 8
    assert result["experts"]["fftoday"]["positions"]["DST"]["skipped"] is True

    # Per-expert same-sample intersection differs by source coverage:
    #   Sleeper P3..P8 ∩ model P1..P6 = {P3,P4,P5,P6} × 2 weeks = 8
    assert espn_qb["n_matched"] == 7
    assert sleeper_qb["n_matched"] == 8

    for block in (espn_qb, sleeper_qb):
        assert block["model_col"] == "pred_attn_nn_total"
        for side in ("model", "expert"):
            assert set(block[side]) >= {"mae", "rmse", "r2", "top_k_hit_rate", "spearman"}
        assert "wilcoxon_abs_error" in block
        for metric in ("rmse", "mae"):
            assert set(block[f"delta_{metric}"]) == {"value", "ci_lo", "ci_hi"}
            assert set(block[f"dm_{metric}"]) >= {"dm_stat", "p_value", "favored"}
            assert block[f"bootstrap_{metric}"]["metric"] == metric
            assert block[f"delta_{metric}"]["value"] == pytest.approx(
                block["model"][metric] - block["expert"][metric]
            )


def test_sleeper_skips_kicker(tmp_path) -> None:
    result = _run(tmp_path, positions=("K",), n_boot=10)
    assert result["experts"]["sleeper"]["positions"]["K"]["skipped"] is True


def test_writes_parseable_nested_json(tmp_path) -> None:
    _run(tmp_path, positions=("QB",), n_boot=20)
    out = tmp_path / "expert_comparison.json"
    assert out.exists()
    payload = json.loads(out.read_text())
    assert set(payload["experts"]) == {"sleeper", "fftoday", "espn"}
    assert payload["experts"]["espn"]["positions"]["QB"]["n_matched"] == 7
    assert payload["experts"]["sleeper"]["positions"]["QB"]["n_matched"] == 8
    # The Sleeper provenance caveat rides along in the output.
    assert "provenance" in payload["experts"]["sleeper"]["note"].lower()


def test_missing_model_column_is_skipped(tmp_path) -> None:
    def bad_loader(pos, eval_seasons, scoring_format):
        return pd.DataFrame(
            {"player_id": ["P4"], "season": [2025], "week": [1], "fantasy_points": [10.0]}
        )

    # No pred_* column ⇒ each expert's QB block short-circuits to a skip.
    result = _run(tmp_path, positions=("QB",), n_boot=10, model_preds_loader=bad_loader)
    assert result["experts"]["espn"]["positions"]["QB"]["skipped"] is True
    assert result["experts"]["sleeper"]["positions"]["QB"]["skipped"] is True


def test_failed_expert_load_is_skipped_not_fatal(tmp_path) -> None:
    """A loader that raises (e.g. Sleeper network/RuntimeError) skips that expert
    but the other expert still produces a comparison."""

    def boom(seasons):
        raise RuntimeError("sleeper unavailable")

    result = _run(tmp_path, positions=("QB",), n_boot=10, sleeper_loader=boom)
    assert result["experts"]["espn"]["positions"]["QB"]["n_matched"] == 7
    assert result["experts"]["sleeper"]["positions"]["QB"]["skipped"] is True


def test_partial_backfill_with_high_variance_and_degenerate_seasons():
    # 40% copied is flagged despite the high residual variance, 30% is allowed.
    # Errors of exactly 0.5 fall outside the near-exact matches.
    errors = pd.Series(
        [0.0] * 4 + [6.0, -6.0] * 3 + [0.0] * 3 + [0.5] + [6.0, -6.0] * 3 + [2.0, 2.0] + [3.0]
    )
    seasons = pd.Series([2022] * 10 + [2023] * 10 + [2024, 2024, 2025])
    actual = pd.Series(10.0, index=errors.index)
    assert mod.lookahead_seasons(actual, actual + errors, seasons) == {2022, 2024, 2025}
