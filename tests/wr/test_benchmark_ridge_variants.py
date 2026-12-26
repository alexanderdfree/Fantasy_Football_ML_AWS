"""Check the WR development screen without fitting any models."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

# --------------------------------------------------------------------------
# _condition_number — tiny unit test
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_condition_number_nonzero_on_full_rank():
    """On a full-rank matrix condition number is finite and >= 1."""
    from src.wr.benchmark_ridge_variants import _condition_number

    X = np.random.default_rng(0).normal(size=(30, 4))
    cond = _condition_number(X)
    assert np.isfinite(cond)
    assert cond >= 1.0


@pytest.mark.unit
def test_condition_number_infinite_on_rank_deficient():
    """A column duplicated → smallest singular value ≈ 0 → cond = inf."""
    from src.wr.benchmark_ridge_variants import _condition_number

    base = np.random.default_rng(0).normal(size=(30, 3))
    X = np.hstack([base, base[:, :1]])  # column 3 == column 0
    cond = _condition_number(X)
    assert np.isinf(cond) or cond > 1e10


# --------------------------------------------------------------------------
# _run_variant — check feature projection and PPR aggregation with a fake model
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_run_variant_builds_metrics_dict(monkeypatch):
    import src.wr.benchmark_ridge_variants as bench

    TARGETS = bench.TARGETS
    frame = pd.DataFrame({"season": [2020, 2021], "f1": [2, 3], "dropped": [4, 5]})
    truth = {target: np.zeros(2) for target in TARGETS}
    truth["receiving_yards"] = np.array([10.0, 20.0])
    truth["receptions"] = np.array([2.0, 1.0])
    prepared = SimpleNamespace(train=frame, test=frame, y_train=truth, y_test=truth)
    cfg = dict(bench.get_config("WR"), get_feature_columns_fn=lambda: ["f1"])
    source = bench.LinearFoldSource("WR", cfg, frame, bench._prepare_position_data)

    def tune(X, y, seasons, **kwargs):
        assert kwargs["fold_source"] is source
        assert kwargs["cfg"] is cfg
        assert kwargs["pca_n_components"] == 1
        assert X.shape == (2, 1)
        return dict.fromkeys(TARGETS, 1.0)

    class FakeRidge:
        def __init__(self, **kwargs):
            assert kwargs["pca_n_components"] == 1

        def fit(self, X, y):
            assert set(y) == set(TARGETS)
            np.testing.assert_array_equal(X[:, 0], frame.f1)

        def predict(self, X):
            return {target: np.zeros(len(X)) for target in TARGETS}

    monkeypatch.setattr(bench, "_tune_ridge_alphas_cv", tune)
    monkeypatch.setattr(bench, "_condition_number", lambda _: 1)
    monkeypatch.setattr(bench, "RidgeMultiTarget", FakeRidge)
    result = bench._run_variant("test-variant", prepared, source, pca_n=1)
    assert result["name"] == "test-variant"
    assert result["n_features"] == 1
    assert result["pca_n"] == 1
    assert result["metrics"]["total"]["rmse"] == pytest.approx(3.0)
    assert "metrics" in result
    assert "total" in result["metrics"]
    assert set(result["metrics"].keys()) == set(TARGETS) | {"total"}


# --------------------------------------------------------------------------
# main — stub parquet reads, feature builders, _run_variant to canned output
# --------------------------------------------------------------------------


@pytest.fixture()
def _stub_main(monkeypatch, tmp_path):
    """Stub every heavy call in ``main()`` so it runs in-process in < 1s."""
    import src.tuning.development as development
    import src.wr.benchmark_ridge_variants as bench

    # Only the training file exists. Deliberate later rows exercise the cutoff.
    monkeypatch.setenv(development.SEASON_ENV, "2023")
    monkeypatch.setattr(development, "SPLITS_DIR", tmp_path)
    pd.DataFrame(
        {
            "season": [2020, 2021, 2022, 2023, 2024, 2025],
            "week": 1,
            "season_type": "REG",
            "player_id": "a",
        }
    ).to_parquet(tmp_path / "train.parquet")
    feature_cols = ["rolling_mean_snap_pct_L5", "week"]

    def prepare(pos, cfg, train, val, score):
        assert pos == "WR"
        assert train.season.tolist() == [2020, 2021]
        assert val.season.tolist() == [2022]
        assert score.season.tolist() == [2023]
        return SimpleNamespace(train=train, test=score, feature_columns=feature_cols)

    monkeypatch.setattr(bench, "_prepare_position_data", prepare)
    seen = {}

    def _canned(name, prepared, source, pca_n=None):
        assert source.frame is prepared.train
        assert source.prepare is bench._prepare_position_data
        cols = source.cfg["get_feature_columns_fn"]()
        aggressive = "aggressive" in name
        assert cols == (["week"] if aggressive else feature_cols)
        assert seen.setdefault(aggressive, source) is source
        # 30 has the lowest MAE but 50 wins by PPR RMSE.
        mae = {None: 3.0, 30: 2.7, 50: 2.8, 80: 2.85}[pca_n]
        rmse = {None: 4.0, 30: 3.7, 50: 3.3, 80: 3.8}[pca_n]
        metrics = {t: {"mae": 1.0, "r2": 0.05, "rmse": 2.0} for t in bench.TARGETS}
        metrics["total"] = {"mae": mae, "r2": 0.2, "rmse": rmse}
        return {
            "name": name,
            "n_features": len(cols),
            "pca_n": pca_n,
            "cond_number": 1e5,
            "best_alphas": {t: 1.0 for t in bench.TARGETS},
            "metrics": metrics,
            "elapsed": 0.01,
        }

    monkeypatch.setattr(bench, "_run_variant", _canned)
    return bench


@pytest.mark.unit
def test_main_runs_and_prints_best_variant(_stub_main, capsys):
    """``main()`` must execute all six variants + emit the comparison tables."""
    _stub_main.main()
    out = capsys.readouterr().out
    assert "WR RIDGE VARIANT COMPARISON" in out
    assert "PER-TARGET R" in out  # Unicode squared may render differently
    assert "Best variant: 3. pcr_50 " in out
    # PCA autoselect branch must fire when variant 6 ("aggressive_drops+pcr")
    # picks the best PCA from variants 2-4.
    assert "[auto] Using PCA(50)" in out
