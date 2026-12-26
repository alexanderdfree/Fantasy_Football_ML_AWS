"""Tests for src.shared.feature_build — FEATURE_CLIP, scale_and_clip,
and build_position_features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.shared.feature_build import (
    BOUNDED_FLAG_DOMAINS,
    FEATURE_CLIP,
    apply_bounded_flag_scaling,
    build_position_features,
    compute_receiver_features,
    fill_nans_with_train_means,
    rolling_agg,
    scale_and_clip,
    team_game_hhi,
)


@pytest.mark.unit
@pytest.mark.parametrize(("agg", "minimum"), [("sum", 1), ("mean", 1), ("count", 1), ("std", 2)])
@pytest.mark.parametrize("keys", ["player_id", ["player_id", "season", "stint_id"]])
@pytest.mark.parametrize(("shift", "fill"), [(1, None), (2, 0), (0, None)])
def test_grouped_windows_exact_even_with_interleaved_keys_and_duplicate_index(
    agg, minimum, keys, shift, fill
):
    rng = np.random.default_rng(12)
    df = pd.DataFrame(
        {
            "player_id": pd.Categorical(
                (["B", "A", "C", "A"] * 10) + [None], categories=list("ABCD")
            ),
            "season": np.repeat([2024, 2025], [32, 9]),
            "stint_id": np.repeat([1, 2, 1], [20, 12, 9]),
            "signal": rng.normal(size=41),
        },
        index=pd.Index(rng.permutation(41) % 17, name="game"),
    )
    df.iloc[[2, 9], -1] = np.nan
    expected = df.groupby(keys, observed=True)["signal"].transform(
        lambda x: getattr(x.shift(shift).rolling(3, min_periods=minimum), agg)()
    )
    if fill is not None:
        expected = expected.fillna(fill)
    actual = rolling_agg(
        df, "signal", keys, 3, agg=agg, shift=shift, min_periods=minimum, fill=fill
    )
    pd.testing.assert_series_equal(actual, expected, check_exact=True)


@pytest.mark.unit
@pytest.mark.parametrize("keys", [[], [None, None]])
@pytest.mark.parametrize("fill", [None, 0])
def test_grouped_windows_preserve_rows_when_every_key_is_missing(keys, fill):
    df = pd.DataFrame(
        {"team": keys, "stat": np.ones(len(keys))}, index=pd.Index([7] * len(keys), name="game")
    )
    expected = pd.Series(np.nan if fill is None else float(fill), index=df.index, name="stat")
    pd.testing.assert_series_equal(rolling_agg(df, "stat", "team", 3, fill=fill), expected)


@pytest.mark.unit
def test_team_game_hhi_preserves_per_roster_float_summation_and_missing_keys():
    rng = np.random.default_rng(125)
    df = pd.DataFrame(
        {
            "recent_team": np.repeat(["A", "B", "C", "D", "E", None], [4, 11, 10, 3, 1, 1]),
            "season": 2025,
            "week": 2,
            "share": rng.random(30),
        }
    )
    df.loc[[0, 28], "share"] = np.nan
    df = df.sample(frac=1, random_state=42)
    df.index = df.index % 8
    keys = ["recent_team", "season", "week"]
    expected = df.groupby(keys)["share"].transform(lambda x: (x**2).sum())
    pd.testing.assert_series_equal(team_game_hhi(df, "share"), expected, check_exact=True)


@pytest.mark.unit
@pytest.mark.parametrize("position", ["WR", "TE"])
def test_receiver_hhi_tracks_current_game_but_rolling_share_uses_prior_targets(position):
    frame = pd.DataFrame(
        {
            "player_id": ["A", "B", "B", "A"],
            "recent_team": "NYJ",
            "season": 2025,
            "week": [2, 1, 2, 1],
            "targets": [0, 1, 0, 3],
        }
    )
    for column in (
        "receptions",
        "receiving_yards",
        "receiving_air_yards",
        "receiving_yards_after_catch",
        "receiving_epa",
        "receiving_first_downs",
        "receiving_tds",
        "carries",
        "redzone_targets",
        "redzone_target_share",
    ):
        frame[column] = 0.0

    # The game-history boundary rejects unknown players before rolling.
    # The lower-level aggregation helper still preserves all input rows.
    with pytest.raises(ValueError, match="Invalid player_id in game history"):
        compute_receiver_features(frame.assign(player_id=None), position)

    compute_receiver_features(frame, position)

    # Week 1 concentration is (3/4)^2 + (1/4)^2 for both players. Week 2
    # has no targets, but its forecast inputs retain the earlier shares.
    assert frame["game_target_hhi"].to_dict() == {0: 0, 1: 0.625, 2: 0, 3: 0.625}
    share = f"team_{position.lower()}_target_share_L3"
    assert frame.loc[[0, 2], share].tolist() == [0.75, 0.25]


# ---------------------------------------------------------------------------
# scale_and_clip
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestScaleAndClip:
    def test_clips_to_feature_clip_bounds(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((200, 5)) * 10  # force extremes well past +/-4
        scaler = StandardScaler()
        out = scale_and_clip(scaler, X, fit=True)
        lo, hi = FEATURE_CLIP
        assert out.min() >= lo
        assert out.max() <= hi

    def test_fit_vs_transform(self):
        rng = np.random.default_rng(0)
        X_train = rng.standard_normal((100, 3))
        X_test = rng.standard_normal((50, 3))
        fit_scaler = StandardScaler()
        scale_and_clip(fit_scaler, X_train, fit=True)
        # After fit, the scaler's mean_ should be the train mean.
        np.testing.assert_allclose(fit_scaler.mean_, X_train.mean(axis=0), atol=1e-6)
        # A transform-only call uses the fitted stats without refitting.
        pre_mean = fit_scaler.mean_.copy()
        scale_and_clip(fit_scaler, X_test)
        np.testing.assert_array_equal(fit_scaler.mean_, pre_mean)

    def test_matches_manual_pipeline(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((50, 4))
        scaler = StandardScaler()
        lo, hi = FEATURE_CLIP
        expected = np.clip(scaler.fit_transform(X), lo, hi)
        got = scale_and_clip(StandardScaler(), X, fit=True)
        np.testing.assert_allclose(got, expected)


# ---------------------------------------------------------------------------
# apply_bounded_flag_scaling
# ---------------------------------------------------------------------------


def _flag_matrix(n: int = 2000, seed: int = 0):
    """(X, cols) with a realistic ~4%-prevalence game_status / practice_status."""
    rng = np.random.default_rng(seed)
    gs = np.where(rng.random(n) < 0.04, 0.5, 1.0)
    ps = np.where(rng.random(n) < 0.05, 1.0, 2.0)
    X = np.column_stack([rng.standard_normal(n), gs, ps, rng.standard_normal(n)])
    return X, ["other_a", "game_status", "practice_status", "other_b"]


@pytest.mark.unit
class TestApplyBoundedFlagScaling:
    def test_reports_the_columns_it_overrode(self):
        X, cols = _flag_matrix()
        scaler = StandardScaler().fit(X)
        assert apply_bounded_flag_scaling(scaler, cols) == ["game_status", "practice_status"]

    def test_no_flag_columns_is_a_reported_noop(self):
        """A whitelist without either flag must report an empty list, not fail.

        The return value is what an A/B arm asserts on — a silent no-op arm
        would otherwise read as a genuine "no effect" result.
        """
        rng = np.random.default_rng(0)
        X = rng.standard_normal((100, 3))
        scaler = StandardScaler().fit(X)
        before = scaler.scale_.copy()
        assert apply_bounded_flag_scaling(scaler, ["a", "b", "c"]) == []
        np.testing.assert_array_equal(scaler.scale_, before)

    def test_maps_semantic_domain_onto_unit_range(self):
        X, cols = _flag_matrix()
        scaler = StandardScaler().fit(X)
        apply_bounded_flag_scaling(scaler, cols)
        # healthy / Questionable / Doubtful / Out and full / limited / DNP.
        probe = np.array(
            [
                [0.0, 1.0, 2.0, 0.0],
                [0.0, 0.5, 1.0, 0.0],
                [0.0, 0.1, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        out = scaler.transform(probe)
        np.testing.assert_allclose(out[:, 1], [1.0, 0.0, -0.8, -1.0], atol=1e-12)
        np.testing.assert_allclose(out[:, 2], [1.0, 0.0, -1.0, -1.0], atol=1e-12)

    def test_never_clips_and_keeps_the_tiers_distinct(self):
        """The bug this fixes: z-scoring collapses Q/Doubtful/Out onto the clip."""
        X, cols = _flag_matrix()
        probe = np.array([[0.0, 1.0, 2.0, 0.0], [0.0, 0.5, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])

        plain = StandardScaler().fit(X)
        baseline = scale_and_clip(plain, probe)
        # Baseline: Questionable and Out are both pinned to the clip floor.
        assert baseline[1, 1] == FEATURE_CLIP[0]
        assert baseline[2, 1] == FEATURE_CLIP[0]

        fixed = StandardScaler().fit(X)
        apply_bounded_flag_scaling(fixed, cols)
        out = scale_and_clip(fixed, probe)
        assert out[1, 1] > out[2, 1]  # Questionable is distinguishable from Out
        assert np.all(np.abs(out[:, 1]) < abs(FEATURE_CLIP[0]))

    def test_leaves_other_columns_bit_identical(self):
        X, cols = _flag_matrix()
        plain = StandardScaler().fit(X)
        fixed = StandardScaler().fit(X)
        apply_bounded_flag_scaling(fixed, cols)
        np.testing.assert_array_equal(plain.transform(X)[:, [0, 3]], fixed.transform(X)[:, [0, 3]])

    def test_var_stays_consistent_with_scale(self):
        X, cols = _flag_matrix()
        scaler = StandardScaler().fit(X)
        apply_bounded_flag_scaling(scaler, cols)
        np.testing.assert_allclose(scaler.var_, scaler.scale_**2)

    def test_rejects_an_unfitted_scaler(self):
        with pytest.raises(ValueError, match="fitted StandardScaler"):
            apply_bounded_flag_scaling(StandardScaler(), ["game_status"])

    def test_rejects_a_misaligned_column_list(self):
        """Wrong-length columns would silently rescale the wrong coordinate."""
        X, cols = _flag_matrix()
        scaler = StandardScaler().fit(X)
        with pytest.raises(ValueError, match="column order would be misaligned"):
            apply_bounded_flag_scaling(scaler, cols[:-1])

    def test_domains_are_the_documented_constants(self):
        assert BOUNDED_FLAG_DOMAINS == {"game_status": (0.5, 0.5), "practice_status": (1.0, 1.0)}

    def test_target_range_scales_the_mapped_domain(self):
        """range=4.0 maps the domain onto exactly +/-FEATURE_CLIP — the largest
        provably clip-free magnitude, and the arm that isolates the clip fix
        from the ~5x magnitude reduction range=1.0 also applies."""
        X, cols = _flag_matrix()
        probe = np.array([[0.0, 1.0, 2.0, 0.0], [0.0, 0.5, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])

        scaler = StandardScaler().fit(X)
        apply_bounded_flag_scaling(scaler, cols, target_range=4.0)
        out = scaler.transform(probe)
        np.testing.assert_allclose(out[:, 1], [4.0, 0.0, -4.0], atol=1e-12)
        np.testing.assert_allclose(out[:, 2], [4.0, 0.0, -4.0], atol=1e-12)
        # Exactly at the bound, so the clip is still a no-op.
        np.testing.assert_array_equal(scale_and_clip(scaler, probe), out)

    def test_wider_range_restores_near_unit_variance(self):
        """The point of the range axis: range=1.0 leaves the column ~5x quieter
        than a standardized feature, range=4.0 nearly restores unit variance."""
        X, cols = _flag_matrix()
        stds = {}
        for rng_val in (1.0, 4.0):
            scaler = StandardScaler().fit(X)
            apply_bounded_flag_scaling(scaler, cols, target_range=rng_val)
            stds[rng_val] = scaler.transform(X)[:, 1].std()
        assert stds[1.0] < 0.35
        assert 0.7 < stds[4.0] < 1.3
        np.testing.assert_allclose(stds[4.0] / stds[1.0], 4.0, rtol=1e-9)

    def test_rejects_a_range_that_would_reintroduce_clipping(self):
        X, cols = _flag_matrix()
        scaler = StandardScaler().fit(X)
        with pytest.raises(ValueError, match="exceeds FEATURE_CLIP"):
            apply_bounded_flag_scaling(scaler, cols, target_range=FEATURE_CLIP[1] + 0.5)

    def test_rejects_a_non_positive_range(self):
        X, cols = _flag_matrix()
        scaler = StandardScaler().fit(X)
        with pytest.raises(ValueError, match="must be positive"):
            apply_bounded_flag_scaling(scaler, cols, target_range=0.0)


# ---------------------------------------------------------------------------
# build_position_features
# ---------------------------------------------------------------------------


def _make_cfg(features: list[str]):
    """Minimal config stubbing add_features_fn / fill_nans_fn."""

    def _add(train, val, test, full_train=None):
        for df in (train, val, test):
            for f in features:
                if f not in df.columns:
                    df[f] = 1.0
        return train, val, test

    def _fill(train, val, test, _feats):
        for df in (train, val, test):
            for f in features:
                if f in df.columns:
                    df[f] = df[f].fillna(0)
        return train, val, test

    return {"add_features_fn": _add, "fill_nans_fn": _fill, "specific_features": features}


def _minimal_df(n: int = 3) -> pd.DataFrame:
    # Schedule merge expects season/week/recent_team; merge_schedule_features
    # short-circuits if _schedule_merged is already present, so set that flag
    # to isolate these tests from the real lookup.
    #
    # Same sentinel pattern for merge_team_box_score_features — it loads
    # data/raw/team_stats_2012_2025.parquet via load_team_week_stats, and
    # under pytest-xdist the concurrent reads occasionally surface as
    # ``pyarrow.lib.ArrowInvalid: Could not open Parquet input source
    # '<Buffer>'`` (CI shared shard failures on PR #337 and PR #349).
    # ``_team_box_score_merged: True`` short-circuits at
    # src/shared/team_box_score.py:186-187 so these unit tests never
    # touch the parquet.
    return pd.DataFrame(
        {
            "season": np.full(n, 2024),
            "week": np.arange(1, n + 1),
            "recent_team": ["KC"] * n,
            "_schedule_merged": True,
            "_team_box_score_merged": True,
        }
    )


@pytest.mark.unit
class TestBuildPositionFeatures:
    def test_starter_selection_uses_raw_depth_even_when_training_mean_is_one(self):
        from src.shared.evaluation_cohorts import depth_chart_starters

        cfg = _make_cfg(["feat_a"])
        _, val, test = build_position_features(
            _minimal_df().assign(depth_chart_rank=1.0),
            _minimal_df().assign(depth_chart_rank=[-1.0, 1.0, np.nan]),
            _minimal_df().assign(depth_chart_rank=[1.0, -1.0, 2.0]),
            cfg,
            ["feat_a", "depth_chart_rank"],
        )
        assert test["depth_chart_rank"].tolist() == [1.0, 1.0, 2.0]
        test_mask, test_meta = depth_chart_starters(test, "WR")
        val_mask, val_meta = depth_chart_starters(val, "WR")
        assert test_mask.fillna(False).tolist() == [True, False, False]
        assert val_mask.fillna(False).tolist() == [False, True, False]
        assert test_meta["unknown_membership"] == 1
        assert val_meta["unknown_membership"] == 2

    def test_three_splits_populated(self):
        cfg = _make_cfg(["feat_a"])
        pos_train, pos_val, pos_test = build_position_features(
            _minimal_df(3), _minimal_df(2), _minimal_df(2), cfg, ["feat_a"]
        )
        assert "feat_a" in pos_train.columns
        assert "feat_a" in pos_val.columns
        assert "feat_a" in pos_test.columns

    def test_test_split_none_returns_none(self):
        cfg = _make_cfg(["feat_a"])
        pos_train, pos_val, pos_test = build_position_features(
            _minimal_df(3), _minimal_df(2), None, cfg, ["feat_a"]
        )
        assert pos_test is None
        assert "feat_a" in pos_train.columns

    def test_missing_columns_raise_keyerror(self):
        # Pre-fix behaviour was to silently backfill missing whitelist cols
        # with 0.0 — that masked the 8c46b59 regression (refresh-splits.yml
        # not calling build_features() shipped a parquet missing 150 cols,
        # and every Batch job's training silently zero-filled them with only
        # a buried print warning). build_position_features now raises
        # KeyError so a missing-col regression fails loudly at training
        # time instead.
        cfg = _make_cfg(["feat_a"])
        with pytest.raises(KeyError, match="whitelisted feature columns are missing"):
            build_position_features(
                _minimal_df(3), _minimal_df(2), _minimal_df(2), cfg, ["feat_a", "feat_missing"]
            )

    def test_inf_and_nan_replaced_with_zero_in_feature_cols(self):
        def _add(train, val, test, full_train=None):
            train = train.copy()
            train["feat_a"] = [1.0, np.inf, -np.inf]
            val = val.copy()
            val["feat_a"] = [np.nan, 2.0]
            test = test.copy()
            test["feat_a"] = [3.0, 4.0]
            return train, val, test

        def _fill(train, val, test, _feats):
            return train, val, test

        cfg = {"add_features_fn": _add, "fill_nans_fn": _fill, "specific_features": ["feat_a"]}
        pos_train, pos_val, pos_test = build_position_features(
            _minimal_df(3), _minimal_df(2), _minimal_df(2), cfg, ["feat_a"]
        )
        # inf -> nan -> 0
        assert list(pos_train["feat_a"]) == [1.0, 0.0, 0.0]
        # nan -> 0
        assert list(pos_val["feat_a"]) == [0.0, 2.0]
        # unchanged
        assert list(pos_test["feat_a"]) == [3.0, 4.0]


# ---------------------------------------------------------------------------
# fill_nans_with_train_means
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFillNansWithTrainMeans:
    def test_fills_nans_with_train_mean_only(self):
        # Train mean for feat_a = (1+3)/2 = 2.0; val/test NaNs must take the
        # train mean, not their own.
        train = pd.DataFrame({"feat_a": [1.0, 3.0]})
        val = pd.DataFrame({"feat_a": [np.nan, 100.0]})
        test = pd.DataFrame({"feat_a": [np.nan]})
        out_t, out_v, out_te = fill_nans_with_train_means(train, val, test, ["feat_a"])
        assert list(out_t["feat_a"]) == [1.0, 3.0]
        assert out_v["feat_a"].iloc[0] == 2.0
        assert out_v["feat_a"].iloc[1] == 100.0
        assert out_te["feat_a"].iloc[0] == 2.0

    def test_inf_replaced_then_filled(self):
        train = pd.DataFrame({"feat_a": [1.0, 3.0]})
        val = pd.DataFrame({"feat_a": [np.inf, -np.inf]})
        test = pd.DataFrame({"feat_a": [np.nan]})
        _, out_v, _ = fill_nans_with_train_means(train, val, test, ["feat_a"])
        # +/-inf replaced with NaN, then filled with train mean = 2.0.
        assert list(out_v["feat_a"]) == [2.0, 2.0]

    def test_all_nan_train_column_zeros_with_warning(self, capsys):
        # Bug #5 from the plan: a column entirely NaN in train would leave
        # train_mean = NaN, so fillna(NaN) was a no-op and the silent zero-
        # feature only got caught by build_position_features's catch-all.
        train = pd.DataFrame({"feat_a": [np.nan, np.nan], "feat_b": [1.0, 2.0]})
        val = pd.DataFrame({"feat_a": [np.nan, 5.0], "feat_b": [np.nan, 4.0]})
        test = pd.DataFrame({"feat_a": [np.nan], "feat_b": [np.nan]})
        out_t, out_v, out_te = fill_nans_with_train_means(train, val, test, ["feat_a", "feat_b"])
        # All-NaN train column → filled with 0 (not left as NaN).
        assert out_t["feat_a"].isna().sum() == 0
        assert (out_t["feat_a"] == 0.0).all()
        assert out_v["feat_a"].iloc[0] == 0.0
        # The non-zero val cell isn't clobbered.
        assert out_v["feat_a"].iloc[1] == 5.0
        assert out_te["feat_a"].iloc[0] == 0.0
        # Non-all-NaN column behaves normally (train mean = 1.5).
        assert out_v["feat_b"].iloc[0] == 1.5
        # And the warning surfaces the silent failure.
        captured = capsys.readouterr().out
        assert "feat_a" in captured
        assert "entirely NaN in training" in captured

    def test_missing_train_column_raises_keyerror(self):
        train = pd.DataFrame({"feat_a": [1.0]})
        val = pd.DataFrame({"feat_a": [1.0]})
        test = pd.DataFrame({"feat_a": [1.0]})
        with pytest.raises(KeyError, match="not in train_df"):
            fill_nans_with_train_means(train, val, test, ["feat_a", "feat_missing"])


# ---------------------------------------------------------------------------
# depth_chart_rank "-1 = missing depth chart" sentinel remediation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDepthChartRankSentinel:
    """build_position_features imputes the loader's -1 sentinel
    (src/data/loader.py) to the train mean of real ranks so it never reaches
    StandardScaler as an out-of-band ~-4 sigma value. Regression guard for the
    QB attn_nn_mae 6.5 -> 8.0 jump caused by 2025's fully-missing depth charts.
    """

    @staticmethod
    def _df_with_dcr(ranks: list[float]) -> pd.DataFrame:
        df = _minimal_df(len(ranks))
        df["depth_chart_rank"] = [float(r) for r in ranks]
        return df

    def test_minus_one_imputed_to_train_real_mean(self):
        # Train real ranks {1,2,3} (+ a sentinel row); test entirely sentinel
        # (the 2025 case). -1 must become the train real-rank mean (2.0).
        train = self._df_with_dcr([1.0, 2.0, 3.0, -1.0])
        val = self._df_with_dcr([1.0, -1.0])
        test = self._df_with_dcr([-1.0, -1.0])
        cfg = _make_cfg(["depth_chart_rank"])
        pos_train, pos_val, pos_test = build_position_features(
            train, val, test, cfg, ["depth_chart_rank"]
        )
        # train real mean = (1+2+3)/3 = 2.0; applied (leakage-safe) to all splits
        assert (pos_test["depth_chart_rank"] == 2.0).all()
        assert (pos_test["depth_chart_rank"] != -1).all()
        assert pos_test["depth_chart_rank"].between(1, 3).all()
        assert sorted(pos_train["depth_chart_rank"]) == [1.0, 2.0, 2.0, 3.0]
        # val: real rank preserved, sentinel imputed to 2.0
        assert list(pos_val["depth_chart_rank"]) == [1.0, 2.0]

    def test_all_sentinel_position_left_constant(self):
        # K-like: depth_chart_rank is all -1 (kickers are never on depth
        # charts). The NaN-mean guard skips imputation, leaving the constant
        # -1 — StandardScaler's zero-variance handling neutralizes it to 0.
        train = self._df_with_dcr([-1.0, -1.0, -1.0])
        val = self._df_with_dcr([-1.0])
        test = self._df_with_dcr([-1.0])
        cfg = _make_cfg(["depth_chart_rank"])
        pos_train, pos_val, pos_test = build_position_features(
            train, val, test, cfg, ["depth_chart_rank"]
        )
        assert (pos_train["depth_chart_rank"] == -1).all()
        assert (pos_val["depth_chart_rank"] == -1).all()
        assert (pos_test["depth_chart_rank"] == -1).all()
