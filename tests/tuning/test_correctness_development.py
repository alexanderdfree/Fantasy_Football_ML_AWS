"""No fitting: exercise numerical functions, switching and fold orchestration."""

import hashlib
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.shared import training as candidate
from src.tuning import correctness_development as audit

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def reset_switches():
    yield
    audit.select_changes("combined")
    audit.STATE.clear()


def test_observed_reference_value_and_gradient():
    from src.analysis.correctness_count_diagnostics import stable_ztnb_reference

    outputs = []
    for dtype, function in [
        (torch.float32, candidate.ztnb2_log_prob),
        (torch.float64, stable_ztnb_reference),
    ]:
        y = torch.tensor([1, 2, 3, 8, 16, 30], dtype=dtype)
        mu = torch.tensor([2e-6, 0.002, 0.2, 2, 12, 30], dtype=dtype, requires_grad=True)
        dispersion = torch.tensor([-5, -3, -1, 0, 1, 3], dtype=dtype, requires_grad=True)
        value = function(y, mu, dispersion)
        outputs.append(
            [
                v.detach().double().numpy()
                for v in (value, *torch.autograd.grad(value.sum(), (mu, dispersion)))
            ]
        )
    for actual, expected in zip(*outputs, strict=True):
        assert np.all(np.abs(actual - expected) / (1 + np.abs(expected)) < 1e-4)


def test_switch_reset_without_fit():
    from src.shared import training
    from src.tuning import correctness_legacy_count

    audit.select_changes("combined")
    candidate_function = training.ztnb2_log_prob
    assert candidate_function.__module__ == "src.shared.training"
    audit.select_changes("baseline")
    assert training.ztnb2_log_prob is correctness_legacy_count.ztnb2_log_prob
    audit.select_changes("precision")
    assert training.ztnb2_log_prob is candidate_function
    audit.select_changes("mean")
    assert training.ztnb2_log_prob is correctness_legacy_count.ztnb2_log_prob


def test_nonfinite_independent_oracle_cannot_pass(monkeypatch):
    from src.analysis import correctness_count_diagnostics as diagnostics

    monkeypatch.setattr(
        diagnostics,
        "stable_ztnb_reference",
        lambda y, mu, log_alpha: (mu + log_alpha) * float("nan"),
    )
    with pytest.raises(ValueError, match="Independent count oracle returned nonfinite"):
        diagnostics.observed_likelihood_check([1.0], [1.0], [0.0], device="cpu")


@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE"])
@pytest.mark.parametrize("origin", [2022, 2023])
def test_split_boundaries(monkeypatch, position, origin):
    from src.tuning import ab_harness

    def read(path):
        assert path.name == "train.parquet"
        return pd.DataFrame({"season": range(2012, 2024), "season_type": "REG"})

    monkeypatch.setattr("src.data.split.read_split", read)
    monkeypatch.setenv("FF_DEVELOPMENT_SEASON", str(origin))
    audit.STATE.update(origin=origin, position=position)
    variant = audit.variants(controls=position == "QB")[0]
    train, val, test = ab_harness._screen_inputs(variant)
    assert train.season.min() == 2013
    assert train.season.max() == origin - 2
    assert list(val.season) == [origin - 1]
    assert list(test.season) == [origin]
    assert audit.STATE["frames"][2] is test
    assert variant.evaluation_split() == {"role": "development", "season": origin}


@pytest.mark.parametrize("position", ["K", "DST"])
@pytest.mark.parametrize("origin", [2022, 2023])
def test_native_provider_defers_imputation_and_preserves_bindings(monkeypatch, position, origin):
    from src.shared import position_data
    from src.shared.registry import get_config
    from src.training.context import RunContext
    from src.tuning import development

    frame = pd.DataFrame({"season": range(2013, origin + 1), "season_type": "REG"})
    kicks = object()

    def load(pos, *, impute_context, through):
        assert pos == position and not impute_context and through == origin
        return frame

    def observe(pos, config, train, val, test, seed, *, context):
        assert pos == position and context.seed == seed == 42
        return (train, val, test), config

    monkeypatch.setenv("FF_DEVELOPMENT_SEASON", str(origin))
    monkeypatch.setattr("src.shared.pipeline.run_pipeline", observe)
    monkeypatch.setattr(position_data, "_native_frame", load)
    monkeypatch.setattr("src.k.data.load_kicks", lambda full: kicks if full is frame else None)
    monkeypatch.setattr(development, "screen_frames", development.screen_frames)
    audit.STATE.update(origin=origin, position=position)
    runner = development.get_runner(position)
    audit.install_native_origin(position)
    audit.install_native_origin(position)
    config = get_config(position)
    (train, val, test), bound = runner(seed=42, config=config, context=RunContext.defaults())
    assert bound["fill_nans_fn"].keywords["fill_nans_fn"] is config["fill_nans_fn"]
    if position == "K":
        assert bound["attn_history_builder_fn"].keywords["kicks_df"] is kicks
    assert train.season.min() == (2015 if position == "K" else 2013)
    assert train.season.max() == origin - 2
    assert list(val.season) == [origin - 1]
    assert list(test.season) == [origin]
    assert audit.STATE["frames"][2] is test


def test_mismatched_development_origin_and_refit_rejected_before_training(monkeypatch):
    monkeypatch.setenv("AWS_BATCH_JOB_ID", "fake-for-no-fit-test")
    monkeypatch.setenv("FF_CORRECTNESS_ORIGIN", "2022")
    monkeypatch.setenv("FF_DEVELOPMENT_SEASON", "2023")
    with pytest.raises(ValueError, match="must match"):
        audit.configure({}, arm="baseline")
    monkeypatch.setenv("FF_DEVELOPMENT_SEASON", "2022")
    with pytest.raises(ValueError, match="without refit"):
        audit.configure({"refit_budget": {"nn": 5}}, arm="baseline")


def test_local_training_and_confirmation_are_rejected(monkeypatch):
    monkeypatch.delenv("AWS_BATCH_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="AWS Batch"):
        audit.configure({}, arm="baseline")
    monkeypatch.setenv("AWS_BATCH_JOB_ID", "fake-for-no-fit-test")
    monkeypatch.setenv("FF_CORRECTNESS_ORIGIN", "2024")
    with pytest.raises(ValueError, match="confirmation"):
        audit.configure({}, arm="baseline")


@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE", "K", "DST"])
def test_configured_position_uses_each_native_filter(position):
    module = importlib.import_module(f"src.{position.lower()}.run_pipeline")
    assert audit.configured_position(module.CONFIG) == position


def test_wr_and_te_shared_targets_keep_distinct_observer_identities(monkeypatch):
    wr = importlib.import_module("src.wr.run_pipeline").CONFIG
    te = importlib.import_module("src.te.run_pipeline").CONFIG
    assert set(wr["targets"]) == set(te["targets"])
    monkeypatch.setenv("AWS_BATCH_JOB_ID", "fake-for-no-fit-test")
    monkeypatch.setenv("FF_CORRECTNESS_ORIGIN", "2022")
    monkeypatch.setenv("FF_DEVELOPMENT_SEASON", "2022")
    monkeypatch.setenv("FF_AMP_DTYPE", "fp32")
    monkeypatch.setenv("FF_FRESH", "1")
    monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "1")
    monkeypatch.setattr(audit, "release_identity", lambda ctx: {})
    monkeypatch.setattr(audit, "select_changes", lambda arm: None)
    monkeypatch.setattr(audit, "install_observer", lambda: None)
    audit.configure(dict(wr), arm="precision")
    assert audit.STATE["position"] == "WR"
    audit.configure(dict(te), arm="precision")
    assert audit.STATE["position"] == "TE"


def test_unknown_filter_identity_fails_before_installing_any_fit_observer(monkeypatch):
    monkeypatch.setenv("AWS_BATCH_JOB_ID", "fake-for-no-fit-test")
    monkeypatch.setenv("FF_CORRECTNESS_ORIGIN", "2022")
    monkeypatch.setenv("FF_DEVELOPMENT_SEASON", "2022")
    monkeypatch.setenv("FF_AMP_DTYPE", "fp32")
    with monkeypatch.context() as guard:
        guard.setattr(audit, "select_changes", lambda arm: pytest.fail("switches installed"))
        guard.setattr(audit, "install_observer", lambda: pytest.fail("observer installed"))
        with pytest.raises(ValueError, match="Unknown production position filter identity"):
            audit.configure({"filter_fn": lambda frame: frame}, arm="baseline")


@pytest.mark.parametrize(
    "suffix,native,positions,arms",
    [
        ("affected", False, {"RB", "WR", "TE"}, ["baseline", "precision", "mean", "combined"]),
        ("qb", False, {"QB"}, ["baseline", "combined"]),
        ("native", True, {"K", "DST"}, ["baseline", "combined"]),
    ],
)
def test_specs_are_eager_and_correct_provider(suffix, native, positions, arms):
    spec = importlib.import_module(f"src.tuning.ab_correctness_{suffix}")
    assert set(spec.POSITIONS) == positions
    assert spec.SEEDS == [42, 123, 7]
    assert spec.SUPPORTS_STACKED is False
    assert [v.name for v in spec.VARIANTS] == arms
    assert all((v.frame_injector is None) == native for v in spec.VARIANTS)


def test_saved_inference_parity_rejects_changed_values(monkeypatch):
    from src.analysis import artifact_eval

    frame = pd.DataFrame({"player_id": ["p"], "season": [2022], "week": [1]})
    for family in audit.FAMILIES:
        frame[f"pred_{family}_total"] = 1.0
        frame[f"pred_{family}_x"] = 1.0
    replay = frame.copy()
    replay["pred_nn_x"] = 2.0
    bundles = {family: family for family in audit.FAMILIES}
    replay.attrs["model_bundle_ids"] = bundles

    def predict(*args, **kwargs):
        assert kwargs["fresh"] is True
        return replay

    monkeypatch.setattr(artifact_eval, "build_test_df_from_artifacts", predict)
    monkeypatch.setattr(
        audit,
        "current_context",
        lambda: SimpleNamespace(output_dir=lambda position: __import__("pathlib").Path("/tmp")),
    )
    audit.STATE["frames"] = (frame, frame, frame)

    class Result(dict):
        recipe = {"targets": ["x"]}

    result = Result(test_df=frame, per_target_preds={}, model_bundle_ids=bundles)
    with pytest.raises(AssertionError):
        audit.inference_parity(result, "WR")


def test_model_family_identifies_both_attention_paths_without_fitting():
    from src.shared import neural_net

    assert audit.model_family(object.__new__(neural_net.MultiHeadNet)) == "nn"
    for cls in (neural_net.MultiHeadNetWithHistory, neural_net.MultiHeadNetWithNestedHistory):
        assert audit.model_family(object.__new__(cls)) == "attn_nn"
    with pytest.raises(ValueError, match="Unrecognized production model"):
        audit.model_family(object())


def test_observer_rejects_numerical_defect_in_corrected_arm_without_fitting(monkeypatch):
    from src.analysis import correctness_count_diagnostics
    from src.shared import neural_net, training

    class FakeTrainer:
        model = object.__new__(neural_net.MultiHeadNetWithHistory)
        device = torch.device("cpu")
        _use_amp = False
        _graphed_step = None

        def train(self, train_loader, val_loader, n_epochs):
            return {
                "checkpoint_selection": {"epoch": 1},
                "val_fantasy_mae_ppr": [1.0],
                "val_fantasy_rmse_ppr": [1.0],
                "val_selection_metric": [1.0],
            }

    predictions = {
        "receptions": np.array([1.0, 2.0]),
        "receptions_value_mu": np.array([0.1, 0.2]),
        "receptions_value_log_alpha": np.array([0.0, 0.0]),
        "receptions_gate_logit": np.array([0.0, 0.0]),
    }
    monkeypatch.setattr(training, "MultiHeadTrainer", FakeTrainer)
    monkeypatch.setattr(
        audit, "_validation_predictions", lambda *args: (predictions, {"receptions": np.ones(2)})
    )
    monkeypatch.setattr(audit, "_checkpoint_metrics", lambda *args: {"mae": 1.0, "rmse": 1.0})
    monkeypatch.setattr(
        correctness_count_diagnostics,
        "observed_likelihood_check",
        lambda *args: {"active_numerical_defect": True},
    )
    saved = []
    monkeypatch.setattr(audit, "evidence", lambda name, payload: saved.append(name))
    audit.STATE.update(arm="combined", position="WR", trainers=[])
    audit.install_observer()
    with pytest.raises(ValueError, match="fails observed reference"):
        FakeTrainer().train(None, None, 1)
    assert saved == ["failed-count-check.json"]


def test_release_identity_checks_hydrated_seal_and_actual_image(monkeypatch, tmp_path):
    from src.data.release import SEAL_NAME
    from src.training.context import RunContext

    context = RunContext(tmp_path / "outputs", tmp_path / "data")
    context.splits_dir.mkdir(parents=True)
    context.raw_root.mkdir()
    seal = json.dumps({"data_producer_sha256": "a" * 64}).encode()
    release = hashlib.sha256(seal).hexdigest()
    (context.splits_dir / SEAL_NAME).write_bytes(seal)
    (context.raw_root / ".release.json").write_text(json.dumps({"release_id": release}))
    monkeypatch.setattr(audit, "image_source_sha", lambda: "b" * 40)
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", "b" * 40)
    monkeypatch.setenv("FF_DATA_FORMAT", "data-release-v1")
    monkeypatch.setenv("FF_DATA_RELEASE", release)
    monkeypatch.setenv("FF_DATASET_ID", release)
    assert audit.release_identity(context) == {
        "source_sha": "b" * 40,
        "data_release": release,
        "data_producer_sha256": "a" * 64,
    }
    monkeypatch.setenv("FF_DATASET_ID", "c" * 64)
    with pytest.raises(ValueError, match="pinned dataset"):
        audit.release_identity(context)
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", "d" * 40)
    with pytest.raises(ValueError, match="training image"):
        audit.release_identity(context)


@pytest.mark.parametrize("arm", audit.ARMS)
def test_marginal_forecast_and_positive_diagnostics_are_checked_per_arm(arm):
    corrected = arm in {"mean", "combined"}
    predictions = {
        "receptions": np.array([1.5 if corrected else 0.75]),
        "receptions_value_mu": np.ones(1),
        "receptions_corrected_conditional_mean": np.array([2.0]),
        "receptions_gate_probability": np.array([0.75]),
    }
    if corrected:
        predictions["receptions_value_conditional_mean"] = np.array([2.0])
    audit.check_reception_outputs(predictions, arm)
    predictions["receptions"] *= 0.5
    with pytest.raises(AssertionError):
        audit.check_reception_outputs(predictions, arm)


@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE", "K", "DST"])
def test_saved_versions_and_restored_state_identity(position, tmp_path):
    from src.shared.registry import get_config, get_inference_spec

    config = get_config(position)
    spec = get_inference_spec(position)
    markers = {
        f"heads.{target}._ztnb_mean_version": torch.tensor(int(target == "receptions"))
        for target in config.get("gated_targets", [])
    }
    restored = {"nn": {"a": torch.tensor(2.0)}, "attn_nn": markers}
    for family, state in restored.items():
        torch.save({"state_dict": state}, tmp_path / spec[f"{family}_file"])
    audit.STATE.update(arm="combined", restored=restored)
    result = SimpleNamespace(recipe=config)
    assert audit.saved_versions(position, result, tmp_path) == {
        k: v.item() for k, v in markers.items()
    }
    restored["nn"]["a"].add_(1)
    with pytest.raises(ValueError, match="selected checkpoint"):
        audit.saved_versions(position, result, tmp_path)


def test_depth_and_elite_scores_exclude_unavailable_labels(monkeypatch, tmp_path):
    from src.shared.comparison_scoring import scoring_components

    monkeypatch.setattr(audit, "current_context", lambda: SimpleNamespace(raw_root=tmp_path))
    frame = pd.DataFrame({t: [1.0, 1.0] for t in scoring_components("WR")})
    frame = frame.assign(
        player_id=["A", "B"], season=2022, week=1, depth_chart_rank=1, fantasy_points=99.0
    )
    for family in audit.FAMILIES:
        frame[f"pred_{family}_total"] = [1.0, 0.0]
    prior = frame.assign(season=2021)
    frame.loc[1, "receptions"] = np.nan
    audit.STATE["frames"] = (prior, prior, frame.copy())
    result = SimpleNamespace(
        prepared=SimpleNamespace(train=prior, val=prior), recipe={"filter_fn": lambda x: x}
    )
    cohorts = audit.precise_cohorts(result, frame, "WR")
    for name in ("weekly_depth_starters", "elite_top24"):
        assert cohorts[name]["n"] == 1
        assert cohorts[name]["models"]["attn_nn"]["n"] == 1
    assert cohorts["weekly_reference_top24"]["status"] == "unavailable"
    frame["depth_chart_rank_raw"] = -1
    assert (
        audit.precise_cohorts(result, frame, "WR")["weekly_depth_starters"]["status"]
        == "unavailable"
    )


def test_full_prior_rank_and_partial_depth_preserve_membership(monkeypatch, tmp_path):
    from src.shared.comparison_scoring import scoring_components

    monkeypatch.setattr(audit, "current_context", lambda: SimpleNamespace(raw_root=tmp_path))
    prior = pd.DataFrame({t: np.zeros(25) for t in scoring_components("WR")})
    prior = prior.assign(
        season=2021, week=1, player_id=[f"p{i}" for i in range(25)], receptions=range(25)
    )
    # A prior top-24 player no longer appears. The 25th-ranked survivor stays out.
    frame = (
        prior.iloc[[0, 24]]
        .copy()
        .assign(season=2022, depth_chart_rank=1, depth_chart_rank_raw=[-1, 1], fantasy_points=0.0)
    )
    for family in audit.FAMILIES:
        frame[f"pred_{family}_total"] = [1.0, 23.87654321]
    result = SimpleNamespace(prepared=SimpleNamespace(train=None, val=prior))
    blocks = audit.precise_cohorts(result, frame, "WR")
    depth, elite = blocks["weekly_depth_starters"], blocks["elite_top24"]
    assert depth["status"] == "partial" and depth["unknown_membership"] == 1
    assert depth["n"] == elite["n"] == 1
    assert depth["cohort_hash"] == elite["cohort_hash"]
    assert depth["models"]["attn_nn"]["mae"] == pytest.approx(0.12345679)
