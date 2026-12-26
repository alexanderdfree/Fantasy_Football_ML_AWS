"""Unit tests for issue #720 attention-knob experiment tooling."""

from __future__ import annotations

import importlib
import os
from contextlib import contextmanager

import optuna
import pytest

from src.tuning import attn_knob_experiments as ake

pytestmark = pytest.mark.unit


def test_attention_knob_inventory_is_the_issue_720_eight():
    assert ake.DEFAULT_SEEDS == (42, 43, 44)
    assert ake.DEFAULT_N_JOBS == 2
    assert ake.KNOB_NAMES == (
        "attn_d_model",
        "attn_n_heads",
        "attn_encoder_hidden_dim",
        "attn_dropout",
        "attn_lr",
        "attn_batch_size",
        "attn_weight_decay",
        "attn_patience",
    )
    assert len(ake.ATTN_KNOBS) == 8


def test_sample_attention_overrides_ranges():
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    trial = study.ask()
    overrides = ake._sample_attention_overrides(trial)

    assert set(overrides) == set(ake.KNOB_NAMES)
    assert overrides["attn_d_model"] in (16, 24, 32, 48, 64)
    assert overrides["attn_n_heads"] in (1, 2, 4)
    assert overrides["attn_d_model"] % overrides["attn_n_heads"] == 0
    assert overrides["attn_encoder_hidden_dim"] in (0, 16, 32, 64)
    assert 0.0 <= overrides["attn_dropout"] <= 0.3
    assert 1e-4 <= overrides["attn_lr"] <= 1e-2
    assert overrides["attn_batch_size"] in (128, 256, 512, 1024)
    assert 1e-5 <= overrides["attn_weight_decay"] <= 1e-3
    assert 15 <= overrides["attn_patience"] <= 30


def test_make_cfg_disables_unneeded_sibling_models_and_deep_copies():
    base = {
        "train_ridge": True,
        "train_base_nn": True,
        "train_lightgbm": True,
        "huber_deltas": {"rushing_yards": 15.0},
    }
    cfg = ake._make_cfg(base, {"attn_lr": 0.001}, ridge_sentinel=False)

    assert cfg["attn_lr"] == 0.001
    assert cfg["train_ridge"] is False
    assert cfg["train_base_nn"] is False
    assert cfg["train_lightgbm"] is False
    assert base["train_ridge"] is True
    cfg["huber_deltas"]["rushing_yards"] = 1.0
    assert base["huber_deltas"]["rushing_yards"] == 15.0


def test_make_cfg_can_keep_ridge_sentinel():
    cfg = ake._make_cfg({}, {}, ridge_sentinel=True)
    assert cfg["train_ridge"] is True
    assert cfg["train_base_nn"] is False


def test_run_one_forces_cpu_device_and_restores(monkeypatch):
    seen: list[tuple[str | None, dict]] = []

    def fake_run(*, seed, config):
        seen.append((os.environ.get("FF_DEVICE"), config))
        return {"attn_nn_metrics": {"total": {"mae": 3.2}}}

    monkeypatch.setenv("FF_DEVICE", "cuda")
    monkeypatch.setattr(ake, "_load_position", lambda position: ({}, fake_run))

    row = ake._run_one("RB", 42, {"attn_lr": 0.001}, ridge_sentinel=False)

    assert row["attn_test_mae"] == 3.2
    assert seen == [
        (
            "cpu",
            {
                "attn_lr": 0.001,
                "train_lightgbm": False,
                "train_base_nn": False,
                "train_ridge": False,
            },
        )
    ]
    assert os.environ["FF_DEVICE"] == "cuda"


def test_prime_feature_cache_forces_cpu_device_and_restores(monkeypatch):
    seen: list[tuple[str | None, dict]] = []

    def fake_run(*, seed, config):
        seen.append((os.environ.get("FF_DEVICE"), config))

    monkeypatch.setenv("FF_DEVICE", "cuda")
    monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "0")
    monkeypatch.setattr(ake, "_load_position", lambda position: ({}, fake_run))

    ake._prime_feature_cache("RB")

    assert seen[0][0] == "cpu"
    assert seen[0][1]["train_attention_nn"] is False
    assert os.environ["FF_DEVICE"] == "cuda"


def test_plackett_burman_design_shape_balance_and_orthogonality():
    design = ake.plackett_burman_design(8)
    assert len(design) == 12
    assert all(len(row) == 8 for row in design)

    for col in range(8):
        values = [row[col] for row in design]
        assert sorted(set(values)) == [-1, 1]
        assert sum(values) == 0

    for left in range(8):
        for right in range(left + 1, 8):
            assert sum(row[left] * row[right] for row in design) == 0


def test_plackett_burman_rejects_unsupported_factor_count():
    with pytest.raises(ValueError, match="1..11"):
        ake.plackett_burman_design(12)


def test_doe_overrides_select_low_and_high_levels():
    overrides = ake.doe_overrides([1, -1, 1, -1, 1, -1, 1, -1])

    assert overrides["attn_d_model"] == 64
    assert overrides["attn_n_heads"] == 1
    assert overrides["attn_encoder_hidden_dim"] == 64
    assert overrides["attn_dropout"] == 0.0
    assert overrides["attn_lr"] == 1e-2
    assert overrides["attn_batch_size"] == 128
    assert overrides["attn_weight_decay"] == 1e-3
    assert overrides["attn_patience"] == 15


def test_doe_overrides_rejects_wrong_sign_count():
    with pytest.raises(ValueError, match="expected 8 signs"):
        ake.doe_overrides([1, -1])


def test_fanova_importance_uses_core_pool_lease(monkeypatch):
    seen: list[tuple[str, object]] = []

    @contextmanager
    def fake_lease(stage, *, default=None):
        seen.append(("lease", stage))
        seen.append(("default", default))
        yield 3

    def fake_get_param_importances(study, *, evaluator):
        seen.append(("n_jobs", evaluator._evaluator._forest.n_jobs))
        return {"attn_lr": 1.0}

    monkeypatch.setattr(ake, "lease_cores", fake_lease)
    monkeypatch.setattr(
        importlib.import_module("optuna.importance"),
        "get_param_importances",
        fake_get_param_importances,
    )

    study = optuna.create_study()
    importances = ake._fanova_param_importances(study, seed=123)

    assert importances == {"attn_lr": 1.0}
    assert seen == [
        ("lease", "fanova_importance"),
        ("default", None),
        ("n_jobs", 3),
    ]


def test_fanova_importance_no_pool_preserves_rf_default(monkeypatch):
    seen: list[int | None] = []

    @contextmanager
    def fake_lease(stage, *, default=None):
        assert stage == "fanova_importance"
        assert default is None
        yield None

    def fake_get_param_importances(study, *, evaluator):
        seen.append(evaluator._evaluator._forest.n_jobs)
        return {"attn_dropout": 1.0}

    monkeypatch.setattr(ake, "lease_cores", fake_lease)
    monkeypatch.setattr(
        importlib.import_module("optuna.importance"),
        "get_param_importances",
        fake_get_param_importances,
    )

    study = optuna.create_study()
    assert ake._fanova_param_importances(study, seed=123) == {"attn_dropout": 1.0}
    assert seen == [None]


def test_dry_run_prints_design_without_training(capsys):
    ake.main(["fanova", "--dry-run", "--seeds", "42", "--n-trials", "7"])
    assert "planned pipeline runs: 7" in capsys.readouterr().out


def test_fanova_cli_threads_n_jobs(monkeypatch):
    seen: list[tuple[int, int, bool, int]] = []

    def fake_run_fanova(
        position,
        seeds,
        *,
        n_trials,
        sampler_seed,
        ridge_sentinel,
        n_jobs,
    ):
        assert position == "RB"
        assert seeds == [42]
        seen.append((n_trials, sampler_seed, ridge_sentinel, n_jobs))
        return {"ok": True}

    monkeypatch.setattr(ake, "run_fanova", fake_run_fanova)

    ake.main(
        [
            "fanova",
            "--seeds",
            "42",
            "--n-trials",
            "7",
            "--sampler-seed",
            "99",
            "--ridge-sentinel",
            "--n-jobs",
            "3",
            "--no-history",
        ]
    )

    assert seen == [(7, 99, True, 3)]


def test_fanova_primes_feature_cache_before_parallel_pool(monkeypatch):
    calls: list[tuple[str, int | str]] = []

    class FakePool:
        def __init__(self, max_workers):
            calls.append(("pool", max_workers))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        ake, "_prime_feature_cache", lambda position: calls.append(("prime", position))
    )
    monkeypatch.setattr(ake, "ProcessPoolExecutor", FakePool)

    result = ake.run_fanova(
        "RB",
        [42],
        n_trials=0,
        sampler_seed=42,
        ridge_sentinel=False,
        n_jobs=2,
    )

    assert calls == [("prime", "RB"), ("pool", 2)]
    assert result["seeds"]["42"]["completed_trials"] == 0
