"""An explicit frequency controls LightGBM row sampling, including on reload."""

import json

import numpy as np
import pytest

from src.shared.models import LightGBMMultiTarget
from src.shared.pipeline import _build_lgbm
from src.shared.registry import ALL_POSITIONS, get_config
from src.training.contracts import resolve_recipe

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("position", sorted(ALL_POSITIONS))
def test_production_bagging_is_off_and_opt_in_reaches_every_head(position):
    cfg = get_config(position)
    assert cfg["lgbm_subsample_freq"] == 0
    assert cfg["lgbm_subsample"] < 1
    for frequency in (0, 1):
        recipe = resolve_recipe(
            position, {**cfg, "lgbm_subsample_freq": frequency}, require_runtime=False
        )
        model = _build_lgbm(recipe["targets"], recipe, seed=42, n_jobs=1)
        for head in model._models.values():
            assert head.get_params()["subsample_freq"] == frequency
            assert head.get_params()["subsample"] == cfg["lgbm_subsample"]


def test_legacy_recipe_and_saved_parameters_do_not_enable_bagging(tmp_path):
    cfg = dict(get_config("TE"))
    cfg.pop("lgbm_subsample_freq")
    model = _build_lgbm(["yards"], cfg, seed=42, n_jobs=1)
    assert model._models["yards"].get_params()["subsample_freq"] == 0
    # Old meta.json carried only the fraction, while the pickled sklearn
    # estimator included LightGBM's default frequency.
    model._params.pop("subsample_freq")
    model.save(tmp_path)
    loaded = LightGBMMultiTarget(["yards"], subsample_freq=1, n_jobs=1)
    loaded.load(tmp_path)
    assert loaded._params["subsample_freq"] == 0
    assert loaded._models["yards"].get_params()["subsample_freq"] == 0
    assert loaded._params["subsample"] == cfg["lgbm_subsample"]


def _fit(fraction, *, frequency=0, override=None):
    rng = np.random.default_rng(31)
    x = rng.normal(size=(160, 5))
    y = {"yards": np.maximum(30 + 10 * x[:, 0] + 8 * x[:, 1] + rng.normal(size=160), 0)}
    model = LightGBMMultiTarget(
        ["yards"],
        n_estimators=12,
        num_leaves=7,
        min_child_samples=3,
        objective="regression",
        subsample=fraction,
        subsample_freq=frequency,
        n_jobs=1,
        seed=31,
    )
    if override is not None:
        model._models["yards"].set_params(subsample_freq=override)
    model.fit(x, y)
    return model, x, model.predict(x)["yards"]


def test_configured_partial_fraction_matches_enabled_bagging_and_changes_predictions():
    configured, _, predictions = _fit(0.5, frequency=1)
    _, _, enabled = _fit(0.5, override=1)
    _, _, disabled = _fit(0.5)
    assert configured._params["subsample_freq"] == 1
    np.testing.assert_array_equal(predictions, enabled)
    assert not np.array_equal(predictions, disabled)
    assert np.max(np.abs(predictions - disabled)) > 1


def test_full_data_fraction_preserves_legacy_predictions():
    model, _, predictions = _fit(1.0)
    _, _, legacy = _fit(1.0, override=0)
    assert model._params["subsample_freq"] == 0
    np.testing.assert_array_equal(predictions, legacy)


@pytest.mark.parametrize("fraction,frequency", [(0.5, 1), (0.5, 0), (1.0, 0)])
def test_saved_metadata_and_loaded_model_retain_effective_fraction(tmp_path, fraction, frequency):
    model, x, expected = _fit(fraction, frequency=frequency)
    model.save(tmp_path)
    meta = json.loads((tmp_path / "lightgbm" / "meta.json").read_text())
    assert meta["params"]["subsample"] == fraction
    assert meta["params"]["subsample_freq"] == frequency
    loaded = LightGBMMultiTarget(["yards"], n_jobs=1)
    loaded.load(tmp_path)
    assert loaded._models["yards"].get_params()["subsample_freq"] == frequency
    assert loaded._models["yards"].get_params()["subsample"] == fraction
    np.testing.assert_array_equal(loaded.predict(x)["yards"], expected)
