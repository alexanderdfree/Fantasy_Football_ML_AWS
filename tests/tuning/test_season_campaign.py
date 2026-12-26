import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.prediction.bundle import _season_provenance, digest
from src.training.context import RunContext, use_context
from src.tuning import season_campaign as campaign

pytestmark = pytest.mark.unit


def test_provenance_records_observed_years_and_refit_selection():
    train = pd.DataFrame({"season": [2021, 2022, 2021]})
    val = pd.DataFrame({"season": [2023]})
    assert _season_provenance(train, val, {}) == {
        "fit_seasons": [2021, 2022],
        "fit_through": 2022,
        "validation_through": 2023,
        "training_role": "historical",
    }
    policy = {"role": "forward", "validation_through": 2023}
    data = _season_provenance(pd.concat([train, val]), val.iloc[:0], {"train_refit_policy": policy})
    assert data["fit_through"] == data["validation_through"] == 2023
    assert data["training_role"] == "forward"


def test_development_grid_is_independent_of_data(capsys, tmp_path):
    campaign.main(["development", "--dry-run", "--output", str(tmp_path)])
    plan = json.loads(capsys.readouterr().out)
    assert plan["cells"] == 108
    assert plan["axes"][1:] == [[2022, 2023], [42, 123, 7], ["baseline", "refit", "refit6"]]
    assert not list(tmp_path.iterdir())


def test_only_load_folds_available_at_origin(tmp_path, monkeypatch):
    from src.data import split

    def load(path):
        names = {"train": range(2013, 2024), "val": [2024], "test": [2025]}
        reads.append(path.split("/")[-1].split(".")[0])
        return pd.DataFrame(
            {"season": names[reads[-1]], "season_type": "REG", "player_id": "p", "week": 1}
        )

    reads = []
    monkeypatch.setattr(split, "read_split", load)
    with use_context(RunContext(tmp_path, tmp_path)):
        _, train, val, score = campaign._inputs("QB", 2022)
        assert reads == ["train"]
        assert (train.season.max(), val.season.item(), score.season.item()) == (2020, 2021, 2022)
        reads.clear()
        _, train, val, score = campaign._inputs("WR", 2024)
        assert reads == ["train", "val"]
        assert (train.season.max(), val.season.item(), score.season.item()) == (2022, 2023, 2024)
        _, train, val, score = campaign._inputs("TE", 2026, forward=True)
        assert (train.season.max(), val.season.item(), score) == (2024, 2025, None)


def _fake(job):
    y = job.metadata["season"]
    if job.metadata["phase"] == "forward":
        assert y == 2026
        return {"refit": {"fit_through": y - 1}, "bundles": {"ridge": "example"}}
    return campaign._score_record(
        job,
        {
            "execution": {"run_id": "unique", "device": "cpu"},
            "cohorts": {},
            "data_id": job.variant,
            "test_df": pd.DataFrame(
                {
                    "season": y,
                    "season_type": "REG",
                    "week": [1, 2, 3],
                    "player_id": "p",
                    "actual_projected_total": [0.0, 1.0, None],
                    "pred_attn_nn_total": [1.0, 2.0, 999.0],
                    "pred_ridge_total": [0.0, 1.0, 2.0],
                }
            ),
        },
    )


def test_complete_campaign_requires_smoke_and_freeze(tmp_path, monkeypatch):
    policy = {"code_id": "revision", "data_id": "release"}

    def run(jobs, **kwargs):
        return [SimpleNamespace(metrics=_fake(job), error=None) for job in jobs]

    monkeypatch.setattr(campaign, "_policy", lambda *a: policy)
    monkeypatch.setattr(campaign, "run_grid", run)
    args = ["--output", str(tmp_path), "--positions", "QB", "--seeds", "7", "--jobs", "1"]
    with pytest.raises(FileNotFoundError):
        campaign.main(["development", *args])
    campaign.main(["smoke", *args])
    campaign.main(["development", *args])
    report = json.loads((tmp_path / "development.json").read_text())
    assert report["complete"] and not report["coverage_complete"]
    record = json.loads((tmp_path / "cells/development/QB-2022-refit-7.json").read_text())
    assert record["unavailable_actuals"] == 1
    assert record["rows"][0]["prediction"] == 1.0
    assert record["provenance"]["execution"] == {"device": "cpu"}
    campaign.main(["freeze", *args, "--candidate", "refit"])
    with pytest.raises(FileExistsError):
        campaign.main(["freeze", *args, "--candidate", "refit6"])
    frozen = digest(json.loads((tmp_path / "frozen.json").read_text()))
    with pytest.raises(ValueError, match="Frozen"):
        campaign.main(["confirmation", *args, "--frozen-id", "incorrect"])
    args += ["--frozen-id", frozen]
    with pytest.raises(FileNotFoundError):
        campaign.main(["forward", *args])
    campaign.main(["confirmation", *args])
    assert json.loads((tmp_path / "confirmation.json").read_text())["seasons"] == [2024, 2025]
    campaign.main(["forward", *args])
    assert (
        json.loads((tmp_path / "forward.json").read_text())["artifacts"][0]["refit"]["fit_through"]
        == 2025
    )
    policy["code_id"] = "changed"
    with pytest.raises(ValueError, match="Frozen"):
        campaign.main(["confirmation", *args])


def test_dev_evidence_cannot_be_replaced_after_freeze(tmp_path):
    dev = tmp_path / "development.json"
    report = {"phase": "development", "policy": {}, "complete": True}
    dev.write_text(json.dumps(report))
    campaign._freeze(tmp_path, {}, "refit6")
    frozen = digest(json.loads((tmp_path / "frozen.json").read_text()))
    dev.write_text(json.dumps({**report, "results": "changed"}))
    with pytest.raises(ValueError, match="Frozen"):
        campaign._verify_freeze(tmp_path, {}, frozen)


def test_failed_smoke_never_advances(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "_policy", lambda *a: {"code_id": "code", "data_id": "data"})
    monkeypatch.setattr(
        campaign, "run_grid", lambda *a, **kw: [SimpleNamespace(error="simulated failure")]
    )
    with pytest.raises(RuntimeError, match="simulated failure"):
        campaign.main(["smoke", "--output", str(tmp_path), "--jobs", "1"])
    assert not (tmp_path / "smoke.json").exists()
