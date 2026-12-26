import os

import pytest

from src.tuning import tune_nn
from src.tuning.ab_ensemble_seeds import ensemble_env
from src.tuning.tune_nn_storage import study_db_path, study_name

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("backend", ["thread", "mps"])
@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize("scope", ["full", "history"])
@pytest.mark.parametrize("width", [0, 24])
@pytest.mark.parametrize("graph", [False, True])
def test_print_best_reads_actual_training_namespace(
    monkeypatch,
    backend,
    n_jobs,
    scope,
    width,
    graph,
):
    graph_env = "1" if graph else "0"
    monkeypatch.setenv("FF_CUDA_GRAPH", graph_env)
    monkeypatch.setenv("FF_CUDA_GRAPH_FULL", graph_env)
    monkeypatch.setenv("FF_COMPILE", "0")
    monkeypatch.setattr(tune_nn, "_cuda_graph_enabled", lambda: os.getenv("FF_CUDA_GRAPH") == "1")
    monkeypatch.setattr(
        tune_nn, "_cuda_graph_full_enabled", lambda: os.getenv("FF_CUDA_GRAPH_FULL") == "1"
    )
    if width:
        with ensemble_env(7):
            trained_version = (
                tune_nn._resolve_storage_version(backend, scope, position="QB")[0]
                + f"_ens{width}x7"
            )
    else:
        tune_nn._force_eager_for_concurrent_thread_trials(backend, n_jobs)
        trained_version = tune_nn._resolve_storage_version(backend, scope, position="QB")[0]
    monkeypatch.setenv("FF_CUDA_GRAPH", graph_env)
    monkeypatch.setenv("FF_CUDA_GRAPH_FULL", graph_env)
    requested = {}
    monkeypatch.setattr(tune_nn.search_protocol, "dataset_identity", lambda: "a" * 64)
    protocol = tune_nn.nn_protocol(2023, "a" * 64, 42, width)
    trained_version = tune_nn.search_protocol.study_version(trained_version, protocol)

    def storage(path, timeout):
        requested["db"] = path
        return object()

    def load(**kwargs):
        requested["study"] = kwargs["study_name"]
        raise LookupError("no training or filesystem reads in this namespace control")

    monkeypatch.setattr(tune_nn, "_make_storage", storage)
    monkeypatch.setattr(tune_nn.optuna, "load_study", load)
    monkeypatch.setattr(
        "sys.argv",
        [
            "tune_nn",
            "QB",
            "--print-best",
            "--scope",
            scope,
            "--parallel-backend",
            backend,
            "--n-jobs",
            str(n_jobs),
            "--stacked-seeds",
            str(width),
            "--stacked-epochs",
            "7",
        ],
    )
    tune_nn.main()
    assert requested == {
        "db": study_db_path("QB", trained_version),
        "study": study_name("QB", trained_version),
    }


@pytest.mark.parametrize("scope, root", [("full", "scheduler"), ("history", "history")])
def test_print_best_resolves_mixed_reception_laws_per_position(monkeypatch, scope, root):
    requests = []
    monkeypatch.setattr(tune_nn.search_protocol, "dataset_identity", lambda: "b" * 64)
    monkeypatch.setattr(tune_nn, "_cuda_graph_enabled", lambda: False)
    monkeypatch.setattr(tune_nn, "_cuda_graph_full_enabled", lambda: False)
    monkeypatch.setattr(tune_nn, "_make_storage", lambda path, timeout: path)

    def load(study_name, storage):
        requests.append((study_name, storage))
        raise LookupError("no saved study")

    monkeypatch.setattr(tune_nn.optuna, "load_study", load)
    tune_nn.main(
        [
            "QB",
            "TE",
            "--origin",
            "2022",
            "--seed",
            "7",
            "--print-best",
            "--scope",
            scope,
            "--parallel-backend",
            "thread",
            "--stacked-seeds",
            "0",
        ]
    )
    protocol = tune_nn.nn_protocol(2022, "b" * 64, 7, 0)
    qb = tune_nn.search_protocol.study_version(f"{root}_v4_fp_rmse_ppr_v1", protocol)
    te = tune_nn.search_protocol.study_version(f"{root}_v5_fp_rmse_ppr_v1", protocol)
    assert requests == [
        (study_name("QB", qb), study_db_path("QB", qb)),
        (study_name("TE", te), study_db_path("TE", te)),
    ]
