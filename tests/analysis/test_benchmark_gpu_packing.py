"""CPU-only contract checks for the offline packing diagnostic."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.analysis import benchmark_gpu_packing as bench
from src.shared.evaluation_cohorts import build_cohorts
from src.shared.position import Position

pytestmark = pytest.mark.unit


def test_plan_covers_every_position_once_per_width(capsys):
    assert bench.main(["--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["branch"] == "nn"
    assert plan["seeds"] == [42, 43, 44]
    assert set(plan["packs"]) == {"1", "2", "3", "6"}
    for width, packs in plan["packs"].items():
        assert all(len(pack) == int(width) for pack in packs)
        assert sorted(pos for pack in packs for pos in pack) == sorted(Position.values())


@pytest.mark.parametrize("flags", ["--widths 2 3", "--seeds 1 1", "--positions K DST --widths 1 3"])
def test_invalid_grid(flags):
    with pytest.raises(SystemExit, match="2"):
        bench.main(["--dry-run", *flags.split()])


def test_mps_requires_own_pid_and_concurrent_clients(monkeypatch):
    snapshot = SimpleNamespace(
        stdout=f"PID ID SERVER DEVICE\n{os.getpid()} 0 3 GPU\n", returncode=0, stderr=""
    )
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **kw: snapshot)
    with pytest.raises(RuntimeError, match="concurrent"):
        bench._check_mps(2, timeout=0)
    snapshot.stdout += f"{os.getpid() + 1} 1 3 GPU\n"
    bench._check_mps(2, timeout=0)


def test_mps_retries_a_busy_daemon_without_trusting_failed_output(monkeypatch):
    stdout = f"{os.getpid()} 0 3 GPU\n{os.getpid() + 1} 1 3 GPU\n"
    busy = SimpleNamespace(
        stdout=stdout, returncode=1, stderr="Cannot send command to MPS control daemon process"
    )
    ready = SimpleNamespace(stdout=stdout, returncode=0, stderr="")
    snapshots = iter([busy, ready, busy])
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **kw: next(snapshots))
    monkeypatch.setattr(bench.time, "sleep", lambda seconds: None)
    bench._check_mps(2)
    with pytest.raises(RuntimeError, match="Cannot send command"):
        bench._check_mps(2, timeout=0)


@pytest.mark.parametrize("position", Position.values())
@pytest.mark.parametrize("branch", ["full", "nn"])
def test_native_loaders_use_private_outputs(monkeypatch, tmp_path, position, branch):
    import pandas as pd

    from src.shared import registry
    from src.shared.training import MultiHeadTrainer
    from src.training.context import current_context

    monkeypatch.setattr(pd, "read_parquet", lambda path: path.name)
    monkeypatch.setattr(MultiHeadTrainer, "train", lambda self: None)
    cohorts = build_cohorts(position, None)

    def fit(*frames, seed, config, context):
        assert not context.reuse_results
        assert seed == context.seed == 123 and context == current_context()
        assert context.output_root.is_dir()
        assert frames == (
            () if position in {"K", "DST"} else ("train.parquet", "val.parquet", "test.parquet")
        )
        if branch == "nn":
            assert config["_artifact_branch"] == "nn" and not config["train_ridge"]
        else:
            assert config is None
        trainer = SimpleNamespace(
            _graphed=True, _graphed_step=True, _graphed_opt=True, _graphed_val=True, _amp_dtype=None
        )
        MultiHeadTrainer.train(trainer)
        trainer._graphed = position != "K"
        MultiHeadTrainer.train(trainer)
        return {
            "data_id": "abc",
            "phase_seconds": {"prepare_data": 1.0},
            "execution": context.metadata(device="cuda:0"),
            "cohorts": cohorts,
            **{
                f"{m}_metrics": {"total": {"mae": 1.0, "rmse": 2.0}}
                for m in ("nn", "attn_nn", "ridge", "lgbm")
            },
        }

    monkeypatch.setattr(registry, "get_runner", lambda pos: fit)
    with bench.isolated_outputs(str(tmp_path), seed=123) as ctx:
        result = bench._fit(position, branch, ctx)
    assert not ctx.output_root.exists()
    assert result["cohorts"] == cohorts
    assert result["captures"][1]["model"] == (position != "K")
    assert ("ridge/total/mae" in result["metrics"]) == (branch == "full")


def _cell(pos, value=2.0):
    return dict(
        position=pos,
        data_id="input",
        metrics={"nn/total/mae": value},
        captures=["step"],
        ok=True,
        cohorts=build_cohorts(pos, None),
    )


@pytest.fixture
def release_id(tmp_path, monkeypatch):
    from src.data import release

    monkeypatch.delenv("FF_DATA_RELEASE", raising=False)
    monkeypatch.delenv("FF_DATASET_ID", raising=False)
    raw, splits = tmp_path / "raw", tmp_path / "splits"
    raw.mkdir()
    splits.mkdir()
    (raw / "weekly.parquet").write_bytes(b"sample")
    for name in release.SPLIT_NAMES:
        (splits / name).write_bytes(name.encode())
    seal = splits / release.SEAL_NAME
    producer = release.data_producer_hashes(Path(release.__file__).resolve().parents[2])
    release._atomic_json(
        seal,
        {
            "schema_version": release.SCHEMA_VERSION,
            "producer": producer,
            "data_producer_sha256": release.producer_fingerprint(producer),
            "files": {k: release._record(p) for k, p in release._input_files(raw, splits).items()},
        },
    )
    selected = release._hash(seal)
    release._atomic_json(
        raw / ".release.json",
        {
            "release_id": selected,
            "provider_sources": "derived_only",
        },
    )
    return selected


@pytest.mark.parametrize("field", ["producer", "data_producer_sha256"])
def test_wrong_producer_in_consistently_sealed_release(tmp_path, monkeypatch, release_id, field):
    from src.data import release

    seal = tmp_path / "splits" / release.SEAL_NAME
    manifest = json.loads(seal.read_bytes())
    if field == "producer":
        manifest[field]["src/features/engineer.py"] = "b" * 64
    else:
        manifest[field] = "b" * 64
    release._atomic_json(seal, manifest)
    release._atomic_json(tmp_path / "raw/.release.json", {"release_id": release._hash(seal)})
    monkeypatch.setattr(bench, "_preflight", lambda w: pytest.fail("GPU accessed"))
    with pytest.raises(ValueError, match="producer differs"):
        bench.main(["--data-root", str(tmp_path), "--output", str(tmp_path / "run")])


def test_preflight_cannot_redefine_input_baseline(tmp_path, monkeypatch, release_id):
    def change_data(width):
        (tmp_path / "splits/train.parquet").write_bytes(b"switched")
        return "test", [0, 1]

    monkeypatch.setattr(bench, "_preflight", change_data)
    monkeypatch.setattr(bench, "_run_pack", lambda *args: pytest.fail("Fit started"))
    with pytest.raises(ValueError, match="changed during preflight"):
        bench.main(["--data-root", str(tmp_path), "--output", str(tmp_path / "run")])
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "name",
    [
        "raw/weekly.parquet",
        "raw/extra.json",
        "splits/train.parquet",
        "splits/val.parquet",
        "splits/test.parquet",
    ],
)
def test_rejects_preexisting_data_drift_before_gpu_use(tmp_path, monkeypatch, release_id, name):
    monkeypatch.setattr(bench, "_preflight", lambda w: pytest.fail("GPU accessed"))
    path = tmp_path / name
    path.write_bytes(b"x" * (path.stat().st_size if path.exists() else 1))
    with pytest.raises(ValueError, match="files disagree"):
        bench.main(["--data-root", str(tmp_path), "--output", str(tmp_path / "run")])
    assert not (tmp_path / "run").exists()


def test_release_marker_and_both_env_pins_must_match(tmp_path, monkeypatch, release_id):
    marker = tmp_path / "raw/.release.json"
    for key in ("FF_DATA_RELEASE", "FF_DATASET_ID"):
        monkeypatch.setenv(key, "0" * 64)
        with pytest.raises(ValueError, match=key):
            bench._verified_release(tmp_path)
        monkeypatch.setenv(key, release_id)
    assert bench._verified_release(tmp_path) == release_id
    marker.write_text(json.dumps({"release_id": "a" * 64}))
    with pytest.raises(ValueError, match="marker disagrees"):
        bench._verified_release(tmp_path)
    marker.unlink()
    with pytest.raises(ValueError, match="Missing raw release marker"):
        bench._verified_release(tmp_path)


def test_report_paired_deltas_with_mixed_launch_order(tmp_path, monkeypatch, release_id):
    from src.artifacts import source

    monkeypatch.setattr(source, "image_source_sha", lambda: "a" * 40)
    monkeypatch.setattr(bench, "_preflight", lambda w: ("test", [0, 1]))

    def measure(positions, seed, args, cores):
        w = len(positions)
        return dict(
            seed=seed,
            width=w,
            wall_s=3 + w,
            ok=True,
            cells=[_cell(p, seed + 0.1 * w) for p in positions],
        )

    monkeypatch.setattr(bench, "_run_pack", measure)
    dest = tmp_path / "run"
    argv = [
        "--positions",
        "QB",
        "DST",
        "--seeds",
        "1",
        "2",
        "3",
        "--widths",
        "1",
        "2",
        "--data-root",
        str(tmp_path),
        "--output",
        str(dest),
    ]
    assert bench.main(argv) == 0
    report = json.loads((dest / "report.json").read_text())
    assert report["ok"]
    assert report["source"] == "a" * 40
    assert report["release_id"] == release_id
    assert report["packs"][0]["cells"][0]["cohorts"] == build_cohorts("QB", None)
    unavailable = report["comparison"]["2"]["incomplete_cohorts"]["DST"]["elite_top24"]
    assert unavailable["status"] == "unavailable"
    assert unavailable["reason"] == "held_out_rows_missing"
    assert [p["width"] for p in report["packs"]] == [1, 1, 2, 2, 1, 1, 1, 1, 2]
    assert report["comparison"]["1"]["timings"]["1"] == {"gpu_seconds": 8, "slowest_pack_s": 4}
    assert report["comparison"]["2"]["timings"]["1"] == {"gpu_seconds": 5, "slowest_pack_s": 5}
    metrics = report["comparison"]["2"]["metrics"]["DST"]["nn/total/mae"]
    assert metrics["paired_delta_mean"] == pytest.approx(0.1)
    assert metrics["paired_delta_sd"] == pytest.approx(0)
    with pytest.raises(SystemExit, match="2"):
        bench.main(argv)


def test_rejects_mid_run_raw_data_drift(tmp_path, monkeypatch, release_id):
    from src.artifacts import source

    monkeypatch.setattr(source, "image_source_sha", lambda: "a" * 40)
    monkeypatch.setattr(bench, "_preflight", lambda w: ("test", [0]))

    def measure(positions, seed, args, cores):
        (args.data_root / "raw" / "late.parquet").write_bytes(b"changed")
        return dict(seed=seed, width=1, wall_s=1, ok=True, cells=[_cell(positions[0])])

    monkeypatch.setattr(bench, "_run_pack", measure)
    dest = tmp_path / "run"
    with pytest.raises(ValueError, match="inputs or splits changed"):
        bench.main(
            [
                "--positions",
                "K",
                "--seeds",
                "42",
                "--widths",
                "1",
                "--data-root",
                str(tmp_path),
                "--output",
                str(dest),
            ]
        )
    assert not json.loads((dest / "report.json").read_text())["ok"]


@pytest.mark.parametrize("model", ["L4", "NVIDIA L4", "NVIDIA A10G"])
def test_preflight_rejects_ram_overcommit(monkeypatch, model):
    import torch

    from src.shared import platform_detect
    from src.tuning import tune_nn

    gpu = SimpleNamespace(
        backend="cuda",
        os="Linux",
        is_wsl=False,
        gpu_name=model,
        compute_capability=(8, 6) if "A10G" in model else (8, 9),
    )
    monkeypatch.setattr(platform_detect, "detect_platform", lambda: gpu)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: "GPU 0 L4\n")
    monkeypatch.setattr(tune_nn, "_cgroup_memory_limit_bytes", lambda: 4 * 1024**3)
    with pytest.raises(RuntimeError, match="memory limit"):
        bench._preflight(6)


@pytest.mark.parametrize(
    "model,capability",
    [
        ("NVIDIA L40S", (8, 9)),
        ("NVIDIA GeForce RTX 4090", (8, 9)),
        ("NVIDIA A10", (8, 6)),
        ("NVIDIA A10G-virtual", (8, 6)),
    ],
)
def test_preflight_rejects_other_models_at_the_same_capability(monkeypatch, model, capability):
    from src.shared import platform_detect

    gpu = SimpleNamespace(
        backend="cuda", os="Linux", is_wsl=False, gpu_name=model, compute_capability=capability
    )
    monkeypatch.setattr(platform_detect, "detect_platform", lambda: gpu)
    with pytest.raises(RuntimeError, match="L4 or A10G"):
        bench._preflight(1)


@pytest.mark.parametrize(
    "mismatch", [dict(captures=["fallback"]), dict(data_id="other"), dict(metrics={})]
)
def test_unmatched_regimes_rejected(mismatch):
    packs = [dict(width=w, seed=42, cells=[_cell("RB")], wall_s=3) for w in (1, 2)]
    packs[1]["cells"][0].update(mismatch)
    with pytest.raises(ValueError, match="changed"):
        bench._summary(packs, SimpleNamespace(widths=[1, 2], positions=["RB"], seeds=[42]))


def test_production_cohort_contract_distinguishes_population_from_scores():
    import copy

    import pandas as pd

    from src.shared.evaluation_cohorts import PRIOR_IMPORTANCE_COLUMN, REFERENCE_VERSION

    frame = pd.DataFrame(
        {
            "player_id": [f"p{i}" for i in range(24)],
            "position": "WR",
            "season": 2025,
            "week": 1,
            "receiving_yards": range(24),
            "receiving_tds": 0,
            "fumbles_lost": 0,
            "receptions": 0,
            "fantasy_points": range(24),
            PRIOR_IMPORTANCE_COLUMN: range(24),
            "pred_nn_total": range(24),
            "pred_attn_nn_total": range(24),
            "depth_chart_rank": [1] * 23 + [None],
            "inherited_opportunity": [0] * 23 + [None],
            "entry_year": 2024,
        }
    )
    reference = frame.assign(reference_version=REFERENCE_VERSION, reference_rank=range(1, 25))
    frame = pd.concat([frame, frame.assign(week=2)], ignore_index=True)
    frame.loc[0, "pred_attn_nn_total"] = float("nan")
    cohorts = build_cohorts("WR", frame, reference=reference)
    assert len(cohorts) == 17
    packs = [dict(width=w, seed=42, cells=[_cell("WR")], wall_s=3) for w in (1, 2)]
    args = SimpleNamespace(widths=[1, 2], positions=["WR"], seeds=[42])
    packs[0]["cells"][0]["cohorts"] = cohorts
    other = packs[1]["cells"][0]
    other["cohorts"] = copy.deepcopy(cohorts)
    other["cohorts"]["elite_top24"]["models"]["NN"]["mae"] += 1
    summary = bench._summary(packs, args)
    incomplete = summary[2]["incomplete_cohorts"]["WR"]
    assert incomplete["weekly_reference_top24"]["status"] == "partial"
    assert incomplete["weekly_depth_starters"]["unknown_membership"] == 2
    assert incomplete["changing_teams"]["status"] == "unavailable"
    assert incomplete["inheritor"]["status"] == "partial"
    assert incomplete["inheritor"]["n"] == 0
    assert incomplete["weeks_5_14"]["status"] == "available"
    assert incomplete["weeks_5_14"]["n"] == incomplete["weeks_5_14"]["n_weeks"] == 0
    assert incomplete["all"]["coverage"]["Attention NN"] == {"n": 47, "missing": 1, "n_weeks": 2}
    assert incomplete["weekly_actual_top24"]["coverage"]["Attention NN"] == {"n_weeks": 1}
    assert (
        other["cohorts"]["elite_top24"]["models"]["NN"]["mae"]
        == cohorts["elite_top24"]["models"]["NN"]["mae"] + 1
    )
    for key, field in (
        ("elite_top24", "cohort_hash"),
        ("weekly_reference_top24", "reference_hash"),
        ("weekly_reference_top24", "status"),
        ("week1", "n"),
        ("weekly_depth_starters", "unknown_membership"),
        ("weeks_5_14", "n_weeks"),
        ("seasonal_actual_top24", "scoring_components"),
    ):
        other["cohorts"] = copy.deepcopy(cohorts)
        other["cohorts"][key][field] = "available" if field == "status" else "changed"
        with pytest.raises(ValueError, match="cohort"):
            bench._summary(packs, args)
    for name, field in (
        ("weekly_actual_top24", "n_weeks"),
        ("elite_top24", "n"),
        ("elite_top24", "n_weeks"),
        ("all", "missing"),
    ):
        other["cohorts"] = copy.deepcopy(cohorts)
        other["cohorts"][name]["models"]["NN"][field] -= 1
        with pytest.raises(ValueError, match="cohort"):
            bench._summary(packs, args)


def test_unavailable_cohort_cannot_report_evaluated_weeks():
    cohorts = build_cohorts("DST", None)
    cohorts["weekly_depth_starters"]["n_weeks"] = 0
    with pytest.raises(ValueError, match="invalid unavailable cohort"):
        bench._cohort_identity("DST", cohorts)


def test_unavailable_cohort_requires_explicit_matching_reason():
    packs = [dict(width=w, seed=42, cells=[_cell("RB")], wall_s=3) for w in (1, 2)]
    args = SimpleNamespace(widths=[1, 2], positions=["RB"], seeds=[42])
    candidate = packs[1]["cells"][0]["cohorts"]
    candidate["elite_top24"]["reason"] = "prior_season_scores_missing"
    with pytest.raises(ValueError, match="cohort"):
        bench._summary(packs, args)
    for pack in packs:
        pack["cells"][0]["cohorts"]["elite_top24"].pop("reason")
    with pytest.raises(ValueError, match="cohort"):
        bench._summary(packs, args)
    for pack in packs:
        pack["cells"][0]["cohorts"].pop("elite_top24")
    with pytest.raises(ValueError, match="cohort"):
        bench._summary(packs, args)


@pytest.mark.parametrize("positions", [["K"], ["WR", "K"]])
def test_pack_uses_spawn_and_cleans_up_on_worker_failure(tmp_path, monkeypatch, positions):
    from src.batch import train
    from src.shared import core_pool
    from src.tuning import tune_nn

    done = []

    @contextmanager
    def daemon(enabled):
        assert enabled == (len(positions) > 1)
        yield
        done.append("daemon")

    def sidecar(path):
        Path(path).write_text("timestamp,gpu,bw,memory\nnow,30,0,512\n")
        return "sampler"

    def execute(tasks, fn, **kw):
        assert kw["environment"]["FF_FRESH"] == "1"
        assert kw["environment"]["OMP_NUM_THREADS"] == "1"
        assert kw["max_workers"] >= 2
        assert [t[0] for t in tasks] == positions
        rows = [kw["on_error"](tasks[0], RuntimeError("worker exited"))]
        rows.extend(_cell(p) for p in positions[1:])
        for i, row in enumerate(rows):
            kw["on_result"](i, row)
        return rows

    monkeypatch.setattr(bench, "run_tasks", execute)
    monkeypatch.setattr(tune_nn, "_NvidiaMPS", daemon)
    monkeypatch.setattr(
        core_pool,
        "start_coordinator",
        lambda *a: ("addr", lambda n: None, lambda: done.append("cores")),
    )
    monkeypatch.setattr(train, "_start_nvidia_smi_sidecar", sidecar)
    monkeypatch.setattr(train, "_stop_nvidia_smi_sidecar", done.append)
    pack = bench._run_pack(
        positions, 42, SimpleNamespace(output=tmp_path, branch="nn", data_root=tmp_path), [0, 1]
    )
    assert done == ["daemon", "sampler", "cores"]
    assert not pack["ok"] and len(pack["cells"]) == len(positions)
    assert pack["gpu"]["mem_peak_gb"] == 0.5
