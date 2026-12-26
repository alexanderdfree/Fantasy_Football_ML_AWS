"""A newer push must already have published real outputs before an older one skips."""

import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from src.artifacts import intent, model_sync, publication, receipts, serving_snapshot
from src.artifacts.source import read_source, source_key
from src.artifacts.storage import canonical_bytes, content_id
from src.orchestration import coalesce_batch, datasets
from tests.artifacts.storage import MemoryS3

pytestmark = pytest.mark.unit
OLD, NEW = "1" * 40, "2" * 40
DATA = "a" * 64
BUCKET = "bucket"
MARKER = f"train-success-markers/{NEW}.txt"


class Index(MemoryS3):
    def __init__(self):
        super().__init__()
        self.age = timedelta(seconds=5)

    def paginate(self, *, Bucket, Prefix):
        yield {}
        for key in list(self.objects):
            if key.startswith(Prefix):
                yield {"Contents": [{"Key": key, "LastModified": datetime.now(UTC) - self.age}]}

    def get_object(self, Bucket, Key):
        return {**super().get_object(Bucket, Key), "Metadata": self.metadata.get(Key, {})}


def make_plan(s3, sha, *, positions=("QB",), lineage=None, epoch=None, **overrides):
    lineage = lineage or [sha]
    s3.objects[source_key("models", sha)] = canonical_bytes(
        {"source_sha": sha, "source_order": len(lineage), "lineage": lineage}
    )
    run = "200-1" if sha == NEW else "100-1"
    plan = {
        "schema_version": 2,
        "data_format": "data-release-v1",
        "dataset_id": DATA,
        "source_id": "f" * 64,
        "git_sha": sha,
        "model_prefix": "models",
        "run_id": run,
        "positions": list(positions),
        "seed": 42,
        "job_definitions": {
            role: {"image": f"registry:5000/train:{sha}"} for role in ("gpu", "cpu")
        },
        "publication_revisions": dict.fromkeys(positions, epoch),
        **overrides,
    }
    plan["intents"] = {
        pos: intent.reserve_intent(
            s3, BUCKET, "models", pos, sha, plan["dataset_id"], run, publication_revision=epoch
        )
        for pos in positions
    }
    pid = content_id(plan)
    datasets.put_immutable_json(s3, BUCKET, f"build-plans/{pid}.json", plan)
    return pid, plan


def publish(s3, pid, plan, tmp_path):
    source = read_source(s3, BUCKET, "models", NEW)
    models = []
    for pos in plan["positions"]:
        key = model_sync.history_prefix("models", pos) + "output/model.tar.gz"
        entry = {
            "position": pos,
            "key": key,
            "sha7": "e" * 7,
            "uploaded_at": "2026-12-26T03-57-28Z",
            "bytes": 100,
            "sha256": "e" * 64,
            "git_sha": NEW,
            "build_plan_id": pid,
            "dataset_id": DATA,
            "data_release": DATA,
            "data_format": "data-release-v1",
            "publication_intent": plan["intents"][pos],
            "publication_revision": None,
            "smoke_passed": True,
        }
        receipt = receipts.claim_successful_output(s3, BUCKET, "models", pos, entry)
        manifest = publication.publish_candidate(
            s3,
            BUCKET,
            "models",
            pos,
            entry=receipt,
            context={"source": source, "intent": plan["intents"][pos]},
            initial_revision=plan["publication_revisions"][pos],
        )
        assert manifest is not None
        assert manifest["promotion_mode"] == "automatic"
        assert manifest["stable"] == receipt
        _, etag = model_sync.load_manifest_snapshot(s3, BUCKET, "models", pos)
        models.append((pos, etag, key))
    serving_snapshot.publish_local(
        tmp_path,
        dict.fromkeys(
            serving_snapshot.FILES,
            canonical_bytes({"schema_version": serving_snapshot.CACHE_SCHEMA_VERSION}),
        ),
    )
    serving_snapshot.publish(
        s3, BUCKET, tmp_path, serving_snapshot.SnapshotBuild(None, tuple(models), pid, DATA)
    )
    s3.put_object(Bucket=BUCKET, Key=MARKER, Body=b"200\n", Metadata={"build-plan-id": pid})


def test_newer_automatic_fleet_finishes_while_older_gate_waits(tmp_path, monkeypatch):
    s3 = Index()
    new, plan = make_plan(s3, NEW, lineage=[NEW, OLD], positions=serving_snapshot.POSITIONS)
    assert coalesce_batch.coalesce(s3, BUCKET, new) is None
    old, _ = make_plan(s3, OLD, positions=("QB", "DST"))
    calls = []

    def finish(duration):
        calls.append(duration)
        publish(s3, new, plan, tmp_path)

    assert coalesce_batch.coalesce(s3, BUCKET, old, sleep=finish) == new
    assert calls == [15]
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(coalesce_batch.boto3, "client", lambda _: s3)
    coalesce_batch.main(["--bucket", BUCKET, "--plan-id", old])
    assert output.read_text() == f"superseded_by={new}\n"
    assert f"train-success-markers/{OLD}.txt" not in s3.objects


@pytest.mark.parametrize(
    "difference",
    [
        {"seed": 43},
        {"positions": ["WR"]},
        {"dataset_id": "d" * 64},
        {"source_id": "c" * 64},
        {"model_prefix": "sandbox"},
        {"job_definitions": {"gpu": {"image": f"registry:5000/train:{NEW}"}}},
        {
            "job_definitions": {
                "gpu": {"image": f"registry:5000/train:{NEW}"},
                "cpu": {"image": f"registry:5000/train-cpu:{NEW}"},
            },
        },
        {"job_definitions": {"gpu": {"image": "registry/train:latest"}, "cpu": {}}},
        {"lineage": [NEW, "e" * 40]},
        {"epoch": "rolled-back"},
    ],
)
def test_unrelated_or_incomplete_work_never_delays_submission(difference):
    s3 = Index()
    new, _ = make_plan(s3, NEW, **{"lineage": [NEW, OLD], **difference})
    old, _ = make_plan(s3, OLD)
    assert coalesce_batch.coalesce(s3, BUCKET, new) is None
    assert coalesce_batch.coalesce(s3, BUCKET, old, sleep=lambda _: pytest.fail("waited")) is None


@pytest.mark.parametrize("setting", coalesce_batch._EXECUTION_ENV)
def test_only_recent_candidates_in_same_execution_regime_can_delay(monkeypatch, setting):
    s3 = Index()
    new, _ = make_plan(s3, NEW, lineage=[NEW, OLD])
    old, _ = make_plan(s3, OLD)
    monkeypatch.setenv(setting, "0")
    assert coalesce_batch.coalesce(s3, BUCKET, new) is None
    monkeypatch.setenv(setting, "1")
    assert coalesce_batch.coalesce(s3, BUCKET, old, sleep=lambda _: pytest.fail("waited")) is None
    s3.age = timedelta(hours=1)
    monkeypatch.setenv(setting, "0")
    assert coalesce_batch.coalesce(s3, BUCKET, old, sleep=lambda _: pytest.fail("waited")) is None


@pytest.mark.parametrize("failure", ["missing", "wrong_run", "wrong_attempt"])
def test_failed_successor_or_mismatched_marker_times_out_and_trains(failure):
    s3 = Index()
    new, _ = make_plan(s3, NEW, lineage=[NEW, OLD])
    old, _ = make_plan(s3, OLD)
    assert coalesce_batch.coalesce(s3, BUCKET, new) is None
    if failure != "missing":
        s3.objects[MARKER] = b"100" if failure == "wrong_run" else b"200"
        s3.metadata[MARKER] = {"build-plan-id": old if failure == "wrong_attempt" else new}
    elapsed = []
    assert (
        coalesce_batch.coalesce(s3, BUCKET, old, sleep=elapsed.append, clock=lambda: sum(elapsed))
        is None
    )
    assert sum(elapsed) == 600


@pytest.mark.parametrize(
    "failure",
    ["rollback", "moved", "receipt", "snapshot", "locked", "frontier", "manual", "unapproved"],
)
def test_success_marker_alone_is_insufficient(tmp_path, failure):
    s3 = Index()
    new, plan = make_plan(s3, NEW, lineage=[NEW, OLD])
    old, _ = make_plan(s3, OLD)
    assert coalesce_batch.coalesce(s3, BUCKET, new) is None
    publish(s3, new, plan, tmp_path)
    key = model_sync.manifest_key("models", "QB")
    manifest = json.loads(s3.objects[key])
    if failure == "rollback":
        manifest["rollback_epoch"] = "changed"
    elif failure == "moved":
        manifest["stable"]["key"] = "different"
    elif failure == "receipt":
        del s3.objects[receipts.receipt_key(new, "QB")]
    elif failure == "locked":
        manifest["gc_lock"] = {"owner": "gc"}
    elif failure == "frontier":
        manifest["intent_frontier"]["sequence"] += 1
    elif failure == "manual":
        manifest["promotion_mode"] = "manual"
    elif failure == "unapproved":
        manifest["stable"]["smoke_passed"] = False
    else:
        s3.objects[next(k for k in s3.objects if k.endswith("/snapshot.json"))] = b"corrupt"
    s3.objects[key] = canonical_bytes(manifest)
    assert coalesce_batch.coalesce(s3, BUCKET, old, sleep=lambda _: pytest.fail("waited")) is None


@pytest.fixture
def workflow_jobs():
    root = Path(__file__).resolve().parents[2]
    return yaml.safe_load((root / ".github/workflows/train-batch.yml").read_text())["jobs"]


@pytest.mark.parametrize(("elapsed", "timeout"), [(5, 18000), (1500, 18000), (4200, 15300)])
def test_long_selection_and_coalescing_leave_time_for_recovery(workflow_jobs, elapsed, timeout):
    steps = {step.get("id"): step for step in workflow_jobs["train"]["steps"]}
    assert "selection_start=$(date +%s)" in steps["build_plan"]["run"]
    launch = steps["train"]
    assert launch["env"]["SELECTION_START"] == "${{ steps.build_plan.outputs.selection_start }}"
    # Run the budget calculation without entering the submission/gh branch.
    budget, boundary, _ = launch["run"].partition('case "$SEED"')
    assert boundary
    result = subprocess.run(
        ["bash", "-eu", "-c", "date() { echo 10000; }\n" + budget + 'printf %s "$FF_WAIT_TIMEOUT"'],
        env={
            "FF_WAIT_TIMEOUT": launch["env"]["FF_WAIT_TIMEOUT"],
            "SELECTION_START": str(10000 - elapsed),
        },
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(result.stdout) == timeout


def test_workflow_skips_submit_and_rollout_only_after_successful_check(workflow_jobs):
    jobs = workflow_jobs
    steps = jobs["train"]["steps"]
    by_id = {step.get("id"): step for step in steps}
    gate = by_id["coalesce"]
    for key in coalesce_batch._EXECUTION_ENV:
        assert gate["env"][key] == by_id["train"]["env"][key]
    assert steps.index(by_id["build_plan"]) < steps.index(gate) < steps.index(by_id["train"])
    assert "github.event_name == 'workflow_run'" in gate["if"]
    assert "github.event.workflow_run.event == 'push'" in gate["if"]
    assert "FF_BATCH_COALESCE" in gate["if"]
    assert gate["continue-on-error"]
    assert "steps.coalesce.outcome != 'success'" in by_id["train"]["if"]
    assert "steps.coalesce.outputs.superseded_by == ''" in by_id["train"]["if"]
    assert "steps.coalesce.outcome == 'success'" in jobs["train"]["outputs"]["superseded_by"]
    assert jobs["ecs_rollout"]["if"] == "needs.train.outputs.superseded_by == ''"
    marker = next(s for s in steps if s.get("name") == "Write train-success marker for dedup")
    record = next(s for s in steps if s.get("run") == "bash scripts/record-benchmark.sh batch")
    assert steps.index(record) < steps.index(marker)
    assert marker["env"]["PLAN_ID"] == record["env"]["FF_BUILD_PLAN_ID"] == gate["env"]["PLAN_ID"]
    assert marker["env"]["HEAD_SHA"] == "${{ github.event.workflow_run.head_sha }}"
    assert "build-plan-id=$PLAN_ID" in marker["run"]
    assert "steps.train.outcome == 'success'" in marker["if"]
    assert "steps.recover.outputs.recovered == 'true'" in marker["if"]
    assert "steps.train.outcome == 'failure'" in by_id["recover"]["if"]
    for step in steps[steps.index(by_id["recover"]) + 1 :]:
        if step["name"] == "Persist Batch lifecycle ledger":
            assert "if [ ! -f batch_lifecycle.json ]" in step["run"]
        elif step["name"] == "Fail when training did not complete":
            assert "steps.train.outcome == 'failure'" in step["if"]
        else:
            assert "steps.train.outcome == 'success'" in step["if"]
            assert "steps.recover.outputs.recovered == 'true'" in step["if"]
