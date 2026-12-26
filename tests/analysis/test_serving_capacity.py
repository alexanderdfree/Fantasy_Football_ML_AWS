"""The offline size comparison must exercise real generation and process changes."""

import json
import sys
import time
from types import SimpleNamespace

import pytest

from src.analysis import serving_capacity as capacity
from src.analysis import serving_load as load
from src.artifacts import serving_snapshot

pytestmark = pytest.mark.unit


def _publish(cache, index):
    files = dict.fromkeys(serving_snapshot.FILES, b"{}")
    files["fingerprint.json"] = json.dumps(
        {"schema_version": serving_snapshot.CACHE_SCHEMA_VERSION}
    ).encode()
    files["snapshot.json"] = json.dumps({"index": index}).encode()
    return serving_snapshot.publish_local(cache, files)


def test_inputs_must_be_distinct_verified_snapshots_of_the_same_dataset(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setenv("FF_DATASET_ID", "a" * 64)
    _publish(first, 1)
    with pytest.raises(ValueError, match="different generation"):
        capacity._stage(tmp_path / "same", (first, first))
    monkeypatch.setenv("FF_DATASET_ID", "b" * 64)
    directory = _publish(second, 2)
    with pytest.raises(ValueError, match="same data release"):
        capacity._stage(tmp_path / "mismatch", (first, second))
    (directory / "snapshot.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        capacity._stage(tmp_path / "corrupt", (first, second))


def test_load_switches_generations_and_checks_served_bytes(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    a, b = _publish(first, 1), _publish(second, 2)
    scratch = tmp_path / "scratch"
    ids, _ = capacity._stage(scratch, (first, second))
    observed = set()

    def get(path):
        current, data = serving_snapshot.read_generation(scratch)
        if path == "/api/snapshot":
            observed.add(current.name)
            return 200, current.name, data["snapshot.json"]
        return (
            200,
            None if path in ("/health", "/ready") else current.name,
            json.dumps(
                {
                    "generation": current.name,
                    "fingerprint": current.name[:12],
                    "degraded_positions": [],
                }
            ).encode(),
        )

    monkeypatch.setattr(load, "_get", get)
    monkeypatch.setattr(load.time, "sleep", lambda _: None)
    report = load.exercise(scratch, count=4, clients=2, refresh=True, generations=ids)
    assert observed == {a.name, b.name}
    assert report["verified_refresh_snapshots"] == 2
    assert set(report["transition_ms"]) == {"/warm", *load.PATHS}
    assert serving_snapshot.active_directory(first) == a
    assert serving_snapshot.active_directory(scratch).name == b.name
    assert set(report["latency"]) == set(load.PATHS)
    assert "/api/predictions?position=ALL" in report["latency"]
    assert "/api/comparison" in report["latency"]
    assert all(rec["requests"] == 4 for rec in report["latency"].values())
    assert load._latency(list(range(1, 101))) == {"requests": 100, "p95_ms": 95, "p99_ms": 99}
    monkeypatch.setattr(
        load,
        "_get",
        lambda path: (200, b.name, b"broken") if path == "/api/snapshot" else get(path),
    )
    with pytest.raises(RuntimeError, match="checksum"):
        load.exercise(scratch, count=4, clients=2, refresh=False, generations=ids)

    # Even accurate old bytes must fail if all measured requests stay stale.
    scratch = tmp_path / "stale"
    capacity._stage(scratch, (first, second))
    stale = (200, a.name, (a / "snapshot.json").read_bytes())
    monkeypatch.setattr(load, "_get", lambda path: stale if path == "/api/snapshot" else get(path))
    with pytest.raises(RuntimeError, match="generation"):
        load.exercise(scratch, count=2, clients=4, refresh=True, generations=ids)


@pytest.mark.parametrize(
    "path",
    [
        "/api/predictions?position=ALL",
        "/api/metrics",
        "/api/comparison",
        "/api/teams",
        "/api/weeks",
        "/api/snapshot",
    ],
)
def test_reload_rejects_missing_generation_on_each_data_route(tmp_path, monkeypatch, path):
    root = tmp_path / "cache"
    selected = _publish(root, 2)
    generation = selected.name
    payload = (selected / "snapshot.json").read_bytes()

    def get(url):
        if url == "/ready":
            return 200, None, json.dumps({"generation": generation}).encode()
        if url == "/warm":
            return (
                200,
                generation,
                json.dumps({"fingerprint": generation[:12], "degraded_positions": []}).encode(),
            )
        return 200, None if url == path else generation, payload

    monkeypatch.setattr(load, "_get", get)
    with pytest.raises(RuntimeError, match="missing or unexpected snapshot generation") as error:
        load.exercise(root, count=2, clients=2, refresh=False, generations=["a" * 64, generation])
    assert path in str(error.value)


@pytest.mark.parametrize(
    "window,returned",
    [
        ("before", "new"),
        ("transition", "old"),
        ("transition", "missing"),
        ("transition", "foreign"),
        ("late", "old"),
        ("after", "old"),
    ],
)
def test_handoff_allows_only_approved_generations_until_deadline(
    tmp_path, monkeypatch, window, returned
):
    first, second, root = (tmp_path / name for name in ("first", "second", "scratch"))
    old, new = _publish(first, 1), _publish(second, 2)
    ids, _ = capacity._stage(root, (first, second))
    completed = False
    offset = 0

    def sleep(seconds):
        nonlocal completed
        assert 0 <= seconds <= load.HANDOFF_SECONDS
        completed = True

    def get(path):
        nonlocal offset
        before = (root / "next.json").exists()
        phase = "before" if before else "after" if completed else "transition"
        active = old if before else new
        if path == "/api/metrics":
            if phase == "transition" and window == "late":
                # The response itself crosses the deadline, before the client
                # pool has completed its transition wave.
                offset += load.HANDOFF_SECONDS + 1
                return 200, old.name, b"{}"
            if phase == window:
                labels = {"old": old.name, "new": new.name, "missing": None, "foreign": "f" * 64}
                return 200, labels[returned], b"{}"
        if path == "/api/snapshot":
            return 200, active.name, (active / "snapshot.json").read_bytes()
        body = {
            "generation": active.name,
            "fingerprint": active.name[:12],
            "degraded_positions": [],
        }
        return 200, active.name, json.dumps(body).encode()

    monkeypatch.setattr(load, "_get", get)
    clock = SimpleNamespace(monotonic=lambda: time.monotonic() + offset, sleep=sleep)
    monkeypatch.setattr(load, "time", clock)
    if window == "transition" and returned == "old":
        load.exercise(root, count=2, clients=2, refresh=True, generations=ids)
        assert completed
    else:
        with pytest.raises(RuntimeError, match="/api/metrics.*generation"):
            load.exercise(root, count=2, clients=2, refresh=True, generations=ids)


@pytest.mark.parametrize("header", ["old", "new", None])
def test_handoff_checks_readiness_header_matches_body_when_present(tmp_path, monkeypatch, header):
    first, second, root = (tmp_path / name for name in ("first", "second", "scratch"))
    old, new = _publish(first, 1), _publish(second, 2)
    ids, _ = capacity._stage(root, (first, second))
    probes = []

    def get(path):
        active = old if (root / "next.json").exists() else new
        if path == "/api/snapshot":
            return 200, active.name, (active / "snapshot.json").read_bytes()
        if path == "/ready" and active == new and not probes:
            probes.append(path)
            value = {"old": old.name, "new": new.name, None: None}[header]
            return 200, value, json.dumps({"generation": new.name}).encode()
        body = {
            "generation": active.name,
            "fingerprint": active.name[:12],
            "degraded_positions": [],
        }
        return 200, active.name, json.dumps(body).encode()

    monkeypatch.setattr(load, "_get", get)
    monkeypatch.setattr(load.time, "sleep", lambda _: None)
    if header == "old":
        with pytest.raises(RuntimeError, match="readiness generation"):
            load.exercise(root, count=2, clients=2, refresh=True, generations=ids)
    else:
        load.exercise(root, count=2, clients=2, refresh=True, generations=ids)
    assert probes == ["/ready"]


def test_reload_cannot_adopt_stale_staging_pointer(tmp_path):
    old = _publish(tmp_path, 1)
    with pytest.raises(RuntimeError, match="staged serving generation"):
        load.exercise(tmp_path, count=2, clients=2, refresh=False, generations=[old.name, "b" * 64])


def test_size_matrix_resets_input_before_each_task(tmp_path, monkeypatch, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    a, b = _publish(first, 1), _publish(second, 2)
    monkeypatch.setattr(
        sys,
        "argv",
        ["capacity", "--image", "local", "--cache", str(first), "--refresh-cache", str(second)],
    )
    monkeypatch.setattr(capacity, "_docker", lambda *args: "sha256:local")

    def measure(image, root, size, dataset, **options):
        assert image == "sha256:local"
        assert options["generations"] == [a.name, b.name]
        assert serving_snapshot.active_directory(root).name == a.name
        (root / "next.json").replace(root / "current.json")
        assert serving_snapshot.active_directory(root).name == b.name
        return {"size": size}

    monkeypatch.setattr(capacity, "_measure", measure)
    capacity.main()
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["size"] for r in results] == list(capacity.SERVING_TASK_SIZES)
    assert all(r["generations"] == [a.name, b.name] for r in results)


@pytest.mark.parametrize("failure", [None, "oom", "limits", "workers", "refresh"])
def test_isolated_task_checks_limits_restarts_and_cleans_up(tmp_path, monkeypatch, failure):
    calls = []
    workers = iter(
        [
            "11 12",
            "11 19" if failure == "refresh" else "11 12",
            "13 14",
            "13 15" if failure == "workers" else "13 14",
        ]
    )

    def docker(*args, **kwargs):
        calls.append(args)
        if args[0] == "run":
            assert json.loads(args[-1])["generations"] == ["a" * 64, "b" * 64]
            assert "--pull=never" in args and args[args.index("--network") + 1].startswith(
                "container:ff-capacity-"
            )
            assert "HTTPConnection" in kwargs["stdin"]
            return "{}"
        if args[0] == "exec" and "children" in args[-1]:
            return next(workers)
        if args[0] == "exec":
            quota = "100000" if failure == "limits" else "50000"
            return f"{quota} 100000\n2147483648\n536870912\noom_kill {int(failure == 'oom')}"
        return ""

    monkeypatch.setattr(capacity, "_docker", docker)

    def measure():
        return capacity._measure(
            "sha256:image",
            tmp_path,
            "0.5vCPU-2GiB",
            "a" * 64,
            generations=["a" * 64, "b" * 64],
            clients=4,
            count=20,
        )

    if failure:
        with pytest.raises(
            RuntimeError,
            match={
                "oom": "memory pressure",
                "limits": "limits",
                "workers": "restarted",
                "refresh": "restarted during refresh",
            }[failure],
        ):
            measure()
    else:
        assert measure()["memory_peak_mib"] == 512
    create = calls[0]
    name = create[create.index("--name") + 1]
    assert create[create.index("--network") + 1] == "none"
    assert create[create.index("--memory") + 1] == "2048m"
    assert create[create.index("--cpus") + 1] == "0.5"
    assert (("kill", "--signal=HUP", name) in calls) == (failure != "refresh")
    assert calls[-1] == ("rm", "-f", name)
