"""Duration-balanced file partitions and AST serial/deadline lane detection.

Partitions test modules before launching pytest so heavy workers import only
their assigned files. Supports scoped partitions matching ``Final-Project``'s
test shards (per-position, serving, shared, or all), longest-processing-time
(LPT) balancing, JUnit XML duration extraction, and flock-locked rolling 3-run
median history caches for both local runs and CI.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import math
import os
import re
import statistics
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, NamedTuple

if os.name != "nt":
    import fcntl
else:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
SHARD_WEIGHTS_PATH = Path(__file__).with_name("shard_weights.json")
TESTPATHS = ("tests",)
PYTHON_FILES = ("test_*.py", "*_test.py")
FILE_OVERHEAD_S = 0.1
HISTORY_WINDOW = 3
MAX_SAMPLE_S = 86_400.0
MAX_HISTORY_FILES = 2048
DEADLINE_MARKER = "deadline"
EXCLUSIVE_MARKER = "exclusive"
LANES = ("all", "parallel", "serial", "workers", "deadline")
SCOPES = ("all", "shared", "serving", "qb", "rb", "wr", "te", "k", "dst")
_POSITIONS = ("qb", "rb", "wr", "te", "k", "dst")


def _pytest_mark_bindings(tree: ast.AST) -> tuple[set[str], set[str]]:
    pytest_names: set[str] = set()
    mark_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pytest":
                    pytest_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
            for alias in node.names:
                if alias.name == "mark":
                    mark_names.add(alias.asname or alias.name)
    return pytest_names, mark_names


def _pytest_marker(
    node: ast.AST,
    pytest_names: set[str],
    mark_names: set[str],
    *,
    allowed: tuple[str, ...] = (DEADLINE_MARKER, EXCLUSIVE_MARKER),
) -> str | None:
    if not isinstance(node, ast.Attribute) or node.attr not in allowed:
        return None
    if isinstance(node.value, ast.Name) and node.value.id in mark_names:
        return node.attr
    if (
        isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id in pytest_names
    ):
        return node.attr
    return None


def _is_serial_only(tree: ast.Module, pytest_names: set[str], mark_names: set[str]) -> bool:
    targets: set[ast.Name] = set()
    value = None
    for statement in tree.body:
        match statement:
            case ast.Assign(targets=[ast.Name(id="pytestmark") as target]):
                targets.add(target)
                value = statement.value
            case ast.AnnAssign(target=ast.Name(id="pytestmark") as target) if (
                statement.value is not None
            ):
                targets.add(target)
                value = statement.value
    if value is None or any(
        isinstance(node, ast.Name) and node.id == "pytestmark" and node not in targets
        for node in ast.walk(tree)
    ):
        return False
    elements = value.elts if isinstance(value, ast.List | ast.Tuple | ast.Set) else [value]
    return any(
        _pytest_marker(
            element.func if isinstance(element, ast.Call) else element, pytest_names, mark_names
        )
        for element in elements
    )


def _serial_item_share(tree: ast.Module, pytest_names: set[str], mark_names: set[str]) -> float:
    def _decorator_score(decorators: Sequence[ast.expr]) -> float:
        for decorator in decorators:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if _pytest_marker(target, pytest_names, mark_names) is not None:
                return 1.0
        for decorator in decorators:
            if any(_pytest_marker(node, pytest_names, mark_names) for node in ast.walk(decorator)):
                return 0.5
        return 0.0

    total = 0
    marked = 0.0
    for statement in tree.body:
        if isinstance(
            statement, ast.FunctionDef | ast.AsyncFunctionDef
        ) and statement.name.startswith("test_"):
            total += 1
            marked += _decorator_score(statement.decorator_list)
        elif isinstance(statement, ast.ClassDef):
            class_score = _decorator_score(statement.decorator_list)
            for member in statement.body:
                if isinstance(
                    member, ast.FunctionDef | ast.AsyncFunctionDef
                ) and member.name.startswith("test_"):
                    total += 1
                    marked += max(class_score, _decorator_score(member.decorator_list))
    if total == 0 or marked <= 0.0:
        return 0.5
    return min(0.95, max(0.05, marked / total))


class LaneFiles(NamedTuple):
    workers: set[str]
    deadline: set[str]
    serial_only: set[str]
    serial_shares: Mapping[str, float] = MappingProxyType({})

    @property
    def serial(self) -> list[str]:
        return sorted(self.workers | self.deadline)


def lane_files(root: Path, files: Iterable[str]) -> LaneFiles:
    """Detect ``exclusive`` and ``deadline`` candidate files via AST inspection."""
    workers: set[str] = set()
    deadline: set[str] = set()
    serial_only: set[str] = set()
    serial_shares: dict[str, float] = {}
    selectors: dict[str, set[str]] = {}
    for name in files:
        selectors.setdefault(name.partition("::")[0], set()).add(name)
    for filename, names in selectors.items():
        possible = {DEADLINE_MARKER, EXCLUSIVE_MARKER}
        try:
            source = (root / filename).read_text(encoding="utf-8")
            possible = {marker for marker in possible if marker in source}
            if not possible:
                continue
            tree = ast.parse(source)
        except (OSError, UnicodeError, SyntaxError):
            markers = possible
            if markers:
                serial_shares[filename] = 0.5
        else:
            bindings = _pytest_mark_bindings(tree)
            markers = {
                marker for node in ast.walk(tree) if (marker := _pytest_marker(node, *bindings))
            }
            if markers:
                if "pytestmark" in source and _is_serial_only(tree, *bindings):
                    serial_only.update(names)
                    serial_shares[filename] = 1.0
                else:
                    serial_shares[filename] = _serial_item_share(tree, *bindings)
        if EXCLUSIVE_MARKER in markers:
            workers.update(names)
        if DEADLINE_MARKER in markers:
            deadline.update(names)
    return LaneFiles(workers, deadline, serial_only, serial_shares)


def split_lane_weights(
    weights: Mapping[str, float], lanes: LaneFiles
) -> tuple[dict[str, float], dict[str, float]]:
    serial_only_files = {name.partition("::")[0] for name in lanes.serial_only}
    serial_lane_files = {name.partition("::")[0] for name in (lanes.workers | lanes.deadline)}
    parallel_weights: dict[str, float] = {}
    serial_weights: dict[str, float] = {}
    for name, seconds in weights.items():
        share = 1.0 if name in serial_only_files else lanes.serial_shares.get(name, 0.0)
        if name not in serial_only_files:
            parallel_weights[name] = round(seconds * (1.0 - share), 3)
        if name in serial_lane_files:
            serial_weights[name] = round(seconds * share, 3)
    return parallel_weights, serial_weights


def parse_shard(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)/(\d+)", value)
    if match is None or not 1 <= int(match[1]) <= int(match[2]):
        raise argparse.ArgumentTypeError(f"expected I/N with 1 <= I <= N, got {value!r}")
    return int(match[1]), int(match[2])


def filter_scope(files: Sequence[str], scope: str) -> list[str]:
    """Filter test files to a named ``Final-Project`` test shard scope."""
    key = scope.lower()
    if key == "all":
        return list(files)
    if key in _POSITIONS:
        prefix = f"tests/{key}/"
        return [name for name in files if name.startswith(prefix)]
    if key == "serving":
        return [
            name
            for name in files
            if name.startswith("tests/serving/")
            or re.fullmatch(r"tests/test_app[^/]*\.py", name)
            or name == "tests/test_client_fixture_generation.py"
        ]
    if key == "shared":
        excluded_prefixes = tuple(f"tests/{pos}/" for pos in _POSITIONS) + ("tests/serving/",)
        return [
            name
            for name in files
            if not name.startswith(excluded_prefixes)
            and not re.fullmatch(r"tests/test_app[^/]*\.py", name)
        ]
    raise ValueError(f"unknown scope: {scope!r}")


def suite_files(
    root: Path,
    testpaths: Sequence[str] = TESTPATHS,
    patterns: Sequence[str] = PYTHON_FILES,
    *,
    scope: str = "all",
) -> list[str]:
    found = sorted(
        {
            path.relative_to(root).as_posix()
            for testpath in testpaths
            for path in (root / testpath).rglob("*.py")
            if "__pycache__" not in path.parts
            and any(fnmatch.fnmatch(path.name, pattern) for pattern in patterns)
        }
    )
    return filter_scope(found, scope)


def load_weights(path: Path = SHARD_WEIGHTS_PATH) -> dict[str, float]:
    weights = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(weights, dict):
        raise ValueError("shard weights must be an object of seconds per test file")
    for name, seconds in weights.items():
        valid = (
            isinstance(name, str)
            and bool(name)
            and isinstance(seconds, int | float)
            and not isinstance(seconds, bool)
            and math.isfinite(seconds)
            and seconds >= 0
        )
        if not valid:
            raise ValueError(f"shard weight for {name!r} must be finite nonnegative seconds")
    return weights


def in_other_lane(item: Any, lane: str) -> bool:
    if lane not in LANES:
        raise ValueError(f"unknown test lane: {lane!r}")
    deadline = item.get_closest_marker(DEADLINE_MARKER) is not None
    workers = item.get_closest_marker(EXCLUSIVE_MARKER) is not None
    selected = {
        "all": True,
        "parallel": not (deadline or workers),
        "serial": deadline or workers,
        "deadline": deadline,
        "workers": workers and not deadline,
    }
    return not selected[lane]


def deselect_items(config: Any, items: list[Any], exclude: Callable[[Any], bool]) -> None:
    kept, deselected = [], []
    for item in items:
        (deselected if exclude(item) else kept).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


def in_other_shard(path: Path, root: Path, files: frozenset[str], mine: frozenset[str]) -> bool:
    try:
        name = path.relative_to(root).as_posix()
    except ValueError:
        return False
    return name in files and name not in mine


def balanced_shards(
    files: Iterable[str],
    weights: Mapping[str, float],
    n: int,
    *,
    group_by_file: bool = False,
) -> tuple[list[list[str]], list[float]]:
    """LPT-balance selectors across ``n`` shards."""
    default = statistics.fmean(weights.values()) if weights else 0.0

    def cost(name: str) -> float:
        key = name.partition("::")[0] if group_by_file else name
        return weights.get(key, default) + FILE_OVERHEAD_S

    shards: list[list[str]] = [[] for _ in range(n)]
    totals = [0.0] * n
    for name in sorted(set(files), key=lambda file: (-cost(file), file)):
        lightest = totals.index(min(totals))
        shards[lightest].append(name)
        totals[lightest] += cost(name)
    return [sorted(shard) for shard in shards], totals


def partition(files: Iterable[str], weights: Mapping[str, float], n: int) -> list[list[str]]:
    shards, _ = balanced_shards(files, weights, n, group_by_file=True)
    return shards


def _case_file(case: ET.Element) -> str | None:
    candidates = [case.get("file", "")]
    parts = case.get("classname", "").split(".")
    if parts and parts[0] != "tests":
        parts.insert(0, "tests")
    for idx, part in enumerate(parts[1:], start=1):
        if part.startswith("test_") or part.endswith("_test"):
            candidates.append("/".join(parts[: idx + 1]) + ".py")
            break
    for raw in candidates:
        path = PurePosixPath(raw)
        if (
            not path.is_absolute()
            and ".." not in path.parts
            and path.parts[:1] == ("tests",)
            and path.suffix == ".py"
            and (path.stem.startswith("test_") or path.stem.endswith("_test"))
        ):
            return path.as_posix()
    return None


def junit_report_timings(
    reports: Sequence[Path],
) -> tuple[dict[str, float], set[str], set[Path]]:
    """Return ``(clean_seconds_by_file, failed_files, parsed_reports)`` from JUnit XMLs."""
    measured: dict[str, float] = {}
    failed: set[str] = set()
    parsed: set[Path] = set()
    for report in reports:
        try:
            root = ET.parse(report).getroot()
        except (OSError, ET.ParseError):
            continue
        parsed.add(report)
        for case in root.iter("testcase"):
            filename = _case_file(case)
            if filename is None:
                continue
            if case.find("failure") is not None or case.find("error") is not None:
                failed.add(filename)
                continue
            try:
                seconds = float(case.get("time", "0"))
                total = measured.get(filename, 0.0) + seconds
            except ValueError:
                failed.add(filename)
                continue
            if not math.isfinite(total) or seconds < 0 or total > MAX_SAMPLE_S:
                failed.add(filename)
                continue
            measured[filename] = total
    clean = {name: seconds for name, seconds in measured.items() if name not in failed}
    return clean, failed, parsed


def load_history(path: Path) -> dict[str, list[float]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    history: dict[str, list[float]] = {}
    for name, samples in raw.items():
        if not isinstance(name, str) or not name or not isinstance(samples, list):
            continue
        valid = [
            round(float(x), 3)
            for x in samples
            if isinstance(x, int | float)
            and not isinstance(x, bool)
            and math.isfinite(x)
            and 0.0 <= x <= MAX_SAMPLE_S
        ][-HISTORY_WINDOW:]
        if valid:
            history[name] = valid
    return history


def overlay_history(
    base: Mapping[str, float],
    history: Mapping[str, Sequence[float]],
    files: Iterable[str] | None = None,
) -> dict[str, float]:
    allowed = set(files) if files is not None else None
    merged = {
        name: float(seconds) for name, seconds in base.items() if allowed is None or name in allowed
    }
    for name, samples in history.items():
        if samples and (allowed is None or name in allowed):
            merged[name] = round(float(statistics.median(samples)), 1)
    return merged


def merge_history(
    history: Mapping[str, Sequence[float]],
    measured: Mapping[str, float],
    *,
    valid_files: Iterable[str] | None = None,
    window: int = HISTORY_WINDOW,
) -> dict[str, list[float]]:
    allowed = set(valid_files) if valid_files is not None else None
    updated: dict[str, list[float]] = {}
    for name, samples in history.items():
        if allowed is not None and name not in allowed:
            continue
        kept = [
            round(float(x), 3)
            for x in samples
            if isinstance(x, int | float)
            and not isinstance(x, bool)
            and math.isfinite(x)
            and 0.0 <= x <= MAX_SAMPLE_S
        ][-window:]
        if kept:
            updated[name] = kept
    fresh_keys: set[str] = set()
    for name, seconds in measured.items():
        if allowed is not None and name not in allowed:
            continue
        if (
            isinstance(seconds, int | float)
            and not isinstance(seconds, bool)
            and math.isfinite(seconds)
            and 0.0 <= seconds <= MAX_SAMPLE_S
        ):
            prior = updated.get(name, [])
            tail = prior[-(window - 1) :] if window > 1 else []
            updated[name] = [*tail, round(float(seconds), 3)]
            fresh_keys.add(name)
    if allowed is None and len(updated) > MAX_HISTORY_FILES:
        budget = max(0, MAX_HISTORY_FILES - len(fresh_keys))
        retained = fresh_keys | set(sorted(updated.keys() - fresh_keys)[:budget])
        updated = {name: updated[name] for name in retained}
    return dict(sorted(updated.items()))


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(encoded)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                os.unlink(tmp_path)


def update_history_cache(
    cache_path: Path,
    measured: Mapping[str, float],
    *,
    valid_files: Iterable[str] | None = None,
) -> dict[str, list[float]]:
    if not measured:
        return load_history(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_path.with_name(f".{cache_path.name}.lock")
    with lock_path.open("a+b") as lock_handle:
        if fcntl is not None:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            current = load_history(cache_path)
            updated = merge_history(current, measured, valid_files=valid_files)
            write_json_atomic(cache_path, updated)
            return updated
        finally:
            if fcntl is not None:
                with suppress(OSError):
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _expand_junit_runs(groups: Sequence[Sequence[Path]]) -> list[list[Path]]:
    buckets: dict[tuple[int, Path], set[Path]] = {}
    for group_idx, paths in enumerate(groups):
        for path in paths:
            for report in path.glob("*.xml") if path.is_dir() else (path,):
                resolved = report.resolve()
                buckets.setdefault((group_idx, resolved.parent), set()).add(resolved)
    return [sorted(bucket) for bucket in buckets.values()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junit", nargs="+", action="append", type=Path, default=[])
    parser.add_argument("--history", type=Path, default=None)
    parser.add_argument("--write-history", type=Path, default=None)
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--scope", choices=SCOPES, default="all")
    args = parser.parse_args(argv)
    if not args.junit and args.history is None:
        parser.error("provide --junit, --history, or both")

    files = suite_files(ROOT, TESTPATHS, PYTHON_FILES, scope=args.scope)
    base_path = args.base if args.base is not None else SHARD_WEIGHTS_PATH
    base = load_weights(base_path) if (args.base is not None or base_path.is_file()) else {}
    history = load_history(args.history) if args.history is not None else {}
    if args.junit:
        parsed_runs = 0
        for group in _expand_junit_runs(args.junit):
            clean, failed, parsed = junit_report_timings(group)
            if not parsed or (not clean and not failed):
                continue
            parsed_runs += 1
            run_measured = {name: clean[name] for name in clean if name not in failed}
            history = merge_history(history, run_measured, valid_files=files)
        if parsed_runs == 0:
            print("no valid JUnit testcase timings found", file=sys.stderr)
            return 1
    if args.write_history is not None:
        write_json_atomic(args.write_history, merge_history(history, {}, valid_files=files))
    weights = overlay_history(base, history, files)

    if args.output is not None:
        write_json_atomic(args.output, weights)
    else:
        sys.stdout.write(json.dumps(weights, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
