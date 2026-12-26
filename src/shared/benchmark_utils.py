"""Shared helpers for local (benchmark.py) and AWS Batch (src/batch/benchmark.py)
benchmark scripts. Consolidates summary-row construction, comparison-table
printing, git-hash capture, and history append.
"""

import datetime
import json
import os
import subprocess

from src.contracts.api import MODEL_SOURCES


def utc_now_iso() -> str:
    """ISO8601 UTC timestamp with seconds precision (no timezone marker).

    Used as the timestamp prefix in run_ids so local benchmarks and CI runs
    sort consistently regardless of the operator's local timezone. The
    marker is omitted to keep the format identical to existing migrated
    filenames (which were unmarked but already produced under UTC by CI).
    """
    return datetime.datetime.now(datetime.UTC).replace(tzinfo=None).isoformat(timespec="seconds")


def get_git_hash(repo_root=None) -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def run_filename(run_entry: dict) -> str:
    # Colons in ISO timestamps are kept inside JSON bodies but stripped from
    # filenames so the directory plays nicely with shell globs and `find`.
    stem = run_entry.get("run_id") or run_entry.get("timestamp") or "run"
    return stem.replace(":", "-") + ".json"


def append_to_history(
    history_dir: str,
    run_entry: dict,
    *,
    pr_number: int | None = None,
) -> str:
    """Record one run by writing a standalone JSON file under ``history_dir``.

    Each run lives in its own ``{run_id}.json`` file (with ``:`` sanitized to
    ``-``) so the history can grow indefinitely without bloating a single
    file. Writes go through ``{path}.tmp`` + ``os.replace`` for crash safety.

    Returns the written path so callers can hand it to
    ``print_history_comparison`` as ``exclude_path`` — that avoids inferring
    "the just-written run" from filename sort order, which is fragile under
    clock skew or mixed timezones.

    ``pr_number`` (when supplied by CI) is recorded as a top-level field so
    the serving UI can deep-link rows to GitHub. Old files without the field
    are read as ``None`` — backward compatible.
    """
    os.makedirs(history_dir, exist_ok=True)
    if pr_number is not None:
        run_entry = {**run_entry, "pr_number": int(pr_number)}
    path = os.path.join(history_dir, run_filename(run_entry))
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(run_entry, f, indent=2, default=_json_default)
    os.replace(tmp, path)
    print(f"Run written to {path}")
    return path


def _json_default(obj):
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def model_selection(result: dict, model: str):
    """Use serialized selection provenance or recover it from local NN history."""
    selection = result.get(f"{model}_selection")
    if selection is None and model in ("nn", "attn_nn"):
        history = "history" if model == "nn" else "attn_history"
        selection = (result.get(history) or {}).get("checkpoint_selection")
    return selection


def _scores(metrics: dict) -> dict:
    # Dry runs and historical records can lack RMSE. Preserve missingness.
    scores = {"mae": round(metrics["mae"], 3), "r2": round(metrics["r2"], 3)}
    if metrics.get("rmse") is not None:
        scores["rmse"] = round(metrics["rmse"], 3)
    return scores


def _per_target(metrics: dict) -> dict:
    return {target: _scores(values) for target, values in metrics.items() if target != "total"}


def _top12_value(result: dict, ranking_key: str) -> float | None:
    """``season_avg_hit_rate`` rounded to 3 dp, or ``None`` when ``result``
    carries no ranking block under ``ranking_key``.

    ``None`` (JSON ``null``) instead of a silent ``0``: the Batch split
    nn/cpu/merge path returned pipeline results without ``*_ranking`` from the
    2026-06-11 BATCH_SPLIT_ACTIVE flip (ADR-0019) until the ranking attach in
    ``src/shared/pipeline.py``'s short-circuit, and the old ``0`` default made
    every merged history row look like a real 0.000 hit rate for a month. A
    missing ranking must be visibly missing.
    """
    rate = (result.get(ranking_key) or {}).get("season_avg_hit_rate")
    return None if rate is None else round(rate, 3)


def _attach_cohort_metrics(summary: dict) -> None:
    """Retain shared-component coverage and signed errors across local and Batch runs.

    Older Batch entries may have no observation counts. A missing count cannot
    be inferred from the number of test rows because truth may be unavailable.
    """
    from src.contracts.api import SERVED_MODEL
    from src.evaluation import MODELS

    summary["served_model"] = SERVED_MODEL[summary["position"]]
    cohorts = summary["cohorts"]
    observed = cohorts.get("all", {})
    summary["shared_actual_basis"] = observed.get("actual_basis")
    ranked = cohorts.get("weekly_actual_top24", {}).get("models", {})
    for model, column in MODELS.items():
        prefix = column.removeprefix("pred_").removesuffix("_total")
        if f"{prefix}_mae" not in summary:
            continue
        paired = observed.get("models", {}).get(model, {})
        for key in ("n", "n_weeks", "missing"):
            summary[f"{prefix}_{key}"] = paired.get(key)
        # Flat history fields preserve the legacy configured-target metrics.
        # D/ST omits the points-allowed tier from the shared-component report.
        for key in ("mae", "rmse", "bias", "r2"):
            summary[f"{prefix}_shared_{key}"] = paired.get(key)
        summary[f"{prefix}_top24_lineup_regret"] = ranked.get(model, {}).get("lineup_regret")


def summarize_pipeline_result(position: str, result: dict) -> dict:
    """Extract a flat summary row from a position pipeline result dict.

    Used by both local (benchmark.py with in-memory result) and AWS Batch
    (src/batch/benchmark.py with parsed benchmark_metrics.json) — the nested shape
    is identical.
    """
    summary = {
        "position": position,
        "nn_wins_mae": result["nn_metrics"]["total"]["mae"]
        < result["ridge_metrics"]["total"]["mae"],
    }
    for model in MODEL_SOURCES:
        selection = model_selection(result, model)
        if selection is not None:
            summary[f"{model}_selection"] = selection
        if f"{model}_metrics" not in result:
            continue
        metrics = result[f"{model}_metrics"]
        for key, value in _scores(metrics["total"]).items():
            summary[f"{model}_{key}"] = value
        summary[f"{model}_per_target"] = _per_target(metrics)
        summary[f"{model}_top12"] = _top12_value(result, f"{model}_ranking")
    if "cv_metrics" in result:
        for model in ("ridge", "nn"):
            total = result["cv_metrics"][model]["total"]
            for stat in ("mae_mean", "mae_std"):
                summary[f"cv_{model}_{stat}"] = round(total[stat], 3)
        summary["best_cv_alphas"] = result["best_cv_alphas"]
    # EC2 path: src/batch/train.py writes these into benchmark_metrics.json so the
    # row appended by src/batch/benchmark.py --download-only carries timing. Local
    # benchmark.py sets elapsed_sec on the summary directly so these no-op for
    # it (result is the in-memory pipeline dict, not the parsed JSON file).
    if "elapsed_sec" in result:
        summary["elapsed_sec"] = result["elapsed_sec"]
    if "phase_seconds" in result:
        summary["phase_seconds"] = result["phase_seconds"]
    from src.shared.evaluation_cohorts import build_cohorts

    summary["cohorts"] = result.get("cohorts") or build_cohorts(position, result.get("test_df"))
    _attach_cohort_metrics(summary)
    from src.evaluation.records import record_for_result
    from src.shared.aggregate_targets import DST_TARGETS, K_TARGETS, POSITION_TARGET_MAP

    summary["evaluation_record"] = (
        result.get("evaluation_record")
        or record_for_result(
            position,
            result,
            cohorts=summary["cohorts"],
            actual_columns={**POSITION_TARGET_MAP, "K": K_TARGETS, "DST": DST_TARGETS}[position],
        ).to_dict()
    )
    return summary


def print_comparison_table(summaries: list, *, header: str, show_time: bool = True) -> None:
    """Print comparisons using one column order across positions and metrics."""
    labels = {"ridge": "Ridge", "nn": "NN", "attn_nn": "Attn", "lgbm": "LGBM"}
    models = [
        key
        for key in MODEL_SOURCES
        if key in ("ridge", "nn") or any(f"{key}_mae" in row for row in summaries)
    ]
    headings = "".join(f" {'Attn NN' if key == 'attn_nn' else labels[key]:>9}" for key in models)
    headings += f" {'Best':>9}"

    def score_cells(values, metric):
        available = {key: val for key, val in values.items() if isinstance(val, (int, float))}
        choose = min if metric == "mae" else max
        best = labels[choose(available, key=available.get)] if available else "—"
        # A missing Top-12 observation is distinct from a measured zero.
        missing = "—" if metric == "top12" else "nan"
        cells = "".join(
            f" {available[key]:>9.3f}" if key in available else f" {missing:>9}" for key in models
        )
        return f"{cells} {best:>9}"

    hdr = f"{'Pos':<5}{headings}"
    if show_time:
        hdr += f" {'Time':>8}"
    width = len(hdr)
    print(f"\n{'=' * width}")
    print(header)
    print("=" * width)
    for metric, title in (("mae", hdr), ("r2", "R-squared"), ("top12", "Top-12 Hit Rate")):
        if metric != "mae":
            print()
        print(title)
        print("-" * width)
        for row in summaries:
            values = {key: row.get(f"{key}_{metric}") for key in models}
            line = f"{row['position']:<5}{score_cells(values, metric)}"
            if show_time and metric == "mae":
                line += f" {row.get('elapsed_sec', 0):>7.0f}s"
            print(line)
        print("=" * width)

    pt_hdr = f"  {'Target':<20}{headings}"
    for metric, title in (("mae", "Per-Target MAE"), ("r2", "Per-Target R²")):
        print(f"\n{title}")
        print("=" * len(pt_hdr))
        for row in summaries:
            print(f"\n  {row['position']}")
            print(pt_hdr)
            print("  " + "-" * (len(pt_hdr) - 2))
            for target in row.get("nn_per_target", row.get("ridge_per_target", {})):
                values = {
                    key: row[f"{key}_per_target"][target][metric]
                    for key in models
                    if target in row.get(f"{key}_per_target", {})
                }
                print(f"  {target:<20}{score_cells(values, metric)}")
        print("=" * len(pt_hdr))

    if any("cv_ridge_mae_mean" in row for row in summaries):
        print(f"\n{'=' * 72}")
        print("Cross-Validation Metrics (mean +/- std across 4 folds)")
        print("=" * 72)
        print(f"{'Pos':<5} {'Ridge MAE':>20} {'NN MAE':>20} {'Best Alphas':>18}")
        print("-" * 66)
        for s in summaries:
            if "cv_ridge_mae_mean" in s:
                # Per-target alphas -> compact distinct-value summary (the column
                # used to format a single scalar, which broke after the
                # per-target rename).
                alphas = s.get("best_cv_alphas", {})
                if isinstance(alphas, dict) and alphas:
                    alpha_str = ",".join(f"{a:g}" for a in sorted(set(alphas.values())))
                else:
                    alpha_str = str(alphas)
                print(
                    f"{s['position']:<5} "
                    f"{s['cv_ridge_mae_mean']:>8.3f} +/- {s['cv_ridge_mae_std']:<6.3f} "
                    f"{s['cv_nn_mae_mean']:>8.3f} +/- {s['cv_nn_mae_std']:<6.3f} "
                    f"{alpha_str:>16}"
                )
        print("=" * 72)


def print_history_comparison(
    history_dir: str,
    summaries: list,
    *,
    exclude_path: str | None = None,
    last_n: int = 5,
) -> None:
    """Print per-position tables comparing the new run vs. the last N history runs.

    Reads every ``*.json`` file at the top level of ``history_dir`` (so any
    ``ablations/`` subdir is naturally excluded), filters to entries that
    recorded each position, and prints one table per position with timestamp,
    git hash, note, and MAE/top-12 columns. Filenames are ISO-timestamp-
    prefixed, so lexical sort orders display chronologically.

    ``exclude_path`` (typically the value returned by ``append_to_history``)
    drops the just-written run from the historical rows so it doesn't
    duplicate the explicit ``> NEW`` row built from ``summaries``. The
    comparison no longer infers "latest filename = new run", which broke
    when local-time and CI-UTC timestamps mixed.
    """
    if not os.path.isdir(history_dir):
        return
    exclude_filename = os.path.basename(exclude_path) if exclude_path else None
    files = sorted(
        f
        for f in os.listdir(history_dir)
        if f.endswith(".json")
        and f != exclude_filename
        and os.path.isfile(os.path.join(history_dir, f))
    )
    history = []
    for fn in files:
        path = os.path.join(history_dir, fn)
        try:
            with open(path) as f:
                history.append(json.load(f))
        except (json.JSONDecodeError, ValueError):
            print(f"(could not read {path} for comparison)")

    def _fmt(x):
        return f"{x:.3f}" if isinstance(x, (int, float)) else "  \u2014  "

    for new in summaries:
        pos = new["position"]
        rows = []
        for entry in history:
            for s in entry.get("results", []):
                if s.get("position") == pos:
                    rows.append(
                        (
                            entry.get("timestamp", "?")[:10],
                            entry.get("git_hash", "?"),
                            (entry.get("note") or "")[:38],
                            s,
                        )
                    )
                    break
        rows = rows[-last_n:]

        hdr = (
            f"{'Date':<11} {'Hash':<9} {'Note':<40} "
            f"{'Ridge':>7} {'NN':>7} {'Attn':>7} {'LGBM':>7} {'Top12':>7}"
        )
        print(f"\n{'=' * len(hdr)}")
        print(f"{pos} history (last {len(rows)} runs + this run)")
        print("=" * len(hdr))
        print(hdr)
        print("-" * len(hdr))
        for date, h, note, s in rows:
            print(
                f"{date:<11} {h:<9} {note:<40} "
                f"{_fmt(s.get('ridge_mae')):>7} {_fmt(s.get('nn_mae')):>7} "
                f"{_fmt(s.get('attn_nn_mae')):>7} {_fmt(s.get('lgbm_mae')):>7} "
                f"{_fmt(s.get('nn_top12')):>7}"
            )
        print(
            f"{'> NEW':<11} {'':<9} {'(this run)':<40} "
            f"{_fmt(new.get('ridge_mae')):>7} {_fmt(new.get('nn_mae')):>7} "
            f"{_fmt(new.get('attn_nn_mae')):>7} {_fmt(new.get('lgbm_mae')):>7} "
            f"{_fmt(new.get('nn_top12')):>7}"
        )
        print("=" * len(hdr))
