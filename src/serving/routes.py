"""Flask blueprint for the dashboard and prediction API."""

import hashlib
import os
import time
import traceback
from contextlib import suppress

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template, request, send_file

from src.artifacts import snapshot_runtime, upcoming
from src.artifacts.position_metadata import POSITION_INFO
from src.artifacts.snapshot_state import current_cache, current_state
from src.config import TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from src.contracts import upcoming_status
from src.contracts.feature_names import WEATHER_FEATURES_ALL
from src.contracts.serialization import (
    _MODEL_PRED_PREFIXES,
    _ROW_PRED_PREFIXES,
    _actual_col,
    _pred_col,
    _records_to_player_rows,
    _round_or_none,
    _safe_num,
    _safe_str,
    _validate_scoring,
)
from src.contracts.target_units import TARGET_UNITS
from src.serving import benchmark_history, season_accuracy, timeline
from src.serving.state import core
from src.serving.wiki import WIKI_DOCS, _render_wiki_doc
from src.shared.registry import ALL_POSITIONS, _position_config

app = Blueprint("main", __name__)

# Sortable keys for /api/predictions: the realized total ("actual"), the week, and
# every model/expert prediction column. Derived from the canonical prefix tuple so
# a new model flows through without editing this whitelist (#498).
_SORTABLE_PRED_KEYS = {"actual", "week", *(f"{prefix}_pred" for prefix in _ROW_PRED_PREFIXES)}


@app.route("/")
def index():
    return render_template("index.html")


def _public_service_host() -> str:
    return os.environ.get("FF_SERVICE_HOST", "").strip() or request.host or "fantasy.example.com"


@app.route("/privacy")
def privacy():
    return render_template("privacy.html", service_host=_public_service_host())


@app.route("/support")
def support():
    issues_url = f"https://github.com/{benchmark_history._BENCHMARK_REPO_SLUG}/issues"
    return render_template(
        "support.html",
        service_host=_public_service_host(),
        issues_url=issues_url,
    )


@app.route("/favicon.ico")
def favicon():
    """Serve the SVG favicon for clients that request /favicon.ico directly.

    The ``<link rel="icon" type="image/svg+xml">`` in index.html covers
    HTML-parsing browsers; this route keeps the auto-requested /favicon.ico from
    404-ing for everything else. All current major browsers render an SVG served
    here.
    """
    resp = send_file(
        os.path.join(current_app.static_folder, "favicon.svg"), mimetype="image/svg+xml"
    )
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


def _results_for_position(position, scoring):
    """Results rows for ``position`` ("ALL" → all positions).

    A single position triggers its lazy per-position load and slices the shared
    ``_cache["results"]``; "ALL" returns the full multi-position frame. Used by
    /api/predictions.
    """
    if position != "ALL":
        core._ensure_position_loaded(position)
        df = current_cache()["results"]
        return df[df["position"] == position]
    results, _ = core._get_data(scoring)
    return results


@app.route("/api/predictions")
def api_predictions():
    position = request.args.get("position", "ALL")
    week = request.args.get("week", "ALL")
    search = request.args.get("search", "").strip().lower()
    sort_by = request.args.get("sort", "fantasy_points")
    order = request.args.get("order", "desc")
    scoring = _validate_scoring(request.args.get("scoring", "ppr"))
    if position != "ALL" and position not in POSITION_INFO:
        return jsonify({"error": f"Unknown position: {position}"}), 400

    df = _results_for_position(position, scoring)
    if week != "ALL":
        try:
            df = df[df["week"] == int(week)]
        except (ValueError, TypeError):
            return jsonify({"error": f"Invalid week: {week}"}), 400
    if search:
        df = df[df["player_display_name"].str.lower().str.contains(search, na=False, regex=False)]

    rows = _records_to_player_rows(df, scoring=scoring)

    reverse = order == "desc"
    # The legacy "fantasy_points" key and unknown sort keys both mean "actual".
    if sort_by not in _SORTABLE_PRED_KEYS:
        sort_by = "actual"
    rows.sort(key=lambda x: x.get(sort_by) or 0, reverse=reverse)

    return jsonify(
        {
            "players": rows,
            "total": len(rows),
            "scoring": scoring,
            # Banner rendering lives in frontend/src/views/SeasonLeaders.jsx;
            # snapshot_runtime._degraded_positions supplies the unavailable positions.
            "degraded_positions": snapshot_runtime._degraded_positions(),
        }
    )


@app.route("/api/snapshot")
def api_snapshot():
    """Serve verified bytes from the request's captured generation without inference."""
    payload, generation = core._snapshot_response_bytes()
    if payload is None:
        return jsonify({"error": "snapshot not available"}), 404
    from flask import Response

    response = Response(payload, mimetype="application/json")
    response.set_etag(hashlib.sha256(payload).hexdigest())
    response.headers["Cache-Control"] = "no-cache"
    if generation is not None:
        response.headers["X-FFP-Snapshot-Generation"] = generation
    return response.make_conditional(request)


@app.route("/api/upcoming_week")
def api_upcoming_week():
    """Serve the precomputed next-week projections artifact straight off disk.

    Offline builders publish the artifact. Workers only download it. Missing
    artifact (never primed) -> 503 ``warming``; an offseason / no-slate artifact
    carries ``{"available": false}`` and is served 200. The frontend filters
    scoring / position / search client-side, mirroring ``/api/snapshot``.
    """
    payload = upcoming.read_cached_artifact()
    if not isinstance(payload, dict):
        return jsonify({"status": "warming"}), 503
    # Freshness ages even when the file/ETag does not change. Re-downloading an
    # old S3 object must never make it fresh. Retain the last-good predictions
    # with explicit status so clients can inspect them during an outage.
    payload["freshness"] = upcoming_status.freshness(payload)
    payload.setdefault("data_quality", upcoming_status.data_quality(payload.get("sources", {})))
    resp = jsonify(payload)
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/api/metrics")
def api_metrics():
    scoring = _validate_scoring(request.args.get("scoring", "ppr"))
    _, metrics = core._get_data(scoring)
    return jsonify(metrics)


@app.route("/api/weeks")
def api_weeks():
    core._ensure_base_data()
    results = current_cache()["results"]
    weeks = sorted(results["week"].unique().tolist())
    return jsonify({"weeks": [int(w) for w in weeks]})


@app.route("/api/teams")
def api_teams():
    core._ensure_base_data()
    results = current_cache()["results"]
    teams = sorted(t for t in results["recent_team"].dropna().unique().tolist() if t)
    return jsonify({"teams": [str(t) for t in teams]})


@app.route("/api/player/<player_id>")
def api_player(player_id):
    scoring = _validate_scoring(request.args.get("scoring", "ppr"))
    core._ensure_base_data()
    results = current_cache()["results"]
    match = results[results["player_id"] == player_id]
    if match.empty:
        return jsonify({"error": "Player not found"}), 404
    core._ensure_position_loaded(match.iloc[0]["position"])
    results = current_cache()["results"]
    df = results[results["player_id"] == player_id].sort_values("week")

    info = df.iloc[0]
    actual_col = _actual_col(scoring)
    pred_cols = {prefix: _pred_col(prefix, scoring) for prefix in _ROW_PRED_PREFIXES}
    weekly_cols = [c for c in ("week", actual_col, *pred_cols.values()) if c in df.columns]
    weekly = [
        {
            "week": int(r["week"]),
            "actual": _round_or_none(r.get(actual_col)),
            **{f"{prefix}_pred": _safe_num(r.get(column)) for prefix, column in pred_cols.items()},
        }
        for r in df[weekly_cols].to_dict(orient="records")
    ]

    return jsonify(
        {
            "player_id": player_id,
            "name": _safe_str(info["player_display_name"]),
            "position": _safe_str(info["position"]),
            "team": _safe_str(info["recent_team"]),
            "headshot": _safe_str(info.get("headshot_url", "")),
            "weekly": weekly,
            "season_avg": _safe_num(round(df[actual_col].mean(), 2)),
            "season_total": _safe_num(round(df[actual_col].sum(), 2)),
            "scoring": scoring,
        }
    )


@app.route("/api/predictions/breakdown")
def api_predictions_breakdown():
    """Per-stat breakdown for one player-week: each model's predicted raw stats
    plus the actual, for the expandable row in the predictions tab.

    Raw stats (yards / TDs / receptions / PA / YA / ...) are
    scoring-format-invariant, so this endpoint takes no ``scoring`` param and the
    sub-table is identical across PPR / half / standard. Columns are persisted by
    ``_apply_position_models`` (``pred_{model}_{t}`` / ``actual_{t}``); a model
    with no value for any target (a position whose model failed to load) is
    reported in ``unavailable_models``. A stale on-disk snapshot predating these columns
    degrades to ``{"components": [], "unavailable": true}`` rather than erroring.
    """
    player_id = request.args.get("player_id", "")
    week_arg = request.args.get("week", "")
    if not player_id:
        return jsonify({"error": "player_id required"}), 400
    try:
        week = int(week_arg)
    except (ValueError, TypeError):
        return jsonify({"error": f"Invalid week: {week_arg}"}), 400

    core._ensure_base_data()
    df = current_cache()["results"]
    match = df[(df["player_id"] == player_id) & (df["week"] == week)]
    if match.empty:
        return jsonify({"error": "Player/week not found"}), 404
    position = _safe_str(match.iloc[0]["position"])
    if position not in POSITION_INFO:
        return jsonify({"error": f"Unknown position: {position}"}), 400

    # Ensure the position's models have run so the per-target columns are
    # populated (mirrors api_player). No-op on a disk-hydrated container.
    core._ensure_position_loaded(position)
    df = current_cache()["results"]
    match = df[(df["player_id"] == player_id) & (df["week"] == week)]
    if match.empty:
        return jsonify({"error": "Player/week not found"}), 404
    r = match.iloc[0]
    cols = df.columns
    target_infos = POSITION_INFO[position]["targets"]

    # Stale-snapshot guard: if not one per-target column exists, the cache
    # predates this feature — report degraded rather than all-empty cells.
    has_components = any(
        f"actual_{t['key']}" in cols
        or any(f"pred_{prefix}_{t['key']}" in cols for prefix in _MODEL_PRED_PREFIXES)
        for t in target_infos
    )
    components = []
    if has_components:
        for target in target_infos:
            key = target["key"]
            components.append(
                {
                    "key": key,
                    "label": target["label"],
                    "unit": TARGET_UNITS.get(key, ""),
                    "actual": _safe_num(r.get(f"actual_{key}")),
                    **{
                        prefix: _safe_num(r.get(f"pred_{prefix}_{key}"))
                        for prefix in _MODEL_PRED_PREFIXES
                    },
                }
            )

    # A model is unavailable if it has no value for any target (a position whose
    # model failed to load).
    unavailable = [
        prefix for prefix in _MODEL_PRED_PREFIXES if all(c.get(prefix) is None for c in components)
    ]

    return jsonify(
        {
            "player_id": player_id,
            "week": week,
            "position": position,
            "components": components,
            "unavailable_models": unavailable,
            "unavailable": not has_components,
        }
    )


@app.route("/api/weekly_accuracy")
def api_weekly_accuracy():
    scoring = _validate_scoring(request.args.get("scoring", "ppr"))
    results, _ = core._get_data(scoring)
    actual = results[_actual_col(scoring)].values
    # Group only the error columns. A missing prediction is excluded from
    # that model's weekly mean and an all-missing group serializes as null.
    errors = pd.DataFrame(
        {
            f"{model}_mae": np.abs(actual - results[_pred_col(model, scoring)].values)
            for model in _MODEL_PRED_PREFIXES
        }
    )
    weekly = errors.groupby(results["week"].values).mean().round(3)
    return jsonify(
        {
            "weeks": [int(w) for w in weekly.index],
            **{
                key: [None if pd.isna(value) else float(value) for value in values]
                for key, values in weekly.items()
            },
            "scoring": scoring,
        }
    )


@app.route("/api/season_accuracy")
def api_season_accuracy():
    """Grade the published 2026 feed offline; serve only the resulting report."""
    scoring = _validate_scoring(request.args.get("scoring", "ppr"))
    cache = current_app.extensions.setdefault("season_accuracy", season_accuracy.ReportCache())
    report = cache.get(scoring)
    if report is None:
        return jsonify({"error": "Season tracker is temporarily unavailable"}), 503
    response = jsonify(report)
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.route("/api/timeline")
def api_timeline():
    """Matched weekly per-model records plus the committed release changelog."""
    scoring = _validate_scoring(request.args.get("scoring", "ppr"))
    group = request.args.get("group", "offense")
    if group not in timeline.TIMELINE_GROUPS:
        return jsonify({"error": f"Invalid comparison group: {group}"}), 400
    season = request.args.get("season")
    if season is not None:
        try:
            season = int(season)
        except ValueError:
            return jsonify({"error": f"Invalid season: {season}"}), 400
    payload = timeline.compute_timeline(scoring, group, season)
    payload["releases"] = timeline.load_release_changelog()
    return jsonify(payload)


@app.route("/api/position_details")
def api_position_details():
    scoring = _validate_scoring(request.args.get("scoring", "ppr"))
    core._get_data(scoring)  # ensure cache is populated
    details = current_cache().get("position_details", {})
    result = {}
    for pos in ALL_POSITIONS:
        info = dict(POSITION_INFO[pos])
        pos_details = dict(details.get(pos, {}))
        # Swap target_metrics["total"] for the format-specific cached row.
        # Per-target raw-stat MAE is format-invariant and is left untouched.
        target_metrics = dict(pos_details.get("target_metrics", {}))
        total_by_format = target_metrics.pop("total_by_format", {}) or {}
        if total_by_format:
            target_metrics["total"] = total_by_format.get(scoring, target_metrics.get("total", {}))
        if target_metrics:
            pos_details["target_metrics"] = target_metrics
        info.update(pos_details)
        result[pos] = info
    return jsonify(result)


def _categorize_features(features):
    """Bucket feature names into human-readable categories by prefix."""
    weather_set = set(WEATHER_FEATURES_ALL) | {"game_wind", "game_temp"}
    categories = {
        "rolling": [],
        "prior_season": [],
        "ewma": [],
        "trend": [],
        "share": [],
        "matchup": [],
        "defense": [],
        "weather_vegas": [],
        "contextual": [],
        "other": [],
    }
    contextual_set = {
        "is_home",
        "week",
        "is_returning_from_absence",
        "days_rest",
        "practice_status",
        "game_status",
        "depth_chart_rank",
        "rest_days",
        "div_game",
        "spread_line",
    }
    for f in features:
        if f in weather_set:
            categories["weather_vegas"].append(f)
        elif f.startswith("rolling_"):
            categories["rolling"].append(f)
        elif f.startswith("prior_season_"):
            categories["prior_season"].append(f)
        elif f.startswith("ewma_"):
            categories["ewma"].append(f)
        elif f.startswith("trend_") or f.endswith("_trend"):
            categories["trend"].append(f)
        elif "share" in f or "hhi" in f:
            categories["share"].append(f)
        elif f.startswith("opp_def_") or (f.startswith("opp_") and "def" in f):
            categories["defense"].append(f)
        elif f.startswith("opp_") or f.endswith("_rank_vs_pos"):
            categories["matchup"].append(f)
        elif f in contextual_set:
            categories["contextual"].append(f)
        else:
            categories["other"].append(f)
    return {k: v for k, v in categories.items() if v}


def _position_arch_payload(pc, include_features, attn_history=None):
    """Build the per-position JSON payload for /api/model_architecture.

    ``pc`` is the position's :class:`~src.shared.position_config.PositionConfig`;
    ``include_features`` may be a categorized dict (QB/RB/WR/TE) or a flat list
    (K/DST contextual); either shape is normalized to categorized groups.
    """
    scheduler = pc.scheduler_type or "unknown"
    if scheduler == "cosine_warm_restarts":
        scheduler_str = (
            f"CosineAnnealingWarmRestarts(T0={pc.cosine_t0}, T_mult={pc.cosine_t_mult}, "
            f"eta_min={pc.cosine_eta_min})"
        )
    elif scheduler == "onecycle":
        scheduler_str = (
            f"OneCycleLR(max_lr={pc.onecycle_max_lr}, pct_start={pc.onecycle_pct_start})"
        )
        # The attention NN can train at a distinct max_lr (e.g. K) via the
        # ``attn_`` scheduler prefix; the base string above only shows the dense
        # NN's, so surface the attention override when it differs (#845).
        attn_max_lr = getattr(pc, "attn_onecycle_max_lr", None)
        if pc.train_attention_nn and attn_max_lr is not None and attn_max_lr != pc.onecycle_max_lr:
            scheduler_str += f" · attention NN: OneCycleLR(max_lr={attn_max_lr})"
    elif scheduler == "plateau":
        scheduler_str = "ReduceLROnPlateau"
    else:
        scheduler_str = str(scheduler)

    specific = pc.specific_features

    # Normalize feature groupings
    if isinstance(include_features, dict):
        grouped = {k: list(v) for k, v in include_features.items() if v}
        # Ensure position-specific features surface even if not keyed in dict
        if "specific" not in grouped and specific:
            grouped["specific"] = list(specific)
        flat_features = [f for group in grouped.values() for f in group]
    else:
        flat = list(include_features or [])
        grouped = {"specific": list(specific or [])}
        grouped.update(_categorize_features(flat))
        flat_features = list(specific or []) + flat

    payload = {
        "targets": list(pc.targets),
        "backbone_layers": list(pc.nn_backbone_layers),
        "head_hidden": pc.nn_head_hidden,
        "head_hidden_overrides": dict(pc.nn_head_hidden_overrides or {}),
        "dropout": pc.nn_dropout,
        "lr": pc.nn_lr,
        "weight_decay": pc.nn_weight_decay,
        "batch_size": pc.nn_batch_size,
        "epochs": pc.nn_epochs,
        "patience": pc.nn_patience,
        "scheduler": scheduler_str,
        "attention_enabled": bool(pc.train_attention_nn),
        "lightgbm_enabled": bool(pc.train_lightgbm),
        "feature_count": len(flat_features),
        "features": grouped,
    }
    if attn_history:
        payload["features"]["attention_history"] = list(attn_history)
    return payload


@app.route("/api/model_architecture")
def api_model_architecture():
    cache = current_cache()
    model_metadata = cache.get("model_metadata", {})
    model_ids = cache.get("model_bundle_ids", {})
    torch_versions = set()
    positions = {}
    for pos in ALL_POSITIONS:
        pc = _position_config(pos)
        features = pc.contextual_features if pos in ("K", "DST") else pc.include_features
        positions[pos] = _position_arch_payload(pc, features, pc.attn_history_stats)
        payload = positions[pos]
        families = {
            family: metadata
            for family, metadata in model_metadata.get(pos, {}).items()
            if metadata.get("status") == "available"
            and metadata.get("bundle_id") == model_ids.get(pos, {}).get(family)
        }
        payload["metadata_source"] = "bundle" if families else "config_fallback"
        payload["models"] = families
        if not families:
            payload["metadata_note"] = "Configured recipe; served bundle metadata is unavailable."
            continue
        primary = next(
            family for family in ("nn", "attn_nn", "ridge", "lgbm") if family in families
        )
        payload["metadata_family"] = primary
        payload["metadata_note"] = (
            f"Recorded {primary} bundle; family-specific inputs are listed below."
        )
        descriptor = families[primary]
        inputs = descriptor.get("inputs") or {}
        architecture = descriptor.get("architecture") or {}
        kwargs = architecture.get("kwargs") or {}
        options = descriptor.get("training_options") or {}
        prefix = "attn_" if primary == "attn_nn" else "nn_"
        features = list(inputs.get("features", []))
        payload.update(
            targets=list(inputs.get("targets", [])),
            backbone_layers=list(kwargs.get("backbone_layers", [])),
            head_hidden=kwargs.get("head_hidden"),
            head_hidden_overrides=kwargs.get("head_hidden_overrides") or {},
            dropout=kwargs.get("dropout"),
            scheduler=(options.get("scheduler_type") or "Not recorded")
            if primary in {"nn", "attn_nn"}
            else "Not applicable",
            attention_enabled="attn_nn" in model_ids.get(pos, {}),
            lightgbm_enabled="lgbm" in model_ids.get(pos, {}),
            feature_count=len(features),
            features=_categorize_features(features),
        )
        for option in ("lr", "weight_decay", "batch_size", "epochs", "patience"):
            payload[option] = options.get(prefix + option) if primary in {"nn", "attn_nn"} else None
        for metadata in families.values():
            version = (metadata.get("provenance") or {}).get("dependencies", {}).get("torch")
            if version:
                torch_versions.add(version)
        attention = families.get("attn_nn", {}).get("inputs") or {}
        for source, group in (
            ("features", "attention_static"),
            ("history", "attention_history"),
            ("opponent_history", "opponent_history"),
            ("kicks", "kick_history"),
        ):
            if attention.get(source):
                payload["features"][group] = list(attention[source])
    return jsonify(
        {
            "overview": {
                "framework": "PyTorch " + ", ".join(sorted(torch_versions)) + " (served bundles)"
                if torch_versions
                else "PyTorch (served version not recorded)",
                "device": "Execution device is selected by the runner; bundle weights are portable",
                "data_splits": (
                    f"Configured: Train {min(TRAIN_SEASONS)}-{max(TRAIN_SEASONS)}, "
                    f"Val {', '.join(map(str, VAL_SEASONS))}, "
                    f"Test {', '.join(map(str, TEST_SEASONS))} "
                    "(K uses 2015+)"
                ),
                "ensemble": [
                    "Season-average baseline",
                    "Ridge multi-target",
                    "MultiHeadNet (dense)",
                    "MultiHeadNetWithHistory (attention)",
                    "LightGBM",
                ],
            },
            "training_loop": {
                "optimizer": "AdamW",
                "loss": "MultiTargetLoss: per-head MSE (yards/points; all K heads; DST's common counts), Poisson NLL (skill-position TD/INT/fumble counts + DST's four rare counts) or hurdle NegBin (RB/WR/TE receptions on the attention NN; dense NN falls back to Huber) + optional BCE on TD gate",
                "gradient_clip": "clip_grad_norm_(max_norm=1.0)",
                "feature_scaling": "Training-fitted feature scaling, bounded to [-4, 4]",
                "early_stopping": "Best loss-weighted val MAE state restored when training stops (patience or epoch budget)",
                "checkpoint": "Best state_dict kept in memory, saved as .pt",
            },
            "positions": positions,
        }
    )


@app.route("/api/wiki/index")
def api_wiki_index():
    return jsonify(
        [
            {"slug": slug, "name": meta["name"], "group": meta["group"]}
            for slug, meta in WIKI_DOCS.items()
        ]
    )


@app.route("/api/wiki/<slug>")
def api_wiki_page(slug):
    if slug not in WIKI_DOCS:
        return jsonify({"error": "Unknown doc"}), 404
    meta = WIKI_DOCS[slug]
    html = _render_wiki_doc(slug)
    return jsonify({"slug": slug, "name": meta["name"], "group": meta["group"], "html": html})


@app.route("/api/comparison")
def api_comparison():
    """Compare shared projected components on identical regular-season player-weeks."""
    results = None
    try:
        core._ensure_metrics()
        with current_state().cache_lock:
            cache = current_cache()
            published = cache.get("comparison_snapshot")
            results = cache.get("results")
        if published is not None:
            return jsonify(published)
    except Exception:
        traceback.print_exc()
    # Pre-generation caches and explicit local runtime inference remain readable.
    # New published snapshots always carry the precomputed comparison, so their
    # request path never reads raw reference files or reruns cohort evaluation.
    if not current_app.config["ALLOW_RUNTIME_INFERENCE"]:
        return jsonify({"error": "Comparison snapshot is warming"}), 503
    from src.prediction.comparison_snapshot import build_comparison_snapshot

    return jsonify(build_comparison_snapshot(results))


@app.route("/api/benchmark_history")
def api_benchmark_history():
    """Return newest-first synced benchmark rows and their display metadata."""
    return jsonify(
        {
            "repo_slug": benchmark_history._BENCHMARK_REPO_SLUG,
            "rows": benchmark_history._load_benchmark_history_rows(),
            "target_labels": benchmark_history._TARGET_LABELS,
            "target_units": TARGET_UNITS,
        }
    )


@app.route("/health")
def health():
    """ALB liveness stays green during cold start and partial outages.

    Errors without a usable position signal failure. During mixed rollouts
    readiness=1 switches new images to the stricter artifact probe (ADR-0027).
    """
    if request.args.get("readiness") == "1":
        return ready()
    cache = current_cache()
    loaded = set(cache.get("positions_loaded") or ())
    # Keep original diagnostics in the owned cache/logs. Public probes expose
    # availability without paths, provider URLs or exception implementation text.
    errors = {
        key: "Position or model initialization failed"
        for key in list(cache.get("position_load_errors") or {})
    }
    base_error = bool(cache.get("base_load_error"))
    if errors or base_error:
        payload = {"status": "degraded" if loaded else "unhealthy", "position_load_errors": errors}
        if loaded:
            payload["positions_loaded"] = sorted(loaded)
        if base_error:
            payload["base_load_error"] = "Shared data initialization failed"
        return jsonify(payload), 200 if loaded else 503
    return jsonify({"status": "ok"})


@app.route("/warm")
def warm():
    """Hydrate the published generation, or run inference in local mode."""
    t0 = time.time()
    core._ensure_metrics()
    elapsed = round(time.time() - t0, 3)
    cache = current_cache()
    fingerprint = cache.get("snapshot_generation")
    if fingerprint is None:
        fingerprint, _ = core._compute_models_fingerprint()
    return jsonify(
        {
            "status": "ok",
            "fingerprint": fingerprint[:12],
            # ``_ensure_metrics`` populates ``results`` on every success path
            # (hydrate or compute), same guarantee ``/api/predictions`` relies
            # on. ``positions_loaded`` uses the defensive read ``/health`` uses.
            "rows": int(len(cache["results"])),
            "positions_loaded": sorted(cache.get("positions_loaded") or set()),
            "degraded_positions": snapshot_runtime._degraded_positions(),
            "elapsed_s": elapsed,
        }
    )


@app.route("/ready")
def ready():
    """Readiness is a completed artifact generation, never a model computation."""
    owner = current_state()
    if owner.snapshots.current() is None:
        with owner.cache_lock, suppress(OSError, ValueError):
            core._try_hydrate_from_disk()
    snapshot = owner.snapshots.current()
    if snapshot is None:
        return jsonify({"status": "warming"}), 503
    return jsonify({"status": "ready", "generation": snapshot.generation})
