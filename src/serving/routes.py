"""Flask blueprint for the dashboard and prediction API."""

import hashlib
import os
import time
import traceback
import weakref
from contextlib import suppress

import numpy as np
import pandas as pd
from flask import Blueprint, abort, current_app, jsonify, render_template, request, send_file

from src.artifacts import snapshot_runtime, upcoming
from src.artifacts.position_metadata import POSITION_INFO
from src.artifacts.snapshot_state import (
    capture_published_snapshot,
    current_cache,
    current_snapshot,
    current_state,
)
from src.config import TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from src.contracts import upcoming_status
from src.contracts.feature_names import WEATHER_FEATURES_ALL
from src.contracts.serialization import (
    _MODEL_PRED_PREFIXES,
    _ROW_PRED_PREFIXES,
    _actual_col,
    _pred_col,
    _records_to_player_rows,
    _safe_num,
    _safe_str,
    _validate_scoring,
)
from src.contracts.target_units import TARGET_UNITS
from src.serving import benchmark_history, season_accuracy, timeline
from src.serving.state import core
from src.serving.wiki import WIKI_DOCS, _render_wiki_doc
from src.shared.registry import ALL_POSITIONS, position_config

app = Blueprint("main", __name__)

# Sortable keys for /api/predictions: the realized total ("actual"), the week, and
# every model/expert prediction column. Derived from the canonical prefix tuple so
# a new model flows through without editing this whitelist (#498).
_SORTABLE_PRED_KEYS = {"actual", "week", *(f"{prefix}_pred" for prefix in _ROW_PRED_PREFIXES)}


@app.route("/")
def index():
    return render_template(
        "index.html", rosters_enabled=current_app.extensions["ffp_rosters"].enabled
    )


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


def _scoring():
    return _validate_scoring(request.args.get("scoring"))


@app.route("/api/predictions")
def api_predictions():
    position = request.args.get("position", "ALL")
    week = request.args.get("week", "ALL")
    search = request.args.get("search", "").strip().lower()
    sort_by = request.args.get("sort", "actual")
    order = request.args.get("order", "desc")
    scoring = _scoring()
    if position != "ALL" and position not in POSITION_INFO:
        return jsonify({"error": f"Unknown position: {position}"}), 400

    if position == "ALL":
        df, _ = core._get_data(scoring)
    else:
        core._ensure_position_loaded(position)
        results = current_cache()["results"]
        df = results[results["position"] == position]
    if week != "ALL":
        try:
            df = df[df["week"] == int(week)]
        except (ValueError, TypeError):
            return jsonify({"error": f"Invalid week: {week}"}), 400
    if search:
        df = df[df["player_display_name"].str.lower().str.contains(search, na=False, regex=False)]

    # The full default list is expensive to sort and encode on every read.
    # Keep just one body per application, never entries keyed by arbitrary
    # query strings. The weak reference cannot pin a retired data frame.
    snapshot = current_snapshot()
    reuse = (
        not current_app.config["ALLOW_RUNTIME_INFERENCE"]
        and position == "ALL"
        and week == "ALL"
        and not search
        and scoring == "ppr"
        and sort_by in {"actual", "fantasy_points"}
        and order == "desc"
        and snapshot is not None
        and snapshot.cache.get("snapshot_generation")
        and snapshot.cache["results"] is df
    )
    if reuse:
        entry = current_app.extensions.get("ffp_default_predictions")
        if entry is not None and entry[0]() is snapshot:
            # Construct a new response so contract headers and the revocation
            # check still run for this request, including on cache hits.
            return current_app.response_class(entry[1], mimetype=current_app.json.mimetype)

    rows = _records_to_player_rows(df, scoring=scoring)

    reverse = order == "desc"
    # The legacy "fantasy_points" key and unknown sort keys both mean "actual".
    if sort_by not in _SORTABLE_PRED_KEYS:
        sort_by = "actual"
    rows.sort(key=lambda x: x.get(sort_by) or 0, reverse=reverse)

    response = jsonify(
        {
            "players": rows,
            "total": len(rows),
            "scoring": scoring,
            # Banner rendering lives in frontend/src/views/SeasonLeaders.jsx;
            # snapshot_runtime._degraded_positions supplies the unavailable positions.
            "degraded_positions": snapshot_runtime._degraded_positions(),
        }
    )
    if reuse:
        current_app.extensions["ffp_default_predictions"] = (
            weakref.ref(snapshot),
            response.get_data(),
        )
    return response


@app.route("/api/snapshot")
def api_snapshot():
    """Serve verified bytes from the request's captured generation without inference."""
    payload, generation, etag = core._snapshot_response_bytes()
    if payload is None:
        return jsonify({"error": "snapshot not available"}), 404
    from flask import Response

    response = Response(payload, mimetype="application/json")
    # Disk-backed responses already verified this exact payload. Locally
    # generated in-memory responses have no manifest, so compute their ETag.
    response.set_etag(etag or hashlib.sha256(payload).hexdigest())
    response.headers["Cache-Control"] = "no-cache"
    if generation is not None:
        response.headers["X-FFP-Snapshot-Generation"] = generation
    return response.make_conditional(request)


@app.route("/api/rosters")
def api_rosters():
    """Return the cached, unfiltered roster with freshness independent of predictions."""
    payload = current_app.extensions["ffp_rosters"].snapshot()
    if payload is None:
        response = jsonify(error="NFL rosters are unavailable")
        response.headers["Cache-Control"] = "no-store"
        return response, 503
    response = jsonify(payload)
    response.headers["Cache-Control"] = "no-cache"
    response.add_etag()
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
    upcoming_status.apply_gameday_status(payload)
    resp = jsonify(payload)
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/api/metrics")
def api_metrics():
    scoring = _scoring()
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


def _player_results(player_id, week=None):
    """Identify the position first, then read its rows after lazy inference."""

    def matching_rows():
        results = current_cache()["results"]
        selected = results["player_id"] == player_id
        if week is not None:
            selected &= results["week"] == week
        rows = results[selected]
        if rows.empty:
            abort(404, description="Player not found" if week is None else "Player/week not found")
        return rows

    core._ensure_base_data()
    position = _safe_str(matching_rows().iloc[0]["position"])
    if position not in POSITION_INFO:
        abort(400, description=f"Unknown position: {position}")
    core._ensure_position_loaded(position)
    return matching_rows()


@app.route("/api/player/<player_id>")
def api_player(player_id):
    scoring = _scoring()
    df = _player_results(player_id).sort_values("week")
    rows = _records_to_player_rows(df, scoring=scoring)
    fields = ("week", "actual", *(f"{prefix}_pred" for prefix in _ROW_PRED_PREFIXES))
    actuals = df[_actual_col(scoring)]
    # Player details describe the last team in the historical sample.
    # Current player cards get team and position from the upcoming projection.
    seasons = df["season"].dropna().unique() if "season" in df else []
    return jsonify(
        {
            "season": int(seasons[0]) if len(seasons) == 1 else None,
            **{k: rows[-1][k] for k in ("player_id", "name", "position", "team", "headshot")},
            "weekly": [{k: row[k] for k in fields} for row in rows],
            "season_avg": _safe_num(round(actuals.mean(), 2)),
            "season_total": _safe_num(round(actuals.sum(), 2)),
            "scoring": scoring,
        }
    )


@app.route("/api/predictions/breakdown")
def api_predictions_breakdown():
    """One player-week of raw stats, independent of fantasy scoring format."""
    player_id = request.args.get("player_id", "")
    week_arg = request.args.get("week", "")
    if not player_id:
        return jsonify({"error": "player_id required"}), 400
    try:
        week = int(week_arg)
    except (ValueError, TypeError):
        return jsonify({"error": f"Invalid week: {week_arg}"}), 400

    r = _player_results(player_id, week).iloc[0]
    position = _safe_str(r["position"])
    cols = r.index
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
    scoring = _scoring()
    results, _ = core._get_data(scoring)
    # Aggregate squared player errors before taking the root. Missing forecasts
    # are excluded per model and all-missing groups stay null for both metrics.
    columns = {_pred_col(model, scoring): model for model in _MODEL_PRED_PREFIXES}
    errors = (
        results.reindex(columns=list(columns))
        .rename(columns=columns)
        .astype(float)
        .sub(results[_actual_col(scoring)], axis="index")
        .replace([np.inf, -np.inf], np.nan)
    )
    weeks = results["week"]
    weekly = pd.concat(
        [
            errors.pow(2).groupby(weeks).mean().pow(0.5).add_suffix("_rmse"),
            errors.abs().groupby(weeks).mean().add_suffix("_mae"),
        ],
        axis=1,
    ).round(3)
    return jsonify(
        {
            "weeks": [int(w) for w in weekly.index],
            **{key: [_safe_num(value) for value in values] for key, values in weekly.items()},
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
    scoring = _scoring()
    # Older schema-v2 dashboards omit metric and label edges, intervals and
    # week counts as MAE. The current dashboard explicitly requests RMSE.
    metric = request.args.get("metric", "mae")
    if metric not in timeline.METRICS:
        return jsonify({"error": f"Invalid metric: {metric}"}), 400
    group = request.args.get("group", "offense")
    if group not in timeline.TIMELINE_GROUPS:
        return jsonify({"error": f"Invalid comparison group: {group}"}), 400
    season = request.args.get("season")
    if season is not None:
        try:
            season = int(season)
        except ValueError:
            return jsonify({"error": f"Invalid season: {season}"}), 400
    payload = timeline.compute_timeline(scoring, group, season, metric)
    payload["releases"] = timeline.load_release_changelog()
    return jsonify(payload)


@app.route("/api/position_details")
def api_position_details():
    scoring = _scoring()
    core._get_data(scoring)  # ensure cache is populated
    details = current_cache().get("position_details", {})
    result = {}
    for pos in ALL_POSITIONS:
        info = dict(POSITION_INFO[pos])
        pos_details = dict(details.get(pos, {}))
        # Swap target_metrics["total"] for the format-specific cached row.
        # Raw-stat errors are format-invariant. A legacy snapshot may have
        # recorded only MAE, so expose missing RMSEs explicitly on a copy.
        target_metrics = dict(pos_details.get("target_metrics", {}))
        total_by_format = target_metrics.pop("total_by_format", {}) or {}
        if total_by_format or "total" in target_metrics:
            fallback = target_metrics.get("total", {}) if scoring == "ppr" else {}
            target_metrics["total"] = total_by_format.get(scoring, fallback)
        if target_metrics:
            pos_details["target_metrics"] = {
                key: {
                    **row,
                    **{
                        f"{model}_rmse": _safe_num(row.get(f"{model}_rmse"))
                        for model in _MODEL_PRED_PREFIXES
                    },
                }
                for key, row in target_metrics.items()
            }
        info.update(pos_details)
        result[pos] = info
    return jsonify(result)


def _categorize_features(features):
    """Bucket feature names into human-readable categories by prefix."""
    weather_set = set(WEATHER_FEATURES_ALL) | {"game_wind", "game_temp"}
    categories = {}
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
            group = "weather_vegas"
        elif f.startswith("rolling_"):
            group = "rolling"
        elif f.startswith("prior_season_"):
            group = "prior_season"
        elif f.startswith("ewma_"):
            group = "ewma"
        elif f.startswith("trend_") or f.endswith("_trend"):
            group = "trend"
        elif "share" in f or "hhi" in f:
            group = "share"
        elif f.startswith("opp_") and "def" in f:
            group = "defense"
        elif f.startswith("opp_") or f.endswith("_rank_vs_pos"):
            group = "matchup"
        elif f in contextual_set:
            group = "contextual"
        else:
            group = "other"
        categories.setdefault(group, []).append(f)
    return categories


def _position_arch_payload(pc):
    """Configured recipe for a position with no recorded bundle metadata."""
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
        attn_max_lr = pc.attn_onecycle_max_lr
        if pc.train_attention_nn and attn_max_lr is not None and attn_max_lr != pc.onecycle_max_lr:
            scheduler_str += f" · attention NN: OneCycleLR(max_lr={attn_max_lr})"
    elif scheduler == "plateau":
        scheduler_str = "ReduceLROnPlateau"
    else:
        scheduler_str = str(scheduler)

    # K and DST have flat contextual inputs. The skill positions already
    # categorize inputs and can have a narrower "specific" list than the loader.
    grouped = {k: v for k, v in pc.include_features.items() if v}
    if not grouped:
        grouped = _categorize_features(pc.contextual_features)
    if pc.specific_features:
        grouped.setdefault("specific", pc.specific_features)
    count = sum(map(len, grouped.values()))
    if pc.attn_history_stats:
        grouped["attention_history"] = pc.attn_history_stats
    return {
        "metadata_source": "config_fallback",
        "metadata_note": "Configured recipe; served bundle metadata is unavailable.",
        "models": {},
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
        "feature_count": count,
        "features": grouped,
    }


@app.route("/api/model_architecture")
def api_model_architecture():
    # Only a published generation can describe the served model.
    snapshot = current_snapshot()
    cache = snapshot.cache if snapshot is not None else {}
    model_metadata = cache.get("model_metadata", {})
    model_ids = cache.get("model_bundle_ids", {})
    torch_versions = set()
    positions = {}
    for pos in ALL_POSITIONS:
        ids = model_ids.get(pos, {})
        families = {
            family: metadata
            for family, metadata in model_metadata.get(pos, {}).items()
            if metadata.get("status") == "available"
            and metadata.get("bundle_id") == ids.get(family)
        }
        if not families:
            positions[pos] = _position_arch_payload(position_config(pos))
            continue
        primary = next(
            family for family in ("nn", "attn_nn", "ridge", "lgbm") if family in families
        )
        descriptor = families[primary]
        inputs = descriptor.get("inputs") or {}
        architecture = descriptor.get("architecture") or {}
        kwargs = architecture.get("kwargs") or {}
        options = descriptor.get("training_options") or {}
        prefix = "attn_" if primary == "attn_nn" else "nn_"
        features = list(inputs.get("features", []))
        payload = positions[pos] = dict(
            metadata_source="bundle",
            metadata_family=primary,
            metadata_note=f"Recorded {primary} bundle; family-specific inputs are listed below.",
            models=families,
            targets=list(inputs.get("targets", [])),
            backbone_layers=list(kwargs.get("backbone_layers", [])),
            head_hidden=kwargs.get("head_hidden"),
            head_hidden_overrides=kwargs.get("head_hidden_overrides") or {},
            dropout=kwargs.get("dropout"),
            scheduler=(options.get("scheduler_type") or "Not recorded")
            if primary in {"nn", "attn_nn"}
            else "Not applicable",
            attention_enabled="attn_nn" in ids,
            lightgbm_enabled="lgbm" in ids,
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
                "early_stopping": "By default, restore the checkpoint with the lowest validation RMSE on full-PPR fantasy points when training stops.",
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
    snapshot = current_snapshot()
    if snapshot is None:
        with current_state().cache_lock, suppress(OSError, ValueError):
            snapshot = capture_published_snapshot()
            if snapshot is None:
                core._try_hydrate_from_disk()
                snapshot = current_snapshot()
    if snapshot is None:
        return jsonify({"status": "warming"}), 503
    return jsonify({"status": "ready", "generation": snapshot.generation})
