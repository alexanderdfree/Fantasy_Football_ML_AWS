"""Grade one frozen serving policy on forecasts published before each kickoff.

    python -m src.analysis.forecast_cutoffs --archive-dir forecast_archive \
        --season 2027 --policy-id <predeclared-id> --actuals final.parquet --output report.json

Supply the complete finalized player-week population, including known nonparticipants.
Use player_id, position, team, season, week, season_type or game_type, timezone-aware
kickoff, boolean played and observed raw target components (null when unknown).
A missing observation neither establishes nonparticipation nor supplies zero points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.artifacts import forecast_archive
from src.config import PROSPECTIVE_FULL_SEASON, PROSPECTIVE_START_SEASON
from src.contracts.api import MODEL_SOURCES, POSITIONS, SCORING_FORMATS
from src.evaluation.ranking import weekly_ranking_metrics
from src.shared.comparison_scoring import (
    ACTUAL_BASIS,
    EXCLUDED_SOURCES,
    comparison_actuals,
    score_actual_components,
    score_forecast_components,
    scoring_components,
)
from src.shared.comparison_truth import SOURCE_AVAILABLE
from src.shared.comparison_uncertainty import (
    METHOD,
    NOT_APPLICABLE_COHORTS,
    group_gap_intervals,
    served_gap,
)
from src.shared.evaluation_cohorts import (
    KEYS,
    REFERENCE_VERSION,
    TEAM_UNIT_POSITIONS,
    metric_block,
    regular_season_rows,
)

HORIZONS = {"48h": 48 * 60, "24h": 24 * 60, "90m": 90, "latest": 0}
COHORTS = ("weekly_depth_starters", "elite_top24", "weekly_reference_top24")
JOIN = [*KEYS, "team", "position"]


def load_snapshots(directory):
    """Verify the content-addressed copy before trusting any of its times."""
    for path in sorted(Path(directory).rglob("*.json")):
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != path.stem:
            raise ValueError(f"Forecast archive content hash mismatch: {path}")
        yield {**json.loads(body), "_archive_hash": path.stem}


def _utc(value):
    if value is None:
        raise ValueError("Missing forecast or game timestamp")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError(f"Expected timestamp with timezone, got {value!r}")
    return stamp.tz_convert("UTC")


def _truth(actuals, season, scoring):
    required = {*JOIN, "played", "kickoff"}
    if not required <= set(actuals) or not {"game_type", "season_type"}.intersection(actuals):
        raise ValueError(
            "Final observations need player, position, team, season, week, game type, kickoff and played"
        )
    frame = regular_season_rows(actuals.loc[actuals.season.eq(season)]).reset_index(drop=True)
    if frame.empty or frame[JOIN].isna().any().any() or not frame.position.isin(POSITIONS).all():
        raise ValueError("No regular-season observations or invalid player-week identity")
    if not pd.api.types.is_bool_dtype(frame.played):
        raise ValueError("played must be an observed boolean or null")
    frame["player_id"] = frame.player_id.astype(str)
    if frame.duplicated(KEYS).any() or frame.player_id.str.strip().eq("").any():
        raise ValueError("Invalid or duplicated player-week in final observations")
    frame["kickoff"] = frame.kickoff.map(_utc)
    games = frame[["week", "team", "kickoff"]].drop_duplicates()
    if games.duplicated(["week", "team"]).any():
        raise ValueError("Conflicting kickoff times for one team-week")
    truth = frame[[*JOIN, "played"]].copy()
    truth["fantasy_points"] = np.nan
    for position, rows in frame.groupby("position"):
        scored = comparison_actuals(rows, position, scoring)
        if SOURCE_AVAILABLE in rows:
            scored = scored.where(rows[SOURCE_AVAILABLE].eq(True))
        truth.loc[rows.index, "fantasy_points"] = scored.where(rows.played.eq(True))
    return truth, games.set_index(["week", "team"]).kickoff.to_dict()


def _validate_snapshot(snapshot, season):
    if (
        snapshot.get("schema_version") != forecast_archive.SCHEMA_VERSION
        or snapshot.get("evidence_kind") != "observed_live_snapshot"
    ):
        raise ValueError("Prospective evaluation requires archived live publications")
    forecast = snapshot["forecast"]
    if (
        not forecast.get("available")
        or not forecast.get("input_signature")
        or not forecast.get("code_revision")
        or not snapshot.get("data_release")
        or (forecast.get("season"), forecast.get("week")) != (season, snapshot["week"])
    ):
        raise ValueError("Missing forecast input identity or inconsistent publication")
    clocks = snapshot.get("source_observed_at")
    if not isinstance(clocks, dict) or not set(forecast_archive.SOURCE_CLOCKS) <= clocks.keys():
        raise ValueError("Incomplete source observation timestamps")
    models = snapshot["models"]
    if not models or forecast_archive.policy_id(models) != snapshot["policy_id"]:
        raise ValueError("Archived model identity differs from the policy")
    for position, model in models.items():
        served = model["served_model"]
        if (
            position not in POSITIONS
            or served not in MODEL_SOURCES
            or not model.get("bundle_ids", {}).get(served)
            or not model.get("inference_id")
            or any(
                type(model.get(key)) is not int or not 0 < model[key] < season
                for key in ("fit_through", "validation_through")
            )
        ):
            raise ValueError(f"Unknown or in-season model provenance for {position}")
    return max(
        _utc(snapshot["observed_at"]),
        _utc(snapshot["forecast_available_at"]),
        _utc(forecast["generated_at"]),
        *(_utc(time) for time in clocks.values()),
    )


def _select(snapshots, season, policy_id, games):
    """Select whole team slates. A withdrawal supersedes an earlier forecast."""
    latest = {label: {} for label in HORIZONS}
    models = None
    for snapshot in snapshots:
        if snapshot.get("season") != season or snapshot.get("policy_id") != policy_id:
            continue
        available = _validate_snapshot(snapshot, season)
        models = snapshot["models"]
        for game in snapshot["games"]:
            key = (snapshot["week"], game["team"])
            if key not in games:
                continue
            kickoff = games[key]
            if _utc(game["kickoff"]) != kickoff:
                raise ValueError(f"Reconcile changed kickoff before grading {key}")
            if available >= kickoff:
                continue
            for label, minutes in HORIZONS.items():
                if available > kickoff - pd.Timedelta(minutes=minutes):
                    continue
                previous = latest[label].get(key)
                if previous and previous[0] == available and previous[1] != snapshot:
                    raise ValueError(f"Conflicting publications at the same instant for {key}")
                if not previous or available > previous[0]:
                    latest[label][key] = available, snapshot
    if models is None:
        raise ValueError("No archived publications for the requested season and policy")
    return models, latest


def _forecasts(selected, season, scoring):
    rows = []
    for (week, team), (_, snapshot) in selected.items():
        # Never score private raw heads if the selected public forecast was absent.
        published = set()
        for item in snapshot["forecast"]["scoring"][scoring]:
            if item["team"] != team:
                continue
            position = item["position"]
            served = snapshot["models"][position]["served_model"]
            value = item.get(f"{served}_pred")
            if value is not None and np.isfinite(value):
                published.add((position, str(item["player_id"])))
        for player in snapshot["players"]:
            if player["team"] != team:
                continue
            if player["position"] not in POSITIONS or not player.get("player_id"):
                raise ValueError("Unknown player identity or position in forecast")
            labels = {name: player.get(name) for name in COHORTS}
            if snapshot.get("reference_version") != REFERENCE_VERSION:
                labels["weekly_reference_top24"] = None
            rows.append(
                {
                    **{k: player[k] for k in ("player_id", "team", "position")},
                    "eligible": player["eligible"] is True
                    and (player["position"], str(player["player_id"])) in published,
                    "season": season,
                    "week": week,
                    "stats": player.get("stats", {}),
                    **labels,
                }
            )
    frame = pd.DataFrame(rows, columns=[*JOIN, "eligible", "stats", *COHORTS])
    frame["player_id"] = frame.player_id.astype(str)
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate player-week in selected forecasts")
    return frame


def _cohort(frame, name, served, experts):
    # Select on archived labels *before* checking any source's forecast coverage.
    selected = frame if name == "all" else frame.loc[frame[name].eq(True)]
    played = selected.loc[selected.played.eq(True)]
    scored = played.dropna(subset=["fantasy_points"])
    columns = {source: source for source in (served, *experts)}
    paired = scored.dropna(subset=list(columns))
    if name in NOT_APPLICABLE_COHORTS:
        gap = {"status": "not_applicable", "reason": NOT_APPLICABLE_COHORTS[name]}
    else:
        gap = served_gap(
            group_gap_intervals(paired, "fantasy_points", columns, [served], experts),
            served,
        )
    return {
        "unknown_membership": 0 if name == "all" else int(frame[name].isna().sum()),
        "played": len(played),
        "observed_components": len(scored),
        "source_n": {s: int(scored[s].notna().sum()) for s in columns},
        "served_only": metric_block(scored, {served: served})["models"][served],
        "comparison": {
            "status": "available" if len(paired) else "unavailable",
            **metric_block(paired, columns),
            "served_gap": gap,
        },
    }


def _position(frame, position, model, scoring):
    if not model or frame.empty:
        return {"status": "unavailable", "reason": "model_or_position_missing"}
    served = model["served_model"]
    if position in TEAM_UNIT_POSITIONS:
        # Every unit qualifies, even if the model omitted it from the slate.
        frame["weekly_depth_starters"] = True
    experts = ("espn",) if position == "K" else ("rotowire", "espn")
    for source in (served, *experts):
        stats = pd.DataFrame(
            [row.get(source) or {} if isinstance(row, dict) else {} for row in frame.stats],
            index=frame.index,
        )
        scorer = score_actual_components if source == served else score_forecast_components
        values = scorer(stats, position, scoring)
        if source == served:
            values = values.where(frame.eligible.eq(True))
        frame[source] = values.where(np.isfinite(values))
    predicted = frame[served].notna()
    played = frame.played.eq(True).fillna(False)
    starters = frame.weekly_depth_starters.eq(True)
    known = frame.played.notna()
    paired = frame.dropna(subset=["fantasy_points", served, *experts])
    return {
        "status": "available"
        if (predicted & frame.fantasy_points.notna()).any()
        else "unavailable",
        "served_model": served,
        "scoring_components": list(scoring_components(position)),
        "excluded_sources": EXCLUDED_SOURCES.get(position, {}),
        "coverage": {
            "played": int(played.sum()),
            "played_without_forecast": int((played & ~predicted).sum()),
            "played_missing_components": int((played & frame.fantasy_points.isna()).sum()),
            "missed_playing_starters": int((starters & played & ~predicted).sum()),
            "unknown_starter_status_played": int(
                (played & frame.weekly_depth_starters.isna()).sum()
            ),
            "forecast_nonparticipants": int((predicted & known & ~played).sum()),
            "forecast_unknown_participation": int((predicted & ~known).sum()),
        },
        "cohorts": {name: _cohort(frame, name, served, experts) for name in ("all", *COHORTS)},
        "paired_weekly_top24": weekly_ranking_metrics(paired, {s: s for s in (served, *experts)}),
    }


def evaluate_cutoffs(snapshots, actuals, *, season, policy_id, scoring="ppr"):
    """Evaluate only the requested policy and season, with no full-score fallback."""
    if season < PROSPECTIVE_START_SEASON or not policy_id:
        raise ValueError("A prospective season and predeclared policy are required")
    truth, games = _truth(actuals, season, scoring)
    models, selected = _select(snapshots, season, policy_id, games)
    results = {}
    for label, choices in selected.items():
        forecasts = _forecasts(choices, season, scoring)
        joined = truth.merge(forecasts, how="outer", on=JOIN, validate="1:1")
        results[label] = {
            "team_weeks_observed": len(choices),
            "missing_team_weeks": sorted(games.keys() - choices.keys()),
            "publications": [
                {
                    "team": team,
                    "week": week,
                    "available_at": stamp.isoformat(),
                    "input_signature": snapshot["forecast"]["input_signature"],
                    "code_revision": snapshot["forecast"]["code_revision"],
                    "data_release": snapshot["data_release"],
                    "archive_sha256": snapshot.get("_archive_hash"),
                }
                for (week, team), (stamp, snapshot) in sorted(choices.items())
            ],
            "positions": {
                pos: _position(
                    joined.loc[joined.position.eq(pos)].copy(), pos, models.get(pos), scoring
                )
                for pos in POSITIONS
            },
        }
    return {
        "season": season,
        "full_season_target": PROSPECTIVE_FULL_SEASON,
        "weeks_in_truth": sorted(map(int, truth.week.unique())),
        "scope": "observed_live_publications_only",
        "policy_id": policy_id,
        "models": models,
        "scoring": scoring,
        "actual_basis": ACTUAL_BASIS,
        "uncertainty": METHOD,
        "horizons": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", required=True, type=Path)
    parser.add_argument("--actuals", required=True, type=Path)
    parser.add_argument("--season", required=True, type=int)
    parser.add_argument("--policy-id", required=True)
    parser.add_argument("--scoring", choices=SCORING_FORMATS, default="ppr")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = evaluate_cutoffs(
        load_snapshots(args.archive_dir),
        pd.read_parquet(args.actuals),
        season=args.season,
        policy_id=args.policy_id,
        scoring=args.scoring,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
