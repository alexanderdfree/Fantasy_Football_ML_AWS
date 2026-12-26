"""Freeze raw forecasts and pregame memberships at the offline inference boundary."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from src.artifacts.forecast_archive import SCHEMA_VERSION, policy_id
from src.config import SCORING_PPR, SEASONS
from src.contracts.api import MODEL_SOURCES, SERVED_MODEL
from src.contracts.serialization import _safe_num
from src.data.espn_live import espn_to_nflverse_team
from src.data.identity import normalize_team_code
from src.prediction.bundle import digest, file_digest, source_identity
from src.shared.aggregate_targets import DST_TARGETS, K_TARGETS, POSITION_TARGET_MAP
from src.shared.comparison_scoring import comparison_actuals, score_forecast_components
from src.shared.comparison_truth import comparison_source_availability
from src.shared.evaluation_cohorts import REFERENCE_VERSION, ranked_rows, regular_season_rows

_TARGETS = {**POSITION_TARGET_MAP, "K": K_TARGETS, "DST": DST_TARGETS}


def _prior_elite(history, season, position):
    """Rank prior regular-season players before restricting to today's slate."""
    if history is None or not {"season", "week", "player_id", "position"} <= set(history):
        return None
    prior = regular_season_rows(
        history.loc[history["season"].eq(season - 1) & history["position"].eq(position)]
    )
    if prior.empty:
        return None
    components = ["sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]
    if position in POSITION_TARGET_MAP and set(components) <= set(prior):
        prior["fumbles_lost"] = prior[components].sum(axis=1, min_count=len(components))
    prior["importance"] = comparison_actuals(prior, position).where(
        comparison_source_availability(prior, position)
    )
    means = prior.groupby(["season", "player_id"], as_index=False)["importance"].mean().dropna()
    if means.empty:
        return None
    return set(ranked_rows(means, "importance", ["season"], 24)["player_id"])


def _raw(row, targets, prefix=""):
    return {
        key: value for key in targets if (value := _safe_num(row.get(prefix + key))) is not None
    }


def _schedule_team(value):
    """Normalize provider aliases to the live slate's team codes, including LA."""
    if pd.isna(value):
        return None
    return espn_to_nflverse_team(normalize_team_code(value)) or None


def _reference_source(position):
    return "espn" if position == "K" else "rotowire"


def _expert_stats(frames, season, week):
    """Use full slates for reference ranks. Unresolved duplicate identities are unavailable."""
    projections, references = {}, {}
    for source, frame in frames.items():
        if frame is None:
            continue
        complete = not any(
            value is False
            for name, value in frame.attrs.items()
            if name.endswith("fetch_complete_v1")
        )
        if source == "espn" or (source == "rotowire" and "archive_stats" in frame.attrs):
            frame = pd.DataFrame(frame.attrs.get("archive_stats", []))
        if not {"player_id", "position", "season", "week"} <= set(frame):
            continue
        current = frame.loc[frame["season"].eq(season) & frame["week"].eq(week)]
        for pos, group in current.groupby("position"):
            if pos not in _TARGETS:
                continue
            mapped = group.dropna(subset=["player_id"])
            ambiguous = mapped["player_id"].duplicated(keep=False)
            clean = mapped.loc[~ambiguous].copy()
            # Preserve extra stats too. A rushing-only WR has a genuine forecast,
            # even when every component in the narrower comparison is zero.
            keys = SCORING_PPR if pos in POSITION_TARGET_MAP else _TARGETS[pos]
            for row in clean.to_dict("records"):
                raw = _raw(row, keys)
                if raw:
                    team = _schedule_team(row.get("team")) or _schedule_team(row.get("recent_team"))
                    projections.setdefault((pos, str(row["player_id"])), {})[source] = (team, raw)
            if source == _reference_source(pos) and complete and not ambiguous.any():
                scores = score_forecast_components(group, pos)
                # An unresolved ID can occupy a top-24 slot or tie at the
                # cutoff. Never promote the next mapped player in its place.
                possible_top = scores.rank(method="min", ascending=False).le(24)
                if group.loc[possible_top, "player_id"].isna().any():
                    continue
                clean["score"] = scores
                forecasts = clean.dropna(subset=["score"])
                if not forecasts.empty:
                    references[pos] = set(
                        ranked_rows(forecasts, "score", ["season", "week"], 24)["player_id"]
                    )
    return projections, references


def _model_record(position, metadata):
    served = SERVED_MODEL[position]
    provenance = metadata.get(served, {}).get("provenance") or {}
    root = Path(__file__).resolve().parents[1]
    return {
        "served_model": served,
        # Read the executing code, not the training code_id embedded in a
        # bundle. Live eligibility and feature logic can change independently.
        "inference_id": digest(
            {
                "source": source_identity(position),
                "config": file_digest(root / "config.py"),
                "contracts": {p.name: file_digest(p) for p in (root / "contracts").glob("*.py")},
            }
        ),
        "bundle_ids": {family: item["bundle_id"] for family, item in metadata.items()},
        # Missing legacy provenance stays unknown. The data loaded for
        # inference cannot establish which season a bundle actually fitted.
        "fit_through": provenance.get("fit_through"),
        "validation_through": provenance.get("validation_through"),
        "training_role": provenance.get("training_role"),
        "dataset_id": provenance.get("dataset_id"),
    }


def capture(
    forecast,
    results,
    *,
    slate,
    roster,
    live_depth,
    history,
    special,
    experts,
    model_metadata,
    source_times,
):
    """Pair the exact public payload with private, full-precision evaluation inputs."""
    season, week = forecast["season"], forecast["week"]
    projections, references = _expert_stats(experts, season, week)
    histories = {"K": getattr(special, "kicker", None), "DST": getattr(special, "defense", None)}
    models = {pos: _model_record(pos, model_metadata.get(pos, {})) for pos in forecast["positions"]}
    elite = {pos: _prior_elite(histories.get(pos, history), season, pos) for pos in models}
    keys = ["position", "player_id", "recent_team"]
    excluded = roster.loc[
        ~pd.MultiIndex.from_frame(roster[keys]).isin(pd.MultiIndex.from_frame(results[keys]))
    ]
    players = []
    for eligible, frame in ((True, results), (False, excluded)):
        for row in frame.to_dict("records"):
            pos = row["position"]
            if pos not in models:
                continue
            pid = str(row["player_id"])
            rank = live_depth.get((row["recent_team"], pos, pid))
            depth = True if pos in {"K", "DST"} else None
            if pos in POSITION_TARGET_MAP and pd.notna(rank) and rank >= 1:
                depth = rank == 1
            # Retain the published affiliation, even for a stale provider roster.
            # A trade cannot move an old projection to the new team's kickoff.
            projected = projections.get((pos, pid), {})
            expert_teams = {s: team for s, (team, _) in projected.items() if team}
            team = _schedule_team(row["recent_team"])
            conflicts = {s for s, supplied in expert_teams.items() if supplied != team}
            stats = {s: raw for s, (_, raw) in projected.items() if s not in conflicts}
            if eligible:
                for family in MODEL_SOURCES:
                    values = _raw(row, _TARGETS[pos], f"pred_{family}_")
                    if values:
                        stats[family] = values
            players.append(
                {
                    "player_id": pid,
                    "position": pos,
                    "team": row["recent_team"],
                    "eligible": eligible,
                    "stats": stats,
                    "expert_teams": expert_teams,
                    "weekly_depth_starters": None if depth is None else bool(depth),
                    "elite_top24": pid in elite[pos] if elite[pos] is not None else None,
                    # Rank the full source slate first. A conflicting affiliation
                    # neither grants membership nor promotes a lower-ranked player.
                    "weekly_reference_top24": pid in references[pos]
                    if pos in references and _reference_source(pos) not in conflicts
                    else None,
                    "returning": bool(row["is_returning_from_absence"])
                    if pd.notna(row.get("is_returning_from_absence"))
                    else None,
                    "is_rookie": bool(row["is_rookie"]) if pd.notna(row.get("is_rookie")) else None,
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "season": season,
        "week": week,
        "evidence_kind": "staged",
        "historical_replay": season in SEASONS,
        "observed_at": forecast["generated_at"],
        "source_observed_at": source_times,
        "data_release": os.environ.get("FF_DATA_RELEASE"),
        "policy_id": policy_id(models),
        "models": models,
        "games": [
            {
                "team": row["recent_team"],
                "opponent": row["opponent_team"],
                "game_id": row.get("game_id"),
                "kickoff": row.get("kickoff") if isinstance(row.get("kickoff"), str) else None,
            }
            for row in slate.to_dict("records")
        ],
        "players": players,
        "reference_version": REFERENCE_VERSION,
        "forecast": forecast,
    }
