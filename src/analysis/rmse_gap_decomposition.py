"""Attribute offensive fantasy-point MSE to raw-stat heads on seasonal top-30 players.

Each head contributes c_t = scoring_weight_t * (prediction_t - actual_t) to the
residual r. Its contribution to mean squared error is mean(r * c_t). Summing
over heads gives mean(r²), including covariance between heads. A negative
contribution means a head offsets other errors.

Use saved artifacts only. The top-30 cohort is retrospective, selected on
shared-component actuals before intersecting forecasts. No winner is inferred.

    python -m src.analysis.rmse_gap_decomposition --positions RB WR --with-experts
"""

from __future__ import annotations

import argparse
import os

if __name__ == "__main__":
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(name, "2")

import numpy as np
import pandas as pd

from src.analysis import comparison_frames
from src.analysis.artifact_eval import build_test_df_from_artifacts
from src.config import SCORING_PPR
from src.contracts.api import MODEL_SOURCES, SERVED_MODEL_CHAIN
from src.data.split import read_splits
from src.evaluation.metrics import compute_metrics
from src.shared.aggregate_targets import POSITION_TARGET_MAP
from src.shared.comparison_uncertainty import INFORMATION_SET_NOTE
from src.shared.error_analysis import compute_stratum_metrics
from src.shared.evaluation_cohorts import seasonal_top_mask
from src.shared.registry import position_config

_LOSS_PRETTY = {
    "mse": "MSE",
    "huber": "Huber",
    "poisson_nll": "Poisson-NLL",
    "hurdle_negbin": "hurdle-NegBin",
    "hurdle_poisson": "hurdle-Poisson",
}


def _weights(pos: str) -> dict[str, float]:
    return {target: SCORING_PPR[key] for target, key in POSITION_TARGET_MAP[pos].items()}


def _prepare(pos: str, train, val, test):
    frame = build_test_df_from_artifacts(pos, train, val, test)
    df = comparison_frames.comparison_actuals(frame, pos)
    df = df.loc[seasonal_top_mask(df, 30)]
    models = {
        model: f"pred_{model}_total" for model in MODEL_SOURCES if f"pred_{model}_total" in df
    }
    # A missing prediction must neither promote player 31 nor change the
    # sample from one model to the next.
    return df.loc[np.isfinite(df[list(models.values())]).all(axis=1)].copy(), models


def _decompose(df: pd.DataFrame, pos: str, model: str):
    """Return head-level diagnostics and the same per-row contributions used for attribution."""
    weights = pd.Series(_weights(pos))
    predictions = df[[f"pred_{model}_{target}" for target in weights.index]].astype(float)
    predictions.columns = weights.index
    errors = predictions - df[weights.index].astype(float)
    contributions = errors.mul(weights, axis="columns")
    residual = df[f"pred_{model}_total"] - df["fantasy_points"]
    mse = (residual**2).mean()
    by_head = contributions.mul(residual, axis="index").mean()
    np.testing.assert_allclose(
        contributions.sum(axis=1, skipna=False), residual, atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(by_head.sum(), mse, atol=1e-4, rtol=1e-5)

    cfg = position_config(pos)
    nn_loss = (
        pd.Series(cfg.head_losses, dtype=str)
        .reindex(weights.index)
        .fillna("huber")
        .replace(_LOSS_PRETTY)
    )
    objective = cfg.lgbm_objective
    losses = {"ridge": "L2", "lgbm": "L2 (regression)" if objective == "regression" else objective}
    table = pd.DataFrame(
        {
            "loss": losses.get(model, nn_loss),
            "nn_loss": nn_loss,
            "weight": weights,
            "share_pct": 100 * by_head / mse if mse else np.nan,
            "contrib_mse": by_head,
            "bias_fp": contributions.mean(),
            "raw_mae": errors.abs().mean(),
            "raw_bias": errors.mean(),
        }
    )
    return table.rename_axis("target").sort_values("contrib_mse", ascending=False), contributions


def _worst_rows(df, model, contributions):
    """Attribute each large miss to its largest absolute weighted error."""
    pred = df[f"pred_{model}_total"]
    residual = pred - df["fantasy_points"]
    dominant = contributions.abs().to_numpy().argmax(axis=1)
    player = next(
        (c for c in ("player_name", "player_display_name", "display_name", "player") if c in df),
        "player_id",
    )
    rows = pd.DataFrame(
        {
            "player": df[player],
            "season": df["season"],
            "week": df["week"],
            "actual_fp": df["fantasy_points"],
            "pred_fp": pred,
            "resid_fp": residual,
            "dom_head": contributions.columns[dominant],
            "dom_head_fp": contributions.to_numpy()[np.arange(len(df)), dominant],
        }
    )
    return rows.sort_values("resid_fp", key=abs, ascending=False).head(15)


def _signal_stats(y_true, y_pred) -> dict:
    """Report correlation and the in-sample RMSE floor under affine rescaling."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    errors = y_pred - y_true
    rmse = np.sqrt(np.mean(errors**2))
    corr = slope = np.nan
    recal_rmse = rmse
    if len(errors) >= 3 and np.std(y_pred) >= 1e-9 and np.std(y_true) >= 1e-9:
        corr = np.corrcoef(y_pred, y_true)[0, 1]
        slope = corr * np.std(y_true) / np.std(y_pred)
        recal_rmse = np.std(y_true) * np.sqrt(max(0.0, 1.0 - corr**2))
    return {
        "n": len(errors),
        "corr": corr,
        "slope": slope,
        "bias": errors.mean(),
        "rmse": rmse,
        "recal_rmse": recal_rmse,
    }


def _with_experts(df, model):
    """Compare both experts and the model on the same player-weeks and fixed tiers."""
    try:
        joined = comparison_frames.attach_offense_experts(df)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Expert projections unavailable ({exc})")
        return
    sources = (model, "rotowire", "espn")
    columns = [f"pred_{source}_total" for source in sources]
    matched = joined.loc[np.isfinite(joined[columns]).all(axis=1)]
    if matched.empty:
        print("No shared player-weeks for the model, RotoWire and ESPN.")
        return
    print("Signal and calibration on matched rows by actual-score quartile")
    print(INFORMATION_SET_NOTE)
    rows = []
    for scope, group in [("overall", matched), *matched.groupby("tier", observed=True)]:
        for source in sources:
            stats = _signal_stats(group["fantasy_points"], group[f"pred_{source}_total"])
            rows.append({"scope": scope, "source": source, **stats})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def _print_position(pos, train, val, test, *, with_experts):
    df, models = _prepare(pos, train, val, test)
    print(f"\n{pos} retrospective seasonal top 30, {len(df)} shared model player-weeks")
    if df.empty or not models:
        print("No matched model forecasts and component actuals.")
        return
    print("2025 is a development-season backtest. Positive bias means overprediction.")
    actual = df["fantasy_points"]
    overall = {name: compute_metrics(actual, df[column]) for name, column in models.items()}
    print(pd.DataFrame(overall).T.round(4).to_string())

    chain = SERVED_MODEL_CHAIN[pos]
    focus = next((name for name in chain if name in models), None)
    if focus is None:
        print(
            f"No model in the served ranking chain is available. Showing {next(iter(models))} for context."
        )
        focus = next(iter(models))
    elif focus != chain[0]:
        print(f"{chain[0]} unavailable. Using its fallback {focus}.")
    reports = {name: _decompose(df, pos, name) for name in models}
    heads, contributions = reports[focus]
    print(f"\n{focus} mean squared error by head (nn_loss shows the neural objective)")
    print(heads.round(4).to_string())
    if heads.share_pct.notna().any():
        yards = heads.loc[heads.index.str.contains("yards"), "share_pct"].sum()
        print(f"Yardage heads {yards:.1f}% of MSE, other heads {100 - yards:.1f}%")
    if len(models) > 1:
        print("\nPer-head MSE share (%) across all loaded models")
        print(
            pd.DataFrame({m: table.share_pct for m, (table, _) in reports.items()})
            .round(1)
            .to_string()
        )

    df["tier"] = pd.qcut(actual, 4, labels=False, duplicates="drop").fillna(0).astype(int) + 1
    tiers = compute_stratum_metrics(df, "fantasy_points", models[focus], "tier")
    tiers["mean_actual_fp"] = tiers["tier"].map(df.groupby("tier")["fantasy_points"].mean())
    print(f"\n{focus} by actual-score quartile (1 is lowest, ties can reduce the number of tiers)")
    print(tiers.round(3).to_string(index=False))
    print(f"\n{focus} largest residuals and dominant head")
    print(_worst_rows(df, focus, contributions).round(1).to_string(index=False))
    if with_experts:
        _with_experts(df, focus)


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", nargs="*", default=["RB", "WR"])
    parser.add_argument(
        "--with-experts", action="store_true", help="Fetch RotoWire and ESPN projections."
    )
    args = parser.parse_args(argv)
    splits = read_splits()
    for pos in map(str.upper, args.positions):
        if pos not in POSITION_TARGET_MAP:
            print(f"Skipping {pos}, only offensive skill positions have a linear target map.")
            continue
        _print_position(pos, *splits, with_experts=args.with_experts)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    _main()
