"""Numerical evaluation primitives; no data loading, training, plotting, or CLI imports.

Historical metric names, row selection, NaN behavior, and sklearn arithmetic are
preserved. The caller supplies the scored actual column and chosen cohort.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.evaluation import MODEL_COLUMNS, MODELS

ACTUAL = "fantasy_points"
CANONICAL_PRED_COLUMNS = {
    "Season Avg": "pred_baseline",
    **{"Neural Net" if name == "NN" else name: column for name, column in MODEL_COLUMNS.items()},
}


def pred_columns_from_test_df(test_df: pd.DataFrame) -> dict[str, str]:
    """Discover the canonical prediction columns actually present."""
    return available_models(test_df, CANONICAL_PRED_COLUMNS)


def prediction_columns(df: pd.DataFrame) -> dict[str, str]:
    """Dynamic discovery preserving cohort reports' historical short NN label."""
    return available_models(df, {"Season Avg": "pred_baseline", **MODEL_COLUMNS})


def metric_arrays(y_true, y_pred):
    """Widen extreme host arrays before squaring or summing residuals.

    For inputs bounded by M, both the residual and the centered observation
    are bounded by 2M. Keep normal metrics in their original precision.
    """
    observed, forecast = np.asarray(y_true), np.asarray(y_pred)
    # A mixed label/prediction pair can still reduce in FP32 in sklearn.
    if np.float32 in (observed.dtype, forecast.dtype) and observed.size and forecast.size:
        limit = np.sqrt(float(np.finfo(np.float32).max) / observed.size) / 2
        if np.max(np.abs(forecast)) >= limit or np.max(np.abs(observed)) >= limit:
            return observed.astype(np.float64), forecast.astype(np.float64)
    return observed, forecast


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    # r2_score emits UndefinedMetricWarning when n<2; tiny e2e smoke tests can
    # hit that path via single-sample per-target slices, so skip it explicitly.
    y_true, y_pred = metric_arrays(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if y_true.size >= 2 else float("nan")
    return {
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2,
    }


def available_models(df: pd.DataFrame, models: dict[str, str] | None = None) -> dict[str, str]:
    """Subset of ``models`` whose prediction column is present in ``df``."""
    models = models or MODELS
    return {name: col for name, col in models.items() if col in df.columns}


def per_model_metrics(
    df: pd.DataFrame, models: dict[str, str] | None = None, actual: str = ACTUAL
) -> dict[str, dict[str, float]]:
    """RMSE / MAE / signed bias / n for each model on ``df``.

    Bias = mean(pred - actual): positive means over-prediction.
    """
    models = models or available_models(df)
    if len(df) == 0:
        return {
            name: {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "n": 0}
            for name in models
        }
    y = df[actual].to_numpy(dtype=float)
    out: dict[str, dict[str, float]] = {}
    for name, col in models.items():
        p = df[col].to_numpy(dtype=float)
        m = compute_metrics(y, p)
        out[name] = {
            "rmse": m["rmse"],
            "mae": m["mae"],
            "bias": float(np.mean(p - y)),
            "n": int(len(df)),
        }
    return out


def bucket_model_table(
    df: pd.DataFrame,
    bucket_col: str,
    models: dict[str, str] | None = None,
    *,
    actual: str = ACTUAL,
) -> pd.DataFrame:
    """Per-model RMSE/MAE/bias/n by bucket plus error deltas vs global."""
    models = models or prediction_columns(df)
    global_metrics = per_model_metrics(df, models, actual)
    out = []
    for name, col in models.items():
        for bucket, sub in df.groupby(bucket_col, observed=True, sort=True):
            m = per_model_metrics(sub, {name: col}, actual)[name]
            out.append(
                {
                    "model": name,
                    "bucket": str(bucket),
                    "n": int(m["n"]),
                    "rmse": m["rmse"],
                    "drmse": m["rmse"] - global_metrics[name]["rmse"],
                    "mae": m["mae"],
                    "dmae": m["mae"] - global_metrics[name]["mae"],
                    "bias": m["bias"],
                }
            )
    return pd.DataFrame(out)


def bias_corrected_mae(
    df: pd.DataFrame, y_true_col: str, y_pred_col: str, group_col: str
) -> pd.Series:
    """Per-group mean(|error - mean(error)|), the bias-removed MAE."""
    tmp = df[[group_col, y_true_col, y_pred_col]].dropna().copy()
    tmp["_e"] = tmp[y_pred_col] - tmp[y_true_col]
    centered = tmp["_e"] - tmp.groupby(group_col, observed=True)["_e"].transform("mean")
    tmp["_abs_centered"] = centered.abs()
    return tmp.groupby(group_col, observed=True)["_abs_centered"].mean()


def best_model(
    df: pd.DataFrame, models: dict[str, str] | None = None, *, metric: str = "rmse"
) -> tuple[str | None, float]:
    """Return the model and score with lowest overall RMSE (or explicit MAE)."""
    if metric not in ("rmse", "mae"):
        raise ValueError("metric must be 'rmse' or 'mae'")
    models = models or available_models(df)
    best_name, best_score = None, float("inf")
    for name, col in models.items():
        error = df[col] - df[ACTUAL]
        score = np.sqrt(error.pow(2).mean()) if metric == "rmse" else error.abs().mean()
        if score < best_score:
            best_name, best_score = name, score
    return best_name, (best_score if best_name is not None else float("nan"))
