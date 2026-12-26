"""Paired clamp-vs-log-rate validation for ungated Poisson NN heads.

Run a single eager cell first, then the affected five positions with three
seeds. K has no Poisson heads; its unchanged architecture is contract-tested.

    python -m src.tuning.ab_poisson_log_rate --positions RB --seeds 42 --no-stacked-seeds
    python -m src.tuning.launch_ab --spec src.tuning.ab_poisson_log_rate --positions RB --seeds 42

The spec retains all production model/loss settings except the output-link
switch. Shared-component fantasy metrics accompany per-head bias, RMSE and
zero fraction. Sparse-event MAE alone rewards a collapsed zero predictor.
"""

import sys

import numpy as np

from src.shared.comparison_scoring import comparison_actuals, comparison_model_totals
from src.shared.evaluation_cohorts import regular_season_rows
from src.shared.position_config import poisson_log_rate_targets
from src.shared.registry import get_config
from src.tuning.ab_harness import Variant, ab_main, default_metric_fn

POSITIONS = ["QB", "RB", "WR", "TE", "DST"]
SEEDS = [42, 123, 7]
# The stacked harness keeps only attention totals; per-head diagnostics need
# the eager path (``ab_harness.resolve_spec`` reads this for launch_ab runs).
SUPPORTS_STACKED = False


def _legacy(cfg):
    cfg["nn_poisson_log_rate"] = False
    return cfg


def _log_rate(cfg):
    cfg["nn_poisson_log_rate"] = True
    return cfg


VARIANTS = [
    Variant("baseline", cfg_mutator=_legacy),
    Variant("log_rate", cfg_mutator=_log_rate, expect_ridge_identical=True),
]


def metric_fn(result, position):
    # The harness default uses full fantasy points. Keep all model and head
    # diagnostics on the same regular-season rows and projected components.
    frame = comparison_model_totals(regular_season_rows(result["test_df"]), position, rescore=True)
    frame["fantasy_points"] = comparison_actuals(frame, position)
    if frame.empty or frame["fantasy_points"].isna().any():
        raise ValueError(f"Shared actual components unavailable for {position}")
    cfg = get_config(position)
    # Report both arms on the same targets, including the legacy shorthand.
    poisson = poisson_log_rate_targets(
        cfg.get("head_losses") or {}, cfg.get("poisson_targets") or ()
    )
    diagnostics = {}
    for model, prefix in (("NN", "nn"), ("Attention NN", "attn_nn")):
        for target in sorted(poisson):
            column = f"pred_{prefix}_{target}"
            if column not in frame:
                raise ValueError(
                    f"Sparse-head validation requires {column}. Use eager execution "
                    "(--no-stacked-seeds) so per-target predictions are retained."
                )
            predicted = frame[column].to_numpy(dtype=float)
            actual = frame[target].to_numpy(dtype=float)
            error = predicted - actual
            diagnostics[f"{model}:{target}"] = {
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt(np.square(error).mean())),
                "bias": float(error.mean()),
                "zero_fraction": float((predicted == 0).mean()),
                "mean_prediction": float(predicted.mean()),
                "mean_actual": float(actual.mean()),
                "poisson_nll": float(
                    (predicted - actual * np.log(np.maximum(predicted, 1e-8))).mean()
                ),
                "n": len(actual),
            }
    for prefix in ("nn", "attn_nn"):
        total = f"pred_{prefix}_total"
        if total not in frame or not np.isfinite(frame[total]).all():
            raise ValueError(f"Shared forecast components unavailable for {total}")
    return {**default_metric_fn({"test_df": frame}, position), **diagnostics}


def main(argv=None):
    # The stacked harness retains only attention totals. This spec needs the
    # individual heads to detect collapse; default to the eager production path.
    args = sys.argv[1:] if argv is None else argv
    return ab_main("src.tuning.ab_poisson_log_rate", ["--no-stacked-seeds", *args])


if __name__ == "__main__":
    main()
