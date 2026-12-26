"""Screen WR Ridge variants using one development season.

Rank PCR and aggressive feature drops by PPR RMSE. FF_DEVELOPMENT_SEASON
selects the scored year. The search never reads the confirmation partitions.

Usage:
    python -m src.wr.benchmark_ridge_variants
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.shared.evaluation import compute_target_metrics
from src.shared.models import RidgeMultiTarget
from src.shared.pipeline import _prepare_position_data, _tune_ridge_alphas_cv
from src.shared.registry import get_config
from src.training.ridge_folds import LinearFoldSource
from src.tuning.development import general_frames
from src.wr.config import POSITION_CONFIG

TARGETS = POSITION_CONFIG.targets

# ── Aggressive feature drops (on top of INCLUDE_FEATURES whitelist) ────────
EXTRA_DROPS = {
    # snap_pct L5 rolling — kept in production intentionally (see the
    # `if w != 5 or stat == "snap_pct"` guard in src/wr/config.py's
    # _INCLUDE_FEATURES). The aggressive variant drops it here to test the
    # r=0.993 redundancy-with-L8 claim; this is not an accidental retention.
    "rolling_mean_snap_pct_L5",
    "rolling_std_snap_pct_L5",
    "rolling_max_snap_pct_L5",
    # Redundant matchup features
    "opp_recv_pts_allowed_to_pos",  # r=0.993 with opp_fantasy_pts_allowed_to_pos
    "opp_rush_pts_allowed_to_pos",  # irrelevant for WR receiving
    # Prior-season receiving_yards — r>0.98 with fantasy_points priors
    "prior_season_mean_receiving_yards",
    "prior_season_std_receiving_yards",
    "prior_season_max_receiving_yards",
    # Prior-season receptions — r>0.97 with targets/fantasy_points priors
    "prior_season_mean_receptions",
    "prior_season_std_receptions",
    "prior_season_max_receptions",
    # Carry-related rolling — WRs rarely carry. (carry_share_L3/L5 were later
    # dropped from the WR whitelist entirely as sparse noise in PR #1320, so
    # they no longer need an EXTRA_DROPS entry here.)
    "rolling_mean_carries_L3",
    "rolling_std_carries_L3",
    "rolling_max_carries_L3",
    "rolling_mean_carries_L8",
    "rolling_std_carries_L8",
    "rolling_max_carries_L8",
    # Prior-season carries
    "prior_season_mean_carries",
    "prior_season_std_carries",
    "prior_season_max_carries",
}


def _condition_number(X):
    """Condition number of scaled X."""
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    s = np.linalg.svd(X_s, compute_uv=False)
    return s[0] / s[-1] if s[-1] > 1e-15 else float("inf")


def _run_variant(name, prepared, source, pca_n=None):
    """Use the same feature projection in every inner fold and the outer fit."""
    t0 = time.time()
    cfg = source.cfg
    feature_cols = cfg["get_feature_columns_fn"]()
    X_train = prepared.train[feature_cols].to_numpy(dtype=np.float32)
    X_score = prepared.test[feature_cols].to_numpy(dtype=np.float32)
    cond = _condition_number(X_train)

    best_alphas = _tune_ridge_alphas_cv(
        X_train,
        prepared.y_train,
        prepared.train["season"].to_numpy(),
        targets=TARGETS,
        alpha_grids=cfg["ridge_alpha_grids"],
        n_cv_folds=cfg.get("ridge_cv_folds", 4),
        refine_points=cfg.get("ridge_refine_points", 5),
        pca_n_components=pca_n,
        cfg=cfg,
        fold_source=source,
    )
    model = RidgeMultiTarget(
        target_names=TARGETS,
        alpha=best_alphas,
        pca_n_components=pca_n,
        non_negative_targets=cfg["nn_non_negative_targets"],
    )
    model.fit(X_train, prepared.y_train)
    target_metrics = compute_target_metrics(prepared.y_test, model.predict(X_score), TARGETS)

    elapsed = time.time() - t0
    return {
        "name": name,
        "n_features": len(feature_cols),
        "pca_n": pca_n,
        "cond_number": cond,
        "best_alphas": best_alphas,
        "metrics": target_metrics,
        "elapsed": elapsed,
    }


def main():
    train, val, score = general_frames()
    cfg = get_config("WR")
    prepared = _prepare_position_data("WR", cfg, train, val, score)
    base_cols = list(prepared.feature_columns)
    aggressive_cols = [c for c in base_cols if c not in EXTRA_DROPS]
    # Reuse the same fold preparations across PCA sizes for a given projection.
    sources = {}
    for columns in (base_cols, aggressive_cols):
        variant_cfg = dict(cfg, get_feature_columns_fn=lambda cols=columns: list(cols))
        sources[tuple(columns)] = LinearFoldSource("WR", variant_cfg, train, _prepare_position_data)

    print(
        f"WR development season {score['season'].iloc[0]} "
        f"({len(prepared.train)} fit rows, {len(prepared.test)} scored)"
    )
    print(f"Base features: {len(base_cols)}, Aggressive features: {len(aggressive_cols)}")
    print(f"Dropped by aggressive: {len(base_cols) - len(aggressive_cols)}")
    dropped = sorted(set(base_cols) - set(aggressive_cols))
    for d in dropped:
        print(f"  - {d}")

    # ── Run variants ─────────────────────────────────────────────────────────
    variants = [
        ("1. baseline", base_cols, None),
        ("2. pcr_80", base_cols, 80),
        ("3. pcr_50", base_cols, 50),
        ("4. pcr_30", base_cols, 30),
        ("5. aggressive_drops", aggressive_cols, None),
        # The last arm uses the best development score among variants 2–4.
        ("6. aggressive_drops+pcr", aggressive_cols, None),
    ]

    results = []
    for name, cols, pca_n in variants:
        # For variant 6, use the best PCA from variants 2-4
        if name == "6. aggressive_drops+pcr" and results:
            pcr_results = [r for r in results if r["pca_n"] is not None]
            if pcr_results:
                best_pcr = min(pcr_results, key=lambda r: r["metrics"]["total"]["rmse"])
                pca_n = best_pcr["pca_n"]
                print(f"\n  [auto] Using PCA({pca_n}) from best PCR variant")

        print(f"\n{'=' * 60}")
        print(f"  Variant: {name} (features={len(cols)}, PCA={pca_n})")
        print(f"{'=' * 60}")

        r = _run_variant(name, prepared, sources[tuple(cols)], pca_n=pca_n)
        results.append(r)
        m = r["metrics"]["total"]
        print(
            f"  -> PPR RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R2={m['r2']:.3f}  "
            f"cond={r['cond_number']:.2e}  ({r['elapsed']:.1f}s)"
        )

    # ── Comparison table ─────────────────────────────────────────────────────
    # Per-target columns iterate ``TARGETS`` so all four raw stats (incl.
    # ``fumbles_lost``) render; pre-2024 versions hardcoded three stale
    # fantasy-points-era column labels (recv_fl/rush_fl/td_pts) whose data
    # rows actually printed receiving_tds/receiving_yards/receptions MAEs.
    label_map = {
        "receiving_tds": "rec_tds",
        "receiving_yards": "rec_yds",
        "receptions": "recs",
        "fumbles_lost": "fum_lost",
    }
    target_header = " ".join(f"{label_map.get(t, t[:8]):>8}" for t in TARGETS)
    header = (
        f"{'Variant':<28} {'Feats':>5} {'PCA':>4} {'Cond#':>10} "
        f"{'PPR RMSE':>10} {'Δ RMSE':>8} {'PPR MAE':>9} {'PPR R2':>9} "
        f"{target_header} {'Time':>6}"
    )
    table_width = len(header)
    print(f"\n\n{'=' * table_width}")
    print("  WR RIDGE VARIANT COMPARISON")
    print(f"{'=' * table_width}")
    print(header)
    print("-" * table_width)

    baseline_rmse = results[0]["metrics"]["total"]["rmse"]
    for r in results:
        m = r["metrics"]
        pca_str = str(r["pca_n"]) if r["pca_n"] else "-"
        cond_str = f"{r['cond_number']:.1e}" if r["cond_number"] < 1e15 else "inf"
        delta = m["total"]["rmse"] - baseline_rmse
        target_cells = " ".join(f"{m[t]['mae']:>8.3f}" for t in TARGETS)
        print(
            f"{r['name']:<28} {r['n_features']:>5} {pca_str:>4} {cond_str:>10} "
            f"{m['total']['rmse']:>10.3f} {delta:>+8.3f} "
            f"{m['total']['mae']:>9.3f} {m['total']['r2']:>9.3f} "
            f"{target_cells} {r['elapsed']:>5.1f}s"
        )

    print(f"{'=' * table_width}")

    # Per-target R2 table \u2014 iterate ``TARGETS`` so every raw stat (incl.
    # ``fumbles_lost``) renders. Pre-2024 versions hardcoded three columns
    # (recv_td/recv_yd/recs) and dropped fumbles_lost (M18 fix was incomplete
    # here \u2014 the MAE table above was migrated but this R2 table was missed).
    r2_target_header = " ".join(f"{label_map.get(t, t[:8]):>8}" for t in TARGETS)
    r2_hdr = f"{'Variant':<28} {'PPR':>8} {r2_target_header}"
    r2_width = len(r2_hdr)
    print(f"\n{'=' * r2_width}")
    print("  PER-TARGET R\u00b2 BY VARIANT")
    print(f"{'=' * r2_width}")
    print(r2_hdr)
    print("-" * r2_width)
    for r in results:
        m = r["metrics"]
        r2_cells = " ".join(f"{m[t]['r2']:>8.3f}" for t in TARGETS)
        print(f"{r['name']:<28} {m['total']['r2']:>8.3f} {r2_cells}")
    print(f"{'=' * r2_width}")

    best = min(results, key=lambda r: r["metrics"]["total"]["rmse"])
    print(
        f"\nBest variant: {best['name']} "
        f"(PPR RMSE={best['metrics']['total']['rmse']:.3f}, "
        f"MAE={best['metrics']['total']['mae']:.3f}, "
        f"R2={best['metrics']['total']['r2']:.3f})"
    )
    print(f"  Best alphas: {best['best_alphas']}")


if __name__ == "__main__":
    main()
