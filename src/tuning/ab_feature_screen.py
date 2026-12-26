"""Plackett–Burman feature-family screen on the production Ridge configuration.

The eight core families retain their original order and all 12 design rows.
Each arm filters both the flat and attention-static paths. The shared family
map comes from the position configs because the runtime cfg has already
flattened those categories (#1172). The extended and sub-family screens
disable PCA, whereas this screen keeps the production setting throughout.

    python -m src.tuning.ab_feature_screen --list
    python -m src.tuning.launch_ab --spec src.tuning.ab_feature_screen
    python -m src.tuning.ab_feature_screen --positions WR --no-stacked-seeds
"""

from __future__ import annotations

from src.tuning.ab_harness import ab_main
from src.tuning.feature_groups import (
    CORE_FAMILIES,
    build_drop_variants,
    main_effects,
    skill_family_columns,
)

POSITIONS = ["RB"]
BASELINE = "baseline"
SCREENED_FAMILIES = CORE_FAMILIES
VARIANTS, ROW_DROPS = build_drop_variants(
    skill_family_columns(SCREENED_FAMILIES), disable_pca=False
)


def feature_main_effects(
    variant_seed_mae: dict[str, dict[int, float]],
) -> dict[str, dict[str, float]]:
    """Mean within-seed MAE when a family is dropped minus when it is kept."""
    return main_effects(variant_seed_mae, ROW_DROPS, SCREENED_FAMILIES)


if __name__ == "__main__":
    ab_main(__spec__.name)
