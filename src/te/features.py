from functools import partial

from src.features.engineer import flatten_include_features
from src.shared.feature_build import compute_receiver_features
from src.shared.feature_build import fill_receiver_nans as fill_nans
from src.te.config import POSITION_CONFIG

__all__ = ["get_feature_columns", "add_specific_features", "fill_nans"]

_compute_features = partial(compute_receiver_features, position="TE")


def get_feature_columns() -> list[str]:
    """Return the complete ordered list of feature columns for the TE model."""
    return flatten_include_features(POSITION_CONFIG.include_features)


def add_specific_features(train_df, val_df, test_df, full_train=None):
    """Add the TE-specific engineered features to each split.

    ``full_train`` is accepted for the shared ``add_features_fn`` contract
    (#574/#531) but unused: TE runs at ``min_games_per_season=1`` (no train
    filter), so the within-frame team-TE-target denominators in the red-zone /
    opportunity block are already complete (no undercount to correct).
    """
    for df in [train_df, val_df, test_df]:
        _compute_features(df)
    return train_df, val_df, test_df
