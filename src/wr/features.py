from functools import partial

from src.features.engineer import flatten_include_features
from src.shared.feature_build import compute_receiver_features
from src.shared.feature_build import fill_receiver_nans as fill_nans
from src.wr.config import POSITION_CONFIG

__all__ = ["get_feature_columns", "add_specific_features", "fill_nans"]

_compute_features = partial(compute_receiver_features, position="WR")


def get_feature_columns() -> list[str]:
    """Return the complete ordered list of feature columns for the WR model."""
    return flatten_include_features(POSITION_CONFIG.include_features)


def add_specific_features(train_df, val_df, test_df, full_train=None):
    """Add the WR-specific engineered features to each split.

    ``team_wr_target_share_L3`` divides player targets by the team's WR-target
    total per game. When ``full_train`` (the pre-min-games-filter train) is
    supplied, those totals are computed over it — not the filtered ``train_df`` —
    so dropped low-volume WRs don't undercount the denominator (#531). Only the
    min-games-filtered rows are returned; ``fill_nans`` + the StandardScaler
    still fit on those filtered rows in ``build_position_features`` (#569).
    """
    base_train = train_df if full_train is None else full_train
    for df in [base_train, val_df, test_df]:
        _compute_features(df)
    if full_train is None:
        return base_train, val_df, test_df
    train_out = base_train[base_train.index.isin(train_df.index)]
    return train_out, val_df, test_df
