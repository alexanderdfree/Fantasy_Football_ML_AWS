"""Training-only preprocessing for inner linear-model validation folds."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from src.shared.models import RidgeModel, clamp_nonnegative_prediction


def expanding_indices(split_values, n_folds):
    """Yield train and validation row indices for successive whole periods."""
    if n_folds < 1:
        raise ValueError("At least one validation period is required")
    periods = np.unique(split_values)
    return [
        (np.flatnonzero(split_values < period), np.flatnonzero(split_values == period))
        for period in periods[1:][-n_folds:]
    ]


@dataclass(frozen=True)
class LinearFold:
    X_train: np.ndarray
    X_val: np.ndarray
    y_train: Mapping[str, np.ndarray]
    y_val: Mapping[str, np.ndarray]

    def ridge_basis(self, components):
        """Fit once per fold, before the grid fans out to worker threads."""
        model = RidgeModel(pca_n_components=components)
        return LinearFold(
            model.fit_basis(self.X_train),
            model.transform_basis(self.X_val),
            self.y_train,
            self.y_val,
        )

    def predict_ridge(self, target, alpha, *, nonnegative=True):
        """Run the usual Ridge solver on a precomputed fold basis."""
        solver = RidgeModel(alpha=alpha).model
        solver.fit(self.X_train, self.y_train[target])
        prediction = solver.predict(self.X_val)
        return clamp_nonnegative_prediction(prediction) if nonnegative else prediction


@dataclass
class LinearFoldSource:
    """One outer fit's unfiltered rows and its production feature preparer.

    K and D/ST providers leave context values unfilled until preparation.
    Cache once per outer fit across all Ridge targets. The shared feature
    cache handles reuse across outer fits by raw frame, recipe and side inputs.
    """

    position: str
    cfg: Mapping
    frame: pd.DataFrame
    prepare: Callable

    @cached_property
    def folds(self) -> list[LinearFold]:
        col = self.cfg.get("cv_split_column", "season")
        periods = self.frame[col].to_numpy()
        if col == "week":
            # A week override must remain chronological across season boundaries.
            periods = self.frame["season"].to_numpy() * 100 + periods
        indices = expanding_indices(periods, self.cfg.get("ridge_cv_folds", 4))
        if not indices:
            raise ValueError(f"{self.position}: no earlier period for linear validation")
        folds = []
        for train, val in indices:
            data = self.prepare(
                self.position, self.cfg, self.frame.iloc[train], self.frame.iloc[val]
            )
            if not len(data.X_train) or not len(data.X_val):
                raise ValueError(f"{self.position}: empty inner fold at {periods[val[0]]}")
            folds.append(LinearFold(data.X_train, data.X_val, data.y_train, data.y_val))
        return folds
