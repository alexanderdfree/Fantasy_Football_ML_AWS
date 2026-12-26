"""Lagged pandas windows shared by the split, live and per-position builders."""

import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer


class _GroupWindow(BaseIndexer):
    """Clip each trailing window to the first row of its group."""

    def __init__(self, starts: np.ndarray, window: int):
        super().__init__(window_size=window)
        self.end = np.arange(1, len(starts) + 1, dtype=np.int64)
        self.start = np.maximum(starts, self.end - window)

    def get_window_bounds(
        self, num_values=0, min_periods=None, center=None, closed=None, step=None
    ):
        return self.start, self.end


class GroupedHistory:
    """Shift once and reuse the group boundaries across columns and windows.

    Rows within each group must already be chronological. Use positional row
    numbers internally so even interleaved groups and duplicate index labels
    can be put back in the caller's order. Missing keys stay out of history,
    as in a groupby transform.
    """

    def __init__(
        self, df: pd.DataFrame, by: str | list[str], columns: list[str], *, shift: int = 1
    ):
        groups = df.groupby(by, sort=False)
        codes = groups.ngroup().reset_index(drop=True)
        lagged = groups[columns].shift(shift).reset_index(drop=True)
        self.index = df.index
        # The production builders normally have contiguous groups already.
        if not codes.is_monotonic_increasing:
            codes = codes.dropna().sort_values(kind="stable")
            lagged = lagged.iloc[codes.index]
        self.codes = codes.to_numpy()
        self.lagged = lagged
        self.starts = np.maximum.accumulate(
            np.where(codes.ne(codes.shift()), np.arange(len(codes), dtype=np.int64), 0)
        )

    def _restore(self, result: pd.DataFrame) -> pd.DataFrame:
        return result.reindex(pd.RangeIndex(len(self.index))).set_axis(self.index)

    def rolling(
        self, window: int, agg: str, *, min_periods: int = 1, columns: list[str] | None = None
    ) -> pd.DataFrame:
        # Keep pandas' own numerical kernels (including sample std and NaN
        # handling), without constructing a Series and Rolling per group.
        bounds = _GroupWindow(self.starts, window)
        values = self.lagged if columns is None else self.lagged[columns]
        rolling = values.rolling(bounds, min_periods=min_periods)
        return self._restore(getattr(rolling, agg)())

    def ewma(self, columns: list[str], span: int) -> pd.DataFrame:
        values = self.lagged[columns]
        if values.empty:
            return self._restore(values.astype(float))
        ewma = values.groupby(self.codes, sort=False).ewm(span=span, min_periods=1)
        return self._restore(ewma.mean().droplevel(0))
