"""Forecasting models, from a naive baseline up to a physics + machine-learning hybrid.

All models share one interface: ``fit(X, y)`` on a feature table from
:func:`loadcast.features.make_features`, then ``predict(X)`` returning a NumPy array.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]


class Forecaster(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Forecaster: ...

    def predict(self, X: pd.DataFrame) -> FloatArray: ...


class SeasonalNaive:
    """Forecast = the same hour one week earlier (falls back to 48 h ago, then the mean).

    The baseline every other model has to beat. If a complex model cannot beat this, it is not
    earning its complexity.
    """

    def __init__(self) -> None:
        self._mean = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SeasonalNaive:
        self._mean = float(np.nanmean(y.to_numpy(dtype=float)))
        return self

    def predict(self, X: pd.DataFrame) -> FloatArray:
        week = X["lag168"].to_numpy(dtype=float)
        out = np.where(np.isnan(week), X["lag48"].to_numpy(dtype=float), week)
        return np.where(np.isnan(out), self._mean, out).astype(float)


class ChangePointModel:
    """Schedule + heating + cooling: the classic building-energy "change-point" regression.

    ``load = base[hour_of_week] + heat * max(T_heat - T, 0) + cool * max(T - T_cool, 0)``

    * ``base`` is a separate level for each of the 168 hours of the week (the occupancy schedule).
    * ``T_heat`` and ``T_cool`` are balance temperatures below/above which heating/cooling load
      appears. They are chosen by a grid search on the training data only.
    * Slopes are fitted by ordinary least squares.

    It is physically interpretable (you can read the balance points and slopes), which is why it
    is the backbone of the hybrid model and not just a baseline.
    """

    HEAT_GRID: tuple[int, ...] = tuple(range(6, 20, 2))
    COOL_GRID: tuple[int, ...] = tuple(range(14, 28, 2))

    def __init__(self) -> None:
        self.base = np.zeros(168)
        self.heat_slope = 0.0
        self.cool_slope = 0.0
        self.t_heat = 14.0
        self.t_cool = 20.0
        self._fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ChangePointModel:
        how = X["hour_of_week"].to_numpy(dtype=int)
        temp = X["temp_c"].to_numpy(dtype=float)
        target = y.to_numpy(dtype=float)
        ok = np.isfinite(temp) & np.isfinite(target)
        how, temp, target = how[ok], temp[ok], target[ok]
        if how.size < 168:
            raise ValueError("need at least one week of data to fit")
        onehot = np.zeros((how.size, 168))
        onehot[np.arange(how.size), how] = 1.0
        counts = onehot.sum(axis=0)
        best: tuple[float, FloatArray, float, float] | None = None
        for t_heat in self.HEAT_GRID:
            for t_cool in self.COOL_GRID:
                if t_cool < t_heat:
                    continue
                design = np.column_stack(
                    [onehot, np.maximum(t_heat - temp, 0.0), np.maximum(temp - t_cool, 0.0)]
                )
                coef, *_ = np.linalg.lstsq(design, target, rcond=None)
                sse = float(np.sum((design @ coef - target) ** 2))
                if best is None or sse < best[0]:
                    best = (sse, coef, float(t_heat), float(t_cool))
        assert best is not None
        _, coef, self.t_heat, self.t_cool = best
        self.base = coef[:168].copy()
        self.base[counts == 0] = float(target.mean())  # hours of the week never seen in training
        self.heat_slope, self.cool_slope = float(coef[168]), float(coef[169])
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> FloatArray:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        temp = X["temp_c"].to_numpy(dtype=float)
        heat = np.where(np.isnan(temp), 0.0, np.maximum(self.t_heat - temp, 0.0))
        cool = np.where(np.isnan(temp), 0.0, np.maximum(temp - self.t_cool, 0.0))
        base = self.base[X["hour_of_week"].to_numpy(dtype=int)]
        return np.asarray(base + self.heat_slope * heat + self.cool_slope * cool, dtype=float)

    def params(self) -> dict[str, float]:
        """The interpretable parameters, for reports and sanity checks."""
        return {
            "t_heat": self.t_heat,
            "t_cool": self.t_cool,
            "heat_slope": self.heat_slope,
            "cool_slope": self.cool_slope,
        }
