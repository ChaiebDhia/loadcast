"""Peak-risk alerts: from a point forecast and its error history to ``P(tomorrow is a peak day)``.

A "peak day" is a day whose maximum hourly load reaches a threshold (by default the 90th
percentile of the building's *training* daily peaks). That is the quantity demand charges and
load-shedding programmes care about, and it is something an operator can act on, which an
interval alone is not.

The probability comes from the empirical distribution of *relative* peak errors on the
calibration days: ``P = share of past errors e with predicted_peak * (1 + e) >= threshold``,
with add-one smoothing so no probability is ever claimed to be exactly 0 or 1 from a finite
sample. This is a split-conformal predictive distribution for the daily peak.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]


def daily_peaks(series: pd.Series, tz: str) -> pd.Series:
    """Maximum hourly value per *local* calendar day, keeping only complete 24-hour days."""
    local_dates = pd.DatetimeIndex(series.index).tz_convert(tz).date
    grouped = series.groupby(local_dates)
    peaks = grouped.max()
    return peaks[grouped.count() == 24].astype(float)


class PeakRiskModel:
    """Probability that a day's peak reaches the high-demand threshold."""

    def __init__(self, quantile: float = 0.9) -> None:
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must be in (0, 1)")
        self.quantile = quantile
        self.threshold = float("nan")
        self._rel_errors: FloatArray = np.array([])

    def fit(
        self,
        peak_actual_train: npt.ArrayLike,
        peak_actual_cal: npt.ArrayLike,
        peak_pred_cal: npt.ArrayLike,
    ) -> PeakRiskModel:
        """Threshold comes from training days only; error history from calibration days only."""
        self.threshold = float(
            np.quantile(np.asarray(peak_actual_train, dtype=float), self.quantile)
        )
        actual = np.asarray(peak_actual_cal, dtype=float)
        pred = np.asarray(peak_pred_cal, dtype=float)
        if actual.size == 0 or actual.shape != pred.shape:
            raise ValueError("calibration peaks must be non-empty and the same length")
        self._rel_errors = np.sort((actual - pred) / pred)
        return self

    def probability(self, peak_pred: npt.ArrayLike) -> FloatArray:
        if self._rel_errors.size == 0:
            raise RuntimeError("model is not fitted")
        pred = np.asarray(peak_pred, dtype=float)
        needed = self.threshold / pred - 1.0  # smallest relative error that reaches the threshold
        n = self._rel_errors.size
        exceed = n - np.searchsorted(self._rel_errors, needed, side="left")
        return np.asarray((exceed + 1.0) / (n + 1.0), dtype=float)

    def outcome(self, peak_actual: npt.ArrayLike) -> npt.NDArray[np.int_]:
        """1 where the realised peak reached the threshold."""
        return (np.asarray(peak_actual, dtype=float) >= self.threshold).astype(int)


def alert_metrics(
    p: npt.ArrayLike, outcome: npt.ArrayLike, tau: float = 0.5
) -> dict[str, float | int]:
    """Precision and recall of the rule "alert when probability >= tau" (NaN when undefined)."""
    alert = np.asarray(p, dtype=float) >= tau
    truth = np.asarray(outcome, dtype=int) == 1
    tp = int(np.sum(alert & truth))
    fp = int(np.sum(alert & ~truth))
    fn = int(np.sum(~alert & truth))
    precision = tp / (tp + fp) if tp + fp > 0 else float("nan")
    recall = tp / (tp + fn) if tp + fn > 0 else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall}
