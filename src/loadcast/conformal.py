"""Conformal prediction intervals with finite-sample guarantees, adapted to time series.

Three interval methods are provided and compared in the evaluation:

``SplitConformal(normalize=False)``
    Classic split conformal: one constant half-width from the calibration residuals.
``SplitConformal(normalize=True)``
    Same, but residuals are divided by the forecast level, so intervals widen when the load is
    high (buildings are far noisier at 100 kW than at 40 kW).
:func:`rolling_intervals`
    A rolling calibration window that only uses errors that would really be known at issue time
    (a ``delay_days`` lag), optionally with Adaptive Conformal Inference (Gibbs & Candes, 2021),
    which nudges the miscoverage level up or down after each day to chase the target coverage
    when the data drift away from the calibration period.

Split conformal guarantees ``P(y in interval) >= 1 - alpha`` only if calibration and test points
are exchangeable. Hourly loads are not (seasons drift), which is exactly why the rolling variants
exist and why the evaluation reports measured coverage instead of assuming the guarantee.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

HOURS_PER_DAY = 24
ALPHA_BOUNDS = (0.005, 0.5)


def conformal_quantile(scores: npt.ArrayLike, alpha: float) -> float:
    """The ``ceil((n + 1)(1 - alpha))``-th smallest score; ``inf`` if there are too few scores."""
    s = np.asarray(scores, dtype=float)
    n = s.size
    if n == 0:
        raise ValueError("no calibration scores")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return float(np.partition(s, k - 1)[k - 1])


def _scale(yhat: FloatArray, floor: float, normalized: bool) -> FloatArray:
    return np.maximum(yhat, floor) if normalized else np.ones_like(yhat)


class SplitConformal:
    """Split conformal intervals around a point forecast (see module docstring)."""

    def __init__(self, alpha: float = 0.1, *, normalize: bool = False, floor_frac: float = 0.1):
        self.alpha = alpha
        self.normalize = normalize
        self.floor_frac = floor_frac
        self.quantile = math.nan
        self.floor = 0.0

    def fit(self, y_cal: npt.ArrayLike, yhat_cal: npt.ArrayLike) -> SplitConformal:
        y = np.asarray(y_cal, dtype=float)
        yhat = np.asarray(yhat_cal, dtype=float)
        self.floor = self.floor_frac * float(np.mean(y))
        scores = np.abs(y - yhat) / _scale(yhat, self.floor, self.normalize)
        self.quantile = conformal_quantile(scores, self.alpha)
        return self

    def interval(self, yhat: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        if math.isnan(self.quantile):
            raise RuntimeError("model is not fitted")
        f = np.asarray(yhat, dtype=float)
        half = self.quantile * _scale(f, self.floor, self.normalize)
        return np.maximum(f - half, 0.0), f + half  # a building cannot use negative energy


def rolling_intervals(
    y: npt.ArrayLike,
    yhat: npt.ArrayLike,
    n_cal: int,
    alpha: float = 0.1,
    *,
    window_days: int = 60,
    delay_days: int = 2,
    gamma: float = 0.0,
    normalized: bool = True,
    floor_frac: float = 0.1,
) -> tuple[FloatArray, FloatArray, list[float]]:
    """Day-by-day rolling conformal intervals for the rows after ``n_cal``.

    Rows are hourly and split into 24-row day blocks. For test day ``d`` the calibration set is the
    errors of days ``d - delay_days - window_days + 1 .. d - delay_days`` (calibration days first,
    then already-realised test days). The delay matches the forecast protocol: when day ``d`` is
    issued, the last two days of actuals do not exist yet.

    ``gamma > 0`` enables Adaptive Conformal Inference: after each realised day the working
    miscoverage level moves by ``gamma * (alpha - observed_miss_rate)``.

    Returns ``(lo, hi, alpha_trace)`` for the test rows (``len(y) - n_cal``) and the working alpha
    used for each test day.
    """
    obs = np.asarray(y, dtype=float)
    pred = np.asarray(yhat, dtype=float)
    if obs.shape != pred.shape or obs.ndim != 1:
        raise ValueError("y and yhat must be 1-D arrays of equal length")
    if n_cal % HOURS_PER_DAY != 0 or n_cal < (delay_days + 1) * HOURS_PER_DAY:
        raise ValueError("n_cal must be a whole number of days, at least delay_days + 1")
    n = obs.size
    block = np.arange(n) // HOURS_PER_DAY
    first_test = n_cal // HOURS_PER_DAY
    floor = floor_frac * float(np.mean(obs[:n_cal]))
    scale = _scale(pred, floor, normalized)
    scores = np.abs(obs - pred) / scale
    lo = np.full(n, np.nan)
    hi = np.full(n, np.nan)
    miss_rate: dict[int, float] = {}
    alpha_now = alpha
    trace: list[float] = []
    for d in range(first_test, int(block[-1]) + 1):
        last_known = d - delay_days
        if gamma > 0.0 and last_known >= first_test:
            alpha_now = float(
                np.clip(alpha_now + gamma * (alpha - miss_rate[last_known]), *ALPHA_BOUNDS)
            )
        window = (block >= max(0, last_known - window_days + 1)) & (block <= last_known)
        q = conformal_quantile(scores[window], alpha_now)
        rows = block == d
        half = q * scale[rows]
        lo[rows] = np.maximum(pred[rows] - half, 0.0)
        hi[rows] = pred[rows] + half
        miss_rate[d] = float(np.mean((obs[rows] < lo[rows]) | (obs[rows] > hi[rows])))
        trace.append(alpha_now)
    return lo[n_cal:], hi[n_cal:], trace
