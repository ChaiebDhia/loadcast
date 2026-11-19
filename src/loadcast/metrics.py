"""Accuracy, interval and probability metrics, plus the resampling used to report them.

Accuracy uses the ASHRAE Guideline 14 yardsticks that building-energy engineers already know:
CV(RMSE) and NMBE, with the published hourly acceptance thresholds (CV(RMSE) <= 30 %,
|NMBE| <= 10 %). They are used here as a familiar scale for out-of-sample forecasts, not as a
claim that a forecast is a calibrated simulation model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from sklearn.metrics import roc_auc_score

FloatArray = npt.NDArray[np.float64]

ASHRAE14_HOURLY_CVRMSE = 30.0
ASHRAE14_HOURLY_NMBE = 10.0


def _arrays(y: npt.ArrayLike, yhat: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    a = np.asarray(y, dtype=float)
    b = np.asarray(yhat, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("expected two 1-D arrays of equal length >= 2")
    return a, b


def cv_rmse(y: npt.ArrayLike, yhat: npt.ArrayLike, p: int = 1) -> float:
    """Coefficient of variation of the RMSE in percent, ``sqrt(SSE / (n - p)) / mean(y)``."""
    a, b = _arrays(y, yhat)
    return float(100.0 * math.sqrt(np.sum((a - b) ** 2) / (a.size - p)) / np.mean(a))


def nmbe(y: npt.ArrayLike, yhat: npt.ArrayLike, p: int = 1) -> float:
    """Normalised mean bias error in percent; positive means the forecast is too low."""
    a, b = _arrays(y, yhat)
    return float(100.0 * np.sum(a - b) / ((a.size - p) * np.mean(a)))


def mae(y: npt.ArrayLike, yhat: npt.ArrayLike) -> float:
    a, b = _arrays(y, yhat)
    return float(np.mean(np.abs(a - b)))


def passes_ashrae14_hourly(cv: float, bias: float) -> bool:
    return cv <= ASHRAE14_HOURLY_CVRMSE and abs(bias) <= ASHRAE14_HOURLY_NMBE


def coverage(y: npt.ArrayLike, lo: npt.ArrayLike, hi: npt.ArrayLike) -> float:
    """Share of observations inside ``[lo, hi]``."""
    a = np.asarray(y, dtype=float)
    return float(np.mean((a >= np.asarray(lo, dtype=float)) & (a <= np.asarray(hi, dtype=float))))


def relative_width(y: npt.ArrayLike, lo: npt.ArrayLike, hi: npt.ArrayLike) -> float:
    """Mean interval width over mean observed load (unit-free, comparable across buildings)."""
    a = np.asarray(y, dtype=float)
    return float(np.mean(np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)) / np.mean(a))


def interval_score(y: npt.ArrayLike, lo: npt.ArrayLike, hi: npt.ArrayLike, alpha: float) -> float:
    """Winkler/Gneiting-Raftery interval score: width plus a penalty ``2/alpha`` per unit missed."""
    a = np.asarray(y, dtype=float)
    low = np.asarray(lo, dtype=float)
    high = np.asarray(hi, dtype=float)
    penalty = (2.0 / alpha) * (np.maximum(low - a, 0.0) + np.maximum(a - high, 0.0))
    return float(np.mean(high - low + penalty))


def brier(p: npt.ArrayLike, outcome: npt.ArrayLike) -> float:
    """Mean squared error of probability forecasts; 0 is perfect, lower is better."""
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(outcome, dtype=float)) ** 2))


def auroc(p: npt.ArrayLike, outcome: npt.ArrayLike) -> float:
    """Area under the ROC curve; NaN if only one class is present."""
    o = np.asarray(outcome, dtype=int)
    if o.min() == o.max():
        return float("nan")
    return float(roc_auc_score(o, np.asarray(p, dtype=float)))


def reliability_table(
    p: npt.ArrayLike, outcome: npt.ArrayLike, bins: int = 10
) -> list[tuple[float, float, int]]:
    """Per probability bin: (mean forecast probability, observed frequency, count)."""
    probs = np.asarray(p, dtype=float)
    obs = np.asarray(outcome, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(probs, edges[1:-1]), 0, bins - 1)
    rows: list[tuple[float, float, int]] = []
    for b in range(bins):
        mask = which == b
        if mask.any():
            rows.append((float(probs[mask].mean()), float(obs[mask].mean()), int(mask.sum())))
    return rows


def expected_calibration_error(p: npt.ArrayLike, outcome: npt.ArrayLike, bins: int = 10) -> float:
    """Count-weighted mean gap between forecast probability and observed frequency."""
    rows = reliability_table(p, outcome, bins)
    total = sum(n for _, _, n in rows)
    return float(sum(abs(mp - freq) * n for mp, freq, n in rows) / total)


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion; well behaved at 0 and 1, unlike the Wald interval."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    phat = successes / trials
    denom = 1.0 + z**2 / trials
    centre = (phat + z**2 / (2 * trials)) / denom
    half = z * math.sqrt(phat * (1 - phat) / trials + z**2 / (4 * trials**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_mean_ci(
    values: Sequence[float] | FloatArray,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Cluster bootstrap of a mean: resample *buildings* with replacement.

    Hours inside a building are strongly autocorrelated, so the building, not the hour, is the
    independent unit. Returns ``(mean, lower, upper)``.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("no finite values")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap_diff(
    a: Sequence[float] | FloatArray,
    b: Sequence[float] | FloatArray,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Cluster bootstrap CI of the mean paired difference ``a - b`` across buildings."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("paired samples must have equal length")
    keep = np.isfinite(x) & np.isfinite(y)
    return bootstrap_mean_ci(x[keep] - y[keep], n_boot=n_boot, seed=seed, level=level)
