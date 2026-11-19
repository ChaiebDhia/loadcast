"""Peak-risk tests, centred on calibration: a stated 30 % should happen about 30 % of the time."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from loadcast import data, peaks
from loadcast import metrics as m


def test_daily_peaks_use_local_days_and_drop_partial_days() -> None:
    b = data.synthetic_building(seed=0, days=10, tz="America/New_York")
    series = b.load.iloc[5:-7]  # starts and ends mid-day in UTC
    result = peaks.daily_peaks(series, b.tz)
    local_dates = np.asarray(series.index.tz_convert(b.tz).date)
    counts = pd.Series(local_dates).value_counts()
    complete_days = sorted(d for d, n in counts.items() if n == 24)
    assert list(result.index) == complete_days  # partial first and last days are dropped
    for day in complete_days:  # each peak is the maximum of exactly that local day
        assert result[day] == series.to_numpy()[local_dates == day].max()


def test_probability_is_monotone_bounded_and_smoothed() -> None:
    train = np.linspace(80.0, 120.0, 100)
    pred = np.linspace(80.0, 120.0, 50)
    model = peaks.PeakRiskModel(0.9).fit(train, pred * 1.0, pred)  # forecasts were exact
    grid = np.linspace(60.0, 140.0, 81)
    p = model.probability(grid)
    assert (np.diff(p) >= 0).all() and p.min() > 0.0 and p.max() <= 1.0
    n = 50
    assert p[0] == pytest.approx(1 / (n + 1))  # never claims exactly 0 from a finite sample
    assert p[-1] == pytest.approx(1.0)


def test_threshold_uses_training_days_only() -> None:
    model = peaks.PeakRiskModel(0.9).fit(np.arange(1.0, 101.0), [500.0, 600.0], [500.0, 600.0])
    assert model.threshold == pytest.approx(np.quantile(np.arange(1.0, 101.0), 0.9))


def test_probabilities_are_calibrated_on_data_that_follow_the_model() -> None:
    """Peaks = forecast x (1 + e), e ~ N(0, 0.08): probabilities must match frequencies."""
    rng = np.random.default_rng(0)

    def draw(n: int) -> tuple[np.ndarray, np.ndarray]:
        pred = rng.uniform(70.0, 130.0, n)
        return pred, pred * (1.0 + rng.normal(0.0, 0.08, n))

    pred_cal, act_cal = draw(2000)
    pred_test, act_test = draw(20_000)
    model = peaks.PeakRiskModel(0.9).fit(act_cal, act_cal, pred_cal)
    p, outcome = model.probability(pred_test), model.outcome(act_test)
    assert m.expected_calibration_error(p, outcome) < 0.03
    climatology = np.full_like(p, outcome.mean())
    assert m.brier(p, outcome) < 0.7 * m.brier(climatology, outcome)
    assert m.auroc(p, outcome) > 0.9


def test_alert_metrics_known_values() -> None:
    result = peaks.alert_metrics([0.9, 0.8, 0.2, 0.7], [1, 0, 1, 0], tau=0.5)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 1)
    assert result["precision"] == pytest.approx(1 / 3) and result["recall"] == pytest.approx(0.5)
    none = peaks.alert_metrics([0.1, 0.2], [0, 0])
    assert math.isnan(none["precision"]) and math.isnan(none["recall"])


def test_bad_inputs() -> None:
    with pytest.raises(ValueError):
        peaks.PeakRiskModel(1.5)
    with pytest.raises(RuntimeError):
        peaks.PeakRiskModel().probability([1.0])
    with pytest.raises(ValueError):
        peaks.PeakRiskModel().fit([1.0, 2.0], [], [])
