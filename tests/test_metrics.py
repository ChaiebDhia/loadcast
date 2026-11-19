"""Metric tests against hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pytest

from loadcast import metrics as m


def test_cv_rmse_and_nmbe_known_values() -> None:
    y = np.array([10.0, 10.0, 10.0, 10.0])
    yhat = np.array([12.0, 8.0, 12.0, 8.0])
    assert m.cv_rmse(y, yhat) == pytest.approx(100 * math.sqrt(16 / 3) / 10)
    assert m.nmbe(y, yhat) == pytest.approx(0.0)
    assert m.nmbe(y, y - 1.0) == pytest.approx(100 * 4 / (3 * 10))  # forecast too low -> positive
    assert m.mae(y, yhat) == pytest.approx(2.0)


def test_perfect_forecast_scores_zero() -> None:
    y = np.array([3.0, 5.0, 8.0])
    assert m.cv_rmse(y, y) == 0.0 and m.mae(y, y) == 0.0


def test_ashrae14_thresholds() -> None:
    assert m.passes_ashrae14_hourly(29.9, -9.9)
    assert not m.passes_ashrae14_hourly(30.1, 0.0)
    assert not m.passes_ashrae14_hourly(10.0, 10.1)


def test_bad_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        m.cv_rmse([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        m.mae([1.0], [1.0])


def test_coverage_width_and_interval_score() -> None:
    y = np.array([5.0, 7.0, 10.0])
    lo = np.array([4.0, 8.0, 9.0])
    hi = np.array([6.0, 9.0, 11.0])
    assert m.coverage(y, lo, hi) == pytest.approx(2 / 3)
    # widths are 2, 1, 2 -> mean 5/3; mean load is 22/3
    assert m.relative_width(y, lo, hi) == pytest.approx(5 / 22)
    # 7 is 1 below lo=8 -> penalty (2/0.1)*1 = 20 added to that interval's width of 1
    assert m.interval_score(y, lo, hi, alpha=0.1) == pytest.approx((2 + 21 + 2) / 3)


def test_brier_and_auroc() -> None:
    assert m.brier([1.0, 0.0], [1, 0]) == 0.0
    assert m.brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert m.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert m.auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert math.isnan(m.auroc([0.3, 0.6], [1, 1]))  # one class only -> undefined, not a crash


def test_reliability_and_ece() -> None:
    p = [0.5, 0.5, 0.5, 0.5]
    assert m.expected_calibration_error(p, [1, 0, 1, 0]) == pytest.approx(0.0)
    assert m.expected_calibration_error([0.9] * 4, [0, 0, 0, 0]) == pytest.approx(0.9)
    table = m.reliability_table([0.05, 0.95, 0.95], [0, 1, 1], bins=10)
    assert [row[2] for row in table] == [1, 2] and table[1][1] == 1.0


def test_wilson_interval_matches_textbook_values() -> None:
    lo, hi = m.wilson_interval(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    lo0, hi0 = m.wilson_interval(0, 10)
    assert lo0 == 0.0 and hi0 == pytest.approx(0.2775, abs=1e-3)
    with pytest.raises(ValueError):
        m.wilson_interval(0, 0)


def test_bootstrap_is_deterministic_and_covers_the_mean() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(10.0, 2.0, 200)
    a = m.bootstrap_mean_ci(values, seed=1)
    assert a == m.bootstrap_mean_ci(values, seed=1)
    mean, lo, hi = a
    assert lo < mean < hi and hi - lo < 1.0
    assert m.bootstrap_mean_ci([4.0, 4.0, 4.0]) == (4.0, 4.0, 4.0)
    with pytest.raises(ValueError):
        m.bootstrap_mean_ci([float("nan")])


def test_paired_difference_ignores_nan_pairs_and_detects_a_shift() -> None:
    a = np.array([5.0, 6.0, 7.0, np.nan, 9.0])
    b = np.array([4.0, 5.0, 6.0, 8.0, 8.0])
    mean, lo, hi = m.paired_bootstrap_diff(a, b)
    assert mean == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    with pytest.raises(ValueError):
        m.paired_bootstrap_diff([1.0], [1.0, 2.0])
