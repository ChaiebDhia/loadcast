"""Conformal interval tests: guarantee, adaptation, and no peeking at unrealised actuals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from loadcast import conformal as c
from loadcast import metrics as m


def test_conformal_quantile_picks_the_right_order_statistic() -> None:
    scores = np.arange(1.0, 10.0)  # 9 scores
    assert c.conformal_quantile(scores, alpha=0.2) == 8.0  # ceil(10 * 0.8) = 8th smallest
    assert c.conformal_quantile(scores, alpha=0.01) == math.inf  # too few points to promise 99 %
    with pytest.raises(ValueError):
        c.conformal_quantile([], 0.1)


def test_split_conformal_meets_its_finite_sample_guarantee() -> None:
    rng = np.random.default_rng(0)
    yhat_cal, yhat_test = rng.uniform(50, 150, 500), rng.uniform(50, 150, 20_000)
    y_cal = yhat_cal + rng.normal(0, 5, 500)
    y_test = yhat_test + rng.normal(0, 5, 20_000)
    lo, hi = c.SplitConformal(alpha=0.1).fit(y_cal, yhat_cal).interval(yhat_test)
    assert 0.88 <= m.coverage(y_test, lo, hi) <= 0.93


def test_normalised_intervals_are_narrower_where_the_load_is_low() -> None:
    rng = np.random.default_rng(1)
    yhat = rng.uniform(20, 200, 4000)
    y = yhat * np.exp(rng.normal(0, 0.1, 4000))  # noise proportional to the level
    model = c.SplitConformal(alpha=0.1, normalize=True).fit(y[:2000], yhat[:2000])
    lo, hi = model.interval(yhat[2000:])
    width = hi - lo
    assert width[yhat[2000:] < 50].mean() < 0.5 * width[yhat[2000:] > 150].mean()
    assert 0.87 <= m.coverage(y[2000:], lo, hi) <= 0.93


def test_intervals_never_go_below_zero() -> None:
    model = c.SplitConformal(alpha=0.1).fit(
        [10.0, 12.0, 8.0, 9.0] * 10, [5.0, 20.0, 1.0, 15.0] * 10
    )
    lo, hi = model.interval([1.0, 2.0])
    assert (lo >= 0).all() and (hi > lo).all()


def test_unfitted_interval_is_an_error() -> None:
    with pytest.raises(RuntimeError):
        c.SplitConformal().interval([1.0])


def _drifting_series() -> tuple[np.ndarray, np.ndarray, int]:
    """Calibration noise sd=2, then the noise triples: the exchangeability assumption breaks."""
    rng = np.random.default_rng(2)
    n_cal, n_test = 60 * 24, 120 * 24
    yhat = np.full(n_cal + n_test, 100.0)
    noise = np.concatenate([rng.normal(0, 2, n_cal), rng.normal(0, 6, n_test)])
    return yhat + noise, yhat, n_cal


def test_rolling_and_aci_recover_coverage_that_split_conformal_loses() -> None:
    y, yhat, n_cal = _drifting_series()
    y_test = y[n_cal:]
    split = c.SplitConformal(alpha=0.1).fit(y[:n_cal], yhat[:n_cal])
    split_cov = m.coverage(y_test, *split.interval(yhat[n_cal:]))
    lo, hi, _ = c.rolling_intervals(y, yhat, n_cal, 0.1, window_days=30, normalized=False)
    rolling_cov = m.coverage(y_test, lo, hi)
    lo, hi, trace = c.rolling_intervals(
        y, yhat, n_cal, 0.1, window_days=30, gamma=0.05, normalized=False
    )
    aci_cov = m.coverage(y_test, lo, hi)
    assert split_cov < 0.70  # the guarantee is gone once the noise triples
    assert rolling_cov > split_cov + 0.10 and aci_cov > split_cov + 0.10
    assert aci_cov >= rolling_cov - 0.01
    assert len(trace) == 120 and min(trace) < 0.1  # ACI tightened alpha to chase the target


@pytest.mark.parametrize("gamma", [0.0, 0.05])
def test_rolling_intervals_do_not_peek_at_unrealised_actuals(gamma: float) -> None:
    """Corrupting actuals from day D onward must not change intervals for days <= D + 1."""
    y, yhat, n_cal = _drifting_series()
    base = c.rolling_intervals(y, yhat, n_cal, 0.1, gamma=gamma, window_days=30)
    day = 80
    tampered = y.copy()
    tampered[day * 24 :] += 1_000.0
    other = c.rolling_intervals(tampered, yhat, n_cal, 0.1, gamma=gamma, window_days=30)
    safe_rows = (day + 2) * 24 - n_cal  # days up to D+1 only depend on actuals through D-1
    np.testing.assert_array_equal(base[0][:safe_rows], other[0][:safe_rows])
    np.testing.assert_array_equal(base[1][:safe_rows], other[1][:safe_rows])
    assert not np.array_equal(base[1][safe_rows:], other[1][safe_rows:])  # test can fail


def test_rolling_rejects_bad_inputs() -> None:
    y = np.ones(24 * 10)
    with pytest.raises(ValueError):
        c.rolling_intervals(y, y, n_cal=30)  # not whole days
    with pytest.raises(ValueError):
        c.rolling_intervals(y, y, n_cal=24)  # fewer than delay_days + 1 days
    with pytest.raises(ValueError):
        c.rolling_intervals(y, y[:-1], n_cal=24 * 5)
