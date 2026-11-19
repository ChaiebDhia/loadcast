"""Model tests: what each model should recover on a building whose physics we know."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loadcast import data, features, models
from loadcast import metrics as m


def _table(
    seed: int = 3, days: int = 365, **kw: float
) -> tuple[pd.DataFrame, pd.Series, data.Building]:
    b = data.synthetic_building(seed=seed, days=days, **kw)
    X = features.make_features(b.load, b.weather, b.tz, b.country)
    keep = X.dropna(subset=list(features.WARMUP_COLUMNS)).index
    return X.loc[keep], b.load.loc[keep], b


def test_seasonal_naive_repeats_last_week_and_falls_back() -> None:
    X, y, _ = _table(days=40)
    model = models.SeasonalNaive().fit(X, y)
    np.testing.assert_allclose(model.predict(X), X["lag168"].to_numpy())
    holey = X.copy()
    holey.iloc[0, holey.columns.get_loc("lag168")] = np.nan
    holey.iloc[0, holey.columns.get_loc("lag48")] = np.nan
    assert model.predict(holey)[0] == pytest.approx(float(y.mean()))


def test_changepoint_recovers_known_physics_exactly() -> None:
    """Noise-free, uniform-coupling building: balance points and slopes must be recovered."""
    X, y, _ = _table(days=365, noise=0.0, coupling=0.0)
    model = models.ChangePointModel().fit(X, y)
    p = model.params()
    assert (p["t_heat"], p["t_cool"]) == (14.0, 20.0)
    assert p["heat_slope"] == pytest.approx(3.0, abs=1e-6)
    assert p["cool_slope"] == pytest.approx(4.0, abs=1e-6)
    np.testing.assert_allclose(model.predict(X), y.to_numpy(), atol=1e-6)


def test_changepoint_handles_missing_temperature_and_unseen_hours() -> None:
    X, y, _ = _table(days=365, noise=0.0, coupling=0.0)
    model = models.ChangePointModel().fit(X, y)
    no_temp = X.iloc[:5].copy()
    no_temp["temp_c"] = np.nan
    assert np.isfinite(model.predict(no_temp)).all()
    # a training table covering only weekdays leaves weekend cells unseen -> filled with the mean
    weekdays = X[X["dow"] < 5]
    model2 = models.ChangePointModel().fit(weekdays, y.loc[weekdays.index])
    assert np.isfinite(model2.base).all()


def test_changepoint_requires_fit_and_enough_data() -> None:
    X, y, _ = _table(days=40)
    with pytest.raises(RuntimeError):
        models.ChangePointModel().predict(X)
    with pytest.raises(ValueError):
        models.ChangePointModel().fit(X.iloc[:50], y.iloc[:50])


def test_changepoint_beats_naive_when_weather_drives_load() -> None:
    X, y, _ = _table(days=365, noise=0.05, coupling=0.0)
    split = int(len(X) * 0.7)
    tr, te = slice(0, split), slice(split, None)
    naive = models.SeasonalNaive().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    cp = models.ChangePointModel().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    assert m.cv_rmse(y.iloc[te], cp) < m.cv_rmse(y.iloc[te], naive)
