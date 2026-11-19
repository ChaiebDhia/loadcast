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


def _split(X: pd.DataFrame, y: pd.Series, frac: float = 0.7) -> tuple[int, int]:
    cut = int(len(X) * frac)
    return cut, len(X)


def test_boosting_is_deterministic_and_needs_fit() -> None:
    X, y, _ = _table(days=120)
    a = models.GradientBoostingModel(seed=1).fit(X, y).predict(X)
    b = models.GradientBoostingModel(seed=1).fit(X, y).predict(X)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(RuntimeError):
        models.GradientBoostingModel().predict(X)


def test_hybrid_beats_physics_when_the_physics_is_incomplete() -> None:
    """coupling=0.6 makes HVAC response depend on occupancy, which a single slope cannot express.

    The hybrid's boosting stage should find that interaction and cut the error.
    """
    X, y, _ = _table(seed=4, days=365, noise=0.05, coupling=0.6)
    cut, _ = _split(X, y)
    train_X, test_X, train_y, test_y = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    physics = models.ChangePointModel().fit(train_X, train_y).predict(test_X)
    hybrid = models.HybridModel(seed=0).fit(train_X, train_y).predict(test_X)
    assert m.cv_rmse(test_y, hybrid) < 0.9 * m.cv_rmse(test_y, physics)


def test_hybrid_does_not_break_a_building_the_physics_already_explains() -> None:
    X, y, _ = _table(seed=5, days=365, noise=0.05, coupling=0.0)
    cut, _ = _split(X, y)
    train_X, test_X, train_y, test_y = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    physics = models.ChangePointModel().fit(train_X, train_y).predict(test_X)
    hybrid = models.HybridModel(seed=0).fit(train_X, train_y).predict(test_X)
    assert m.cv_rmse(test_y, hybrid) < 1.1 * m.cv_rmse(test_y, physics)


def test_make_model_registry() -> None:
    for name in models.MODEL_NAMES:
        assert hasattr(models.make_model(name, seed=0), "fit")
    with pytest.raises(ValueError, match="unknown model"):
        models.make_model("prophet")
