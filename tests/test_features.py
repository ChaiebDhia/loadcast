"""Feature tests, centred on the no-leakage guarantee."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loadcast import data, features


@pytest.fixture(scope="module")
def building() -> data.Building:
    return data.synthetic_building(seed=1, days=60)


def _feats(b: data.Building, load: pd.Series | None = None) -> pd.DataFrame:
    return features.make_features(b.load if load is None else load, b.weather, b.tz, b.country)


def test_columns_are_stable(building: data.Building) -> None:
    feats = _feats(building)
    assert tuple(feats.columns) == features.FEATURE_COLUMNS
    assert feats.index.equals(building.load.index)


def test_no_leakage_from_the_future(building: data.Building) -> None:
    """Corrupting every load value from hour k onward must not change any feature before k+48."""
    k = 600
    tampered = building.load.copy()
    tampered.iloc[k:] = tampered.iloc[k:] + 10_000.0
    clean, dirty = _feats(building), _feats(building, tampered)
    cutoff = k + features.LAG_FLOOR_H
    pd.testing.assert_frame_equal(clean.iloc[:cutoff], dirty.iloc[:cutoff])
    # sanity: the tampering is visible once the 48 h floor has passed, so the test can fail
    assert not clean["lag48"].iloc[cutoff:].equals(dirty["lag48"].iloc[cutoff:])


def test_load_features_use_the_documented_lags(building: data.Building) -> None:
    feats = _feats(building)
    t = 400
    assert feats["lag48"].iloc[t] == building.load.iloc[t - 48]
    assert feats["lag168"].iloc[t] == building.load.iloc[t - 168]
    window = building.load.iloc[t - 48 - 23 : t - 48 + 1]
    assert feats["roll24_s48"].iloc[t] == pytest.approx(window.mean())


def test_warmup_rows_are_nan_then_complete(building: data.Building) -> None:
    feats = _feats(building)
    assert feats["lag168"].iloc[:168].isna().all()
    ready = feats.dropna(subset=list(features.WARMUP_COLUMNS))
    # the first full 168 h window of 48 h-delayed load ends at row 48 + 168 - 1 (both ends included)
    first_ready = features.HOURS_PER_WEEK + features.LAG_FLOOR_H - 1
    assert ready.index[0] == building.load.index[first_ready]
    assert not ready.isna().any().any()


def test_calendar_features_use_local_time() -> None:
    b = data.synthetic_building(seed=0, days=200, tz="America/New_York")
    feats = _feats(b)
    local = b.load.index.tz_convert("America/New_York")
    assert (feats["hour"].to_numpy() == local.hour).all()
    assert (feats["hour_of_week"].to_numpy() == local.day_of_week * 24 + local.hour).all()


def test_public_holidays_are_flagged_in_local_dates() -> None:
    b = data.synthetic_building(seed=0, days=200, tz="America/New_York")
    feats = _feats(b)
    local_date = b.load.index.tz_convert("America/New_York").date
    july4 = np.array([d.month == 7 and d.day == 4 for d in local_date])
    assert july4.any() and (feats["is_holiday"].to_numpy()[july4] == 1).all()
    assert feats["is_holiday"].mean() < 0.1


def test_unknown_country_gives_no_holidays(building: data.Building) -> None:
    flags = features.holiday_flags(building.load.index.tz_convert("UTC"), None)
    assert flags.sum() == 0
    assert features.holiday_flags(building.load.index.tz_convert("UTC"), "ZZ").sum() == 0


def test_irregular_index_is_rejected(building: data.Building) -> None:
    broken = building.load.drop(building.load.index[100])
    with pytest.raises(ValueError, match="gap-free"):
        features.make_features(broken, building.weather, building.tz)
    with pytest.raises(ValueError, match="too short"):
        features.make_features(building.load.iloc[:1], building.weather, building.tz)
