"""Leakage-safe features for day-ahead hourly load forecasting.

Forecast protocol
-----------------
The forecast for every hour of day *D* is issued at the start of day *D-1*, so the horizon is
24-47 hours. Any feature built from the load series therefore uses only values at least
``LAG_FLOOR_H = 48`` hours before the target hour; ``tests/test_features.py`` proves it by
tampering with the future and checking that no feature moves.

Weather features use the observed weather as a stand-in for a weather *forecast* (an "oracle
weather" assumption). Real deployments use forecast weather, which is noisier; the evaluation
module quantifies that gap with a weather-noise stress test instead of hiding it.
"""

from __future__ import annotations

from datetime import date

import holidays
import numpy as np
import pandas as pd

LAG_FLOOR_H = 48
HOURS_PER_WEEK = 168

FEATURE_COLUMNS: tuple[str, ...] = (
    "hour_of_week",
    "hour",
    "dow",
    "month",
    "is_weekend",
    "is_holiday",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "temp_c",
    "humidity",
    "dew_point_c",
    "temp_mean_24h",
    "temp_mean_168h",
    "temp_lag24",
    "hdd15",
    "cdd22",
    "lag48",
    "lag168",
    "roll24_s48",
    "roll168_s48",
)

# Columns that need a full week of load history; rows before it are dropped from evaluation.
WARMUP_COLUMNS: tuple[str, ...] = ("lag168", "roll168_s48", "temp_c")


def require_hourly(index: pd.DatetimeIndex) -> None:
    """Rolling and shift features assume a gap-free hourly index; fail loudly otherwise."""
    if len(index) < 2:
        raise ValueError("series is too short")
    steps = index[1:] - index[:-1]
    if not (steps == pd.Timedelta(hours=1)).all():
        raise ValueError("index must be a regular, gap-free hourly index")


def holiday_flags(local_index: pd.DatetimeIndex, country: str | None) -> np.ndarray:
    """1 where the local calendar date is a public holiday in ``country``, else 0."""
    zeros = np.zeros(len(local_index), dtype=int)
    if country is None:
        return zeros
    years = range(int(local_index.year.min()), int(local_index.year.max()) + 1)
    try:
        calendar = holidays.country_holidays(country, years=years)
    except NotImplementedError:
        return zeros
    dates: list[date] = list(local_index.date)
    return np.fromiter((d in calendar for d in dates), dtype=int, count=len(dates))


def make_features(
    load: pd.Series, weather: pd.DataFrame, tz: str, country: str | None = None
) -> pd.DataFrame:
    """Build the model features for every hour of ``load.index`` (see module docstring)."""
    index = pd.DatetimeIndex(load.index)
    require_hourly(index)
    local = index.tz_convert(tz)
    hour = np.asarray(local.hour)
    dow = np.asarray(local.day_of_week)
    doy = np.asarray(local.day_of_year)
    temp = weather["temp_c"].reindex(index)

    feats = pd.DataFrame(index=index)
    feats["hour_of_week"] = dow * 24 + hour
    feats["hour"] = hour
    feats["dow"] = dow
    feats["month"] = np.asarray(local.month)
    feats["is_weekend"] = (dow >= 5).astype(int)
    feats["is_holiday"] = holiday_flags(local, country)
    feats["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    feats["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    feats["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feats["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    feats["temp_c"] = temp
    feats["humidity"] = weather["humidity"].reindex(index)
    feats["dew_point_c"] = weather["dew_point_c"].reindex(index)
    feats["temp_mean_24h"] = temp.rolling(24, min_periods=12).mean()
    feats["temp_mean_168h"] = temp.rolling(HOURS_PER_WEEK, min_periods=84).mean()
    feats["temp_lag24"] = temp.shift(24)
    feats["hdd15"] = np.maximum(15.0 - temp, 0.0)
    feats["cdd22"] = np.maximum(temp - 22.0, 0.0)

    delayed = load.shift(LAG_FLOOR_H)
    feats["lag48"] = delayed
    feats["lag168"] = load.shift(HOURS_PER_WEEK)
    feats["roll24_s48"] = delayed.rolling(24, min_periods=24).mean()
    feats["roll168_s48"] = delayed.rolling(HOURS_PER_WEEK, min_periods=HOURS_PER_WEEK).mean()
    return feats.loc[:, list(FEATURE_COLUMNS)]
