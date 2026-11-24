"""Data access.

Two sources behind one interface (:class:`Building`):

* **BDG1** - real hourly whole-building electricity meters and site weather from the Building
  Data Genome Project 1 (MIT licence). Files are pinned to an exact git commit and verified
  against SHA-256 checksums, so a changed or truncated download fails loudly.
* **Synthetic** - a deterministic building simulator with known physics, used by tests and CI so
  the whole pipeline runs without a network.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW_URL = "https://raw.githubusercontent.com/buds-lab/the-building-data-genome-project"
METER_FILE = "data/processed/temp_open_utc_complete.csv"
META_FILE = "data/raw/meta_open.csv"
WEATHER_DIR = "data/external/weather"

# Sanity limits applied to raw weather readings; anything outside is treated as missing.
_TEMP_RANGE = (-60.0, 60.0)


class ChecksumError(RuntimeError):
    """A downloaded file did not match its pinned SHA-256 digest."""


@dataclass(frozen=True)
class Building:
    """One building: an hourly load series and aligned hourly weather (both in UTC)."""

    uid: str
    usage: str
    tz: str
    country: str | None
    load: pd.Series
    weather: pd.DataFrame


def manifest() -> dict[str, Any]:
    """Return the pinned dataset manifest shipped inside the package."""
    text = resources.files("loadcast").joinpath("data_manifest.json").read_text(encoding="utf-8")
    parsed: dict[str, Any] = json.loads(text)
    return parsed


def country_for_tz(tz: str) -> str | None:
    """Map an IANA timezone to an ISO country code for public-holiday lookup."""
    if tz.startswith("America/"):
        return "US"
    return {"Europe/London": "GB", "Europe/Zurich": "CH", "Asia/Singapore": "SG"}.get(tz)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(
    cache_dir: Path,
    files: Sequence[str] | None = None,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> list[Path]:
    """Download (or reuse) pinned dataset files, verifying every byte against the manifest.

    Existing files are re-hashed and only re-downloaded if they do not match. A download is
    written to a temporary file and moved into place only after its checksum is verified, so an
    interrupted or corrupted transfer never leaves a bad file in the cache.
    """
    man = manifest()
    entries: dict[str, Any] = man["files"]
    wanted = list(entries) if files is None else list(files)
    paths: list[Path] = []
    for rel in wanted:
        if rel not in entries:
            raise KeyError(f"{rel!r} is not in the pinned manifest")
        info = entries[rel]
        dest = cache_dir / rel
        if (
            dest.exists()
            and dest.stat().st_size == info["bytes"]
            and sha256_file(dest) == info["sha256"]
        ):
            paths.append(dest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
        os.close(fd)
        try:
            url = f"{RAW_URL}/{man['commit']}/{rel}"
            with opener(url, timeout=120) as response, open(tmp_name, "wb") as out:
                shutil.copyfileobj(response, out)
            actual = sha256_file(Path(tmp_name))
            if actual != info["sha256"]:
                raise ChecksumError(f"{rel}: expected {info['sha256']}, got {actual}")
            os.replace(tmp_name, dest)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        paths.append(dest)
    return paths


def load_metadata(cache_dir: Path) -> pd.DataFrame:
    """Read the building metadata table with the columns this project uses."""
    meta = pd.read_csv(cache_dir / META_FILE)
    out = pd.DataFrame(
        {
            "uid": meta["uid"],
            "usage": meta["primaryspaceusage"].fillna("Unknown"),
            "tz": meta["timezone"],
            "weather_file": meta["newweatherfilename"],
        }
    )
    return out.dropna(subset=["uid", "tz", "weather_file"]).reset_index(drop=True)


def read_weather(path: Path) -> pd.DataFrame:
    """Read one BDG1 weather file into an hourly UTC table (temp_c, humidity, dew_point_c)."""
    raw = pd.read_csv(path, usecols=["DateUTC<br />", "TemperatureC", "Humidity", "Dew PointC"])
    stamp = pd.to_datetime(
        raw["DateUTC<br />"].astype(str).str.replace("<br />", "", regex=False),
        utc=True,
        errors="coerce",
    )
    frame = pd.DataFrame(
        {
            "temp_c": pd.to_numeric(raw["TemperatureC"], errors="coerce").to_numpy(),
            "humidity": pd.to_numeric(raw["Humidity"], errors="coerce").to_numpy(),
            "dew_point_c": pd.to_numeric(raw["Dew PointC"], errors="coerce").to_numpy(),
        },
        index=pd.DatetimeIndex(stamp),
    )
    frame = frame[frame.index.notna()]
    frame = frame[~frame.index.duplicated(keep="first")].sort_index()
    lo, hi = _TEMP_RANGE
    frame.loc[(frame["temp_c"] < lo) | (frame["temp_c"] > hi), "temp_c"] = np.nan
    frame.loc[(frame["humidity"] < 0) | (frame["humidity"] > 100), "humidity"] = np.nan
    return frame.resample("1h").mean()


def read_meters(cache_dir: Path) -> pd.DataFrame:
    """Read the wide meter table (one column per building, UTC index)."""
    meters = pd.read_csv(cache_dir / METER_FILE, index_col=0)
    meters.index = pd.DatetimeIndex(pd.to_datetime(meters.index, utc=True))
    return meters


def _clean_series(
    raw: pd.Series, *, min_hours: int, min_complete: float, max_zero_frac: float = 0.2
) -> pd.Series | None:
    """Apply the explicit quality filter; return a gap-free hourly series or ``None``."""
    series = raw.dropna()
    if len(series) < min_hours:
        return None
    full_index = pd.date_range(series.index.min(), series.index.max(), freq="1h")
    full = series.reindex(full_index)
    if full.isna().mean() > 1.0 - min_complete:
        return None
    # Only gaps of up to 3 hours are interpolated. Any longer hole rejects the building: filling it
    # would invent data the models then learn from.
    full = full.interpolate(limit=3, limit_area="inside")
    if full.isna().any():
        return None
    flat = float(full.std()) == 0.0
    if flat or float(full.mean()) <= 0.0 or float((full <= 0).mean()) > max_zero_frac:
        return None
    return full


def iter_buildings(
    cache_dir: Path,
    *,
    usages: Sequence[str] | None = None,
    max_buildings: int | None = None,
    seed: int = 0,
    min_hours: int = 8000,
    min_complete: float = 0.98,
) -> Iterator[Building]:
    """Yield buildings that pass the quality filter, in a seeded random order.

    Selection is deterministic and decided *before* any model is fitted: shuffle the metadata with
    ``seed``, then keep the first ``max_buildings`` that pass the filter. Nothing is dropped
    afterwards based on how a model performed.
    """
    meta = load_metadata(cache_dir)
    if usages:
        meta = meta[meta["usage"].isin(list(usages))]
    meters = read_meters(cache_dir)
    weather_cache: dict[str, pd.DataFrame] = {}
    yielded = 0
    for row in meta.sample(frac=1.0, random_state=seed).itertuples(index=False):
        if max_buildings is not None and yielded >= max_buildings:
            return
        if row.uid not in meters.columns:
            continue
        load = _clean_series(meters[row.uid], min_hours=min_hours, min_complete=min_complete)
        if load is None:
            continue
        wfile = str(row.weather_file)
        if wfile not in weather_cache:
            wpath = cache_dir / WEATHER_DIR / wfile
            if not wpath.exists():
                continue
            weather_cache[wfile] = read_weather(wpath)
        weather = weather_cache[wfile].reindex(load.index)
        weather = weather.interpolate(limit=6, limit_area="inside")
        if weather["temp_c"].isna().mean() > 0.01:
            continue
        weather = weather.ffill().bfill()
        yield Building(
            uid=str(row.uid),
            usage=str(row.usage),
            tz=str(row.tz),
            country=country_for_tz(str(row.tz)),
            load=load.rename(str(row.uid)),
            weather=weather,
        )
        yielded += 1


def synthetic_building(
    seed: int = 0,
    *,
    days: int = 365,
    tz: str = "America/New_York",
    noise: float = 0.06,
    coupling: float = 0.6,
) -> Building:
    """Simulate a building with known physics so tests can check what a model should recover.

    Load = occupancy-driven base schedule + heating below 14 C (slope 3 per degree) + cooling
    above 20 C (slope 4 per degree). ``coupling`` is the share of the HVAC response that scales
    with occupancy (0 = identical slopes at every hour). Noise is multiplicative lognormal, so
    errors grow with load like they do in real buildings.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2012-01-01", periods=days * 24, freq="1h", tz="UTC")
    local = index.tz_convert(tz)
    hour = np.asarray(local.hour)
    dow = np.asarray(local.day_of_week)
    doy = np.asarray(local.day_of_year)
    seasonal = 12.0 + 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.0)
    diurnal = 4.0 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    shocks = rng.normal(0.0, 0.6, len(index))
    ar = np.zeros(len(index))
    for i in range(1, len(index)):
        ar[i] = 0.97 * ar[i - 1] + shocks[i]
    temp = seasonal + diurnal + 2.0 * ar
    humidity = np.clip(60.0 + 12.0 * rng.standard_normal(len(index)), 10.0, 100.0)
    occupied = ((hour >= 7) & (hour < 19) & (dow < 5)).astype(float)
    base = 40.0 + 60.0 * occupied
    scale = (1.0 - coupling) + coupling * occupied
    heat = 3.0 * np.maximum(14.0 - temp, 0.0) * scale
    cool = 4.0 * np.maximum(temp - 20.0, 0.0) * scale
    mean_load = base + heat + cool
    load = mean_load * np.exp(rng.normal(0.0, noise, len(index)))
    weather = pd.DataFrame(
        {"temp_c": temp, "humidity": humidity, "dew_point_c": temp - (100.0 - humidity) / 5.0},
        index=index,
    )
    uid = f"synthetic-{seed}"
    return Building(
        uid=uid,
        usage="Office",
        tz=tz,
        country=country_for_tz(tz),
        load=pd.Series(load, index=index, name=uid),
        weather=weather,
    )
