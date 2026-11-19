"""Data layer tests. Nothing here touches the network."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from loadcast import data


def _fake_manifest(payload: bytes, rel: str = "data/raw/x.csv") -> dict[str, Any]:
    return {
        "commit": "deadbeef",
        "files": {rel: {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}},
    }


class _Opener:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls = 0

    def __call__(self, url: str, timeout: int = 0) -> io.BytesIO:
        self.calls += 1
        assert "deadbeef" in url  # downloads are pinned to the manifest commit, never a branch
        return io.BytesIO(self.payload)


def test_fetch_verifies_and_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"a,b\n1,2\n"
    monkeypatch.setattr(data, "manifest", lambda: _fake_manifest(payload))
    opener = _Opener(payload)
    (path,) = data.fetch(tmp_path, opener=opener)
    assert path.read_bytes() == payload and opener.calls == 1
    data.fetch(tmp_path, opener=opener)  # second call reuses the verified file
    assert opener.calls == 1


def test_fetch_rejects_corrupt_download_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data, "manifest", lambda: _fake_manifest(b"good"))
    with pytest.raises(data.ChecksumError):
        data.fetch(tmp_path, opener=_Opener(b"tampered"))
    assert list(tmp_path.rglob("*")) == [tmp_path / "data", tmp_path / "data" / "raw"]


def test_fetch_redownloads_a_modified_cached_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"ok-data"
    monkeypatch.setattr(data, "manifest", lambda: _fake_manifest(payload))
    (path,) = data.fetch(tmp_path, opener=_Opener(payload))
    path.write_bytes(b"corrupted!")
    opener = _Opener(payload)
    data.fetch(tmp_path, opener=opener)
    assert opener.calls == 1 and path.read_bytes() == payload


def test_fetch_unknown_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        data.fetch(tmp_path, files=["not/in/manifest.csv"])


def test_shipped_manifest_is_pinned_and_complete() -> None:
    man = data.manifest()
    assert len(man["commit"]) == 40
    assert data.METER_FILE in man["files"] and data.META_FILE in man["files"]
    assert sum(1 for k in man["files"] if k.startswith(data.WEATHER_DIR)) == 39
    assert all(len(v["sha256"]) == 64 for v in man["files"].values())


def test_country_for_tz() -> None:
    assert data.country_for_tz("America/Phoenix") == "US"
    assert data.country_for_tz("Europe/London") == "GB"
    assert data.country_for_tz("Mars/Olympus") is None


def _mini_cache(tmp_path: Path) -> Path:
    """Write a tiny but structurally faithful BDG1 cache."""
    hours = pd.date_range("2012-01-01", periods=9000, freq="1h", tz="UTC")
    rng = np.random.default_rng(1)
    good = 50 + 20 * np.sin(np.arange(9000) / 24) + rng.normal(0, 1, 9000)
    gappy = good.copy()
    gappy[100:140] = np.nan  # 40-hour gap: too long to interpolate -> must be rejected
    flat = np.full(9000, 7.0)
    meters = pd.DataFrame({"Good": good, "Gappy": gappy, "Flat": flat}, index=hours)
    meters.index.name = "timestamp"
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/external/weather").mkdir(parents=True)
    meters.to_csv(tmp_path / data.METER_FILE)
    pd.DataFrame(
        {
            "uid": ["Good", "Gappy", "Flat"],
            "primaryspaceusage": ["Office", "Office", "Dormitory"],
            "timezone": ["America/Chicago"] * 3,
            "newweatherfilename": ["weather0.csv"] * 3,
        }
    ).to_csv(tmp_path / data.META_FILE, index=False)
    stamps = pd.date_range("2012-01-01", periods=9000 * 2, freq="30min", tz="UTC")
    pd.DataFrame(
        {
            "DateUTC<br />": [s.strftime("%Y-%m-%d %H:%M:%S") + "<br />" for s in stamps],
            "TemperatureC": np.where(np.arange(len(stamps)) == 5, -9999.0, 10.0),
            "Humidity": 50.0,
            "Dew PointC": 3.0,
        }
    ).to_csv(tmp_path / data.WEATHER_DIR / "weather0.csv", index=False)
    return tmp_path


def test_iter_buildings_applies_quality_filter(tmp_path: Path) -> None:
    cache = _mini_cache(tmp_path)
    buildings = list(data.iter_buildings(cache, min_hours=8000))
    assert [b.uid for b in buildings] == ["Good"]  # gappy and constant series are rejected
    b = buildings[0]
    assert b.country == "US" and b.load.index.tz is not None
    assert b.weather["temp_c"].between(-60, 60).all()  # the -9999 sentinel was removed
    assert b.weather.index.equals(b.load.index)


def test_iter_buildings_is_deterministic_and_respects_limit(tmp_path: Path) -> None:
    cache = _mini_cache(tmp_path)
    a = [b.uid for b in data.iter_buildings(cache, seed=3, max_buildings=1)]
    b = [b.uid for b in data.iter_buildings(cache, seed=3, max_buildings=1)]
    assert a == b and len(a) == 1
    assert list(data.iter_buildings(cache, usages=["Dormitory"])) == []


def test_synthetic_building_is_deterministic() -> None:
    a = data.synthetic_building(seed=5, days=30)
    b = data.synthetic_building(seed=5, days=30)
    pd.testing.assert_series_equal(a.load, b.load)
    assert (a.load > 0).all() and len(a.load) == 30 * 24


def test_synthetic_building_follows_its_stated_physics() -> None:
    """With no noise and uniform coupling, load minus the HVAC terms is exactly the schedule."""
    b = data.synthetic_building(seed=2, days=60, noise=0.0, coupling=0.0)
    temp = b.weather["temp_c"].to_numpy()
    hvac = 3.0 * np.maximum(14.0 - temp, 0.0) + 4.0 * np.maximum(temp - 20.0, 0.0)
    schedule = np.round(b.load.to_numpy() - hvac, 6)
    assert set(np.unique(schedule)) <= {40.0, 100.0}
