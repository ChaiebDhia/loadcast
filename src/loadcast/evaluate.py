"""End-to-end evaluation: one chronological split per building, honest statistics across buildings.

Protocol (fixed before any model is fitted)
-------------------------------------------
* Each building's single usable year is cut **chronologically** into whole 24-hour blocks:
  55 % train, 15 % calibration, 30 % test. Nothing from the future is ever used to fit,
  calibrate or choose a threshold.
* Models are fitted once on train. Calibration data set the uncertainty quantiles. The test
  period is only ever scored.
* Accuracy: ASHRAE Guideline 14 CV(RMSE) and NMBE. Uncertainty: coverage, width, interval score for
  four interval methods. Decisions: probability that a day is a peak day.
* A weather-noise stress test deploys the models with noisy temperatures to show how much of the
  headline result relies on the "oracle weather" assumption.
* Across buildings, every mean is reported with a cluster bootstrap CI (buildings are the
  independent unit) and model comparisons are paired.
"""

from __future__ import annotations

import json
import os
import platform
import zlib
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn

from loadcast import __version__
from loadcast import metrics as m
from loadcast.conformal import SplitConformal, rolling_intervals
from loadcast.data import Building
from loadcast.features import WARMUP_COLUMNS, make_features
from loadcast.models import MODEL_NAMES, make_model
from loadcast.peaks import PeakRiskModel, alert_metrics, daily_peaks

Row = dict[str, Any]

INTERVAL_METHODS: tuple[str, ...] = ("split_abs", "split_norm", "rolling_norm", "rolling_aci")


@dataclass(frozen=True)
class EvalConfig:
    train_frac: float = 0.55
    cal_frac: float = 0.15
    alpha: float = 0.1
    seed: int = 0
    window_days: int = 60
    delay_days: int = 2
    gamma: float = 0.02
    peak_quantile: float = 0.9
    noise_levels: tuple[float, ...] = (1.0, 2.0, 3.0)
    models: tuple[str, ...] = MODEL_NAMES
    n_examples: int = 6


def _finite(value: float) -> float | None:
    return None if not np.isfinite(value) else float(value)


def _stable_seed(*parts: object) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def _round(arr: np.ndarray, digits: int = 2) -> list[float]:
    return [round(float(v), digits) for v in arr]


def _accuracy(y: np.ndarray, yhat: np.ndarray) -> dict[str, Any]:
    cv, bias = m.cv_rmse(y, yhat), m.nmbe(y, yhat)
    return {
        "cv_rmse": _finite(cv),
        "nmbe": _finite(bias),
        "mae": _finite(m.mae(y, yhat)),
        "ashrae14": bool(m.passes_ashrae14_hourly(cv, bias)),
    }


def _interval_metrics(
    y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float
) -> dict[str, float | None]:
    mean_y = float(np.mean(y))
    return {
        "coverage": _finite(m.coverage(y, lo, hi)),
        "rel_width": _finite(m.relative_width(y, lo, hi)),
        "rel_interval_score": _finite(m.interval_score(y, lo, hi, alpha) / mean_y),
    }


def _intervals(
    y_ct: np.ndarray, yhat_ct: np.ndarray, n_cal: int, cfg: EvalConfig
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """All four interval methods for the test rows, given calibration + test rows."""
    y_cal, yhat_cal, yhat_te = y_ct[:n_cal], yhat_ct[:n_cal], yhat_ct[n_cal:]
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    out["split_abs"] = SplitConformal(cfg.alpha).fit(y_cal, yhat_cal).interval(yhat_te)
    out["split_norm"] = (
        SplitConformal(cfg.alpha, normalize=True).fit(y_cal, yhat_cal).interval(yhat_te)
    )
    for name, gamma in (("rolling_norm", 0.0), ("rolling_aci", cfg.gamma)):
        lo, hi, _ = rolling_intervals(
            y_ct,
            yhat_ct,
            n_cal,
            cfg.alpha,
            window_days=cfg.window_days,
            delay_days=cfg.delay_days,
            gamma=gamma,
        )
        out[name] = (lo, hi)
    return out


def _peak_block(
    b: Building,
    y: pd.Series,
    preds: dict[str, np.ndarray],
    bounds: tuple[int, int, int],
    cfg: EvalConfig,
) -> dict[str, Any] | None:
    """Peak-day probabilities for the hybrid and the naive baseline, plus two reference rules."""
    n_train, n_cal, _ = bounds
    index = y.index
    train_peaks = daily_peaks(y.iloc[:n_train], b.tz)
    actual_cal = daily_peaks(y.iloc[n_train : n_train + n_cal], b.tz)
    actual_te = daily_peaks(y.iloc[n_train + n_cal :], b.tz)
    if len(train_peaks) < 20 or len(actual_cal) < 10 or len(actual_te) < 10:
        return None

    def peaks_of(name: str) -> tuple[pd.Series, pd.Series]:
        series = pd.Series(preds[name], index=index[n_train:])
        return daily_peaks(series.iloc[:n_cal], b.tz), daily_peaks(series.iloc[n_cal:], b.tz)

    result: dict[str, Any] = {}
    outcome: np.ndarray | None = None
    for label, name in (("hybrid", "hybrid"), ("naive", "seasonal_naive")):
        if name not in preds:
            continue
        pred_cal, pred_te = peaks_of(name)
        model = PeakRiskModel(cfg.peak_quantile).fit(
            train_peaks.to_numpy(), actual_cal.to_numpy(), pred_cal.reindex(actual_cal.index)
        )
        days = actual_te.index.intersection(pred_te.index)
        outcome = model.outcome(actual_te.loc[days].to_numpy())
        prob = model.probability(pred_te.loc[days].to_numpy())
        result[label] = prob
        if label == "hybrid":
            result["hard"] = (pred_te.loc[days].to_numpy() >= model.threshold).astype(float)
            result["climatology"] = np.full(
                len(days), float(np.mean(train_peaks.to_numpy() >= model.threshold))
            )
    if outcome is None or "hybrid" not in result:
        return None
    return {
        "n_days": int(outcome.size),
        "n_positive": int(outcome.sum()),
        "outcome": [int(v) for v in outcome],
        "p": {k: _round(v, 4) for k, v in result.items()},
        "brier": {k: _finite(m.brier(v, outcome)) for k, v in result.items()},
    }


def evaluate_building(b: Building, cfg: EvalConfig = EvalConfig(), *, example: bool = False) -> Row:
    """Evaluate every model, interval method, peak rule and stress level on one building."""
    feats = make_features(b.load, b.weather, b.tz, b.country)
    ready = feats.dropna(subset=list(WARMUP_COLUMNS)).index
    n = (len(ready) // 24) * 24
    X, y = feats.loc[ready].iloc[:n], b.load.loc[ready].iloc[:n]
    days = n // 24
    n_train = int(cfg.train_frac * days) * 24
    n_cal = int(cfg.cal_frac * days) * 24
    if n_train < 24 * 60 or n_cal < 24 * (cfg.delay_days + 10) or n - n_train - n_cal < 24 * 14:
        raise ValueError("series too short for the chronological split")
    n_test = n - n_train - n_cal
    train_X, train_y = X.iloc[:n_train], y.iloc[:n_train]

    preds: dict[str, np.ndarray] = {}
    for name in cfg.models:
        model = make_model(name, cfg.seed).fit(train_X, train_y)
        preds[name] = model.predict(X.iloc[n_train:])  # calibration rows then test rows
    y_ct = y.iloc[n_train:].to_numpy()
    y_te = y_ct[n_cal:]

    out: dict[str, Any] = {
        "uid": b.uid,
        "usage": b.usage,
        "tz": b.tz,
        "n_train_h": n_train,
        "n_cal_h": n_cal,
        "n_test_h": n_test,
        "mean_load": float(np.mean(y_te)),
        "models": {
            name: {
                **_accuracy(y_te, preds[name][n_cal:]),
                "cal_cv_rmse": _finite(m.cv_rmse(y_ct[:n_cal], preds[name][:n_cal])),
            }
            for name in cfg.models
        },
    }
    if "hybrid" not in preds:
        return out

    intervals = _intervals(y_ct, preds["hybrid"], n_cal, cfg)
    out["intervals"] = {
        name: _interval_metrics(y_te, lo, hi, cfg.alpha) for name, (lo, hi) in intervals.items()
    }
    out["peaks"] = _peak_block(b, y, preds, (n_train, n_cal, n), cfg)

    stress: dict[str, Any] = {}
    hybrid = make_model("hybrid", cfg.seed).fit(train_X, train_y)
    for sigma in cfg.noise_levels:
        rng = np.random.default_rng(_stable_seed(cfg.seed, b.uid, sigma))
        noisy = b.weather.copy()
        noisy["temp_c"] = noisy["temp_c"] + rng.normal(0.0, sigma, len(noisy))
        Xn = make_features(b.load, noisy, b.tz, b.country).loc[ready].iloc[:n]
        yhat_noisy = np.concatenate(
            [preds["hybrid"][:n_cal], hybrid.predict(Xn.iloc[n_train + n_cal :])]
        )
        iv = _intervals(y_ct, yhat_noisy, n_cal, cfg)
        stress[str(sigma)] = {
            "cv_rmse": _finite(m.cv_rmse(y_te, yhat_noisy[n_cal:])),
            "coverage_split_norm": _finite(m.coverage(y_te, *iv["split_norm"])),
            "coverage_rolling_aci": _finite(m.coverage(y_te, *iv["rolling_aci"])),
        }
    out["stress"] = stress

    if example:
        lo, hi = intervals["rolling_aci"]
        k = min(24 * 14, n_test)
        out["example"] = {
            "start": str(y.index[n_train + n_cal]),
            "y": _round(y_te[:k]),
            "yhat": _round(preds["hybrid"][n_cal : n_cal + k]),
            "lo": _round(lo[:k]),
            "hi": _round(hi[:k]),
        }
    return out


def _col(rows: list[Row], *path: str) -> np.ndarray:
    vals: list[float] = []
    for row in rows:
        cur: Any = row
        for key in path:
            cur = cur.get(key) if isinstance(cur, dict) else None
            if cur is None:
                break
        vals.append(np.nan if cur is None else float(cur))
    return np.asarray(vals, dtype=float)


def _ci(values: np.ndarray, seed: int) -> dict[str, float]:
    mean, lo, hi = m.bootstrap_mean_ci(values, seed=seed)
    return {"mean": mean, "lo": lo, "hi": hi, "n": int(np.isfinite(values).sum())}


def summarise(rows: list[Row], cfg: EvalConfig) -> dict[str, Any]:
    """Aggregate per-building results into the numbers the report quotes."""
    s: dict[str, Any] = {"n_buildings": len(rows)}
    models: dict[str, Any] = {}
    for name in cfg.models:
        cv = _col(rows, "models", name, "cv_rmse")
        passed = int(sum(bool(r["models"][name]["ashrae14"]) for r in rows))
        wlo, whi = m.wilson_interval(passed, len(rows))
        models[name] = {
            "cv_rmse": _ci(cv, cfg.seed),
            "cv_rmse_median": float(np.nanmedian(cv)),
            "nmbe": _ci(_col(rows, "models", name, "nmbe"), cfg.seed),
            "ashrae14_pass_rate": {"rate": passed / len(rows), "lo": wlo, "hi": whi},
        }
    s["models"] = models
    pairs = [("hybrid", "seasonal_naive"), ("hybrid", "changepoint"), ("hybrid", "gbm")]
    diffs: dict[str, Any] = {}
    for a, b in pairs:
        if a in cfg.models and b in cfg.models:
            va, vb = _col(rows, "models", a, "cv_rmse"), _col(rows, "models", b, "cv_rmse")
            mean, lo, hi = m.paired_bootstrap_diff(va, vb, seed=cfg.seed)
            diffs[f"{a}_minus_{b}"] = {
                "mean": mean,
                "lo": lo,
                "hi": hi,
                "share_a_better": float(np.mean(va < vb)),
            }
    s["cv_rmse_paired_differences"] = diffs
    if set(MODEL_NAMES) <= set(cfg.models):
        s["selector"] = _selector(rows, cfg)
    if "hybrid" not in cfg.models:
        return s

    nominal = 1.0 - cfg.alpha
    ivs: dict[str, Any] = {}
    for method in INTERVAL_METHODS:
        cov = _col(rows, "intervals", method, "coverage")
        ivs[method] = {
            "coverage": _ci(cov, cfg.seed),
            "share_within_3pts": float(np.mean(np.abs(cov - nominal) <= 0.03)),
            "p10_coverage": float(np.quantile(cov, 0.10)),
            "rel_width": _ci(_col(rows, "intervals", method, "rel_width"), cfg.seed),
            "rel_interval_score": _ci(
                _col(rows, "intervals", method, "rel_interval_score"), cfg.seed
            ),
        }
    s["intervals"] = {"nominal": nominal, "methods": ivs}

    stress: dict[str, Any] = {}
    for sigma in cfg.noise_levels:
        key = str(sigma)
        stress[key] = {
            "cv_rmse": _ci(_col(rows, "stress", key, "cv_rmse"), cfg.seed),
            "coverage_split_norm": _ci(_col(rows, "stress", key, "coverage_split_norm"), cfg.seed),
            "coverage_rolling_aci": _ci(
                _col(rows, "stress", key, "coverage_rolling_aci"), cfg.seed
            ),
        }
    s["stress"] = stress
    s["peaks"] = _summarise_peaks(rows, cfg)
    return s


def _selector(rows: list[Row], cfg: EvalConfig) -> dict[str, Any]:
    """EXPLORATORY: per building, pick the model with the lowest *calibration* CV(RMSE).

    Added after a 6-building pilot showed the naive baseline winning on very stable buildings; it
    is reported separately and never replaces the pre-specified comparison. Calibration
    predictions are out-of-sample (models are fitted on the training block only), so the choice
    uses no test data. ``oracle`` picks the best model per building *in hindsight* and is shown
    only as an unattainable ceiling.
    """
    names = list(cfg.models)
    cal = np.column_stack([_col(rows, "models", n, "cal_cv_rmse") for n in names])
    test = np.column_stack([_col(rows, "models", n, "cv_rmse") for n in names])
    pick = np.argmin(np.where(np.isfinite(cal), cal, np.inf), axis=1)
    chosen = test[np.arange(len(rows)), pick]
    out: dict[str, Any] = {
        "cv_rmse": _ci(chosen, cfg.seed),
        "share_chosen": {n: float(np.mean(pick == i)) for i, n in enumerate(names)},
        "oracle_cv_rmse": _ci(np.nanmin(test, axis=1), cfg.seed),
    }
    for other in ("hybrid", "seasonal_naive"):
        mean, lo, hi = m.paired_bootstrap_diff(
            chosen, _col(rows, "models", other, "cv_rmse"), seed=cfg.seed
        )
        out[f"minus_{other}"] = {"mean": mean, "lo": lo, "hi": hi}
    return out


def _summarise_peaks(rows: list[Row], cfg: EvalConfig) -> dict[str, Any] | None:
    blocks = [r["peaks"] for r in rows if r.get("peaks")]
    if not blocks:
        return None
    outcome = np.concatenate([np.asarray(b["outcome"], dtype=int) for b in blocks])
    pooled = {
        k: np.concatenate([np.asarray(b["p"][k], dtype=float) for b in blocks])
        for k in blocks[0]["p"]
    }
    brier = {k: m.brier(v, outcome) for k, v in pooled.items()}
    per_building = {
        k: np.asarray([b["brier"][k] if b["brier"].get(k) is not None else np.nan for b in blocks])
        for k in pooled
    }
    skill: dict[str, Any] = {}
    for k in ("hybrid", "naive", "hard"):
        if k in pooled:
            mean, lo, hi = m.paired_bootstrap_diff(
                per_building["climatology"], per_building[k], seed=cfg.seed
            )
            skill[k] = {
                "pooled_brier_skill": 1.0 - brier[k] / brier["climatology"],
                "brier_gain_vs_climatology": {"mean": mean, "lo": lo, "hi": hi},
            }
    return {
        "n_buildings": len(blocks),
        "n_days": int(outcome.size),
        "n_positive": int(outcome.sum()),
        "base_rate": float(outcome.mean()),
        "pooled_brier": brier,
        "skill": skill,
        "auroc": {k: m.auroc(v, outcome) for k, v in pooled.items() if k in ("hybrid", "naive")},
        "ece_hybrid": m.expected_calibration_error(pooled["hybrid"], outcome),
        "reliability_hybrid": m.reliability_table(pooled["hybrid"], outcome),
        "alert_at_0.5": {
            k: alert_metrics(pooled[k], outcome, 0.5) for k in ("hybrid", "naive", "hard")
        },
    }


class IncompleteRunError(RuntimeError):
    """The run stopped at its per-invocation cap; re-run the same command to continue."""

    def __init__(self, done: int, new: int) -> None:
        super().__init__(f"{done} buildings done ({new} evaluated in this run); re-run to continue")
        self.done = done
        self.new = new


def _cache_path(row_cache: Path, uid: str) -> Path:
    return row_cache / f"{uid}.json"


def _load_cached(row_cache: Path | None, uid: str, cfg: EvalConfig) -> dict[str, Any] | None:
    """Return a cached result for ``uid`` only if it was produced with an identical config."""
    if row_cache is None:
        return None
    path = _cache_path(row_cache, uid)
    if not path.exists():
        return None
    try:
        payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if payload.get("config") == _json_safe(asdict(cfg)) else None


def _save_cached(
    row_cache: Path | None, uid: str, cfg: EvalConfig, payload: dict[str, Any]
) -> None:
    """Atomically write one building's result (a crash can never leave a half-written file)."""
    if row_cache is None:
        return
    row_cache.mkdir(parents=True, exist_ok=True)
    path = _cache_path(row_cache, uid)
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps({"config": _json_safe(asdict(cfg)), **_json_safe(payload)}, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def run_evaluation(
    buildings: Iterable[Building],
    cfg: EvalConfig = EvalConfig(),
    *,
    progress: Callable[[int, str], None] | None = None,
    meta: dict[str, Any] | None = None,
    row_cache: Path | None = None,
    max_new: int | None = None,
) -> dict[str, Any]:
    """Evaluate every building and return the full, JSON-ready result document.

    A building that raises is recorded under ``failures`` (and counted in the report) rather than
    silently dropped, so a bad run cannot hide behind a smaller sample.

    With ``row_cache`` each building's result is saved as soon as it is computed and reused on the
    next run (only if the config is identical), so a long run can be interrupted and resumed;
    ``max_new`` caps how many buildings one invocation evaluates and raises
    :class:`IncompleteRunError` when more remain. A resumed run produces exactly the same
    document as an uninterrupted one (tested).
    """
    rows: list[Row] = []
    failures: list[dict[str, str]] = []
    new = 0
    for i, b in enumerate(buildings):
        cached = _load_cached(row_cache, b.uid, cfg)
        if cached is not None:
            payload = cached
        else:
            if max_new is not None and new >= max_new:
                raise IncompleteRunError(done=len(rows) + len(failures), new=new)
            try:
                payload = {"row": evaluate_building(b, cfg, example=len(rows) < cfg.n_examples)}
            except Exception as exc:
                payload = {"failure": {"uid": b.uid, "error": f"{type(exc).__name__}: {exc}"}}
            _save_cached(row_cache, b.uid, cfg, payload)
            new += 1
        if "row" in payload:
            rows.append(payload["row"])
        else:
            failures.append(payload["failure"])
        if progress is not None:
            progress(i + 1, b.uid)
    if not rows:
        raise RuntimeError("no building could be evaluated")
    document = {
        "meta": {
            "loadcast": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "config": asdict(cfg),
            **(meta or {}),
        },
        "summary": summarise(rows, cfg),
        "failures": failures,
        "buildings": rows,
    }
    safe: dict[str, Any] = _json_safe(document)
    return safe


def _json_safe(obj: Any) -> Any:
    """Replace NaN/inf (invalid JSON) with ``None`` and NumPy scalars with Python ones."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
