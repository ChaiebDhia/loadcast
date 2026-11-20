"""End-to-end evaluation tests on synthetic buildings (no network)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from loadcast import data, evaluate

CFG = evaluate.EvalConfig(noise_levels=(2.0,), n_examples=1)


@pytest.fixture(scope="module")
def document() -> dict[str, Any]:
    buildings = [data.synthetic_building(seed=s, days=240, coupling=0.6) for s in range(3)]
    return evaluate.run_evaluation(buildings, CFG, meta={"source": "synthetic"})


def test_document_is_valid_json_with_the_expected_sections(document: dict[str, Any]) -> None:
    text = json.dumps(document, allow_nan=False)  # NaN/inf would raise: it must be strict JSON
    assert set(json.loads(text)) == {"meta", "summary", "failures", "buildings"}
    assert document["failures"] == [] and document["summary"]["n_buildings"] == 3
    assert document["meta"]["source"] == "synthetic" and "scikit_learn" in document["meta"]


def test_split_is_chronological_and_in_whole_days(document: dict[str, Any]) -> None:
    for row in document["buildings"]:
        assert row["n_train_h"] % 24 == row["n_cal_h"] % 24 == 0
        assert row["n_train_h"] > row["n_cal_h"] > 0 and row["n_test_h"] > 24 * 14
        assert 0.5 < row["n_train_h"] / (row["n_train_h"] + row["n_cal_h"] + row["n_test_h"]) < 0.6


def test_every_model_is_scored_and_hybrid_beats_the_naive_baseline(
    document: dict[str, Any],
) -> None:
    models = document["summary"]["models"]
    assert set(models) == set(CFG.models)
    assert models["hybrid"]["cv_rmse"]["mean"] < models["seasonal_naive"]["cv_rmse"]["mean"]
    paired = document["summary"]["cv_rmse_paired_differences"]["hybrid_minus_seasonal_naive"]
    assert paired["hi"] < 0 and paired["share_a_better"] == 1.0  # hybrid wins on every building


def test_adaptive_intervals_track_the_nominal_level(document: dict[str, Any]) -> None:
    methods = document["summary"]["intervals"]["methods"]
    assert set(methods) == set(evaluate.INTERVAL_METHODS)
    for name in ("rolling_norm", "rolling_aci"):
        assert 0.80 <= methods[name]["coverage"]["mean"] <= 0.97
    assert (
        methods["split_norm"]["rel_width"]["mean"] < methods["split_abs"]["rel_width"]["mean"] * 1.5
    )


def test_stress_test_degrades_accuracy_as_weather_noise_grows(document: dict[str, Any]) -> None:
    clean = document["summary"]["models"]["hybrid"]["cv_rmse"]["mean"]
    noisy = document["summary"]["stress"]["2.0"]["cv_rmse"]["mean"]
    assert noisy > clean  # weather errors must cost accuracy; if not, the test is not real


def test_peak_risk_block_is_present_and_consistent(document: dict[str, Any]) -> None:
    peaks = document["summary"]["peaks"]
    assert peaks is not None and peaks["n_days"] > 30
    assert 0.0 < peaks["base_rate"] < 0.5
    assert peaks["pooled_brier"]["hybrid"] < peaks["pooled_brier"]["climatology"]
    assert 0.0 <= peaks["ece_hybrid"] < 0.3


def test_example_series_is_stored_for_plotting(document: dict[str, Any]) -> None:
    ex = document["buildings"][0]["example"]
    assert len(ex["y"]) == len(ex["yhat"]) == len(ex["lo"]) == len(ex["hi"]) == 24 * 14
    assert all(lo <= hi for lo, hi in zip(ex["lo"], ex["hi"], strict=True))
    assert "example" not in document["buildings"][1]


def test_results_are_reproducible() -> None:
    b = data.synthetic_building(seed=9, days=240)
    first = evaluate.evaluate_building(b, CFG)
    second = evaluate.evaluate_building(b, CFG)
    assert json.dumps(first, default=float) == json.dumps(second, default=float)


def test_failures_are_recorded_not_swallowed() -> None:
    good = data.synthetic_building(seed=1, days=240)
    too_short = data.synthetic_building(seed=2, days=20)
    doc = evaluate.run_evaluation([good, too_short], CFG)
    assert doc["summary"]["n_buildings"] == 1
    assert len(doc["failures"]) == 1 and "too short" in doc["failures"][0]["error"]


def test_all_failures_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="no building"):
        evaluate.run_evaluation([data.synthetic_building(seed=2, days=20)], CFG)


def test_progress_callback_is_called_per_building() -> None:
    seen: list[tuple[int, str]] = []
    buildings = [data.synthetic_building(seed=s, days=240) for s in (1, 2)]
    evaluate.run_evaluation(buildings, CFG, progress=lambda i, uid: seen.append((i, uid)))
    assert seen == [(1, "synthetic-1"), (2, "synthetic-2")]


def test_json_safe_handles_numpy_and_non_finite_values() -> None:
    cleaned = evaluate._json_safe(
        {"a": np.float64("nan"), "b": [np.int64(3), np.bool_(True)], "c": (1.5, float("inf"))}
    )
    assert cleaned == {"a": None, "b": [3, True], "c": [1.5, None]}


def test_selector_uses_calibration_error_only_and_is_labelled(document: dict[str, Any]) -> None:
    sel = document["summary"]["selector"]
    assert abs(sum(sel["share_chosen"].values()) - 1.0) < 1e-9
    # the hindsight oracle can never be worse than any attainable strategy
    assert sel["oracle_cv_rmse"]["mean"] <= sel["cv_rmse"]["mean"] + 1e-9
    for row in document["buildings"]:
        assert all(row["models"][n]["cal_cv_rmse"] is not None for n in CFG.models)
