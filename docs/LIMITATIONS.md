# Limitations

Read these before relying on any number in `RESULTS.md`.

**Data**
1. **One year per building.** With a 55/15/30 split the test period is mostly a different season
   from the training data. Year-round and multi-year skill are not demonstrated.
2. **Electricity only**, from non-residential buildings (mostly university and school buildings at
   a limited set of sites) recorded between 2010 and 2015. Nothing here speaks to heat demand,
   heat pumps, or residential buildings.
3. **Selection**: 150 of 507 buildings, one seed. Confidence intervals describe sampling
   variability across buildings, not dataset shift or a different selection seed.

**Models and evaluation**
4. **Static models.** Fitted once and never retrained, unlike a deployed system.
5. **Observed weather stands in for a weather forecast.** The stress test perturbs temperature only,
   with independent noise per hour; real forecast errors are autocorrelated and affect humidity too.
6. **The hybrid is not better than plain boosting** (+1.48 CV(RMSE) points, CI [0.30, 3.00]) and is
   not distinguishable from the naive baseline. A candidate reason is that boosting trains on
   in-sample physics residuals, which understate out-of-sample error. This is a hypothesis; it has
   not been tested.
7. **No multiple-comparison correction** across the reported paired differences.
8. **ASHRAE Guideline 14** thresholds were written for calibrated simulation models, not forecasts;
   they are used as a familiar scale, not as an acceptance test.
9. The per-building **model selector is exploratory** (added after a pilot).

**Uncertainty and decisions**
10. **Peak-day probabilities are overconfident above about 0.4.** Among days with a stated
    probability of at least 0.5 the forecasts averaged 0.70 but peaks occurred on 0.45. A naive
    forecast with the same procedure scored better. Calibration uses only a 15 % window and does not
    adapt to seasonal drift (see ROADMAP).
11. **Coverage is an average guarantee, not a per-hour one.** Rolling + ACI reached 88.8 % on average
    for a nominal 90 %; the 10th-percentile building reached 86.3 %.
12. The peak threshold comes from training days; if the test season has no extreme days, a building
    contributes few or no positive days.

**Engineering status**
13. The GitHub Actions workflows (lint, strict mypy, 3.11 to 3.13 matrix, minimum-versions, CodeQL,
    release, Docker build) are written and YAML-validated and every command they run has been run
    locally, but they have **not run on GitHub**. The Docker image has **not been built**.
    Everything was verified on Linux only.
14. Lower bounds in `pyproject.toml` are tested (`uv --resolution lowest-direct`, CI job
    `minimum-versions`). **Upper bounds are open**, so a future library release can break things;
    CI will catch it, and tests turn deprecation warnings raised by this code into failures.
