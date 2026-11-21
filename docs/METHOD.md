# Method

## Question

For a non-residential building with an hourly electricity meter, how well can we forecast load for
every hour of **tomorrow**, how honest can we make the *uncertainty* around that forecast, and can
the forecast support a yes/no operating decision ("will tomorrow be a peak day?").

## Forecast protocol

The forecast for day *D* is issued at the **start of day D-1**, a horizon of 24 to 47 hours. Every
feature built from the load series is therefore shifted by at least 48 hours
(`features.LAG_FLOOR_H`). `tests/test_features.py` proves it: it adds +10,000 to every load value
from hour *k* onward and asserts that no feature before *k+48* changes.

Features: local calendar (hour-of-week, public holidays, cyclic terms), weather (temperature,
humidity, dew point, 24 h and 168 h temperature means, heating/cooling degrees), and delayed load
(lag 48 h, lag 168 h, rolling 24 h and 168 h means that end 48 h back). Weather uses observed
values as a stand-in for a forecast; see LIMITATIONS.

## Models

| Name | What it is |
|---|---|
| Seasonal naive | Same hour one week earlier. The bar every model must clear. |
| Change-point physics | `base[hour_of_week] + heat * max(T_heat - T, 0) + cool * max(T - T_cool, 0)`, balance temperatures chosen by grid search on training data. Interpretable; recovers known parameters exactly on noise-free synthetic data. |
| Gradient boosting | Histogram gradient boosting, deliberately regularised, on all features. |
| Hybrid | Change-point physics first, then boosting on its residual (with the physics prediction as a feature). |

## Uncertainty

Four 90 % interval methods around the hybrid forecast:

1. **Split conformal**: one constant half-width from calibration residuals.
2. **Split conformal, level-normalised**: residuals divided by the forecast level.
3. **Rolling conformal**: a 60-day rolling calibration window that only uses errors that exist at
   issue time (a 2-day delay).
4. **Rolling + adaptive (ACI)**: as 3, with Adaptive Conformal Inference (Gibbs and Candes, 2021)
   nudging the working miscoverage level after each realised day.

Split conformal's coverage guarantee needs calibration and test points to be exchangeable; seasonal
load is not. Methods 3 and 4 exist because of that, and the evaluation reports *measured* coverage.
`tests/test_conformal.py` demonstrates the failure and the repair on controlled drift, and proves
the rolling methods do not peek at unrealised actuals.

## Decision layer

A "peak day" is a day whose maximum hourly load reaches the 90th percentile of the building's
*training* daily peaks. The probability that tomorrow is one comes from the empirical distribution
of relative peak errors on calibration days (a split-conformal predictive distribution, with
add-one smoothing). It is compared with a hard yes/no threshold and with always predicting the
base rate.

## Evaluation protocol (fixed before any model was fitted)

* One **chronological** split per building, in whole 24-hour blocks: 55 % train, 15 % calibration,
  30 % test. Models are fitted once on train; calibration sets the uncertainty quantiles; the test
  period is only scored.
* Accuracy: ASHRAE Guideline 14 CV(RMSE) and NMBE, with the published hourly thresholds (30 % and
  10 %) used as a familiar yardstick.
* Intervals: coverage, relative width, Winkler interval score.
* Probabilities: Brier score, AUROC, reliability table, expected calibration error.
* Weather stress test: models are deployed with temperature noise (sd 1, 2, 3 C).
* Across buildings: **cluster bootstrap** (buildings are the independent unit, because hours inside
  a building are strongly autocorrelated); model comparisons are paired.
* Building selection: seeded shuffle of the 507 BDG1 buildings, first 150 that pass the quality
  filter. No building is removed after a model has run.
