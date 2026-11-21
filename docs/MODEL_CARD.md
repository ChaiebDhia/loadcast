# Model card

**What it is.** Four day-ahead hourly load forecasters (seasonal naive, change-point physics, gradient
boosting, a physics + boosting hybrid), four interval methods, and a peak-day probability.

**Intended use.** Research and engineering evaluation of forecast uncertainty for building electricity
load; a template for honest evaluation of such systems.

**Not for.** Automatic control of a real building, demand-charge or contract decisions, safety-relevant
systems, or any building type or climate unlike the evaluation data, without re-validation.

**Evaluation data.** 150 buildings from BDG1 (see `DATASET.md`), chronological 55/15/30 split.

**Headline results** (full tables with confidence intervals in `RESULTS.md`):
* Hourly day-ahead CV(RMSE): 24.0 to 27.8 % depending on model; no model wins on every building.
* 90 % intervals: plain split conformal covers 84.5 %; rolling + adaptive conformal covers 88.8 %.
* Peak-day probability: Brier skill 0.14 against the base rate, but overconfident above ~0.4.

**Caveats that matter most.** One year per building; observed weather stands in for forecasts;
static (never retrained) models; peak-day probabilities are overconfident. See `LIMITATIONS.md`.
