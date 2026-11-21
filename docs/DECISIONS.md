# Decision log

Short records of choices that affect results: what was decided, why, and what it costs.

## D1. Day-ahead protocol with a 48-hour lag floor
**Context.** A forecast issued at the start of day D-1 cannot use the last day of actuals.
**Decision.** Every load-derived feature is shifted by at least 48 h; the property is tested by
tampering with the future, not just asserted.
**Cost.** Throws away the most recent (most informative) load values, so absolute accuracy is lower
than for a same-day forecast. That is the honest price of a day-ahead product.

## D2. Chronological split, never shuffled
**Decision.** Train, then calibrate, then test, in time order, in whole days.
**Cost.** With one year per building the test period is a different season from much of the
training data, so results measure "the next four months", not year-round skill.

## D3. Observed weather as a forecast stand-in, plus a stress test
**Decision.** Use observed weather and quantify the optimism with temperature-noise stress levels
instead of hiding it.
**Result.** Errors up to 3 C cost about 0.6 CV(RMSE) points on average (see RESULTS.md). The noise
is i.i.d. and applies to temperature only; real forecast errors are autocorrelated.

## D4. Four interval methods, and why
**Context.** Split conformal assumes exchangeability; hourly loads drift with the seasons.
**Decision.** Compare split, normalised split, rolling, and rolling + ACI, all with an issue-time
delay so nothing peeks.
**Result.** Split conformal covered 84.5 % for a nominal 90 %; rolling + ACI reached 88.8 %.

## D5. Cluster bootstrap over buildings
**Decision.** Resample buildings, not hours; paired differences for model comparisons.
**Why.** Hours within a building are strongly autocorrelated, so hour-level confidence intervals
would be far too narrow.

## D6. A strict data-quality rule, tightened after a test caught a flaw
**Context.** The first filter allowed up to 0.5 % residual gaps and forward-filled them; a test
showed a 37-hour hole slipping through, which would have taught models fabricated data.
**Decision.** Only gaps of up to 3 hours are interpolated; any longer hole rejects the building.

## D7. Pilot rule, and one exploratory analysis added after it
**Context.** A 6-building pilot was run only to find bugs and measure runtime. It showed the naive
baseline beating complex models on some very stable buildings.
**Decision.** No modelling choice was changed because of the pilot. One analysis *was* added
afterwards: logging each model's calibration-period error and reporting, as **exploratory**, a
per-building model selector that uses calibration data only. It sits in its own section and never
replaces the pre-specified comparison. The six pilot buildings are part of the final 150.

## D8. Reporting the failure that a summary number hid
**Context.** The pooled calibration error of the peak probabilities (0.030) looks excellent, but
92 % of days sit in low-probability bins that dominate it. Above a stated 0.5 the alerts are
overconfident (stated 0.70, observed 0.45).
**Decision.** The report computes and prints this automatically under the reliability table, and it
is recorded as a limitation. It was **not** tuned away on test data.

## D9. Pin the data and verify every byte
**Decision.** BDG1 files are pinned to an exact upstream commit and checked against SHA-256 digests;
downloads are atomic. A different or truncated file fails loudly.

## D10. Resumable runs
**Context.** A long run was killed when its host process ended after 2 of 150 buildings.
**Decision.** Per-building results are cached atomically and reused only if the config is identical;
a test proves a resumed run is byte-identical to an uninterrupted one.
