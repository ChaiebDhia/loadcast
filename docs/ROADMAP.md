# Roadmap (in priority order)

1. **Rolling calibration for peak probabilities.** The headline weakness. Reuse the delayed rolling
   window already used for intervals so peak probabilities adapt to seasonal drift. Success
   criterion fixed in advance: stated probability of at least 0.5 should be within 0.10 of the
   observed frequency.
2. **Multi-year data.** BDG2 (about 1,600 buildings, two years) is stored with Git LFS and was not
   reachable from the environment this was built in. Two years would test seasonal generalisation
   directly.
3. **Real weather forecasts** (numerical weather prediction archives) in place of observed weather.
4. **Why is the hybrid worse than boosting?** Test the in-sample-residual hypothesis with
   cross-fitted physics residuals.
5. **Selection robustness**: repeat with several selection seeds and report the spread.
6. **Rolling-origin evaluation** with periodic retraining, closer to how a deployed system runs.
7. **Heat demand and heat pumps** instead of electricity.
