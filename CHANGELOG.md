# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/)
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-11-21

### Added
- Checksum-pinned loader for the Building Data Genome Project 1 and a deterministic synthetic
  building simulator.
- Leakage-safe day-ahead features (48 h lag floor), with a tamper test.
- Four forecasters: seasonal naive, change-point physics, gradient boosting, physics + boosting hybrid.
- Four 90 % interval methods: split, level-normalised split, rolling, rolling with Adaptive Conformal
  Inference, each with an issue-time delay and a no-peeking test.
- Peak-day probability, with Brier score, AUROC and reliability reporting.
- Chronological evaluation with cluster-bootstrap confidence intervals, a weather-noise stress test,
  and a resumable, capped runner.
- `loadcast fetch | run | report` CLI and a numbers-only report generator.
- Real-data results for 150 buildings (`results/`, `docs/RESULTS.md`).
- CI, CodeQL, release workflow, Dependabot, pre-commit, Dockerfile.

### Fixed
- Replaced `DatetimeIndex.dayofweek` / `dayofyear` (removed in pandas 4) with `day_of_week` /
  `day_of_year`; deprecations raised by this code now fail the tests.

### Verified
- 72 tests on Python 3.11, 3.12 and 3.13 and on the oldest supported libraries; the full
  150-building evaluation re-run from scratch reproduces the published results exactly.
- CI job `minimum-versions` and a tested-versions constraints file (`constraints-py312.txt`).

### Known limitations
See `docs/LIMITATIONS.md`. Notably: peak-day probabilities are overconfident above about 0.4, and the
physics + boosting hybrid is not better than plain boosting.
