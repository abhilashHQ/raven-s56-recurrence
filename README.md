# RAVEN S56+ recurrence test

Out-of-sample test of the 1,196 RAVEN TESS planet candidates (Lafarga et al. 2026) that were never promoted to TOIs: do their transits recur in TESS Sectors 56+, which RAVEN never searched?

- `PREREGISTRATION.md`: thresholds and predictions, committed before unblinding.
- `raven_recurrence.py`: Gate 1 posterior-predictive recurrence search + injection-recovery harness.
- `fetch.py`: downloads S56+ TESS-SPOC / QLP light curves from MAST.
- `run_pilot.py`: runs Gate 1 + per-target completeness, assigns RECOVERED / KILLED / UNCONSTRAINED.
- `results/`: outputs.

Built for a Claudestronomy (macrogrants) proposal. Work in progress, nothing here is a planet claim.
