# Pre-registration: out-of-sample recurrence test of unfollowed RAVEN candidates

Committed before any unfollowed candidate's Sector 56+ light curve was searched. Any later change to thresholds, code or sample is logged in `CHANGELOG.md` with the reason and date.

## Question

RAVEN (Lafarga et al. 2026, arXiv:2603.22597, Zenodo 19661443) searched TESS-SPOC FFI light curves from Sectors 1-55 and released 2,170 vetted candidates. 1,196 of them had no TOI or CTOI as of 2026-11-28 (ExoFOP TOI list, 8,175 rows). Do their transits recur in TESS Sectors 56+, data RAVEN never saw?

## Sample

- Unfollowed set: `data/raven_vet_table.csv` rows with empty `toi` and `ctoi` whose TIC is not in the ExoFOP TOI list of 2026-11-28. N = 1,196.
- Tier B (reported separately): the 113 with `ntransits_full <= 2`, since their propagated windows are too wide for the constrained-search trial-factor advantage.
- Positive controls: RAVEN candidates whose TIC now has TFOPWG disposition CP or KP (N = 393).
- Negative controls (planned, not in pilot): known EBs / Kepler false positives observed by TESS in S56+.

## Prior per candidate

From RAVEN's own fit: period `juliet_per`, mid-time `juliet_t0`, their larger asymmetric 1-sigma errors, duration `juliet_tdur` (hours), box depth `bls_depth` (ppm) with a 20% depth uncertainty.

## Gate 1 (signal recurrence), fixed

Code: `raven_recurrence.py` (`run_recurrence_search`), written by Gemini Neon and reviewed by Claude.

- Search grid: 3-sigma posterior-predictive window in (P, T_ref) at the median S56+ epoch.
- Pass requires all of:
  - red-noise-scaled SNR >= 5.0
  - combined empirical FAP <= 0.01 (max of transit-masked circular-shift FAP with 500 shifts and flux-inversion FAP)
  - |depth z-score vs prior| <= 3.5
  - at least one transit covered

## Verdicts

- RECOVERED: passes Gate 1.
- KILLED: fails Gate 1 AND per-target injection completeness >= 0.90. Completeness is measured by injecting the candidate's own depth and duration half a period away from its real ephemeris in its own S56+ light curve, 20 injections, with the same prior width and the same Gate 1 (200 shifts per injection), and counting passes within half a duration of the true time.
- UNCONSTRAINED: fails Gate 1 with completeness < 0.90. No claim either way.
- NO_DATA: no usable S56+ TESS-SPOC or QLP light curve.

## Predictions (written before unblinding)

1. Positive controls: Gate 1 recovers >= 80% of controls that have S56+ data.
2. Unfollowed set: the recovered fraction is lower than for controls, since RAVEN's median SNR is 7.4 and some fraction are noise or systematics.
3. A KILLED candidate is evidence the S1-55 signal was not astrophysical-periodic at the stated ephemeris and depth. It is not evidence about other periods.

## What Gate 1 does not test

Recurrence shows a signal is real and periodic. It does not rule out eclipsing binaries, background or nearby EBs, or blends. That is Gate 2 (centroid / difference imaging, Gaia neighbours, TRICERATOPS, odd-even, secondary), calibrated separately on negative controls, followed by an adversarial agent review of each surviving dossier. Nothing here is a planet claim.
