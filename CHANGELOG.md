# Changelog (deviations from PREREGISTRATION.md)

## 2026-11-28, after positive-control run 1, before any unfollowed candidate was searched

Run 1 on 60 random CP/KP controls (`results/pilot_controls_run1.csv`): 55/58 with data RECOVERED (94.8%), 2 UNCONSTRAINED, 1 KILLED (a confirmed planet, TIC 398572544). Root causes and changes:

1. **Search window 3 sigma -> 6 sigma.** TIC 398572544 transits 5.5 h (5.4 sigma) from the RAVEN-predicted time, so the search clipped the transit edge (`results/debug_398572544.png`). Calibrating RAVEN's juliet ephemerides against ExoFOP TOI ephemerides for 391 CP/KP planets at BTJD 3400: median |z| = 0.54 (core fine), but 2.0% have |z| > 3 vs 0.3% expected. A 6-sigma window brings the miss rate to 0.5%. FAP is still computed empirically over the same, wider window.
2. **Depth z-score removed from Gate 1, moved to Gate 2.** Median measured/prior depth ratio on controls is 0.83 (box estimator vs RAVEN BLS depth), and cross-sector aperture dilution shifts depths further. A depth gate here kills real planets. Depth consistency is now a Gate 2 diagnostic, still reported in the output.
3. **Detrending added.** Each orbit segment is flattened with a wotan biweight, window = max(3 x T14, 0.5 d), before the search. The original module only subtracted a local out-of-transit baseline.
4. **Per-target completeness fixed.** The real signal was left in the light curve during injections, so circular-shift nulls slid it into the search window and inflated the null distribution (completeness 0.15 on a SNR 93 planet). Now: points within 1 x T14 of the best-fit ephemeris are removed first, and injections go at random phases of +-(0.2-0.4) P, away from both the real transits and phase 0.5, where an EB secondary would sit.

Gate 1 now: SNR_red >= 5, empirical FAP <= 0.01, >= 1 transit covered, 6-sigma window. Kill rule unchanged (fail + completeness >= 0.90).

## 2026-11-28, after positive-control run 2, before any unfollowed candidate was searched

Run 2 (`results/pilot_controls_run2.csv`): 57/58 RECOVERED (98.3%), 1 KILLED (TIC 206284139, confirmed planet, QLP S92, SNR 13.8 but FAP 1.0). Root cause (`results/debug_206284139.png`): a scattered-light/glint event at BTJD 3816.4 with points at 2.2x and 0.38x the baseline, plus QLP `flux_err` (median 3,700 ppm) underestimating the real scatter. Circular shifts carried the spike into the window, so every null beat the real transit. Changes:

5. **Outlier handling.** Per orbit segment: clip upward points > 5 MAD; mask +-0.05 d around any upward spike > 20 MAD (glint events, which also carry the downward partner points). Downward points are never clipped, since real transits sit far beyond 20 sigma.
6. **Error floor.** Per-point error = max(reported flux_err, robust point-to-point scatter of the segment).
7. **Depth sanity bound in Gate 1** (Gemini Neon's proposal): recovered depth / RAVEN depth must be within [0.35, 2.5], so an unrelated deeper or much shallower event inside the window cannot count as a recovery. On run 2 controls the ratio spans 0.59-1.12, so the bound rejects no real planet.
8. **Gate 2 light-curve checks** (`gate2.py`, Gemini Neon) run on every RECOVERED target: odd/even, secondary eclipse at phase 0.3-0.7, V vs U shape. Gaia neighbour and centroid checks are not yet wired in.

Known limitation kept: Gate 1's `estimate_red_noise_beta` returns ~1.0 on correlated noise. Significance comes from the empirical FAP, not SNR_red. `gate2.py` uses Neon's fixed local-boxcar beta.

## 2026-11-28, Gemini Neon sign-off on changes 1-8, before opening any unfollowed result

Neon reviewed C1-C5 (window, depth gate, detrend, clipping/error floor, beta): ACCEPT C1-C4, MODIFY C5.

9. **Gate 1 red-noise beta** replaced with Neon's local-boxcar estimator (`gate2.estimate_boxcar_red_noise_beta`), computed at the best-fit ephemeris and applied identically to the real SNR and every null. The old estimator returned ~1.0 on correlated noise.
10. **Gate 2 v2** (Neon): continuous ephemeris/shape refinement, partial-transit rejection, empirical odd/even scatter with a 20% fractional-difference and >=2 transits/parity requirement, secondary scan with its own empirical FAP + leave-one-out, V-shape is a concern unless implied Rp > 2 RJup (Gaia R* from RAVEN).
11. The unfollowed run made with the old beta is superseded and was never opened (`results/superseded/pilot_unfollowed_oldbeta_UNOPENED.csv`).

Control run 4 (`results/pilot_controls.csv`): Gate 1 58/58 RECOVERED, min SNR_red 6.5, 56/58 completeness >= 0.9. Gate 2 v2 58/58 PASS (run 3 v1: 42/58), 2 with grazing-V concerns. Gate 2 is not yet tested on real EBs.
