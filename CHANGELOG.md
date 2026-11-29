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

## 2026-11-29, Gaia neighbours wired in (Amendment v1.1), before opening any unfollowed result

12. **Gaia DR3 source.** The ESA Gaia TAP endpoint hung and VizieR returned 404 on 2026-11-29, so `gaia_neighbours.py` queries the MAST Gaia DR3 mirror (`Catalogs.query_region`, 63 arcsec cone). Same catalogue, same columns.
13. **Target self-match bug (Claude's loader).** Control run 5 (`results/pilot_controls_run5_selfmatch_bug.csv`) counted the target's own Gaia source as a neighbour when its epoch-2016 position sat more than 0.1 arcsec from the TIC position (e.g. TIC 201248411: neighbour at 0.11 arcsec, dmag 0.000). `load_neighbours` now excludes the target by Gaia source_id. No threshold changed.

Run 5 also showed that 29/58 CP/KP fail `FAIL_NEB_BLEND`, mostly from real neighbours 15-45 arcsec away that could produce the depth at <=50% eclipse depth. Raised with Neon (decision pending); no change made to the NEB rule.

Control run 6 (`results/pilot_controls.csv`, self-match fixed) and negatives (`results/pilot_negatives.csv`):
- CP/KP: Gate 1 58/58 RECOVERED. Gate 2 with Gaia neighbours: 31 PASS, 27 FAIL_NEB_BLEND.
- Negatives (53 with data): Gate 1 45 RECOVERED, 3 KILLED, 5 UNCONSTRAINED. Gate 2: 9 PASS, 28 FAIL_NEB_BLEND, 8 FAIL_EB_OE_SEC.
- Diagnostic only (`diag/gate2_noneb.csv`): Gate 2 with neighbours=None passes 58/58 CP/KP and 36/45 recovered negatives.

## 2026-11-29, Amendment v1.2 (Neon's difference-image centroid NEB rule)

14. `diffimg_centroid.py` implements Neon's v1.2 criterion on 10x10 TESScut cutouts (348 cutouts, all S56+ sectors of the 103 recovered controls + negatives). `gate2.run_gate2(diffimg_cutouts=...)`: a dilution-possible neighbour alone no longer kills; neighbour records now carry ra/dec/source_id. Neon's synthetic benchmark unchanged except Blended_NEB (no pixel data in the synthetic case, so it now passes with NEB_NOT_EXCLUDED, as v1.2 specifies).

v1.2 run (`results/pilot_controls.csv`, `results/pilot_negatives.csv`; v1.1 runs kept as `*_run6_v11.csv`, `*_v11.csv`):
- CP/KP: 56/58 PASS, 2 FAIL_CENTROID (TIC 166836920, 377064495).
- Negatives (53 with data): Gate 1 45 RECOVERED / 3 KILLED / 5 UNCONSTRAINED; Gate 2 28 PASS, 9 FAIL_NEB_BLEND, 8 FAIL_EB_OE_SEC. Pipeline passes 28/53.
- The 2 control FAIL_CENTROIDs come from single bad epochs in 2-3-epoch stacks: a pointing-jitter dipole (166836920 epoch 311) and background-ring residuals (307809773 epochs 278, 568). Clean epochs show the expected depth centred on the star.
- Diagnostic only (`diag/centroid_ref_compare.csv`, not adopted): OOT-image reference and a robust variant (drop epochs within 2.5 T14 of quality bits 32/128, leave-one-out epoch rejection at chi2_nu > 4, plane background).
- TESS-SPOC labels one sector 1751 in its own headers (NASA/Ames); TESScut serves it. Kept as real data.

## 2026-11-29, Neon GO on frozen v1.2

Neon: unblind the 150 on frozen v1.2, no v1.3. Diagnostic variants (b)/(c) stay unadopted (differences inside sqrt(N) noise on N=45). Per-epoch quality flags and difference-image chi2 go into the agent JSON so any FAIL_CENTROID on a 2-3 epoch stack is audited for single-epoch artifacts without changing the frozen cuts.
Procedure: pass 1 (no cutouts) identifies RECOVERED targets and their S56+ sectors; cutouts are fetched for those; pass 2 is the final result. Gate 1 is seeded per TIC, so pass 2 reproduces pass 1's Gate 1 exactly.

## 2026-11-29, unfollowed pilot unblinded (frozen v1.2)

`results/pilot_unfollowed.csv` (pass 2, final; pass 1 in `results/unfollowed_pass1_nocutouts.csv`, Gate 1 identical): 11 RECOVERED, 9 KILLED (5 Tier B), 130 UNCONSTRAINED. Gate 2: 10 PASS_PLANET_CANDIDATE, 1 FAIL_EB_OE_SEC (TIC 147285336).
Median per-target completeness is 0.05 (controls 1.0): median RAVEN depth 962 ppm for the unfollowed vs 6,480 ppm for CP/KP controls. Sensitivity of S56+ FFI data, not the method, limits the kill list.
For agent audit: TIC 171398153 (centroid offset 52", z=3.7, below the kill bar) and TIC 69369434 (degenerate centroid fit, recovered/prior depth 2.0, completeness 0.15).

## 15. Two-agent layer, first run (Codex CLI, gpt-6.2-sol), 2026-11-29
- Backend: each agent call is a separate `codex exec --ephemeral` session, read-only sandbox, empty working dir, web search off. Agent 2 is a fresh session that sees only the evidence JSON and Agent 1's dossier. Prompts are unchanged from agent_prompts.py. The schema was made strict (additionalProperties false, all keys required) because structured output requires that.
- Blinding: agents/build_evidence.py drops label, fp_class, source and ntransits_prior and assigns anonymous ids (agents/blind_key.csv). It re-runs Gate 1 with the same seed (identical to the pilot) to expose FAP_shift/FAP_invert, per-transit coverage with distance to momentum dumps and gaps, per-sector depths, and per-sector centroids.
- 76/131 completed before the Codex account hit its usage limit. A runner bug cached empty outputs as dossiers. Fixed: empty output or a nonzero exit now raises, and the empty files were deleted.
- Partial result (results/agent_layer.csv):
  - Gate 2 PASS: controls 36/36 HOLD, negatives 12/12 HOLD. Zero discrimination.
  - Gate 2 FAIL: 9/9 REJECT_FP_EB, which only echoes Gate 2.
  - KILLED: 6/6 downgraded to UNCONSTRAINED because the evidence did not describe the injection protocol.
  - Unfollowed: 100519629 is REJECT_SYSTEMATIC (single deep event next to a dump) and 69369434 is UNCONSTRAINED (single event). Both were flags we expected. 171398153 is HOLD, and the agent found a 5.2σ sector-71 vs 72 depth drift.
- Root cause: the rubric gives no CLEAR thresholds and no promotion criterion, so any unquantified alternative (2P alias, unresolved companion) becomes a CONCERN and then a HOLD. Taken to Neon before changing anything.

## 16. Agent prompts v1.1 (Neon), partial run 81/131, 2026-11-29
- Neon's agent_prompts.py v1.1 adopted verbatim. v1.0 kept as agent_prompts_v1_0.py; the schema and scorer are identical.
- Evidence extended for the v1.1 rubric (agents/evidence_v11):
  - injection_protocol.
  - per_transit_summary: LOO SNR with the deepest epoch dropped, and the fraction of epochs within 0.25 d of a dump or gap.
  - p2_2p_phase_coverage: odd/even epoch stacks and the phase-0.5 stack.
  - Gate 2 boolean flags from a deterministic re-run of run_gate2. Its disposition matches the pilot.
- Anonymous ids are the same as run 1. The second Codex account also capped, at 81/131.
- Partial result (results/agent_layer_v11.csv):
  - Controls (40, all Gate 2 PASS): 33 PROMOTE, 6 HOLD, 1 REJECT_SYSTEMATIC (53498154, one epoch next to a gap drives it). Strict recall 82.5%.
  - Negatives that passed Gate 2 (14): 12 PROMOTE, 2 HOLD, 0 rejected. So the agent layer adds no astrophysical specificity beyond Gate 2.
  - Gate 2 FAIL negatives: 9/9 REJECT_FP_EB.
  - Unfollowed: 100519629 and 69369434 are REJECT_SYSTEMATIC (single-epoch recoveries, LOO SNR 0.57 and ~0). 166077852, 129490242, 270984673 and 313303774 are PROMOTE. 398829215 and 21435135 are HOLD.
  - KILLED unfollowed: 5/5 CALIBRATED_KILL.

## 17. Agent prompts v1.1, full run 131/131, 2026-11-29
- Finished after the Codex quota reset. All 131 verdicts written with no errors (results/agent_layer_v11.csv).
- Benchmark (111 targets): TP 48, FP 19, FN 1, TN 25, HOLD 9 positive and 9 negative. Strict recall 82.8%, strict FPR 35.8%, precision 71.6%, abstention 16.2%.
- Controls (58):
  - Gate 2 PASS (56): 48 PROMOTE, 7 HOLD, 1 REJECT_SYSTEMATIC (53498154).
  - Gate 2 FAIL (2): both HOLD. The agent did not echo Gate 2 on true planets.
- Negatives:
  - Gate 2 PASS (28): 19 PROMOTE, 9 HOLD, 0 rejected.
  - Gate 2 FAIL (17): 17/17 REJECT_FP_EB.
  - KILLED: 3/3 CALIBRATED_KILL. UNCONSTRAINED: 5/5 UNCONSTRAINED.
- Gate 2 PASS precision is 48/67 = 71.6%, close to the Gate 2 PASS base rate of 56/84 = 66.7%. Among Gate 2 survivors the agent layer does not separate astrophysical false positives from planets.
- Its value is as a systematics and consistency auditor:
  - It rejects single-epoch recoveries no gate tests (69369434, 100519629).
  - It catches the sector depth drift plus centroid combination on 171398153, which is now REJECT_FP_EB.
- Unfollowed (20):
  - PROMOTE (5): 32152429, 129490242, 166077852, 270984673, 313303774.
  - HOLD (2): 21435135, 398829215.
  - REJECT_SYSTEMATIC (2): 69369434, 100519629.
  - REJECT_FP_EB (2): 147285336 (Gate 2 FAIL), 171398153.
  - CALIBRATED_KILL: 9/9 KILLED.

## 18. Visual check of the 5 agent-promoted unfollowed targets, 2026-11-29
`results/promote_plots/` holds folded S56+ light curves and per-epoch panels.
- 166077852: clear in every epoch. Depth is 5,569 ppm against a prior of 8,371.
- 32152429: visible across 124 epochs. There are isolated 5-15% dips, but they repeat every 12-14 d, the TESS orbit, which makes them scattered-light ramps at orbit boundaries at random phases, not the signal.
- 129490242: visible.
- 270984673 (one sector) and 313303774 (5 epochs): faint and marginal.
