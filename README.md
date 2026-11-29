# RAVEN S56+ recurrence test

RAVEN (Lafarga et al. 2026, [arXiv:2603.22597](https://arxiv.org/abs/2603.22597)) found 2,170 planet candidates in TESS sectors 1-55. 1,196 of them never became TOIs, and RAVEN never looked at sectors 56+. 953 of those 1,196 have been observed again in sectors 56-97.

This repo checks whether each candidate's transit shows up again in that newer data, at the period, time and depth RAVEN predicted. Every target gets one of three verdicts:

- **Recovered**: the transit recurs. The candidate then goes through false-positive checks (Gate 2) and an agent review.
- **Killed**: it doesn't recur, and injecting the same transit into the same light curve shows we would have caught it at least 90% of the time. This is a calibrated null.
- **Unconstrained**: it doesn't recur, but the data isn't sensitive enough to say it should have. No claim either way.

Status: pilot done on 150 of the 953. Work in progress. Nothing here is a planet claim.

![Gate 1 verdicts](figures/gate1_verdicts.png)

Gate 1 recovers all 58 known planets that have new data. Known false positives mostly recover too, which is expected: an eclipsing binary repeats just like a planet does. Telling those apart is Gate 2's job.

## Why most of the pilot is unconstrained

![Completeness vs depth](figures/completeness_vs_depth.png)

Each point is one target. The y axis shows how often we recover the target's own transit when we inject it at a different phase of its own S56+ light curve. Known planets are deep (median 6,480 ppm) and sit near 1.0. The unfollowed candidates are shallow (median ~960 ppm), and most fall far below the 0.90 needed for a kill. Most of the 130 unconstrained targets come down to sensitivity, not evidence against the signal. Deeper light curves built from the raw images (TGLC) are the planned fix.

## Gate 2: is it a planet or a binary?

Every recovered target goes through `gate2.py`:

- odd/even depth difference
- secondary eclipse search
- V vs U shape
- Gaia DR3 neighbours that could produce the depth
- a difference-image centroid test on TESScut cutouts

On the benchmark, Gate 2 passes 56/58 known planets and catches 17 of the 45 recovered known false positives. The other 28 false positives pass, mostly blends that TESS pixels cannot resolve.

## Agent layer

Each Gate 2 survivor gets a blinded evidence file: anonymous id, no labels. Two separate Codex sessions then work on it:

- Agent 1 writes a vetting dossier.
- Agent 2, in a fresh session, attacks the dossier and returns a structured verdict.

Prompts and rubric are in `agent_prompts.py`.

![Agent layer verdicts](figures/agent_layer.png)

- **Planets vs binaries:** on the 84 benchmark targets that passed Gate 2, the agents promote planets at 71.6% precision. Promoting all of them would give 66.7%, so they add little to the planet-or-binary call.
- **Fake recurrences:** they catch recoveries driven by a single bad epoch next to a data gap or momentum dump, which no gate tests for. In the unfollowed pilot they rejected two of those (TIC 69369434, 100519629). They also rejected 171398153 for a 5.2 sigma depth change between sectors plus a centroid offset.
- **Known limitation:** both agents currently run on the same model, and separate sessions of one model can share the same mistakes.

## Current candidates

Five unfollowed targets survive Gate 1, Gate 2 and the agent review: TIC 166077852, 32152429, 129490242, 270984673 and 313303774. None has had human review yet.

![TIC 166077852](figures/example_166077852.png)

TIC 166077852 is the clearest: the dip is visible in every S56+ transit. Its depth is 5,569 ppm against RAVEN's 8,371. TIC 32152429 also shows deep dips every ~13.7 days, which line up with TESS orbit boundaries (scattered light), separate from the transit. TIC 270984673 and 313303774 are faint. Folded light curves for all five are in `results/promote_plots/`.

## Side finding: RAVEN's timing errors

Checked against ExoFOP ephemerides for 391 confirmed planets, RAVEN's predicted transit times miss by more than 3 sigma for 2.0% of planets, against 0.3% expected. That is about 7 times too often, so the search uses a 6 sigma window. Details are in `CHANGELOG.md`, change 1.

## How this was run

- `PREREGISTRATION.md` fixed the thresholds and predictions before any unfollowed light curve was opened.
- `CHANGELOG.md` records every later change, bug fix and its evidence, in order.
- Known planets and known false positives were scored before the unfollowed set was unblinded.
- Gemini ("Neon") wrote Gate 1, Gate 2, the centroid criterion and the agent prompts. Claude wrote the pipeline around them, reviewed them and ran everything. Every change to a threshold or rubric was agreed by both and logged.

## Files

| Path | What it is |
|---|---|
| `raven_recurrence.py` | Gate 1: posterior-predictive recurrence search with empirical FAP |
| `run_pilot.py` | Runs Gate 1, per-target injection completeness, and Gate 2 on recovered targets |
| `gate2.py`, `gaia_neighbours.py`, `diffimg_centroid.py` | Gate 2 checks |
| `fetch.py`, `fetch_tesscut.py` | Download S56+ light curves and TESScut cutouts from MAST |
| `build_priors.py` | Builds per-target priors from RAVEN's tables |
| `agents/` | Blinded evidence builder, Codex runner, scorer |
| `results/` | All outputs, including superseded runs |
| `figures/` | README figures (`make_figures.py` rebuilds them) |
| `data/` | RAVEN tables, TOI list, sector coverage |
