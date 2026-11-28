"""Run the pre-registered Gate 1 recurrence test on cached S56+ light curves.

Usage: python run_pilot.py targets.csv lc_root out.csv [--workers 6] [--n-inj 20]

Verdicts (see PREREGISTRATION.md):
  RECOVERED      passes Gate 1 at the RAVEN ephemeris
  KILLED         fails Gate 1 and per-target injection completeness >= 0.90
  UNCONSTRAINED  fails Gate 1 and completeness < 0.90
  NO_DATA        no usable sector >= 56 light curve
"""
import argparse
import glob
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from raven_recurrence import CandidatePrior, inject_trapezoid_transit, run_recurrence_search

warnings.filterwarnings("ignore")
RAVEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raven_vet_table.csv")
KILL_COMPLETENESS = 0.90
GATE = dict(n_sigma=3.0, snr_threshold=5.0, fap_threshold=0.01, max_depth_z=3.5)


def load_lc(tdir):
    import lightkurve as lk

    files = sorted(glob.glob(os.path.join(tdir, "**", "*.fits"), recursive=True))
    ts, fs, es, secs, authors = [], [], [], [], set()
    for f in files:
        try:
            lc = lk.read(f, quality_bitmask="default").remove_nans()
        except Exception:
            continue
        if len(lc) < 100:
            continue
        flux = np.asarray(lc.flux.value, float)
        err = np.asarray(lc.flux_err.value, float)
        med = np.nanmedian(flux)
        if not np.isfinite(med) or med == 0:
            continue
        ts.append(np.asarray(lc.time.value, float))
        fs.append(flux / med)
        es.append(err / abs(med))
        secs.append(int(lc.meta.get("SECTOR", -1)))
        authors.add("QLP" if "qlp" in os.path.basename(f) else "TESS-SPOC")
    if not ts:
        return None
    t, f, e = np.concatenate(ts), np.concatenate(fs), np.concatenate(es)
    bad = ~np.isfinite(e) | (e <= 0)
    if bad.any():
        mad = np.nanmedian(np.abs(f - np.nanmedian(f))) / 0.6745
        e[bad] = mad
    o = np.argsort(t)
    return t[o], f[o], e[o], sorted(set(secs)), "+".join(sorted(authors))


def prior_from_row(r):
    perr = max(r.juliet_per_uncup, r.juliet_per_uncdn)
    terr = max(r.juliet_t0_uncup, r.juliet_t0_uncdn)
    depth = float(r.bls_depth)
    return CandidatePrior(
        period=float(r.juliet_per), period_err=float(perr), t0=float(r.juliet_t0),
        t0_err=float(terr), duration_days=float(r.juliet_tdur) / 24.0,
        depth_ppm=depth, depth_err_ppm=0.2 * depth, tic_id=int(r.ticid),
    )


def per_target_completeness(t, f, e, prior, n_inj, rng):
    """Inject the candidate's own transit shape half a period away from its real
    ephemeris, search with the same prior width, count Gate 1 passes."""
    rec = 0
    for _ in range(n_inj):
        p_true = rng.normal(prior.period, prior.period_err)
        shift = 0.5 * prior.period
        t0_true = rng.normal(prior.t0, prior.t0_err) + shift
        f_inj = inject_trapezoid_transit(t, f, p_true, t0_true, prior.duration_days, prior.depth_ppm)
        inj_prior = CandidatePrior(**{**prior.__dict__, "t0": prior.t0 + shift})
        res = run_recurrence_search(t, f_inj, e, inj_prior, n_null_shifts=200, rng=rng, **GATE)
        k = round((res.best_t_ref - t0_true) / p_true)
        dt = abs(res.best_t_ref - (t0_true + k * p_true))
        if res.passed_gate1 and dt <= 0.5 * prior.duration_days:
            rec += 1
    return rec / n_inj


def process(row_dict, lc_root, n_inj):
    r = pd.Series(row_dict)
    out = {"ticid": int(r.ticid), "ntransits_s1_55": int(r.ntransits_full), "raven_snr": float(r.juliet_snr)}
    loaded = load_lc(os.path.join(lc_root, str(int(r.ticid))))
    if loaded is None:
        return {**out, "verdict": "NO_DATA"}
    t, f, e, secs, author = loaded
    prior = prior_from_row(r)
    rng = np.random.default_rng(int(r.ticid) % (2**32))
    res = run_recurrence_search(t, f, e, prior, n_null_shifts=500, rng=rng, **GATE)
    comp = per_target_completeness(t, f, e, prior, n_inj, rng)
    if res.passed_gate1:
        verdict = "RECOVERED"
    elif comp >= KILL_COMPLETENESS:
        verdict = "KILLED"
    else:
        verdict = "UNCONSTRAINED"
    return {
        **out, "verdict": verdict, "sectors": " ".join(map(str, secs)), "pipeline": author,
        "completeness_at_prior_depth": comp, "snr_red": res.snr_red, "fap": res.fap_combined,
        "depth_ppm": res.depth_ppm, "prior_depth_ppm": prior.depth_ppm, "depth_z": res.depth_zscore,
        "beta": res.red_noise_beta, "n_transits_s56plus": res.n_transits_covered,
        "sigma_t_hr": res.sigma_t_ref_hr, "best_period": res.best_period, "best_t0": res.best_t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets")
    ap.add_argument("lc_root")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-inj", type=int, default=20)
    a = ap.parse_args()
    raven = pd.read_csv(RAVEN).drop_duplicates("ticid", keep="first")
    tics = set(pd.read_csv(a.targets).ticid.astype(int))
    rows = raven[raven.ticid.isin(tics)].to_dict("records")
    results = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, r, a.lc_root, a.n_inj): r["ticid"] for r in rows}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                results.append(fu.result())
            except Exception as exc:
                results.append({"ticid": futs[fu], "verdict": "ERROR", "error": repr(exc)[:200]})
            if i % 10 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    df = pd.DataFrame(results)
    df.to_csv(a.out, index=False)
    print(df.verdict.value_counts().to_string())


if __name__ == "__main__":
    main()
