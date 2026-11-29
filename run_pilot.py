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
GATE = dict(n_sigma=6.0, snr_threshold=5.0, fap_threshold=0.01, max_depth_z=np.inf)


DEPTH_RATIO_BOUNDS = (0.35, 2.5)


def detrend(t, f, duration_days):
    from wotan import flatten

    window = max(3.0 * duration_days, 0.5)
    out = np.empty_like(f)
    breaks = np.where(np.diff(t) > 0.5)[0] + 1
    for seg in np.split(np.arange(len(t)), breaks):
        out[seg] = flatten(t[seg], f[seg], method="biweight", window_length=window, edge_cutoff=0.0)
    return out


def clean(t, f, e):
    """Clip upward outliers (>5 MAD), mask +-0.05 d around catastrophic upward
    spikes (>20 MAD, glints / scattered light), and floor errors at the robust
    point-to-point scatter of each orbit segment. Downward points are never
    clipped, since deep transits sit far beyond 20 sigma."""
    ok = np.isfinite(f)
    t, f, e = t[ok], f[ok], e[ok]
    keep = np.ones(len(t), bool)
    e = e.copy()
    breaks = np.where(np.diff(t) > 0.5)[0] + 1
    for seg in np.split(np.arange(len(t)), breaks):
        if len(seg) < 20:
            continue
        sig = np.median(np.abs(np.diff(f[seg]) - np.median(np.diff(f[seg])))) / (0.6745 * np.sqrt(2))
        resid = f[seg] - np.median(f[seg])
        keep[seg[resid > 5 * sig]] = False
        for ts in t[seg][resid > 20 * sig]:
            keep[np.abs(t - ts) < 0.05] = False
        e[seg] = np.maximum(e[seg], sig)
    return t[keep], f[keep], e[keep]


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
    depth = float(r.depth_ppm)
    return CandidatePrior(
        period=float(r.per), period_err=float(r.per_err), t0=float(r.t0),
        t0_err=float(r.t0_err), duration_days=float(r.tdur_h) / 24.0,
        depth_ppm=depth, depth_err_ppm=0.2 * depth, tic_id=int(r.ticid),
    )


def per_target_completeness(t, f, e, prior, best, n_inj, rng):
    """Remove the strongest in-window signal (best-fit ephemeris), then inject the
    candidate's own depth/duration at random phases away from it and away from
    phase 0.5, search with the same prior width, count Gate 1 passes."""
    ph = np.abs(((t - best.best_t_ref + 0.5 * best.best_period) % best.best_period) - 0.5 * best.best_period)
    keep = ph > 1.0 * prior.duration_days
    t, f, e = t[keep], f[keep], e[keep]
    rec = 0
    for _ in range(n_inj):
        frac = rng.uniform(0.2, 0.4) * rng.choice([-1, 1])
        shift = frac * prior.period
        p_true = rng.normal(prior.period, prior.period_err)
        t0_true = rng.normal(prior.t0, prior.t0_err) + shift
        f_inj = inject_trapezoid_transit(t, f, p_true, t0_true, prior.duration_days, prior.depth_ppm)
        inj_prior = CandidatePrior(**{**prior.__dict__, "t0": prior.t0 + shift})
        res = run_recurrence_search(t, f_inj, e, inj_prior, n_null_shifts=200, rng=rng, **GATE)
        k = round((res.best_t_ref - t0_true) / p_true)
        dt = abs(res.best_t_ref - (t0_true + k * p_true))
        ratio = res.depth_ppm / max(prior.depth_ppm, 1.0)
        ok_depth = DEPTH_RATIO_BOUNDS[0] <= ratio <= DEPTH_RATIO_BOUNDS[1]
        if res.passed_gate1 and ok_depth and dt <= 0.5 * prior.duration_days:
            rec += 1
    return rec / n_inj


def process(row_dict, lc_root, n_inj, gaia_dir=None, tesscut_dir=None):
    r = pd.Series(row_dict)
    out = {"ticid": int(r.ticid), "label": r.label, "fp_class": r.fp_class, "source": r.source,
           "ntransits_prior": r.ntransits}
    loaded = load_lc(os.path.join(lc_root, str(int(r.ticid))))
    if loaded is None:
        return {**out, "verdict": "NO_DATA"}
    t, f, e, secs, author = loaded
    prior = prior_from_row(r)
    f = detrend(t, f, prior.duration_days)
    t, f, e = clean(t, f, e)
    rng = np.random.default_rng(int(r.ticid) % (2**32))
    res = run_recurrence_search(t, f, e, prior, n_null_shifts=500, rng=rng, **GATE)
    comp = per_target_completeness(t, f, e, prior, res, n_inj, rng)
    ratio = res.depth_ppm / max(prior.depth_ppm, 1.0)
    passed = res.passed_gate1 and DEPTH_RATIO_BOUNDS[0] <= ratio <= DEPTH_RATIO_BOUNDS[1]
    if passed:
        verdict = "RECOVERED"
    elif comp >= KILL_COMPLETENESS:
        verdict = "KILLED"
    else:
        verdict = "UNCONSTRAINED"
    g2 = {}
    if verdict == "RECOVERED":
        from gate2 import run_gate2

        from gaia_neighbours import load_neighbours

        rstar = float(r.rstar) if np.isfinite(r.rstar) and r.rstar > 0 else None
        tg, nbs = load_neighbours(gaia_dir, int(r.ticid), res.depth_ppm, float(r.ra), float(r.dec)) if gaia_dir else (None, None)
        cuts = None
        if tesscut_dir and os.path.isdir(os.path.join(tesscut_dir, str(int(r.ticid)))):
            from diffimg_centroid import load_cutouts

            cuts = load_cutouts(os.path.join(tesscut_dir, str(int(r.ticid))))
        g = run_gate2(t, f, e, res.best_period, res.best_t_ref, prior.duration_days, res.depth_ppm,
                      tic_id=int(r.ticid), target_rstar_rsun=rstar, target_ra=float(r.ra),
                      target_dec=float(r.dec), target_gmag=tg, neighbours=nbs, diffimg_cutouts=cuts)
        c = g.neb_centroid
        out.update({"n_cutouts": len(cuts) if cuts else 0,
                    "cen_snr": c.snr_max if c else None, "cen_nsec": c.n_sectors_used if c else None,
                    "cen_d_arcsec": c.d_star if c else None, "cen_z": c.z_star if c else None,
                    "cen_sigma_eff": c.sigma_eff if c else None,
                    "cen_kill_by": c.killing_neighbour if c else None})
        nb = g.neb_result
        out.update({"gaia_target_g": tg, "n_neighbours": nb.n_neighbours_checked if nb else None,
                    "neb_min_req_depth": nb.min_required_depth_frac if nb else None,
                    "neb_worst_sep": nb.worst_neighbour_sep_arcsec if nb else None,
                    "neb_worst_dmag": nb.worst_neighbour_dmag if nb else None})
        g2 = {
            "gate2": g.disposition, "oe_sigma": g.odd_even_sigma, "oe_frac": g.odd_even_frac_diff,
            "n_odd": g.n_odd_clean, "n_even": g.n_even_clean, "sec_snr": g.sec_snr, "sec_fap": g.sec_fap,
            "sec_phase": g.sec_phase, "ingress_frac": g.ingress_frac, "v_dchi2": g.v_vs_u_delta_chi2,
            "rp_rjup": g.implied_rp_rjup, "beta_gate2": g.red_noise_beta, "concerns": "; ".join(g.concerns),
        }
    return {
        **out, **g2, "verdict": verdict, "sectors": " ".join(map(str, secs)), "pipeline": author,
        "completeness_at_prior_depth": comp, "snr_red": res.snr_red, "fap": res.fap_combined,
        "depth_ppm": res.depth_ppm, "prior_depth_ppm": prior.depth_ppm, "depth_z": res.depth_zscore,
        "beta": res.red_noise_beta, "n_transits_s56plus": res.n_transits_covered,
        "sigma_t_hr": res.sigma_t_ref_hr, "best_period": res.best_period, "best_t0": res.best_t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("priors", help="standardized priors CSV from build_priors.py")
    ap.add_argument("lc_root")
    ap.add_argument("out")
    ap.add_argument("--gaia-dir", default=None)
    ap.add_argument("--tesscut-dir", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-inj", type=int, default=20)
    a = ap.parse_args()
    rows = pd.read_csv(a.priors, keep_default_na=False, na_values=[""]).to_dict("records")
    for r in rows:
        r["fp_class"] = r["fp_class"] if isinstance(r["fp_class"], str) else ""
    results = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, r, a.lc_root, a.n_inj, a.gaia_dir, a.tesscut_dir): r["ticid"] for r in rows}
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
