"""Build blinded per-target evidence JSON for the two-agent layer.

Re-runs the frozen v1.2 Gate 1 search (same seed, so identical to the pilot) and, for RECOVERED
targets, Gate 2 with cutouts, to expose quantities the results CSVs do not store: FAP_shift /
FAP_invert, per-sector depths, per-transit coverage and distance to momentum dumps / data gaps,
and per-sector difference-image centroids.

Blinding: label, fp_class, source and ntransits_prior are dropped and each target gets an
anonymous integer id (key kept in agents/blind_key.csv, never shown to the agents).

Usage: python agents/build_evidence.py out_dir
"""
import glob
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from run_pilot import GATE, DEPTH_RATIO_BOUNDS, clean, detrend, load_lc, prior_from_row  # noqa: E402
from raven_recurrence import run_recurrence_search  # noqa: E402

DATA = os.path.expanduser("~/cstro_data")
SETS = {"controls": "controls", "negatives": "negatives", "unfollowed": "unfollowed"}


def dump_times(tdir):
    from astropy.io import fits

    out = []
    for f in glob.glob(os.path.join(tdir, "**", "*.fits"), recursive=True):
        try:
            with fits.open(f) as h:
                d = h[1].data
                q = np.asarray(d["QUALITY"], int)
                t = np.asarray(d["TIME"], float)
                out.append(t[((q & (32 | 128)) != 0) & np.isfinite(t)])
        except Exception:
            continue
    return np.concatenate(out) if out else np.array([])


def r(x, n=4):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def epoch_table(t, f, e, P, T, t14, dumps):
    gaps = np.where(np.diff(t) > 0.5)[0]
    edges = np.concatenate([[t[0]], t[gaps], t[gaps + 1], [t[-1]]])
    rows = []
    for n in range(int(np.ceil((t[0] - T) / P)), int(np.floor((t[-1] - T) / P)) + 1):
        tc = T + n * P
        dt = t - tc
        i_in = np.abs(dt) <= 0.5 * t14
        oot = (np.abs(dt) > 0.75 * t14) & (np.abs(dt) <= 2.5 * t14)
        if i_in.sum() == 0:
            continue
        d = (np.median(f[oot]) if oot.sum() else 1.0) - np.mean(f[i_in])
        de = np.sqrt(np.mean(e[i_in] ** 2) / i_in.sum())
        rows.append({
            "epoch": n, "t_mid_btjd": r(tc, 4), "n_in": int(i_in.sum()), "n_oot": int(oot.sum()),
            "depth_ppm": r(d * 1e6, 1), "depth_err_ppm": r(de * 1e6, 1),
            "nearest_momentum_dump_d": r(np.min(np.abs(dumps - tc)), 3) if len(dumps) else None,
            "nearest_gap_or_sector_edge_d": r(np.min(np.abs(edges - tc)), 3),
        })
    return rows


def _stack(rows):
    rows = [x for x in rows if x["depth_ppm"] is not None and x["depth_err_ppm"]]
    if not rows:
        return None, None
    w = np.array([1 / x["depth_err_ppm"] ** 2 for x in rows])
    d = np.array([x["depth_ppm"] for x in rows])
    return float(np.sum(w * d) / np.sum(w)), float(1 / np.sqrt(np.sum(w)))


def transit_summary(rows):
    """Leave-the-deepest-out check and dump/gap proximity over epochs with >= 5 in-transit points."""
    ok = [x for x in rows if x["n_in"] >= 5]
    out = {"n_epochs": len(ok)}
    if not ok:
        return out
    d, e = _stack(ok)
    out["stacked_depth_ppm"], out["stacked_snr"] = r(d, 1), r(d / e, 2)
    if len(ok) >= 2:
        deepest = max(ok, key=lambda x: x["depth_ppm"] / x["depth_err_ppm"])
        d2, e2 = _stack([x for x in ok if x is not deepest])
        out["loo_drop_deepest_epoch"] = deepest["epoch"]
        out["loo_depth_ppm"], out["loo_snr"] = r(d2, 1), r(d2 / e2, 2)
    near = [x for x in ok if (x["nearest_momentum_dump_d"] is not None and x["nearest_momentum_dump_d"] <= 0.25)
            or x["nearest_gap_or_sector_edge_d"] <= 0.25]
    out["frac_epochs_within_0p25d_of_dump_or_gap"] = r(len(near) / len(ok), 3)
    out["epochs_within_0p15d_of_dump"] = [x["epoch"] for x in ok if x["nearest_momentum_dump_d"] is not None
                                          and x["nearest_momentum_dump_d"] <= 0.15]
    return out


def alias_coverage(t, f, e, rows, P, T, t14):
    """2P test: odd vs even epoch stacks. P/2 test: stacked depth at phase 0.5 (where the
    missing alternating transits of a true P/2 signal would sit)."""
    ok = [x for x in rows if x["n_in"] >= 5]
    od, oe = _stack([x for x in ok if x["epoch"] % 2])
    ed, ee = _stack([x for x in ok if not x["epoch"] % 2])
    out = {"n_odd_epochs": sum(1 for x in ok if x["epoch"] % 2), "n_even_epochs": sum(1 for x in ok if not x["epoch"] % 2),
           "odd_stack_depth_ppm": r(od, 1), "odd_stack_err_ppm": r(oe, 1),
           "even_stack_depth_ppm": r(ed, 1), "even_stack_err_ppm": r(ee, 1)}
    if od is not None and ed is not None:
        out["odd_even_stack_diff_sigma"] = r(abs(od - ed) / np.hypot(oe, ee), 2)
    half = epoch_table(t, f, e, P, T + 0.5 * P, t14, np.array([]))
    hd, he = _stack([x for x in half if x["n_in"] >= 5])
    out["phase_0p5_n_epochs_covered"] = sum(1 for x in half if x["n_in"] >= 5)
    out["phase_0p5_stack_depth_ppm"], out["phase_0p5_stack_err_ppm"] = r(hd, 1), r(he, 1)
    if hd is not None:
        out["phase_0p5_snr"] = r(hd / he, 2)
    return out


def sector_depths(t, f, e, sec_of_t, P, T, t14):
    out = []
    ph = np.abs(((t - T + 0.5 * P) % P) - 0.5 * P)
    for s in np.unique(sec_of_t):
        m = sec_of_t == s
        i_in = m & (ph <= 0.5 * t14)
        oot = m & (ph > 0.75 * t14) & (ph <= 2.5 * t14)
        if i_in.sum() < 3 or oot.sum() < 3:
            continue
        d = np.median(f[oot]) - np.mean(f[i_in])
        de = np.std(f[oot]) / np.sqrt(i_in.sum())
        out.append({"sector": int(s), "depth_ppm": r(d * 1e6, 1), "depth_err_white_ppm": r(de * 1e6, 1),
                    "n_in": int(i_in.sum())})
    return out


def sector_of_times(tdir, t):
    from astropy.io import fits

    lab = np.full(len(t), -1)
    for f in glob.glob(os.path.join(tdir, "**", "*.fits"), recursive=True):
        try:
            with fits.open(f) as h:
                s = int(h[0].header.get("SECTOR", -1))
                tt = np.asarray(h[1].data["TIME"], float)
        except Exception:
            continue
        tt = tt[np.isfinite(tt)]
        if len(tt):
            lab[(t >= tt.min()) & (t <= tt.max())] = s
    return lab


def gate2_flags(row, t, f, e, res, prior):
    """Re-run Gate 2 exactly as run_pilot.process does (it is deterministic) for the boolean flags."""
    from diffimg_centroid import load_cutouts
    from gaia_neighbours import load_neighbours
    from gate2 import run_gate2

    tic = int(row["ticid"])
    rstar = float(row["rstar"]) if pd.notna(row["rstar"]) and row["rstar"] > 0 else None
    tg, nbs = load_neighbours(os.path.join(DATA, "gaia"), tic, res.depth_ppm, float(row["ra"]), float(row["dec"]))
    cdir = os.path.join(DATA, "tesscut", str(tic))
    cuts = load_cutouts(cdir) if os.path.isdir(cdir) else None
    g = run_gate2(t, f, e, res.best_period, res.best_t_ref, prior.duration_days, res.depth_ppm, tic_id=tic,
                  target_rstar_rsun=rstar, target_ra=float(row["ra"]), target_dec=float(row["dec"]),
                  target_gmag=tg, neighbours=nbs, diffimg_cutouts=cuts)
    return {"disposition_rerun": g.disposition, "flag_odd_even": bool(g.flag_odd_even),
            "flag_secondary": bool(g.flag_secondary), "flag_v_shape": bool(g.flag_v_shape),
            "flag_neb_blend": bool(g.flag_neb_blend), "flag_centroid": bool(g.flag_centroid),
            "odd_even_sigma": r(g.odd_even_sigma, 2), "odd_even_frac_diff": r(g.odd_even_frac_diff, 3),
            "n_odd_clean": g.n_odd_clean, "n_even_clean": g.n_even_clean, "f_ing": r(g.ingress_frac, 3),
            "implied_rp_rjup": r(g.implied_rp_rjup, 3) if g.implied_rp_rjup is not None else None,
            "gaia_ruwe": None, "gaia_nss_flag": None}


def build(row, csvrow, set_name, anon):
    tic = int(row["ticid"])
    tdir = os.path.join(DATA, SETS[set_name], str(tic))
    loaded = load_lc(tdir)
    ev = {"tic_id": anon, "raven_id": None,
          "discovery": {"pipeline": "TESS-SPOC S1-55 (catalog prior)", "period_d": r(row["per"], 6),
                        "t0_btjd": r(row["t0"], 4), "duration_hr": r(row["tdur_h"], 3),
                        "depth_ppm": r(row["depth_ppm"], 1),
                        "rstar_rsun": r(row["rstar"], 3) if pd.notna(row["rstar"]) else None},
          "deterministic_verdict": csvrow["verdict"]}
    if loaded is None:
        return ev
    t, f, e, secs, author = loaded
    prior = prior_from_row(pd.Series(row))
    f = detrend(t, f, prior.duration_days)
    t, f, e = clean(t, f, e)
    rng = np.random.default_rng(tic % (2**32))
    res = run_recurrence_search(t, f, e, prior, n_null_shifts=500, rng=rng, **GATE)
    ratio = res.depth_ppm / max(prior.depth_ppm, 1.0)
    ev["out_of_sample"] = {"sectors": secs, "pipeline": author, "n_points": int(len(t))}
    ev["gate1"] = {
        "passed": bool(res.passed_gate1 and DEPTH_RATIO_BOUNDS[0] <= ratio <= DEPTH_RATIO_BOUNDS[1]),
        "thresholds": {"snr_red_min": 5.0, "fap_max": 0.01, "depth_ratio_bounds": list(DEPTH_RATIO_BOUNDS),
                       "window_n_sigma": 6.0, "kill_completeness_min": 0.90},
        "best_period_d": r(res.best_period, 6), "best_t_ref_btjd": r(res.best_t_ref, 4),
        "sigma_t_ref_hr": r(res.sigma_t_ref_hr, 3), "depth_ppm": r(res.depth_ppm, 1),
        "depth_err_ppm": r(res.depth_err_ppm, 1), "depth_ratio_to_prior": r(ratio, 3),
        "depth_zscore_vs_prior": r(res.depth_zscore, 2), "snr_white": r(res.snr_white, 2),
        "snr_red": r(res.snr_red, 2), "red_noise_beta": r(res.red_noise_beta, 3),
        "fap_shift": r(res.fap_shift, 4), "fap_invert": r(res.fap_invert, 4), "fap_combined": r(res.fap_combined, 4),
        "n_transits_covered": int(res.n_transits_covered), "n_in_transit_pts": int(res.n_in_transit_pts),
        "per_target_injection_completeness_at_prior_depth": r(csvrow["completeness_at_prior_depth"], 3),
        "injection_protocol": {
            "n_inj": 20, "real_transits_masked": True,
            "mask": "points within +-1.0 T14 of the Gate 1 best-fit ephemeris removed before injecting",
            "injection_phase": "uniform in +-(0.2-0.4) P from the prior T0 (avoids primary 0.0 and secondary 0.5)",
            "P_T0_sampling": "P_true ~ N(P_prior, sigma_P), T0_true ~ N(T0_prior, sigma_T0) + shift; search window "
                             "is the same 6-sigma posterior-predictive window shifted by the same phase",
            "real_gaps": "injected into the real S56+ cadences, so real sector/orbit gaps are included",
            "model": "trapezoid at the prior depth and duration",
            "recovery_criterion": "same Gate 1 cuts (SNR_red >= 5, FAP <= 0.01 with 200 null shifts, depth ratio "
                                  "in [0.35, 2.5]) and |t_ref - t_true| <= 0.5 T14",
        },
    }
    P, T, t14 = res.best_period, res.best_t_ref, prior.duration_days
    ev["per_transit"] = epoch_table(t, f, e, P, T, t14, dump_times(tdir))
    ev["per_sector_depth"] = sector_depths(t, f, e, sector_of_times(tdir, t), P, T, t14)
    ev["per_transit_summary"] = transit_summary(ev["per_transit"])
    ev["p2_2p_phase_coverage"] = alias_coverage(t, f, e, ev["per_transit"], P, T, t14)
    if csvrow["verdict"] == "RECOVERED":
        g2 = {k: csvrow.get(k) for k in ["gate2", "oe_sigma", "oe_frac", "n_odd", "n_even", "sec_snr", "sec_fap",
                                         "sec_phase", "ingress_frac", "v_dchi2", "rp_rjup", "beta_gate2", "concerns",
                                         "gaia_target_g", "n_neighbours", "neb_min_req_depth", "neb_worst_sep",
                                         "neb_worst_dmag", "n_cutouts", "cen_snr", "cen_nsec", "cen_d_arcsec",
                                         "cen_z", "cen_sigma_eff", "cen_kill_by"]}
        g2 = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in g2.items()}
        g2.update(gate2_flags(row, t, f, e, res, prior))
        g2["notes"] = ("neb_min_req_depth = smallest eclipse depth any Gaia DR3 neighbour within 63\" would need "
                       "(<=0.50 means it could mimic the signal). cen_* = TESScut difference-image centroid "
                       "offset of the dimming source from the target (arcsec), z = offset/sigma_eff. "
                       "RUWE and Gaia NSS flags were not queried. TRICERATOPS was not run.")
        g2["per_sector_centroid"] = []
        cdir = os.path.join(DATA, "tesscut", str(tic))
        if os.path.isdir(cdir):
            from diffimg_centroid import _sector_centroid, load_cutouts

            for c in load_cutouts(cdir):
                sc = _sector_centroid(c, P, T, t14, float(row["ra"]), float(row["dec"]))
                g2["per_sector_centroid"].append({
                    "sector": sc.sector, "n_transits_used": sc.n_transits, "peak_snr": r(sc.snr, 2),
                    "offset_e_n_arcsec": None if sc.offset_arcsec is None else [r(x, 2) for x in sc.offset_arcsec],
                    "sigma_arcsec": None if sc.cov_arcsec2 is None else r(np.sqrt(np.trace(sc.cov_arcsec2) / 2), 2)})
        ev["gate2"] = g2
    return ev


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    jobs, key = [], []
    rng = np.random.default_rng(7)
    for s in SETS:
        pri = pd.read_csv(os.path.join(ROOT, "data", f"priors_{s}.csv"))
        res = pd.read_csv(os.path.join(ROOT, "results", f"pilot_{s}.csv")).set_index("ticid")
        if s == "unfollowed":
            res = res[res.verdict.isin(["RECOVERED", "KILLED"])]
        else:
            res = res[res.verdict != "NO_DATA"]
        for p in pri[pri.ticid.isin(res.index)].to_dict("records"):
            jobs.append((p, res.loc[p["ticid"]].to_dict(), s))
    ids = rng.permutation(np.arange(1001, 1001 + len(jobs)))
    for (p, c, s), a in zip(jobs, ids):
        key.append({"anon_id": int(a), "ticid": int(p["ticid"]), "set": s, "label": p["label"],
                    "fp_class": p["fp_class"] if isinstance(p["fp_class"], str) else "", "verdict": c["verdict"]})
    pd.DataFrame(key).to_csv(os.path.join(ROOT, "agents", "blind_key.csv"), index=False)
    with ProcessPoolExecutor(6) as ex:
        futs = {ex.submit(build, p, c, s, int(a)): int(a) for (p, c, s), a in zip(jobs, ids)}
        for i, fu in enumerate(as_completed(futs), 1):
            a = futs[fu]
            try:
                ev = fu.result()
                json.dump(ev, open(os.path.join(out, f"{a}.json"), "w"), indent=1, default=str)
            except Exception as exc:
                print("ERR", a, repr(exc)[:200], flush=True)
            if i % 20 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print("done", len(jobs))


if __name__ == "__main__":
    main()
