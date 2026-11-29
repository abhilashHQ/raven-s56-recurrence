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
    }
    P, T, t14 = res.best_period, res.best_t_ref, prior.duration_days
    ev["per_transit"] = epoch_table(t, f, e, P, T, t14, dump_times(tdir))
    ev["per_sector_depth"] = sector_depths(t, f, e, sector_of_times(tdir, t), P, T, t14)
    if csvrow["verdict"] == "RECOVERED":
        g2 = {k: csvrow.get(k) for k in ["gate2", "oe_sigma", "oe_frac", "n_odd", "n_even", "sec_snr", "sec_fap",
                                         "sec_phase", "ingress_frac", "v_dchi2", "rp_rjup", "beta_gate2", "concerns",
                                         "gaia_target_g", "n_neighbours", "neb_min_req_depth", "neb_worst_sep",
                                         "neb_worst_dmag", "n_cutouts", "cen_snr", "cen_nsec", "cen_d_arcsec",
                                         "cen_z", "cen_sigma_eff", "cen_kill_by"]}
        g2 = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in g2.items()}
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
