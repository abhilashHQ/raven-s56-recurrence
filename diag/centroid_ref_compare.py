"""Diagnostic: v1.2 NEB centroid with catalog reference (frozen) vs OOT-centroid reference (proposal)."""
import os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_pilot import load_lc, detrend, clean
from gate2 import run_gate2, check_gaia_neighbour_dilution
from gaia_neighbours import load_neighbours
from diffimg_centroid import load_cutouts, evaluate_neb_centroid
warnings.filterwarnings("ignore")
H = os.path.expanduser("~/cstro_data")
VARIANTS = [("catalog", False), ("oot", False), ("catalog", True), ("oot", True)]


def one(a):
    row, pri, n = a
    tic = int(row["ticid"])
    t, f, e, *_ = load_lc(f"{H}/{n}/{tic}")
    dur = float(pri["tdur_h"]) / 24
    f = detrend(t, f, dur); t, f, e = clean(t, f, e)
    g = run_gate2(t, f, e, row["best_period"], row["best_t0"], dur, row["depth_ppm"], tic_id=tic)
    tg, nbs = load_neighbours(f"{H}/gaia", tic, row["depth_ppm"], pri["ra"], pri["dec"])
    depth = max(row["depth_ppm"], 10.0)
    per_nb = check_gaia_neighbour_dilution(pri["ra"], pri["dec"], tg, depth, nbs).per_neighbour if tg is not None else []
    cuts = load_cutouts(f"{H}/tesscut/{tic}")
    out = {"set": n, "ticid": tic, "gate2_v12": row["gate2"]}
    for ref, rob in VARIANTS:
        c = evaluate_neb_centroid(cuts, g.refined_period, g.refined_t_ref, g.t14_fit_hr / 24, pri["ra"], pri["dec"], per_nb, ref, rob)
        ref = ref + ("_robust" if rob else "")
        out.update({f"{ref}_d": c.d_star, f"{ref}_z": c.z_star, f"{ref}_kill_neb": c.kill_neb, f"{ref}_kill_unc": c.kill_uncatalogued})
    return out


if __name__ == "__main__":
    args = []
    for n in ["controls", "negatives"]:
        d = pd.read_csv(f"results/pilot_{n}.csv")
        p = pd.read_csv(f"data/priors_{n}.csv").drop_duplicates("ticid").set_index("ticid")
        args += [(r, p.loc[r["ticid"]].to_dict(), n) for r in d[d.verdict == "RECOVERED"].to_dict("records")]
    with ProcessPoolExecutor(4) as ex:
        o = pd.DataFrame(list(ex.map(one, args)))
    o.to_csv("diag/centroid_ref_compare.csv", index=False)
    for ref in ["catalog", "oot", "catalog_robust", "oot_robust"]:
        eb = o.gate2_v12 == "FAIL_EB_OE_SEC"
        fail = eb | o[f"{ref}_kill_neb"] | o[f"{ref}_kill_unc"]
        print(ref, "controls pass", int((~fail[o.set == "controls"]).sum()), "/", int((o.set == "controls").sum()),
              "| negatives rejected", int(fail[o.set == "negatives"].sum()), "/", int((o.set == "negatives").sum()),
              "| neb kills", int(o[f"{ref}_kill_neb"][o.set == "negatives"].sum()),
              "| unc kills ctrl/neg", int(o[f"{ref}_kill_unc"][o.set == "controls"].sum()), int(o[f"{ref}_kill_unc"][o.set == "negatives"].sum()))
    print(o.groupby("set")[[c for c in o.columns if c.endswith("_z")]].median())
