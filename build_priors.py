"""Build standardized prior tables (one row per target) for the pilot runner.

Outputs in data/:
  priors_controls.csv    RAVEN priors for the 60 CP/KP pilot controls
  priors_unfollowed.csv  RAVEN priors for the 150 pilot unfollowed candidates
  priors_negatives.csv   frozen negative-control selection (PREREGISTRATION v1.1)
"""
import numpy as np
import pandas as pd
import tess_stars2px as tp
from astropy.coordinates import SkyCoord
import astropy.units as u

D = "data/"
COLS = ["ticid", "per", "per_err", "t0", "t0_err", "tdur_h", "depth_ppm", "ra", "dec",
        "rstar", "ntransits", "source", "label", "fp_class"]
NEB_KW = ["neb", "nearby", "neighbo", "off-target", "centroid", "faint star", "contaminat", "blend"]
EB_KW = ["eb", "sb1", "sb2", "odd-even", "odd/even", "secondary", "v-shape", "binary"]


def from_raven(v, label):
    return pd.DataFrame({
        "ticid": v.ticid.astype(int),
        "per": v.juliet_per,
        "per_err": np.maximum(v.juliet_per_uncup, v.juliet_per_uncdn),
        "t0": v.juliet_t0,
        "t0_err": np.maximum(v.juliet_t0_uncup, v.juliet_t0_uncdn),
        "tdur_h": v.juliet_tdur,
        "depth_ppm": v.bls_depth,
        "ra": v.ra, "dec": v.dec, "rstar": v.gaia_rstar,
        "ntransits": v.ntransits_full, "source": "RAVEN", "label": label, "fp_class": "",
    })[COLS]


def fp_class(comment):
    c = str(comment).lower()
    words = set(c.replace("/", " ").replace(",", " ").replace(";", " ").replace(".", " ").split())
    if any(k in c for k in NEB_KW if k != "neb") or "neb" in words:
        return "NEB"
    if any(k in c for k in EB_KW if k != "eb") or "eb" in words:
        return "EB"
    return ""


def main():
    v = pd.read_csv(D + "raven_vet_table.csv").drop_duplicates("ticid")
    toi = pd.read_csv(D + "toi.csv", low_memory=False)

    ctl = set(pd.read_csv(D + "pilot_controls.csv").ticid)
    unf = set(pd.read_csv(D + "pilot_unfollowed.csv").ticid)
    from_raven(v[v.ticid.isin(ctl)], "CP/KP").to_csv(D + "priors_controls.csv", index=False)
    from_raven(v[v.ticid.isin(unf)], "UNFOLLOWED").to_csv(D + "priors_unfollowed.csv", index=False)

    disp = toi.drop_duplicates("TIC ID").set_index("TIC ID")["TFOPWG Disposition"]
    rv_neg = v[v.ticid.map(disp).isin(["FP", "FA"])]
    neg_raven = from_raven(rv_neg, "")
    neg_raven["label"] = neg_raven.ticid.map(disp)
    neg_raven["fp_class"] = neg_raven.ticid.map(toi.drop_duplicates("TIC ID").set_index("TIC ID")["Comments"]).map(fp_class)

    f = toi[(toi["TFOPWG Disposition"] == "FP") & ~toi["TIC ID"].isin(set(v.ticid))].copy()
    f = f[f["Period (days)"].between(0.5, 16) & f["TESS Mag"].between(11.0, 13.8) & f["Depth (ppm)"].between(300, 30000)]
    f = f.drop_duplicates("TIC ID")
    c = SkyCoord(f.RA.values, f.Dec.values, unit=(u.hourangle, u.deg))
    f["ra"], f["dec"] = c.ra.deg, c.dec.deg
    res = tp.tess_stars2px_function_entry(f["TIC ID"].values, f.ra.values, f.dec.values)
    sm = pd.DataFrame({"tic": res[0], "sec": res[3]})
    late = set(sm[(sm.sec >= 56) & (sm.sec <= 97)].tic)
    f = f[f["TIC ID"].isin(late)]
    f["fp_class"] = f.Comments.map(fp_class)
    rng = np.random.default_rng(2026)
    picks = []
    for cls in ["NEB", "EB"]:
        pool = f[f.fp_class == cls]
        picks.append(pool.iloc[rng.choice(len(pool), size=min(20, len(pool)), replace=False)])
    f = pd.concat(picks)
    neg_toi = pd.DataFrame({
        "ticid": f["TIC ID"].astype(int),
        "per": f["Period (days)"],
        "per_err": f["Period (days) err"].fillna(1e-4).clip(lower=1e-6),
        "t0": f["Epoch (BJD)"] - 2457000.0,
        "t0_err": f["Epoch (BJD) err"].fillna(1e-3).clip(lower=1e-5),
        "tdur_h": f["Duration (hours)"],
        "depth_ppm": f["Depth (ppm)"],
        "ra": f.ra, "dec": f.dec, "rstar": f["Stellar Radius (R_Sun)"],
        "ntransits": np.nan, "source": "TOI", "label": "FP", "fp_class": f.fp_class,
    })[COLS]
    neg = pd.concat([neg_raven, neg_toi], ignore_index=True)
    neg.to_csv(D + "priors_negatives.csv", index=False)
    print("controls", len(ctl), "unfollowed", len(unf))
    print("negatives", len(neg), neg.groupby(["source", "fp_class"]).size().to_dict())


if __name__ == "__main__":
    main()
