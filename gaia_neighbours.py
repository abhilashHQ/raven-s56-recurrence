"""Fetch and cache Gaia DR3 sources within 63 arcsec of each target (PREREGISTRATION v1.1).

Usage: python gaia_neighbours.py priors.csv cache_dir
Writes cache_dir/<ticid>.json = {"target_g": float|null, "sources": [[ra, dec, g, source_id], ...]}
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astroquery.mast import Catalogs


def fetch(tic, ra, dec, cache_dir):
    """Gaia DR3 via the MAST mirror (the ESA TAP endpoint was unreachable on 2026-11-29)."""
    out = os.path.join(cache_dir, f"{tic}.json")
    if os.path.exists(out):
        return
    r = Catalogs.query_region(SkyCoord(ra, dec, unit="deg"), radius=63 * u.arcsec, catalog="Gaia", version=3)
    t = r["source_id", "ra", "dec", "phot_g_mean_mag"].to_pandas().dropna(subset=["phot_g_mean_mag"])
    sep = np.hypot((t.ra - ra) * np.cos(np.radians(dec)), t.dec - dec) * 3600.0
    near = t[sep <= 3.0]
    target_g = float(near.phot_g_mean_mag.min()) if len(near) else None
    srcs = [[float(r.ra), float(r.dec), float(r.phot_g_mean_mag), str(r.source_id)] for r in t.itertuples()]
    json.dump({"target_g": target_g, "sources": srcs}, open(out, "w"))


def load_neighbours(cache_dir, tic, depth_ppm, ra, dec):
    """Apply the frozen rule: target = brightest within 3"; keep G <= G_t + 6 (+7.5 if depth < 500 ppm).
    The target's own Gaia source is excluded by source_id (its epoch-2016 position can sit >0.1" from the TIC position)."""
    p = os.path.join(cache_dir, f"{tic}.json")
    if not os.path.exists(p):
        return None, None
    d = json.load(open(p))
    src = d["sources"]
    cosd = np.cos(np.radians(dec))
    near = [s for s in src if np.hypot((s[0] - ra) * cosd, s[1] - dec) * 3600.0 <= 3.0]
    if not near:
        return None, None
    tgt = min(near, key=lambda s: s[2])
    lim = tgt[2] + (7.5 if depth_ppm < 500 else 6.0)
    nbs = [{"ra": s[0], "dec": s[1], "gmag": s[2], "source_id": s[3]} for s in src if s[2] <= lim and s[3] != tgt[3]]
    return tgt[2], nbs

def main():
    pri = pd.read_csv(sys.argv[1])
    cache = sys.argv[2]
    os.makedirs(cache, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        futs = [ex.submit(fetch, int(r.ticid), float(r.ra), float(r.dec), cache) for r in pri.itertuples()]
        errs = 0
        for f in futs:
            try:
                f.result()
            except Exception as e:
                errs += 1
                print("ERR", repr(e)[:150])
    print(f"done {len(pri) - errs}/{len(pri)}")


if __name__ == "__main__":
    main()
