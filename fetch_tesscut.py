"""Fetch 10x10 TESScut FFI cutouts for the S56+ sectors of RECOVERED targets (Amendment v1.2).

Usage: python fetch_tesscut.py results.csv priors.csv out_root
Writes out_root/<ticid>/s<sector>.fits
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import astropy.units as u
import pandas as pd
from astropy.coordinates import SkyCoord
from astroquery.mast import Tesscut


def fetch(tic, ra, dec, sector, root):
    d = os.path.join(root, str(tic))
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"s{sector:04d}.fits")
    if os.path.exists(out):
        return
    hl = Tesscut.get_cutouts(coordinates=SkyCoord(ra, dec, unit="deg"), size=10, sector=sector)
    if not hl:
        raise RuntimeError(f"no cutout {tic} s{sector}")
    hl[0].writeto(out + ".part", overwrite=True)
    os.replace(out + ".part", out)


def main():
    res, pri, root = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]).drop_duplicates("ticid").set_index("ticid"), sys.argv[3]
    rec = res[res.verdict == "RECOVERED"]
    jobs = [(int(r.ticid), float(pri.loc[r.ticid, "ra"]), float(pri.loc[r.ticid, "dec"]), int(s), root)
            for r in rec.itertuples() for s in str(r.sectors).split() if int(s) >= 56]
    errs = 0
    with ThreadPoolExecutor(3) as ex:
        for j, f in zip(jobs, [ex.submit(fetch, *j) for j in jobs]):
            try:
                f.result()
            except Exception as e:
                errs += 1
                print("ERR", j[0], j[3], repr(e)[:150], flush=True)
    print(f"done {len(jobs) - errs}/{len(jobs)} cutouts")


if __name__ == "__main__":
    main()
