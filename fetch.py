"""Download post-RAVEN (sector >= 56) TESS FFI light curves for a target list.

Usage: python fetch.py targets.csv out_dir [--min-sector 56] [--workers 8]
targets.csv needs a `ticid` column.
"""
import argparse
import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import lightkurve as lk
import pandas as pd
import requests

warnings.filterwarnings("ignore")
AUTHORS = ["TESS-SPOC", "QLP"]
MAST_DL = "https://mast.stsci.edu/api/v0.1/Download/file"


def _download(uri, dest):
    if os.path.exists(dest):
        return
    with requests.get(MAST_DL, params={"uri": uri}, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        tmp = dest + ".part"
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(1 << 16):
                fh.write(chunk)
    os.replace(tmp, dest)


def fetch_one(tic, out_dir, min_sector):
    tdir = os.path.join(out_dir, str(tic))
    marker = os.path.join(tdir, "_done.json")
    if os.path.exists(marker):
        return tic, json.load(open(marker))
    os.makedirs(tdir, exist_ok=True)
    got = {}
    for author in AUTHORS:
        r = lk.search_lightcurve(f"TIC {tic}", author=author)
        if not len(r):
            continue
        keep = [i for i, s in enumerate(r.table["sequence_number"]) if int(s) >= min_sector]
        if not keep:
            continue
        for i in keep:
            _download(r.table["dataURI"][i], os.path.join(tdir, r.table["productFilename"][i]))
        got[author] = sorted(int(r.table["sequence_number"][i]) for i in keep)
        break
    json.dump(got, open(marker, "w"))
    return tic, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets")
    ap.add_argument("out_dir")
    ap.add_argument("--min-sector", type=int, default=56)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    tics = pd.read_csv(a.targets).ticid.astype(int).unique()
    summary = {}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_one, t, a.out_dir, a.min_sector) for t in tics]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                tic, got = f.result()
                summary[int(tic)] = got
            except Exception as e:
                print("ERR", e)
            if i % 20 == 0:
                print(f"{i}/{len(tics)}", flush=True)
    json.dump(summary, open(os.path.join(a.out_dir, "_summary.json"), "w"))
    n = sum(1 for g in summary.values() if g)
    print(f"done: {n}/{len(tics)} targets have sector>={a.min_sector} light curves")


if __name__ == "__main__":
    main()
