"""Diagnostic: rerun Gate 2 on RECOVERED targets with neighbours=None (light-curve checks only)."""
import os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_pilot import load_lc, detrend, clean
from gate2 import run_gate2
warnings.filterwarnings("ignore")

def one(a):
    row, pri, root = a
    t, f, e, *_ = load_lc(os.path.join(root, str(int(row["ticid"]))))
    dur = float(pri["tdur_h"]) / 24
    f = detrend(t, f, dur); t, f, e = clean(t, f, e)
    rs = float(pri["rstar"]) if np.isfinite(pri["rstar"]) and pri["rstar"] > 0 else None
    g = run_gate2(t, f, e, row["best_period"], row["best_t0"], dur, row["depth_ppm"], tic_id=int(row["ticid"]), target_rstar_rsun=rs)
    return int(row["ticid"]), g.disposition, "; ".join(g.concerns)

if __name__ == "__main__":
    out = []
    for n in ["controls", "negatives"]:
        d = pd.read_csv(f"results/pilot_{n}.csv"); p = pd.read_csv(f"data/priors_{n}.csv").drop_duplicates("ticid").set_index("ticid")
        r = d[d.verdict == "RECOVERED"]
        args = [(row, p.loc[row["ticid"]].to_dict(), os.path.expanduser(f"~/cstro_data/{n}")) for row in r.to_dict("records")]
        with ProcessPoolExecutor(4) as ex:
            for tic, disp, c in ex.map(one, args):
                out.append({"set": n, "ticid": tic, "gate2_noneb": disp, "concerns_noneb": c})
    pd.DataFrame(out).to_csv("diag/gate2_noneb.csv", index=False)
    o = pd.DataFrame(out); print(pd.crosstab(o.set, o.gate2_noneb))
