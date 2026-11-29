"""Folded S56+ light curves and per-epoch cutouts for the agent-promoted unfollowed targets."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from run_pilot import load_lc, detrend, clean, prior_from_row
pri = pd.read_csv(os.path.join(ROOT, "data", "priors_unfollowed.csv")).set_index("ticid")
res = pd.read_csv(os.path.join(ROOT, "results", "pilot_unfollowed.csv")).set_index("ticid")
for tic in map(int, sys.argv[1:]):
    r, s = pri.loc[tic], res.loc[tic]
    t, f, e, secs, _ = load_lc(os.path.expanduser(f"~/cstro_data/unfollowed/{tic}"))
    p = prior_from_row(pd.Series({**r.to_dict(), "ticid": tic}))
    f = detrend(t, f, p.duration_days); t, f, e = clean(t, f, e)
    P, T0, D = s.best_period, s.best_t0, p.duration_days
    ph = ((t - T0 + 0.5 * P) % P) - 0.5 * P
    n = np.round((t - T0) / P).astype(int)
    ep = [k for k in np.unique(n) if np.sum(np.abs(t - (T0 + k * P)) < 0.5 * D) >= 3]
    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(2, 1, 1)
    w = np.abs(ph) < 3 * D
    ax.plot(ph[w] * 24, f[w], ".", ms=2, color="0.6")
    b = np.linspace(-3 * D, 3 * D, 61); idx = np.digitize(ph[w], b)
    bm = [np.median(f[w][idx == i]) if np.sum(idx == i) > 2 else np.nan for i in range(1, len(b))]
    ax.plot(0.5 * (b[1:] + b[:-1]) * 24, bm, "r-", lw=2)
    ax.axvspan(-12 * D, 12 * D, color="b", alpha=0.07)
    ax.set_title(f"TIC {tic}  P={P:.4f} d  depth {s.depth_ppm:.0f} ppm (prior {s.prior_depth_ppm:.0f})  SNR_red {s.snr_red:.1f}  sectors {secs}  {len(ep)} epochs")
    ax.set_ylim(np.nanpercentile(f[w], 0.5), np.nanpercentile(f[w], 99.5))
    ax.set_xlabel("hours from mid-transit")
    for j, k in enumerate(ep[:12]):
        a = fig.add_subplot(2, 12, 13 + j)
        m = np.abs(t - (T0 + k * P)) < 2.5 * D
        a.plot((t[m] - T0 - k * P) * 24, f[m], ".", ms=2, color="k")
        a.axvspan(-12 * D, 12 * D, color="b", alpha=0.1); a.set_title(f"E{k}", fontsize=7); a.tick_params(labelsize=5)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "promote_plots", f"{tic}.png"), dpi=80); plt.close(fig)
    print(tic, "epochs", len(ep))
