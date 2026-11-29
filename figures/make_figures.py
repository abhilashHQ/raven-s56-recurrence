"""README figures, built from the frozen v1.2 results and the v1.1 agent layer."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: pd.read_csv(os.path.join(ROOT, "results", f))
OUT = os.path.join(ROOT, "figures")
S1, S2, S3, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b4b2ab"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#d6d4cd", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def stacked(ax, rows, cats, colors):
    for i, (name, counts) in enumerate(rows):
        n, left = sum(counts), 0
        for c, col in zip(counts, colors):
            if c:
                ax.barh(i, c / n, left=left, height=0.55, color=col, edgecolor=SURF, linewidth=2)
                if c / n > 0.03:
                    ax.text(left + c / n / 2, i, str(c), ha="center", va="center", color="white", fontsize=10, weight="bold")
            left += c / n
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], cats, ncol=len(cats), frameon=False,
              loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    clean(ax)


# 1. Gate 1 verdicts by sample
c, n, u = R("pilot_controls.csv"), R("pilot_negatives.csv"), R("pilot_unfollowed.csv")
vc = lambda d: [int((d.verdict == v).sum()) for v in ("RECOVERED", "KILLED", "UNCONSTRAINED")]
fig, ax = plt.subplots(figsize=(9, 2.9))
stacked(ax, [(f"Known planets (n={len(c[c.verdict!='NO_DATA'])})", vc(c)),
             (f"Known false positives (n={len(n[n.verdict!='NO_DATA'])})", vc(n)),
             (f"Unfollowed RAVEN pilot (n={len(u)})", vc(u))],
        ["Recovered", "Killed (calibrated)", "Unconstrained"], [S1, S2, GRAY])
ax.set_title("Gate 1: does the transit show up again in TESS sectors 56+?", loc="left", color=INK, pad=28, fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "gate1_verdicts.png"), dpi=150); plt.close(fig)

# 2. Completeness vs prior depth
fig, ax = plt.subplots(figsize=(9, 4.2))
for d, col, lab in ((u, S2, "Unfollowed RAVEN pilot"), (c[c.verdict != "NO_DATA"], S1, "Known planets")):
    jit = np.random.default_rng(0).uniform(-0.015, 0.015, len(d))
    ax.scatter(d.prior_depth_ppm, d.completeness_at_prior_depth + jit, s=28, color=col, alpha=0.8,
               edgecolor=SURF, linewidth=1, label=lab)
ax.axhline(0.9, color=INK2, lw=1, ls="--"); ax.text(9.8e4, 0.86, "kill needs completeness >= 0.90", color=INK2, fontsize=9, ha="right", va="top")
ax.set_xscale("log"); ax.set_xlim(100, 1e5); ax.set_ylim(-0.05, 1.08)
ax.set_xlabel("RAVEN transit depth (ppm)"); ax.set_ylabel("injection completeness")
ax.set_title("Why most non-recoveries are unconstrained: shallow transits fall below S56+ sensitivity",
             loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, loc="center right"); ax.grid(axis="y", color="#ebe9e3"); clean(ax)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "completeness_vs_depth.png"), dpi=150); plt.close(fig)

# 3. Agent layer on Gate 2 survivors
a = R("agent_layer_v11.csv")
g2 = a[a.gate2.astype(str).str.startswith("PASS")]
av = lambda d: [int((d.agent_verdict == "PROMOTE_CTOI").sum()), int((d.agent_verdict == "HOLD_NEEDS_HUMAN").sum()),
                int(d.agent_verdict.str.startswith("REJECT").sum())]
rows = [(f"Known planets (n={len(g2[g2.set=='controls'])})", av(g2[g2.set == "controls"])),
        (f"Known false positives (n={len(g2[g2.set=='negatives'])})", av(g2[g2.set == "negatives"])),
        (f"Unfollowed (n={len(g2[g2.set=='unfollowed'])})", av(g2[g2.set == "unfollowed"]))]
fig, ax = plt.subplots(figsize=(9, 2.9))
stacked(ax, rows, ["Promote", "Hold for human", "Reject"], [S1, GRAY, S2])
ax.set_title("Agent layer on Gate 2 survivors (blinded)", loc="left", color=INK, pad=28, fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "agent_layer.png"), dpi=150); plt.close(fig)
print(rows)
