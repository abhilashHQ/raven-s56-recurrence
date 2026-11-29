"""Unblind and score Agent 2 verdicts. Usage: python agents/score.py verdict_dir"""
import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agent_prompts import score_agent_verdicts  # noqa: E402

key = pd.read_csv(os.path.join(ROOT, "agents", "blind_key.csv")).set_index("anon_id")
rows = []
for f in glob.glob(os.path.join(sys.argv[1], "*.verdict.json")):
    v = json.load(open(f, encoding="utf-8"))
    aid = int(os.path.basename(f).split(".")[0])
    k = key.loc[aid]
    gate2 = None
    ev = json.load(open(os.path.join(ROOT, "agents", "evidence", f"{aid}.json")))
    gate2 = (ev.get("gate2") or {}).get("gate2")
    rows.append({"anon_id": aid, "ticid": k.ticid, "set": k.set, "label": k.label, "fp_class": k.fp_class,
                 "pipeline_verdict": k.verdict, "gate2": gate2, "agent_verdict": v["final_verdict"],
                 "confidence": v["confidence"], "agrees_a1": v["agrees_with_agent1"],
                 "action": v["recommended_action"], "kill_reason": v["primary_kill_reason"],
                 **{f"r_{n}": c["status"] for n, c in v["rubric_checks"].items()}})
df = pd.DataFrame(rows).sort_values(["set", "ticid"])
df.to_csv(os.path.join(ROOT, "results", "agent_layer" + ("_v11" if "v11" in sys.argv[1] else "") + ".csv"), index=False)

bench = df[df.set != "unfollowed"]
gt = {int(r.anon_id): ("CP" if r.label == "CP/KP" else "FP") for r in bench.itertuples()}
verd = [{"tic_id": int(r.anon_id), "final_verdict": r.agent_verdict} for r in bench.itertuples()]
print("ALL benchmark:", json.dumps(score_agent_verdicts(verd, gt), indent=1))
rec = bench[bench.pipeline_verdict == "RECOVERED"]
print("RECOVERED-only:", json.dumps(score_agent_verdicts(
    [x for x in verd if x["tic_id"] in set(rec.anon_id)], gt), indent=1))
g2pass = rec[rec.gate2.astype(str).str.startswith("PASS")]
print("Gate2-PASS-only (agent value-add over deterministic gates):", json.dumps(score_agent_verdicts(
    [x for x in verd if x["tic_id"] in set(g2pass.anon_id)], gt), indent=1))
print(pd.crosstab([bench.label, bench.fp_class], bench.agent_verdict).to_string())
print(df[df.set == "unfollowed"][["ticid", "pipeline_verdict", "gate2", "agent_verdict", "confidence", "kill_reason"]].to_string())
