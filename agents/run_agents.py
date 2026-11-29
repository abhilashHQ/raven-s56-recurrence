"""Run Agent 1 (dossier) then a fresh Agent 2 (adversarial verdict) per target via Codex CLI.

Each call is a separate `codex exec --ephemeral` session in an empty working directory with a
read-only sandbox and web search disabled, so the agents see only the blinded evidence JSON
(and Agent 2 additionally Agent 1's dossier). Prompts and schema come unchanged from
agent_prompts.py; the schema is only made strict (additionalProperties false) as structured
output requires.

Usage: python agents/run_agents.py evidence_dir out_dir [--model gpt-6.2-sol] [--workers 4] [--only id,id]
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agent_prompts import (PROMPT_VERSION, AGENT1_SYSTEM_PROMPT, AGENT1_USER_TEMPLATE, AGENT2_SYSTEM_PROMPT,  # noqa: E402
                           AGENT2_USER_TEMPLATE, VERDICT_SCHEMA)

CODEX = shutil.which("codex") or shutil.which("codex.cmd")
ISOLATION = ("You have no tools you need to use: do not run commands, read files, or search the web. "
             "Work only from the text in this message.\n\n")


def strict(s):
    s = copy.deepcopy(s)
    if s.get("type") == "object":
        s["additionalProperties"] = False
        s["required"] = list(s.get("properties", {}))
        for v in s["properties"].values():
            strict_inplace(v)
    return s


def strict_inplace(v):
    if v.get("type") == "object":
        v.update(strict(v))
    if v.get("type") == "array" and isinstance(v.get("items"), dict):
        strict_inplace(v["items"])


def codex(prompt, model, schema_path=None):
    with tempfile.TemporaryDirectory() as work:
        out = os.path.join(work, "last.txt")
        cmd = [CODEX, "exec", "-m", model, "--ephemeral", "--skip-git-repo-check", "-s", "read-only",
               "-C", work, "-c", 'web_search="disabled"', "-o", out, "-"]
        if schema_path:
            cmd[2:2] = ["--output-schema", schema_path]
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=1800)
        text = open(out, encoding="utf-8").read().strip() if os.path.exists(out) else ""
        if p.returncode != 0 or not text:
            raise RuntimeError(f"codex exit {p.returncode}: {(p.stderr or p.stdout)[-400:]}")
        return text


def run_one(path, out_dir, model, schema_path):
    aid = os.path.splitext(os.path.basename(path))[0]
    vpath = os.path.join(out_dir, f"{aid}.verdict.json")
    if os.path.exists(vpath):
        return aid, "cached"
    ev = open(path, encoding="utf-8").read()
    dpath = os.path.join(out_dir, f"{aid}.dossier.md")
    if os.path.exists(dpath):
        dossier = open(dpath, encoding="utf-8").read()
    else:
        dossier = codex(ISOLATION + AGENT1_SYSTEM_PROMPT + "\n\n" + AGENT1_USER_TEMPLATE.format(evidence_json=ev), model)
        open(dpath, "w", encoding="utf-8").write(dossier)
    raw = codex(ISOLATION + AGENT2_SYSTEM_PROMPT + "\n\n" + AGENT2_USER_TEMPLATE.format(
        evidence_json=ev, agent1_dossier_md=dossier), model, schema_path)
    v = json.loads(raw)
    json.dump(v, open(vpath, "w", encoding="utf-8"), indent=1)
    return aid, v["final_verdict"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evidence_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    schema_path = os.path.join(a.out_dir, "_verdict_schema_strict.json")
    json.dump(strict(VERDICT_SCHEMA), open(schema_path, "w"), indent=1)
    files = sorted(f for f in os.listdir(a.evidence_dir) if f.endswith(".json"))
    if a.only:
        keep = set(a.only.split(","))
        files = [f for f in files if f[:-5] in keep]
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, os.path.join(a.evidence_dir, f), a.out_dir, a.model, schema_path) for f in files]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                aid, v = fu.result()
                print(f"[{i}/{len(files)}] {aid} {v}", flush=True)
            except Exception as exc:
                print(f"[{i}/{len(files)}] ERR {repr(exc)[:300]}", flush=True)


if __name__ == "__main__":
    main()
