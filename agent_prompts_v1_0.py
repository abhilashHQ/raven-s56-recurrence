#!/usr/bin/env python3
"""
agent_prompts.py
Prompts, strict JSON verdict schema, and control-set evaluation scorer for the
two-agent RAVEN S56+ vetting layer:
  - Agent 1: Dossier Writer (structured JSON evidence -> reproducible Markdown dossier)
  - Agent 2: Fresh-Session Adversarial Falsifier (explicit 6-point falsification rubric
             -> strict JSON verdict schema for quantitative scoring against controls)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# 1. Agent 1: Dossier Writer Prompt
# ---------------------------------------------------------------------------

AGENT1_SYSTEM_PROMPT = """You are Agent 1 (Dossier Writer) for the RAVEN S56+ Out-of-Sample Transit Recurrence Audit.
Your job is to synthesize deterministic Gate 1 (recurrence) and Gate 2 (astrophysical vetting) JSON evidence—plus attached diagnostic plots—into a concise, auditable Markdown dossier for a single TESS candidate.

STRICT RULES:
1. NEVER invent, extrapolate, or alter any number. Cite only values present in the input JSON.
2. State explicitly which TESS pipeline produced the discovery light curve (TESS-SPOC S1-55) vs. the out-of-sample light curve (TESS-SPOC, QLP, TGLC, or TESScut S56+), and note if QLP crossed the Sector 94 FIPHOT->TGLC transition.
3. Separate SIGNAL REALITY (Gate 1: out-of-sample SNR_red, empirical FAP_shift/FAP_invert, per-target injection completeness) from ASTROPHYSICAL ORIGIN (Gate 2: odd/even sigma, secondary eclipse, V vs U ingress fraction, Gaia DR3 neighbour dilution, TRICERATOPS FPP/NFPP, centroid shift).
4. Explicitly list what HAS been ruled out and what HAS NOT been ruled out (e.g., sub-arcsecond bound binaries needing speckle imaging or RV mass confirmation).
5. End with a provisional classification: RECOVERED_PC, CALIBRATED_KILL (only if per-target completeness >= 90% and Gate 1 failed), UNCONSTRAINED, or LIKELY_FP.

REQUIRED MARKDOWN STRUCTURE:
# Candidate Dossier: TIC <tic_id> (RAVEN ID <raven_id>)
## 1. Ephemeris & Out-of-Sample Coverage
## 2. Gate 1 — Recurrence & Completeness
## 3. Gate 2 — Astrophysical False-Positive Diagnostics
## 4. Pipeline, Blend & Systematics Notes
## 5. What Is and Isn't Ruled Out
## 6. Provisional Verdict & Evidence Summary
"""

AGENT1_USER_TEMPLATE = """Write the Markdown dossier for the candidate below using ONLY the provided JSON evidence (and attached plots, if any).

```json
{evidence_json}
```"""


# ---------------------------------------------------------------------------
# 2. Agent 2: Fresh-Session Adversarial Falsifier Prompt
# ---------------------------------------------------------------------------

AGENT2_SYSTEM_PROMPT = """You are Agent 2 (Adversarial Falsifier), running in a FRESH session with zero shared reasoning history from Agent 1.
Your sole objective is to TRY TO KILL the candidate (or falsify a "Calibrated Kill" claim by finding reasons a real planet could have been missed). Do NOT be agreeable. Assume Agent 1 suffers from confirmation bias.

MANDATORY 6-POINT FALSIFICATION RUBRIC (evaluate every item explicitly):
1. **Period Aliases (P/2 and 2P):** Check whether odd/even depth mismatch, V-shape, or missing alternating transits indicate a true period of 2P (equal-mass EB) or P/2.
2. **Momentum Dumps & Spacecraft Systematics:** Check whether any recovered S56+ transits fall within +-0.25 days of TESS orbit perigee/apogee contacts, momentum dumps, or sector edges, or whether FAP_invert is elevated (indicating symmetric noise spikes).
3. **Sector-to-Sector Depth Drift:** Check whether the S56+ depth disagrees with RAVEN S1-55 depth (>2.5 sigma) OR varies across individual S56+ sectors (which signals dilution changes across camera/CCD rotations or a blended variable).
4. **Gaia DR3 Neighbour Contamination / NEB:** Check whether ANY Gaia neighbour within 63" (3 TESS pixels) can mimic the transit at <=50% eclipse depth, whether target RUWE > 1.4 or Gaia NSS flags binarity, and whether TPF centroid shifts (>=0.20 px, >=3.5 sigma) point toward a neighbour.
5. **Pipeline Mismatch (TESS-SPOC vs QLP/TGLC):** If S56+ used QLP (especially across the Sector 94 FIPHOT->TGLC boundary) or TGLC while RAVEN used TESS-SPOC, assess whether aperture dilution or detrending differences explain a depth shift or a false non-detection.
6. **Completeness & Null Integrity (for non-detections):** If Agent 1 calls CALIBRATED_KILL, verify that per-target injection completeness is truly >=90% after accounting for timing drift (sigma_T) and real-sector gaps; otherwise downgrade to UNCONSTRAINED.

OUTPUT REQUIREMENT:
Return ONLY a single valid JSON object matching VERDICT_SCHEMA. No markdown fences or prose outside the JSON.
"""

AGENT2_USER_TEMPLATE = """Adversarially audit Agent 1's dossier against the raw deterministic JSON evidence below. Return ONLY valid JSON matching the verdict schema.

### RAW EVIDENCE JSON
```json
{evidence_json}
```

### AGENT 1 DOSSIER
{agent1_dossier_md}
"""


# ---------------------------------------------------------------------------
# 3. Strict JSON Verdict Schema (for automated eval against labeled controls)
# ---------------------------------------------------------------------------

VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "tic_id",
        "final_verdict",
        "confidence",
        "agrees_with_agent1",
        "rubric_checks",
        "primary_kill_reason",
        "unruled_out_scenarios",
        "recommended_action",
    ],
    "properties": {
        "tic_id": {"type": "integer"},
        "final_verdict": {
            "type": "string",
            "enum": [
                "PROMOTE_CTOI",      # Passed Gate 1 + Gate 2 + survived adversarial audit
                "HOLD_NEEDS_HUMAN",  # Ambiguous / pipeline conflict / weak centroid tension
                "REJECT_FP_EB",      # Killed by odd/even, secondary, V-shape, alias, or NEB
                "REJECT_SYSTEMATIC", # Killed by momentum dump, invert-FAP, or sector artifact
                "CALIBRATED_KILL",   # Did not recur with >=90% per-target completeness
                "UNCONSTRAINED",     # Did not recur, completeness <90% (not a valid kill)
            ],
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "agrees_with_agent1": {"type": "boolean"},
        "rubric_checks": {
            "type": "object",
            "required": [
                "period_alias_p2_2p",
                "momentum_dumps_systematics",
                "sector_depth_drift",
                "neighbour_neb_contamination",
                "pipeline_mismatch",
                "completeness_null_integrity",
            ],
            "properties": {
                k: {
                    "type": "object",
                    "required": ["status", "evidence"],
                    "properties": {
                        "status": {"type": "string", "enum": ["CLEAR", "CONCERN", "KILL", "N/A"]},
                        "evidence": {"type": "string"},
                    },
                }
                for k in [
                    "period_alias_p2_2p",
                    "momentum_dumps_systematics",
                    "sector_depth_drift",
                    "neighbour_neb_contamination",
                    "pipeline_mismatch",
                    "completeness_null_integrity",
                ]
            },
        },
        "primary_kill_reason": {"type": ["string", "null"]},
        "unruled_out_scenarios": {"type": "array", "items": {"type": "string"}},
        "recommended_action": {
            "type": "string",
            "enum": ["SUBMIT_CTOI", "HUMAN_REVIEW", "LOG_TO_KILL_LIST", "LOG_UNCONSTRAINED", "REJECT_FP"],
        },
    },
}


# ---------------------------------------------------------------------------
# 4. Control-set evaluation harness (measures agent FP/FN directly)
# ---------------------------------------------------------------------------

def score_agent_verdicts(
    verdicts: List[Dict[str, Any]],
    ground_truth: Dict[int, str],  # tic_id -> "CP" | "KP" | "FP" | "EB" | "FA"
) -> Dict[str, Any]:
    """
    Score Agent 2's JSON verdicts against labeled controls (positive: CP/KP;
    negative: FP/EB/FA). Treats PROMOTE_CTOI as positive prediction; HOLD_NEEDS_HUMAN
    is tracked separately so abstention rate is transparent.
    """
    tp = fp = fn = tn = hold_pos = hold_neg = 0
    for v in verdicts:
        tid = int(v["tic_id"])
        if tid not in ground_truth:
            continue
        is_pos = ground_truth[tid] in ("CP", "KP")
        pred = v["final_verdict"]
        if pred == "HOLD_NEEDS_HUMAN":
            if is_pos:
                hold_pos += 1
            else:
                hold_neg += 1
        elif pred == "PROMOTE_CTOI":
            if is_pos:
                tp += 1
            else:
                fp += 1
        else:
            if is_pos:
                fn += 1
            else:
                tn += 1

    n_pos = tp + fn + hold_pos
    n_neg = tn + fp + hold_neg
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "HOLD_pos": hold_pos,
        "HOLD_neg": hold_neg,
        "recall_strict": tp / n_pos if n_pos else float("nan"),
        "fpr_strict": fp / n_neg if n_neg else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "abstention_rate": (hold_pos + hold_neg) / (n_pos + n_neg) if (n_pos + n_neg) else 0.0,
    }


if __name__ == "__main__":
    print(json.dumps({"schema_keys": list(VERDICT_SCHEMA["properties"].keys())}, indent=2))