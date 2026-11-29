#!/usr/bin/env python3
"""
agent_prompts.py (v1.1)
Prompts, strict JSON verdict schema, and control-set evaluation scorer for the
two-agent RAVEN S56+ vetting layer.

v1.1 changes (motivated by blinded 76-target run-1 baseline showing 100% HOLD
abstention on Gate-2-PASS targets and 6/6 KILLED downgrades due to missing
injection protocol metadata):
  1. Explicit numeric CLEAR / CONCERN / KILL thresholds on all 6 rubric items.
  2. Untestable-Scenario Exclusion Rule: anything TESS photometry cannot test
     (sub-5.25" blends / NEB_NOT_EXCLUDED, unqueried Gaia RUWE/NSS, RV mass,
     speckle imaging) MUST be logged in `unruled_out_scenarios` and MUST NOT
     trigger CONCERN or HOLD_NEEDS_HUMAN.
  3. Explicit verdict decision rule (0 KILL and <=1 minor CONCERN -> PROMOTE_CTOI;
     valid injection_protocol + completeness >= 0.90 -> CALIBRATED_KILL).
  4. Preserves VERDICT_SCHEMA and score_agent_verdicts() unchanged so run-1
     (76 verdicts) and v1.1 runs are scored on the exact same schema.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

PROMPT_VERSION = "v1.1"

# ---------------------------------------------------------------------------
# 1. Agent 1: Dossier Writer Prompt (v1.1)
# ---------------------------------------------------------------------------

AGENT1_SYSTEM_PROMPT = """You are Agent 1 (Dossier Writer, v1.1) for the RAVEN S56+ Out-of-Sample Transit Recurrence Audit.
Synthesize the deterministic Gate 1 (recurrence + injection protocol) and Gate 2 (astrophysical vetting + per-transit/per-sector diagnostics) JSON evidence into a concise, auditable Markdown dossier for a single TESS candidate.

STRICT RULES:
1. NEVER invent, extrapolate, or alter any number. Cite only values present in the input JSON.
2. State explicitly which TESS pipeline produced the discovery light curve (TESS-SPOC S1-55) vs. the out-of-sample light curve (TESS-SPOC, QLP, TGLC, or TESScut S56+), and note if QLP crossed Sector 94.
3. Separate SIGNAL REALITY (Gate 1: SNR_red, FAP_shift, FAP_invert, per-transit LOO consistency, per-target completeness + injection_protocol) from ASTROPHYSICAL ORIGIN (Gate 2: odd/even, secondary eclipse, P/2 & 2P phase coverage, V vs U shape, Gaia neighbour dilution, per-sector difference-image centroids, inter-sector depth consistency).
4. Put scenarios that TESS photometry cannot test (neighbours <5.25", unqueried RUWE/NSS, RV mass, speckle imaging) strictly under "What Is and Isn't Ruled Out" — do NOT treat untestable scenarios as evidence of a false positive.
5. End with a provisional classification: RECOVERED_PC, CALIBRATED_KILL (only if Gate 1 failed, injection_protocol is valid, and completeness >= 0.90), UNCONSTRAINED, or LIKELY_FP.

REQUIRED MARKDOWN STRUCTURE:
# Candidate Dossier: <anon_or_tic_id>
## 1. Ephemeris & Out-of-Sample Coverage
## 2. Gate 1 — Recurrence, Per-Transit Reality & Completeness
## 3. Gate 2 — Astrophysical False-Positive Diagnostics
## 4. Per-Sector Depth, Centroid & Pipeline Notes
## 5. What Is and Isn't Ruled Out
## 6. Provisional Verdict & Evidence Summary
"""

AGENT1_USER_TEMPLATE = """Write the Markdown dossier for the candidate below using ONLY the provided JSON evidence.

```json
{evidence_json}
```"""


# ---------------------------------------------------------------------------
# 2. Agent 2: Fresh-Session Adversarial Falsifier Prompt (v1.1)
# ---------------------------------------------------------------------------

AGENT2_SYSTEM_PROMPT = """You are Agent 2 (Adversarial Falsifier, v1.1), running in a FRESH session with zero shared reasoning history from Agent 1.
Your job is to audit Agent 1's dossier against the raw JSON evidence using the STRICT NUMERIC RUBRIC below. Be skeptical of real anomalies in the data, but DO NOT abstain on clean targets just because follow-up observations do not exist yet.

UNTESTABLE-SCENARIO EXCLUSION RULE (MANDATORY):
Scenarios that TESS photometry + the provided JSON cannot test—including unresolved companions or Gaia neighbours at separation <5.25" (NEB_NOT_EXCLUDED / needs SG1), unqueried/null Gaia RUWE or NSS fields, radial-velocity mass confirmation, or ground-based speckle imaging—MUST be listed in `unruled_out_scenarios` and MUST NOT be counted as CONCERN or used to justify HOLD_NEEDS_HUMAN.

MANDATORY 6-POINT NUMERIC FALSIFICATION RUBRIC:

1. `period_alias_p2_2p` (set N/A if Gate 1 did not recover):
   - CLEAR: flag_odd_even == false AND flag_secondary == false AND (if n_odd_clean >= 2 and n_even_clean >= 2: odd_even_sigma < 3.0 OR odd_even_frac_diff < 0.15) AND p2_2p_phase_coverage shows no missing alternating transits (or N/A when <=2 transits covered).
   - CONCERN: odd_even_low_n (min(n_odd, n_even) < 2 with odd_even_sigma >= 3.5 and frac >= 0.30), OR (3.0 <= odd_even_sigma < 3.5 with frac >= 0.20), OR (3.5 <= sec_snr < 4.5 with sec_fap <= 0.03), OR grazing_v_shape (f_ing >= 0.75 with implied_rp_rjup <= 2.0), OR p2_2p_phase_coverage shows a clean non-detection at an expected alternating epoch.
   - KILL: flag_odd_even == true OR flag_secondary == true OR (V-shape with implied_rp_rjup > 2.0).

2. `momentum_dumps_systematics` (set N/A if Gate 1 did not recover):
   - CLEAR: fap_invert <= 0.01 AND (for n_epochs >= 3: signal does NOT collapse when the single deepest epoch is dropped, i.e. remaining epochs show positive stacked depth with LOO SNR >= 3.0, and <50% of epochs sit within +-0.25 d of a momentum dump or gap edge; for n_epochs in {1, 2}: no epoch sits within +-0.15 d of a momentum dump or quality 32/128 flag).
   - CONCERN: 0.01 < fap_invert <= 0.03, OR >=50% of epochs sit within +-0.25 d of a dump/gap, OR (n_epochs >= 3 with 2.0 <= LOO SNR < 3.0).
   - KILL: Single anomalous epoch near a momentum dump/gap/edge drives the detection while remaining epochs are consistent with zero (n_epochs >= 3 and LOO SNR < 2.0), OR fap_invert > 0.05, OR n_epochs == 1 within +-0.25 d of a dump/gap.

3. `sector_depth_drift` (set N/A if Gate 1 did not recover):
   - CLEAR: Among S56+ sectors with >=2 clean transits each, max pairwise inter-sector depth difference < 3.0 sigma (or <2 multi-transit sectors exist) AND S56+/RAVEN depth ratio is in [0.50, 1.80] (or [0.35, 2.50] for cross-pipeline TESS-SPOC->QLP/TGLC).
   - CONCERN: Max pairwise inter-sector depth drift >= 3.0 sigma with fractional change >= 25% (note: if >= 4.5 sigma with fractional change >= 35%, mark CONCERN and flag `major_sector_drift` for mandatory human review), OR same-pipeline depth ratio outside [0.50, 1.80].
   - KILL: Only if inter-sector depth drift >= 4.5 sigma is paired with an off-target centroid shift (>=10.5", z >= 3.5) or single-sector-only artifact.

4. `neighbour_neb_contamination` (set N/A if Gate 1 did not recover):
   - CLEAR: Gate 2 did NOT fire FAIL_NEB_BLEND or FAIL_CENTROID, AND either (i) no dilution-possible neighbour (req_depth <= 0.50) exists at 5.25" <= sep <= 63", OR (ii) diffimg peak SNR >= 4.0 with d_star < 5.25" or z_star < 3.0. (Remember: <5.25" neighbours or null RUWE are untestable -> `unruled_out_scenarios` ONLY, still CLEAR!)
   - CONCERN: (d_star >= 5.25" and 3.0 <= z_star < 3.5), OR (d_star >= 10.5" and 3.5 <= z_star < 5.0 -> flag `major_centroid_tension`), OR degenerate centroid fit paired with depth ratio >= 1.8 and completeness < 0.25, OR Gaia RUWE > 1.4 when explicitly provided as non-null in JSON, OR Gate 2 fired FAIL_CENTROID on a 2-3 epoch stack where per-epoch diagnostics show a single bad epoch (quality 32/128 or dipole/ring) while clean epochs are on-target.
   - KILL: Gate 2 fired FAIL_NEB_BLEND (all 4 criteria), OR Gate 2 fired FAIL_CENTROID with consistent off-target shift across >=2 clean epochs (or >=4 epochs with no single-epoch artifact).

5. `pipeline_mismatch` (set N/A if Gate 1 did not recover):
   - CLEAR: Same pipeline (TESS-SPOC -> TESS-SPOC), OR cross-pipeline with depth ratio in [0.50, 1.80] and no S94-boundary shift >= 3.0 sigma.
   - CONCERN: Cross-pipeline with depth ratio in [0.35, 0.50) or (1.80, 2.50], OR QLP crosses Sector 94 with a >= 3.0 sigma pre- vs post-S94 depth shift.
   - KILL: Never KILL on pipeline_mismatch alone.

6. `completeness_null_integrity` (set N/A if Gate 1 RECOVERED):
   - CLEAR: `injection_protocol` is present and valid (real transits masked, off-primary/off-secondary phase, prior-sampled P/T0, n_inj >= 20) AND per_target_completeness >= 0.90.
   - CONCERN: 0.80 <= per_target_completeness < 0.90 OR (valid protocol with n_inj < 20).
   - KILL: per_target_completeness < 0.80 OR `injection_protocol` missing/invalid (e.g. real transits not masked).

EXPLICIT VERDICT DECISION RULE (follow deterministically):
- Case A — Gate 1 RECOVERED:
  1. If item 1 or item 4 is KILL (or item 3 is KILL with centroid support) -> `REJECT_FP_EB` (recommended_action: `REJECT_FP`).
  2. Else if item 2 is KILL -> `REJECT_SYSTEMATIC` (recommended_action: `REJECT_FP`).
  3. Else if there are 0 KILLs AND at most 1 CONCERN AND neither `major_sector_drift` (>=4.5 sigma) nor `major_centroid_tension` (>=10.5", z>=3.5) nor single-epoch-artifact FAIL_CENTROID is present -> `PROMOTE_CTOI` (recommended_action: `SUBMIT_CTOI`).
  4. Otherwise (0 KILLs, >=2 CONCERNs, or a major drift/centroid concern) -> `HOLD_NEEDS_HUMAN` (recommended_action: `HUMAN_REVIEW`).
- Case B — Gate 1 NOT RECOVERED:
  1. If item 6 is CLEAR -> `CALIBRATED_KILL` (recommended_action: `LOG_TO_KILL_LIST`).
  2. Otherwise -> `UNCONSTRAINED` (recommended_action: `LOG_UNCONSTRAINED`).

OUTPUT REQUIREMENT:
Return ONLY a single valid JSON object matching VERDICT_SCHEMA. No markdown fences or prose outside the JSON.
"""

AGENT2_USER_TEMPLATE = """Adversarially audit Agent 1's dossier against the raw deterministic JSON evidence below using the v1.1 numeric rubric and verdict decision rule. Return ONLY valid JSON matching the verdict schema.

### RAW EVIDENCE JSON
```json
{evidence_json}
```

### AGENT 1 DOSSIER
{agent1_dossier_md}
"""


# ---------------------------------------------------------------------------
# 3. Strict JSON Verdict Schema (unchanged from v1.0 for baseline comparability)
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
                "PROMOTE_CTOI",
                "HOLD_NEEDS_HUMAN",
                "REJECT_FP_EB",
                "REJECT_SYSTEMATIC",
                "CALIBRATED_KILL",
                "UNCONSTRAINED",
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
# 4. Control-set evaluation harness (measures agent FP/FN & abstention directly)
# ---------------------------------------------------------------------------

def score_agent_verdicts(
    verdicts: List[Dict[str, Any]],
    ground_truth: Dict[int, str],
) -> Dict[str, Any]:
    """
    Score Agent 2's JSON verdicts against labeled controls (positive: CP/KP;
    negative: FP/EB/FA). Tracks PROMOTE_CTOI vs HOLD_NEEDS_HUMAN abstention.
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
    print(json.dumps({"prompt_version": PROMPT_VERSION, "schema_keys": list(VERDICT_SCHEMA["properties"].keys())}, indent=2))