# -*- coding: utf-8 -*-
import json
import math
import re
from typing import Any, Dict, List, Set

ALLOWED_ACTIONS = {"ACCEPT", "REJECT"}
ALLOWED_STRATEGIES = {"ENGINE_A", "ENGINE_B", "ALL"}
ALLOWED_REGIMES = {"TREND", "RANGE", "SQUEEZE", "EXPANSION", "TRANSITION", "ALL"}
ALLOWED_SESSIONS = {"LONDON", "NEW_YORK", "LONDON_NEW_YORK_OVERLAP", "ASIA", "OFF", "ALL"}
ALLOWED_DIRECTIONS = {"BUY", "SELL", "ALL"}

EVOLUTION_PARAMETER_ALLOWLIST: Dict[str, Dict[str, Any]] = {
    "a_min_rr": {"type": "float", "min": 1.0, "max": 5.0},
    "b_min_rr": {"type": "float", "min": 1.5, "max": 8.0},
    "a_max_sweep_age_bars": {"type": "int", "min": 1, "max": 12},
    "be_min_r": {"type": "float", "min": 0.5, "max": 3.0},
    "be_buffer_r": {"type": "float", "min": 0.0, "max": 0.5},
    "atr_trail_multiplier": {"type": "float", "min": 0.5, "max": 4.0},
    "b_trail_start_r": {"type": "float", "min": 1.0, "max": 5.0},
}


def strip_json_fence(raw_text: str) -> str:
    txt = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else txt


def _check_no_nan(obj: Any) -> None:
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        raise ValueError("NaN or Infinity is not allowed in AI JSON")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_no_nan(v)
    elif isinstance(obj, list):
        for v in obj:
            _check_no_nan(v)


def validate_main_decision_json(
    raw_text: str,
    valid_candidate_ids: Set[str],
    max_accepted: int = 2,
) -> Dict[str, Any]:
    parsed = json.loads(strip_json_fence(raw_text))
    _check_no_nan(parsed)
    if not isinstance(parsed, dict) or "decisions" not in parsed or not isinstance(parsed["decisions"], list):
        raise ValueError("Invalid MAIN JSON root structure")

    seen_ids: Set[str] = set()
    accepted_count = 0
    clean_decisions: List[Dict[str, Any]] = []

    for d in parsed["decisions"]:
        cid = d.get("candidate_id")
        if cid not in valid_candidate_ids:
            raise ValueError(f"Unknown candidate_id: {cid}")
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate_id: {cid}")
        seen_ids.add(cid)

        action = d.get("action")
        if action not in ALLOWED_ACTIONS:
            raise ValueError(f"Invalid action: {action}")
        conf = d.get("confidence")
        if not isinstance(conf, int) or isinstance(conf, bool) or not (1 <= conf <= 5):
            raise ValueError(f"Invalid confidence: {conf}")

        if action == "ACCEPT":
            accepted_count += 1
            if accepted_count > max_accepted:
                raise ValueError(f"Accepted count exceeded max_accepted={max_accepted}")

        clean_decisions.append({
            "candidate_id": cid,
            "action": action,
            "confidence": conf,
            "reason_codes": [str(x) for x in d.get("reason_codes", [])],
            "contradictions": [str(x) for x in d.get("contradictions", [])],
            "reason": str(d.get("reason", "")),
        })

    return {
        "decisions": clean_decisions,
        "market_summary": parsed.get("market_summary", {}),
    }


def validate_evo_json(raw_text: str) -> Dict[str, Any]:
    parsed = json.loads(strip_json_fence(raw_text))
    _check_no_nan(parsed)
    if not isinstance(parsed, dict) or "hypotheses" not in parsed:
        raise ValueError("Invalid EVO JSON root structure")

    valid_hyps = []
    quarantined_hyps = []
    for h in parsed.get("hypotheses", []):
        if h.get("target_strategy") not in ALLOWED_STRATEGIES:
            quarantined_hyps.append({"hypothesis": h, "reason": "invalid_strategy"})
            continue
        changes = h.get("parameter_changes", [])
        allow_ok = True
        for ch in changes:
            p_name = ch.get("parameter")
            spec = EVOLUTION_PARAMETER_ALLOWLIST.get(p_name)
            if not spec:
                allow_ok = False
                break
            val = ch.get("proposed_value")
            if spec["type"] == "int" and (not isinstance(val, int) or isinstance(val, bool)):
                allow_ok = False
                break
            if spec["type"] == "float" and not isinstance(val, (int, float)):
                allow_ok = False
                break
            if not (spec["min"] <= float(val) <= spec["max"]):
                allow_ok = False
                break
        if allow_ok:
            h["requires_human_approval"] = True
            valid_hyps.append(h)
        else:
            quarantined_hyps.append({"hypothesis": h, "reason": "parameter_outside_allowlist"})

    parsed["hypotheses"] = valid_hyps
    parsed["quarantined_hypotheses"] = quarantined_hyps
    return parsed
