# -*- coding: utf-8 -*-
from typing import Any, Dict, List
from data.normalizer import parse_timestamp_utc, session_label_utc
from features.liquidity import check_displacement, compute_liquidity_levels, detect_recent_sweep
from features.structure import evaluate_market_structure
from features.zones import find_quality_zones


def generate_reversal_candidates(
    symbol: str,
    candles_15m: List[Dict],
    regime_info: Dict[str, Any],
    params: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if regime_info.get("is_shock"):
        return []
    atr15 = regime_info["metrics"].get("atr15")
    if not atr15 or atr15 <= 0:
        return []

    levels = compute_liquidity_levels(candles_15m)
    sweep = detect_recent_sweep(
        candles_15m,
        levels,
        atr15,
        max_age_bars=int(params.get("a_max_sweep_age_bars", 4)),
        min_sweep_atr=float(params.get("a_sweep_min_atr", 0.08)),
    )
    if not sweep:
        return []

    direction = sweep["direction"]
    htf_dir = regime_info.get("htf_direction", "NEUTRAL")
    if htf_dir in ("BUY", "SELL") and htf_dir != direction:
        return []

    disp = check_displacement(candles_15m, direction, atr15, float(params.get("a_disp_body_atr", 0.65)))
    if not disp["confirmed"]:
        return []

    st_15m = evaluate_market_structure(candles_15m[-60:])
    mss_ok = (direction == "BUY" and st_15m["bias"] == "BULLISH") or (direction == "SELL" and st_15m["bias"] == "BEARISH")
    if not mss_ok:
        return []

    zones = [z for z in find_quality_zones(candles_15m) if z["side"] == direction]
    if not zones:
        return []

    last_bar = candles_15m[-1]
    last_close = float(last_bar["close"])
    ts_dt = parse_timestamp_utc(last_bar["datetime"])
    sess = session_label_utc(ts_dt)

    candidates: List[Dict[str, Any]] = []
    entry_ratio = float(params.get("a_zone_entry_ratio", 0.30))
    sl_buf = float(params.get("a_sl_buffer_atr", 0.20)) * atr15
    min_rr = float(params.get("a_min_rr", 1.8))

    for idx, z in enumerate(zones[:2]):
        z_span = z["hi"] - z["lo"]
        if direction == "BUY":
            entry = z["hi"] - entry_ratio * z_span
            if entry >= last_close:
                continue
            sl = min(z["lo"], float(sweep["sweep_extreme"])) - sl_buf
            risk = entry - sl
            if risk <= 0:
                continue
            target_sh = st_15m["last_swing_high"]["price"] if st_15m["last_swing_high"] else (entry + min_rr * risk)
            tp = max(target_sh, entry + min_rr * risk)
            rr = (tp - entry) / risk
        else:
            entry = z["lo"] + entry_ratio * z_span
            if entry <= last_close:
                continue
            sl = max(z["hi"], float(sweep["sweep_extreme"])) + sl_buf
            risk = sl - entry
            if risk <= 0:
                continue
            target_sl = st_15m["last_swing_low"]["price"] if st_15m["last_swing_low"] else (entry - min_rr * risk)
            tp = min(target_sl, entry - min_rr * risk)
            rr = (entry - tp) / risk

        if rr < min_rr:
            continue

        score = round(10.0 + z["quality_score"] * 2.0 + sweep["strength"] + disp["body_atr"], 2)
        candidates.append({
            "candidate_id": f"{symbol.replace('/', '')}_{direction}_A_{idx+1:02d}",
            "symbol": symbol,
            "strategy": "ENGINE_A",
            "grade": "A",
            "direction": direction,
            "entry_type": "LIMIT",
            "regime": regime_info["regime"],
            "session": sess,
            "entry_price": round(entry, 3),
            "stop_price": round(sl, 3),
            "target_price": round(tp, 3),
            "estimated_rr": round(rr, 2),
            "score": score,
            "feature_snapshot": {
                "sweep": sweep,
                "displacement": disp,
                "zone": z,
                "htf_bias_1h": regime_info["bias_1h"],
                "htf_bias_4h": regime_info["bias_4h"],
            },
        })
    return candidates
