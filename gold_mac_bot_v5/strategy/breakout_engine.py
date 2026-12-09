# -*- coding: utf-8 -*-
from typing import Any, Dict, List
from data.normalizer import parse_timestamp_utc, session_label_utc


def generate_breakout_candidates(
    symbol: str,
    candles_15m: List[Dict],
    regime_info: Dict[str, Any],
    params: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if regime_info.get("is_shock"):
        return []
    if regime_info.get("regime") not in ("EXPANSION", "TREND"):
        return []

    atr15 = regime_info["metrics"].get("atr15")
    if not atr15 or atr15 <= 0:
        return []

    dp = int(params.get("b_donchian_period", 20))
    if len(candles_15m) <= dp + 1:
        return []

    prev_slice = candles_15m[-(dp + 1) : -1]
    d_hi = max(float(b["high"]) for b in prev_slice)
    d_lo = min(float(b["low"]) for b in prev_slice)

    last_bar = candles_15m[-1]
    last_close = float(last_bar["close"])
    buf = float(params.get("b_break_buffer_atr", 0.10)) * atr15
    htf_dir = regime_info.get("htf_direction", "NEUTRAL")

    direction = None
    if last_close > d_hi + buf and htf_dir == "BUY":
        direction = "BUY"
    elif last_close < d_lo - buf and htf_dir == "SELL":
        direction = "SELL"

    if not direction:
        return []

    sl_buf = float(params.get("b_sl_buffer_atr", 0.25)) * atr15
    min_rr = float(params.get("b_min_rr", 2.5))

    if direction == "BUY":
        entry = d_hi
        sl = min(float(b["low"]) for b in candles_15m[-3:]) - sl_buf
        risk = entry - sl
        if risk <= 0:
            return []
        tp = entry + min_rr * risk
        rr = (tp - entry) / risk
    else:
        entry = d_lo
        sl = max(float(b["high"]) for b in candles_15m[-3:]) + sl_buf
        risk = sl - entry
        if risk <= 0:
            return []
        tp = entry - min_rr * risk
        rr = (entry - tp) / risk

    ts_dt = parse_timestamp_utc(last_bar["datetime"])
    sess = session_label_utc(ts_dt)
    score = round(12.0 + (regime_info["metrics"].get("atr_ratio") or 1.0) * 3.0, 2)

    return [{
        "candidate_id": f"{symbol.replace('/', '')}_{direction}_B_01",
        "symbol": symbol,
        "strategy": "ENGINE_B",
        "grade": "B",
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
            "donchian_high": d_hi,
            "donchian_low": d_lo,
            "atr_ratio": regime_info["metrics"].get("atr_ratio"),
            "adx_15m": regime_info["metrics"].get("adx_15m"),
            "htf_bias_1h": regime_info["bias_1h"],
            "htf_bias_4h": regime_info["bias_4h"],
        },
    }]
