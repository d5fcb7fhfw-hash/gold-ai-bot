# -*- coding: utf-8 -*-
from typing import Any, Dict, List
from features.structure import evaluate_market_structure
from features.volatility import compute_volatility_features


def classify_regime(
    candles_15m: List[Dict],
    candles_1h: List[Dict],
    candles_4h: List[Dict],
    params: Dict[str, Any],
) -> Dict[str, Any]:
    vol = compute_volatility_features(candles_15m, params)
    st_1h = evaluate_market_structure(candles_1h)
    st_4h = evaluate_market_structure(candles_4h)

    bias_1h = st_1h["bias"]
    bias_4h = st_4h["bias"]
    htf_aligned = (bias_1h == bias_4h) and bias_1h in ("BULLISH", "BEARISH")

    adx = vol.get("adx_15m")
    er = vol.get("er_15m")
    bbw_pct = vol.get("bbw_percentile")
    atr_ratio = vol.get("atr_ratio")
    rv_pct = vol.get("rv_percentile")

    is_shock = bool(
        (rv_pct is not None and rv_pct >= float(params.get("shock_rv_pct", 99.0)))
        or (atr_ratio is not None and atr_ratio >= float(params.get("atr_ratio_extreme", 2.0)))
    )

    is_squeeze = bool(
        bbw_pct is not None
        and bbw_pct <= float(params.get("bbw_squeeze_pct", 15.0))
        and (atr_ratio is None or atr_ratio <= 1.0)
    )

    dp = int(params.get("b_donchian_period", 20))
    is_expansion = False
    if len(candles_15m) > dp + 1:
        prev_slice = candles_15m[-(dp + 1) : -1]
        d_hi = max(float(b["high"]) for b in prev_slice)
        d_lo = min(float(b["low"]) for b in prev_slice)
        last_cl = float(candles_15m[-1]["close"])
        if (last_cl > d_hi or last_cl < d_lo) and (atr_ratio is not None and atr_ratio >= 0.9):
            is_expansion = True

    is_trend = bool(
        htf_aligned
        and adx is not None
        and adx >= float(params.get("adx_trend_min", 22.0))
        and er is not None
        and er >= float(params.get("er_trend_min", 0.35))
    )

    is_range = bool(
        not htf_aligned
        and adx is not None
        and adx <= float(params.get("adx_range_max", 18.0))
        and er is not None
        and er <= float(params.get("er_range_max", 0.20))
    )

    if is_expansion:
        regime = "EXPANSION"
    elif is_trend:
        regime = "TREND"
    elif is_squeeze:
        regime = "SQUEEZE"
    elif is_range:
        regime = "RANGE"
    else:
        regime = "TRANSITION"

    return {
        "regime": regime,
        "is_shock": is_shock,
        "bias_1h": bias_1h,
        "bias_4h": bias_4h,
        "htf_aligned": htf_aligned,
        "htf_direction": "BUY" if (htf_aligned and bias_1h == "BULLISH") else ("SELL" if (htf_aligned and bias_1h == "BEARISH") else "NEUTRAL"),
        "metrics": vol,
    }
