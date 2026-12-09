# -*- coding: utf-8 -*-
from typing import Dict, List


def detect_confirmed_swings(candles: List[Dict], left: int = 2, right: int = 2) -> Dict[str, List[Dict]]:
    highs: List[Dict] = []
    lows: List[Dict] = []
    n = len(candles)
    for i in range(left, n - right):
        hi = float(candles[i]["high"])
        lo = float(candles[i]["low"])
        is_sh = all(hi > float(candles[j]["high"]) for j in range(i - left, i)) and all(
            hi >= float(candles[j]["high"]) for j in range(i + 1, i + right + 1)
        )
        is_sl = all(lo < float(candles[j]["low"]) for j in range(i - left, i)) and all(
            lo <= float(candles[j]["low"]) for j in range(i + 1, i + right + 1)
        )
        if is_sh:
            highs.append({
                "index": i,
                "confirmed_index": i + right,
                "price": hi,
                "datetime": candles[i]["datetime"],
                "available_at": candles[i + right].get("available_at", candles[i + right]["datetime"]),
            })
        if is_sl:
            lows.append({
                "index": i,
                "confirmed_index": i + right,
                "price": lo,
                "datetime": candles[i]["datetime"],
                "available_at": candles[i + right].get("available_at", candles[i + right]["datetime"]),
            })
    return {"swing_highs": highs, "swing_lows": lows}


def evaluate_market_structure(candles: List[Dict], left: int = 2, right: int = 2) -> Dict:
    swings = detect_confirmed_swings(candles, left=left, right=right)
    sh = swings["swing_highs"]
    sl = swings["swing_lows"]
    if len(sh) < 2 or len(sl) < 2:
        return {
            "bias": "RANGE",
            "last_swing_high": sh[-1] if sh else None,
            "last_swing_low": sl[-1] if sl else None,
            "swing_highs": sh,
            "swing_lows": sl,
        }

    h1, h2 = sh[-2]["price"], sh[-1]["price"]
    l1, l2 = sl[-2]["price"], sl[-1]["price"]
    last_close = float(candles[-1]["close"])

    if h2 > h1 and l2 > l1 and last_close > l2:
        bias = "BULLISH"
    elif h2 < h1 and l2 < l1 and last_close < h2:
        bias = "BEARISH"
    elif last_close > h2:
        bias = "BULLISH"
    elif last_close < l2:
        bias = "BEARISH"
    else:
        bias = "RANGE"

    return {
        "bias": bias,
        "last_swing_high": sh[-1],
        "last_swing_low": sl[-1],
        "swing_highs": sh,
        "swing_lows": sl,
    }
