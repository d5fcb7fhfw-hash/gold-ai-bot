# -*- coding: utf-8 -*-
from typing import Dict, List
from features.volatility import calc_atr_series


def find_quality_zones(candles_15m: List[Dict], lookback: int = 80) -> List[Dict]:
    n = len(candles_15m)
    if n < 20:
        return []
    atr_series = calc_atr_series(candles_15m, 14)
    start = max(15, n - lookback)
    zones: List[Dict] = []

    for i in range(start, n - 1):
        form_atr = atr_series[i] or 1.0
        c_prev = candles_15m[i - 1]
        c_curr = candles_15m[i]
        c_next = candles_15m[i + 1]

        if float(c_next["low"]) > float(c_prev["high"]):
            gap_lo = float(c_prev["high"])
            gap_hi = float(c_next["low"])
            mitigated = any(float(candles_15m[k]["low"]) <= gap_lo for k in range(i + 2, n))
            if not mitigated:
                zones.append({
                    "type": "FVG",
                    "side": "BUY",
                    "lo": gap_lo,
                    "hi": gap_hi,
                    "formed_at": c_curr["datetime"],
                    "formation_atr": round(form_atr, 5),
                    "age_bars": (n - 1) - i,
                    "quality_score": round(min(2.0, (gap_hi - gap_lo) / form_atr), 3),
                })
        elif float(c_next["high"]) < float(c_prev["low"]):
            gap_hi = float(c_prev["low"])
            gap_lo = float(c_next["high"])
            mitigated = any(float(candles_15m[k]["high"]) >= gap_hi for k in range(i + 2, n))
            if not mitigated:
                zones.append({
                    "type": "FVG",
                    "side": "SELL",
                    "lo": gap_lo,
                    "hi": gap_hi,
                    "formed_at": c_curr["datetime"],
                    "formation_atr": round(form_atr, 5),
                    "age_bars": (n - 1) - i,
                    "quality_score": round(min(2.0, (gap_hi - gap_lo) / form_atr), 3),
                })

        o0, cl0 = float(c_curr["open"]), float(c_curr["close"])
        o1, cl1 = float(c_next["open"]), float(c_next["close"])
        disp = abs(cl1 - o1) / form_atr
        if disp >= 0.8:
            if cl0 < o0 and cl1 > o1 and cl1 > float(c_curr["high"]):
                ob_lo, ob_hi = float(c_curr["low"]), float(c_curr["high"])
                broken = any(float(candles_15m[k]["close"]) < ob_lo for k in range(i + 2, n))
                if not broken:
                    zones.append({
                        "type": "OB",
                        "side": "BUY",
                        "lo": ob_lo,
                        "hi": ob_hi,
                        "formed_at": c_curr["datetime"],
                        "formation_atr": round(form_atr, 5),
                        "age_bars": (n - 1) - i,
                        "quality_score": round(min(2.5, disp), 3),
                    })
            elif cl0 > o0 and cl1 < o1 and cl1 < float(c_curr["low"]):
                ob_lo, ob_hi = float(c_curr["low"]), float(c_curr["high"])
                broken = any(float(candles_15m[k]["close"]) > ob_hi for k in range(i + 2, n))
                if not broken:
                    zones.append({
                        "type": "OB",
                        "side": "SELL",
                        "lo": ob_lo,
                        "hi": ob_hi,
                        "formed_at": c_curr["datetime"],
                        "formation_atr": round(form_atr, 5),
                        "age_bars": (n - 1) - i,
                        "quality_score": round(min(2.5, disp), 3),
                    })

    return zones
