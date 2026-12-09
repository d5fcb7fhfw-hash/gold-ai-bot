# -*- coding: utf-8 -*-
from typing import Dict, List, Optional
from data.normalizer import ny_trading_day, parse_timestamp_utc, session_label_utc
from features.structure import detect_confirmed_swings


def compute_liquidity_levels(candles_15m: List[Dict]) -> List[Dict]:
    if len(candles_15m) < 10:
        return []
    levels: List[Dict] = []

    by_day: Dict[str, List[Dict]] = {}
    for c in candles_15m:
        d = ny_trading_day(parse_timestamp_utc(c["datetime"]))
        by_day.setdefault(d, []).append(c)
    days = sorted(by_day.keys())
    if len(days) >= 2:
        prev_bars = by_day[days[-2]]
        levels.append({
            "name": "PDH",
            "side": "HIGH",
            "price": max(float(b["high"]) for b in prev_bars),
            "strength": 3,
            "formed_at": prev_bars[-1]["datetime"],
        })
        levels.append({
            "name": "PDL",
            "side": "LOW",
            "price": min(float(b["low"]) for b in prev_bars),
            "strength": 3,
            "formed_at": prev_bars[-1]["datetime"],
        })

    cur_day = days[-1]
    cur_bars = by_day[cur_day]
    cur_sess = session_label_utc(parse_timestamp_utc(cur_bars[-1]["datetime"]))
    by_sess: Dict[str, List[Dict]] = {}
    for b in cur_bars:
        s = session_label_utc(parse_timestamp_utc(b["datetime"]))
        if s != cur_sess and s in ("ASIA", "LONDON", "NEW_YORK"):
            by_sess.setdefault(s, []).append(b)
    for s_name, s_bars in by_sess.items():
        levels.append({
            "name": f"{s_name}_HIGH",
            "side": "HIGH",
            "price": max(float(b["high"]) for b in s_bars),
            "strength": 2,
            "formed_at": s_bars[-1]["datetime"],
        })
        levels.append({
            "name": f"{s_name}_LOW",
            "side": "LOW",
            "price": min(float(b["low"]) for b in s_bars),
            "strength": 2,
            "formed_at": s_bars[-1]["datetime"],
        })

    sw = detect_confirmed_swings(candles_15m[-80:], left=2, right=2)
    if sw["swing_highs"]:
        sh = sw["swing_highs"][-1]
        levels.append({"name": "SWING15_HIGH", "side": "HIGH", "price": sh["price"], "strength": 1, "formed_at": sh["datetime"]})
    if sw["swing_lows"]:
        sl = sw["swing_lows"][-1]
        levels.append({"name": "SWING15_LOW", "side": "LOW", "price": sl["price"], "strength": 1, "formed_at": sl["datetime"]})

    return levels


def detect_recent_sweep(
    candles_15m: List[Dict],
    levels: List[Dict],
    atr15: float,
    max_age_bars: int = 4,
    min_sweep_atr: float = 0.08,
) -> Optional[Dict]:
    if not candles_15m or not levels or atr15 <= 0:
        return None
    n = len(candles_15m)
    start_idx = max(0, n - max_age_bars)
    best: Optional[Dict] = None

    for idx in range(n - 1, start_idx - 1, -1):
        bar = candles_15m[idx]
        hi = float(bar["high"])
        lo = float(bar["low"])
        cl = float(bar["close"])
        age = (n - 1) - idx

        for lv in levels:
            px = float(lv["price"])
            if lv["side"] == "LOW":
                penetration = px - lo
                if penetration >= min_sweep_atr * atr15 and cl > px:
                    cand = {
                        "direction": "BUY",
                        "level_name": lv["name"],
                        "level_price": px,
                        "sweep_extreme": lo,
                        "penetration_atr": round(penetration / atr15, 3),
                        "age_bars": age,
                        "swept_at": bar["datetime"],
                        "strength": lv["strength"],
                    }
                    if best is None or cand["strength"] > best["strength"]:
                        best = cand
            elif lv["side"] == "HIGH":
                penetration = hi - px
                if penetration >= min_sweep_atr * atr15 and cl < px:
                    cand = {
                        "direction": "SELL",
                        "level_name": lv["name"],
                        "level_price": px,
                        "sweep_extreme": hi,
                        "penetration_atr": round(penetration / atr15, 3),
                        "age_bars": age,
                        "swept_at": bar["datetime"],
                        "strength": lv["strength"],
                    }
                    if best is None or cand["strength"] > best["strength"]:
                        best = cand
    return best


def check_displacement(candles_15m: List[Dict], direction: str, atr15: float, min_body_atr: float = 0.65) -> Dict:
    if len(candles_15m) < 4 or atr15 <= 0:
        return {"confirmed": False, "body_atr": 0.0}
    best_ratio = 0.0
    for bar in candles_15m[-3:]:
        o = float(bar["open"])
        cl = float(bar["close"])
        if direction == "BUY" and cl > o:
            ratio = (cl - o) / atr15
            best_ratio = max(best_ratio, ratio)
        elif direction == "SELL" and cl < o:
            ratio = (o - cl) / atr15
            best_ratio = max(best_ratio, ratio)
    return {"confirmed": best_ratio >= min_body_atr, "body_atr": round(best_ratio, 3)}
