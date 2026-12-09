# -*- coding: utf-8 -*-
import datetime
import math
from typing import Any, Dict, List, Tuple
from data.normalizer import ensure_utc, parse_timestamp_utc


def _wilder_atr(candles: List[Dict], period: int = 14) -> float:
    trs = []
    for i in range(1, len(candles)):
        h = float(candles[i]["high"])
        l = float(candles[i]["low"])
        pc = float(candles[i - 1]["close"])
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    if not trs:
        return 0.0
    if len(trs) < period:
        return sum(trs) / len(trs)
    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period
    return atr


def is_expected_market_closed(
    t_utc: datetime.datetime,
    fri_close_hour: int = 21,
    sun_open_hour: int = 23,
    daily_break: Tuple[int, int] = (21, 23),
) -> bool:
    wd, h = t_utc.weekday(), t_utc.hour
    if wd == 5:
        return True
    if wd == 4 and h >= fri_close_hour:
        return True
    if wd == 6 and h < sun_open_hour:
        return True
    return daily_break[0] <= h < daily_break[1]


def count_missing_bars(
    times: List[datetime.datetime],
    timeframe_minutes: int,
    params: Dict[str, Any],
) -> int:
    step = datetime.timedelta(minutes=timeframe_minutes)
    missing = 0
    for i in range(1, len(times)):
        t = times[i - 1] + step
        while t < times[i]:
            if not is_expected_market_closed(
                t,
                params.get("dq_close_fri_hour_utc", 21),
                params.get("dq_open_sun_hour_utc", 23),
                tuple(params.get("dq_daily_break_utc", [21, 23])),
            ):
                missing += 1
            t += step
    return missing


def validate_candles(
    candles: List[Dict],
    timeframe_minutes: int,
    received_at: datetime.datetime,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    recv = ensure_utc(received_at)
    base = {
        "timeframe_min": timeframe_minutes,
        "checked_at": recv.isoformat(),
        "n_bars": len(candles) if candles else 0,
    }
    if not candles:
        return {**base, "ok": False, "quality_status": "EMPTY", "issues": [("fatal", "取得失敗/空")], "last_closed_bar_time": None}

    issues = []
    times: List[datetime.datetime] = []
    nonfinite = 0
    bad_ohlc = 0

    for x in candles:
        try:
            times.append(parse_timestamp_utc(x["datetime"]))
        except Exception:
            return {**base, "ok": False, "quality_status": "CORRUPT", "issues": [("fatal", "時刻形式異常")], "last_closed_bar_time": None}
        try:
            o, h, l, cl = (float(x[k]) for k in ("open", "high", "low", "close"))
        except Exception:
            bad_ohlc += 1
            continue
        if not all(math.isfinite(v) for v in (o, h, l, cl)):
            nonfinite += 1
            continue
        tol = 1e-12 * max(abs(h), abs(l), 1.0)
        if min(o, h, l, cl) <= 0 or h < max(o, cl, l) - tol or l > min(o, cl, h) + tol:
            bad_ohlc += 1

    if nonfinite:
        issues.append(("fatal", f"OHLCに非有限値 {nonfinite}本"))
    if bad_ohlc:
        issues.append(("fatal", f"不自然なOHLC {bad_ohlc}本"))
    if len(set(times)) != len(times):
        issues.append(("fatal", "重複した足"))
    if any(times[i] < times[i - 1] for i in range(1, len(times))):
        issues.append(("fatal", "時刻の逆転"))
    if max(times) > recv + datetime.timedelta(minutes=1):
        issues.append(("fatal", "未来の足"))

    delta = datetime.timedelta(minutes=timeframe_minutes)
    closed_idx = [i for i, t in enumerate(times) if t + delta <= recv]
    last_closed = times[closed_idx[-1]] if closed_idx else None

    if last_closed is None:
        issues.append(("fatal", "確定足なし"))
    else:
        lag_min = (recv - (last_closed + delta)).total_seconds() / 60.0
        allowed = params.get("dq_stale_minutes", 35) + (timeframe_minutes - 15)
        if lag_min > allowed:
            issues.append(("fatal", f"古いデータ（確定足終了から{int(lag_min)}分 > {allowed}分）"))

    if not any(s == "fatal" for s, _ in issues) and len(closed_idx) > 20:
        closed_candles = [candles[i] for i in closed_idx]
        atr = _wilder_atr(closed_candles[:-1]) or 1e-9
        jump = abs(float(closed_candles[-1]["close"]) - float(closed_candles[-2]["close"])) / atr
        if jump > params.get("dq_jump_atr_fatal", 15.0):
            issues.append(("fatal", f"異常な価格飛び {jump:.1f}ATR"))

    window = params.get("dq_missing_window", 24)
    missing = count_missing_bars(times[-window:], timeframe_minutes, params)
    if missing > params.get("dq_missing_max", 2):
        issues.append(("fatal", f"足の欠損 {missing}本"))

    is_ok = not any(s == "fatal" for s, _ in issues)
    return {
        **base,
        "ok": is_ok,
        "quality_status": "OK" if is_ok else "STALE_OR_INVALID",
        "issues": issues,
        "last_closed_bar_time": last_closed.isoformat() if last_closed else None,
    }
