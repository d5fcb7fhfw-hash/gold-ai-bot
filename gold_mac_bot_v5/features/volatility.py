# -*- coding: utf-8 -*-
import math
from typing import Dict, List, Optional


def calc_atr_series(candles: List[Dict], period: int = 14) -> List[Optional[float]]:
    n = len(candles)
    out: List[Optional[float]] = [None] * n
    if n < 2:
        return out
    trs = [0.0]
    for i in range(1, n):
        h = float(candles[i]["high"])
        l = float(candles[i]["low"])
        pc = float(candles[i - 1]["close"])
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    if n <= period:
        return out
    atr = sum(trs[1 : period + 1]) / period
    out[period] = atr
    for i in range(period + 1, n):
        atr = (atr * (period - 1) + trs[i]) / period
        out[i] = atr
    return out


def calc_efficiency_ratio(candles: List[Dict], period: int = 32) -> Optional[float]:
    if len(candles) <= period:
        return None
    sub = candles[-(period + 1) :]
    net_change = abs(float(sub[-1]["close"]) - float(sub[0]["close"]))
    volatility_sum = sum(abs(float(sub[i]["close"]) - float(sub[i - 1]["close"])) for i in range(1, len(sub)))
    if volatility_sum <= 1e-12:
        return 0.0
    return round(net_change / volatility_sum, 4)


def calc_adx(candles: List[Dict], period: int = 14) -> Optional[float]:
    n = len(candles)
    if n < period * 2 + 1:
        return None
    trs, plus_dms, minus_dms = [], [], []
    for i in range(1, n):
        h = float(candles[i]["high"])
        l = float(candles[i]["low"])
        ph = float(candles[i - 1]["high"])
        pl = float(candles[i - 1]["low"])
        pc = float(candles[i - 1]["close"])
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
        up_move = h - ph
        down_move = pl - l
        plus_dms.append(up_move if (up_move > down_move and up_move > 0) else 0.0)
        minus_dms.append(down_move if (down_move > up_move and down_move > 0) else 0.0)

    atr_s = sum(trs[:period])
    p_s = sum(plus_dms[:period])
    m_s = sum(minus_dms[:period])
    dxs = []
    for i in range(period, len(trs)):
        if i > period:
            atr_s = atr_s - (atr_s / period) + trs[i]
            p_s = p_s - (p_s / period) + plus_dms[i]
            m_s = m_s - (m_s / period) + minus_dms[i]
        if atr_s <= 1e-12:
            dxs.append(0.0)
            continue
        p_di = 100.0 * (p_s / atr_s)
        m_di = 100.0 * (m_s / atr_s)
        denom = p_di + m_di
        dxs.append(100.0 * abs(p_di - m_di) / denom if denom > 1e-12 else 0.0)

    if len(dxs) < period:
        return None
    adx = sum(dxs[:period]) / period
    for dx in dxs[period:]:
        adx = (adx * (period - 1) + dx) / period
    return round(adx, 4)


def calc_bbw_series(candles: List[Dict], period: int = 20, std_mult: float = 2.0) -> List[Optional[float]]:
    n = len(candles)
    out: List[Optional[float]] = [None] * n
    closes = [float(c["close"]) for c in candles]
    for i in range(period - 1, n):
        window = closes[i - period + 1 : i + 1]
        mean = sum(window) / period
        if abs(mean) <= 1e-12:
            out[i] = 0.0
            continue
        var = sum((x - mean) ** 2 for x in window) / period
        sd = math.sqrt(var)
        upper = mean + std_mult * sd
        lower = mean - std_mult * sd
        out[i] = (upper - lower) / mean
    return out


def percentile_rank(history: List[float], current_val: float) -> Optional[float]:
    valid = [x for x in history if x is not None and math.isfinite(x)]
    if not valid:
        return None
    count_le = sum(1 for x in valid if x <= current_val)
    return round(100.0 * count_le / len(valid), 2)


def compute_volatility_features(candles_15m: List[Dict], params: Dict) -> Dict:
    atr_series = calc_atr_series(candles_15m, int(params.get("adx_period", 14)))
    valid_atrs = [x for x in atr_series if x is not None]
    cur_atr = valid_atrs[-1] if valid_atrs else None
    hist_atrs = sorted(valid_atrs[-500:])
    med_atr = hist_atrs[len(hist_atrs) // 2] if hist_atrs else None
    atr_ratio = round(cur_atr / med_atr, 4) if (cur_atr is not None and med_atr and med_atr > 0) else None

    er_15m = calc_efficiency_ratio(candles_15m, int(params.get("er_period_15m", 32)))
    adx_15m = calc_adx(candles_15m, int(params.get("adx_period", 14)))

    bbw_series = calc_bbw_series(candles_15m, int(params.get("bbw_period", 20)), float(params.get("bbw_std", 2.0)))
    valid_bbws = [x for x in bbw_series if x is not None]
    cur_bbw = valid_bbws[-1] if valid_bbws else None
    bbw_pct = percentile_rank(valid_bbws[-500:], cur_bbw) if cur_bbw is not None else None

    rvs = []
    for i in range(1, len(candles_15m)):
        c0 = float(candles_15m[i - 1]["close"])
        c1 = float(candles_15m[i]["close"])
        if c0 > 0 and c1 > 0:
            rvs.append(abs(math.log(c1 / c0)))
    cur_rv = rvs[-1] if rvs else None
    rv_pct = percentile_rank(rvs[-500:], cur_rv) if cur_rv is not None else None

    return {
        "atr15": round(cur_atr, 5) if cur_atr is not None else None,
        "atr_ratio": atr_ratio,
        "er_15m": er_15m,
        "adx_15m": adx_15m,
        "bbw": round(cur_bbw, 6) if cur_bbw is not None else None,
        "bbw_percentile": bbw_pct,
        "rv_percentile": rv_pct,
    }
