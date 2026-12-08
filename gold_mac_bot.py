#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FX & GOLD 自己進化型 LINE 通知ボット v3.2
- Python が価格(Entry/SL/TP/RR)を決定論で確定、Gemini は「選ぶ/見送る」だけ
- Gemini 呼び出しは 1日 GEMINI_DAILY_CAP 回まで（上限到達後はルールベースで継続）
- Twelve Data は 1回の実行で 10 リクエスト、1分8本以内に自動ペーシング
- v3.2改善: GitHub Actions実行遅延対策（朝9-10時・夜22-23時サマリー）＆ チャンス捕捉率向上（MIN_SCORE=2）
"""
import os
import copy
import json
import time
import datetime
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

try:
    from google import genai
    from google.genai import types
except Exception:  # ローカル検証用
    genai = None
    types = None

# ------------------------------------------------------------------ 設定
TWELVE_DATA_API_KEY = os.environ.get("TWELVE_DATA_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LINE_CHANNEL_ACCESS_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")
LINE_USER_ID = os.environ.get("LINE_USER_ID", "")
# 実在するモデル名をカンマ区切りで指定（Actionsの Variables: GEMINI_MODELS で上書き可）
GEMINI_MODELS = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite,gemini-flash-latest").split(",")
    if m.strip()
]
DRY_RUN = os.environ.get("DRY_RUN") == "1"

UTC = datetime.timezone.utc
JST = datetime.timezone(datetime.timedelta(hours=9))
NOW_UTC = datetime.datetime.now(UTC)
NOW_JST = NOW_UTC.astimezone(JST)

GOLD = "XAU/USD"
SUB_PAIRS = ["USD/JPY", "EUR/USD", "GBP/USD", "GBP/JPY"]  # USD強弱の算出にも使用
TRADE_LOG_FILE = "trade_log.json"
EVOLUTION_FILE = "ai_evolution.json"

GEMINI_DAILY_CAP = 12        # 無料枠(約20/日)に余裕を持たせた自主上限
MAX_SIGNALS_PER_DAY = 4
MAX_ACTIVE_POSITIONS = 3     # PENDING + OPEN
DAILY_LOSS_STOP_R = -3.0     # 本日の累計がこれ以下なら新規停止

# グレードA=堅実型(高勝率狙い) / グレードB=大物狙い(RR1:2.8以上)
RR_A, RR_B = 1.5, 2.8
REACH_A, REACH_B = 1.6, 2.6   # TPまでの距離上限（1H ATR倍）
SL_MAX_ATR1H = 1.5
MAX_ENTRY_DIST_ATR1H = 3.0
MIN_SCORE = 2                # チャンス捕捉率向上のため 3 -> 2 に調整（Geminiが最終選別）
EXPIRE_HOURS = {"A": 4, "B": 8}

BASE_RULES = [
    "GOLDは1H構造と逆の方向に指値を置かない",
    "GOLDはOB/FVGの深い位置に指値、SLはATR余裕で構造の外",
    "指標の150分前〜20分後は新規・待機とも取り消す",
]
DEFAULT_LOG = {"open_positions": [], "closed_history": [], "cancelled_history": [], "daily": {}}
DEFAULT_EVO = {
    "tag_counts": {"TAG_1": 0, "TAG_2": 0, "TAG_3": 0, "TAG_4": 0, "TAG_5": 0},
    "learned_rules": [],
    "gold_short_rules": list(BASE_RULES),
    "gemini_usage": {"date": "", "count": 0},
    "last_summary_key": "",
    "last_weekend_key": "",
    "weekend_market_outlook": "",
    "alchemist_new_formula": "",
    "last_weekend_study": "",
    "last_evolution_note": "",
}
RAW_15M = {}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ JSON永続化
def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path, default):
    data = copy.deepcopy(default)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            for k, v in default.items():
                loaded.setdefault(k, copy.deepcopy(v))
            data = loaded
        except Exception as e:
            log(f"[Load Error] {path}: {e}")
    return data


# ------------------------------------------------------------------ Gemini
class GeminiUnavailable(Exception):
    pass


_client = None


def gemini_left(evo):
    u = evo["gemini_usage"]
    today = NOW_JST.strftime("%Y-%m-%d")
    if u.get("date") != today:
        u["date"], u["count"] = today, 0
    return GEMINI_DAILY_CAP - u["count"]


def generate_json(prompt, evo):
    """JSONモード。成功/失敗にかかわらず試行ごとに使用回数へ加算（保守的）"""
    global _client
    if genai is None:
        raise GeminiUnavailable("google-genai未インストール")
    if not GEMINI_API_KEY:
        raise GeminiUnavailable("GEMINI_API_KEY未設定")
    if gemini_left(evo) <= 0:
        raise GeminiUnavailable("本日のGemini上限に到達")
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    cfg = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2)
    last = "モデル候補なし"
    for model in GEMINI_MODELS:
        for attempt in range(2):
            if gemini_left(evo) <= 0:
                raise GeminiUnavailable("本日のGemini上限に到達")
            evo["gemini_usage"]["count"] += 1
            try:
                resp = _client.models.generate_content(model=model, contents=prompt, config=cfg)
                return json.loads(resp.text)
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                log(f"[Gemini {model}] {last[:200]}")
                if "404" in last or "NOT_FOUND" in last or "PerDay" in last:
                    break
                if "429" in last and attempt == 0:
                    time.sleep(65)
                    continue
                break
    raise GeminiUnavailable(last[:160])


# ------------------------------------------------------------------ データ取得
_last_td = 0.0


def fetch_candles(symbol, interval, size):
    """Twelve Data。1分8本以内に自動ペーシング。古い→新しい順で返す"""
    global _last_td
    url = (f"https://api.twelvedata.com/time_series?symbol={urllib.parse.quote(symbol)}"
           f"&interval={interval}&outputsize={size}&apikey={TWELVE_DATA_API_KEY}")
    for attempt in range(2):
        wait = 7.7 - (time.time() - _last_td)
        if wait > 0:
            time.sleep(wait)
        _last_td = time.time()
        try:
            data = json.loads(urllib.request.urlopen(url, timeout=20).read().decode("utf-8"))
            if "values" in data:
                return list(reversed(data["values"]))
            if data.get("code") == 429 and attempt == 0:
                time.sleep(62)
                continue
            log(f"[TD] {symbol} {interval}: {str(data)[:120]}")
            break
        except Exception as e:
            log(f"[TD Error] {symbol} {interval}: {e}")
    return []


def fetch_news(queries, per=2):
    out = []
    for q in queries:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=ja&gl=JP&ceid=JP:ja"
        try:
            root = ET.fromstring(urllib.request.urlopen(url, timeout=10).read())
            out += [f"- {i.findtext('title', '')}" for i in root.findall('.//item')[:per]]
        except Exception:
            pass
    return "\n".join(out) or "特になし"


def fetch_calendar():
    try:
        req = urllib.request.Request("https://nfs.faireconomy.media/ff_calendar_thisweek.json",
                                     headers={"User-Agent": "Mozilla/5.0"})
        return json.loads(urllib.request.urlopen(req, timeout=10).read().decode("utf-8"))
    except Exception as e:
        log(f"[Calendar] 取得失敗（ロック判定なしで続行）: {e}")
        return []


SYMBOL_CCY = {
    "XAU/USD": {"USD"}, "USD/JPY": {"USD", "JPY"}, "EUR/USD": {"EUR", "USD"},
    "GBP/USD": {"GBP", "USD"}, "GBP/JPY": {"GBP", "JPY"}, "EUR/JPY": {"EUR", "JPY"}, "AUD/USD": {"AUD", "USD"},
}


def blocked_symbols(events, now_utc, ahead_min=150, behind_min=20):
    blocked = {}
    for ev in events:
        if ev.get("impact") != "High":
            continue
        try:
            t = datetime.datetime.fromisoformat(ev["date"])
        except Exception:
            continue
        diff = (t - now_utc).total_seconds() / 60
        if -behind_min <= diff <= ahead_min:
            for sym, ccys in SYMBOL_CCY.items():
                if ev.get("country") in ccys:
                    blocked[sym] = f"{ev.get('country')} {ev.get('title')}（{int(diff)}分後）"
    return blocked


# ------------------------------------------------------------------ 指標・構造
def get_spread_buffer(symbol):
    if "XAU" in symbol:
        return 0.40
    return 0.03 if "JPY" in symbol else 0.0003


def parse_td_dt(s):
    return datetime.datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)


def wilder_atr(c, period=14):
    trs = []
    for i in range(1, len(c)):
        h, l, pc = float(c[i]["high"]), float(c[i]["low"]), float(c[i - 1]["close"])
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    if not trs:
        return 0.0
    if len(trs) < period:
        return sum(trs) / len(trs)
    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period
    return atr


def wilder_rsi(closes, period=14):
    if len(closes) <= period:
        return 50.0
    g = l = 0.0
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        g += max(d, 0)
        l += max(-d, 0)
    ag, al = g / period, l / period
    for i in range(period + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (period - 1) + max(d, 0)) / period
        al = (al * (period - 1) + max(-d, 0)) / period
    return 100.0 if al == 0 else 100 - 100 / (1 + ag / al)


def resample_4h(c1h):
    out, cur, key = [], None, None
    for x in c1h:
        t = parse_td_dt(x["datetime"])
        k = (t.date(), t.hour // 4)
        if k != key:
            if cur:
                out.append(cur)
            cur = {"datetime": x["datetime"], "open": x["open"], "high": float(x["high"]),
                   "low": float(x["low"]), "close": x["close"]}
            key = k
        else:
            cur["high"] = max(cur["high"], float(x["high"]))
            cur["low"] = min(cur["low"], float(x["low"]))
            cur["close"] = x["close"]
    if cur:
        out.append(cur)
    return out


def find_swings(c, n=3):
    hs, ls = [], []
    for i in range(n, len(c) - n):
        h, l = float(c[i]["high"]), float(c[i]["low"])
        if all(h > float(c[j]["high"]) for j in range(i - n, i + n + 1) if j != i):
            hs.append((i, h))
        if all(l < float(c[j]["low"]) for j in range(i - n, i + n + 1) if j != i):
            ls.append((i, l))
    return hs, ls


def structure_bias(c, n=3):
    hs, ls = find_swings(c, n)
    if len(hs) < 2 or len(ls) < 2:
        return "range"
    hh, hl = hs[-1][1] > hs[-2][1], ls[-1][1] > ls[-2][1]
    if hh and hl:
        return "up"
    if not hh and not hl:
        return "down"
    return "range"


def find_zones(c, atr, lookback=80):
    zones, n = [], len(c)
    for i in range(max(3, n - lookback), n):
        h0, l0 = float(c[i - 2]["high"]), float(c[i - 2]["low"])
        h2, l2 = float(c[i]["high"]), float(c[i]["low"])
        if l2 - h0 >= 0.2 * atr:
            zones.append({"type": "FVG", "side": "BUY", "lo": h0, "hi": l2, "idx": i})
        if l0 - h2 >= 0.2 * atr:
            zones.append({"type": "FVG", "side": "SELL", "lo": h2, "hi": l0, "idx": i})
        o, cl = float(c[i]["open"]), float(c[i]["close"])
        if abs(cl - o) >= 1.2 * atr:
            up = cl > o
            for j in range(i - 1, max(i - 4, 0), -1):
                oj, cj = float(c[j]["open"]), float(c[j]["close"])
                if (up and cj < oj) or (not up and cj > oj):
                    zones.append({"type": "OB", "side": "BUY" if up else "SELL",
                                  "lo": float(c[j]["low"]), "hi": float(c[j]["high"]), "idx": i})
                    break
    alive = []
    for z in zones:
        mid = (z["lo"] + z["hi"]) / 2
        after = c[z["idx"] + 1:]
        if z["side"] == "BUY" and all(float(x["low"]) > mid for x in after):
            alive.append(z)
        elif z["side"] == "SELL" and all(float(x["high"]) < mid for x in after):
            alive.append(z)
    return alive


def detect_sweeps(c15, levels_hi, levels_lo, window=20):
    out, n = [], len(c15)
    for k in range(max(0, n - window), n):
        h, l, cl = float(c15[k]["high"]), float(c15[k]["low"]), float(c15[k]["close"])
        for lv in levels_hi:
            if h > lv > cl:
                out.append({"dir": "SELL", "level": round(lv, 4), "bars_ago": n - 1 - k})
        for lv in levels_lo:
            if l < lv < cl:
                out.append({"dir": "BUY", "level": round(lv, 4), "bars_ago": n - 1 - k})
    return out


def session_label(now_utc):
    h = now_utc.hour
    if h < 7:
        return "ASIA"
    if h < 13:
        return "LONDON"
    return "NY" if h < 21 else "OFF"


def analyze_symbol(symbol):
    c1h_raw = fetch_candles(symbol, "1h", 300)
    c15_raw = fetch_candles(symbol, "15min", 500)
    if len(c1h_raw) < 60 or len(c15_raw) < 100:
        return {"symbol": symbol, "error": "データ不足"}
    RAW_15M[symbol] = c15_raw
    c1h, c15 = c1h_raw[:-1], c15_raw[:-1]
    c4h = resample_4h(c1h)
    price = float(c15_raw[-1]["close"])
    a15, a1h = wilder_atr(c15), wilder_atr(c1h)
    closes_1h = [float(x["close"]) for x in c1h]

    hi24 = max(float(x["high"]) for x in c1h[-24:])
    lo24 = min(float(x["low"]) for x in c1h[-24:])
    dates = sorted({parse_td_dt(x["datetime"]).date() for x in c1h})
    prev = [x for x in c1h if parse_td_dt(x["datetime"]).date() == dates[-2]] if len(dates) >= 2 else []
    pdh = max(float(x["high"]) for x in prev) if prev else hi24
    pdl = min(float(x["low"]) for x in prev) if prev else lo24
    asia = [x for x in c15 if parse_td_dt(x["datetime"]).date() == dates[-1] and parse_td_dt(x["datetime"]).hour < 7]
    asia_h = max(float(x["high"]) for x in asia) if asia else None
    asia_l = min(float(x["low"]) for x in asia) if asia else None

    hs15, ls15 = find_swings(c15, 3)
    hs1h, ls1h = find_swings(c1h, 3)
    liq_hi = [("15M高値", p) for _, p in hs15[-12:]] + [("1H高値", p) for _, p in hs1h[-8:]] + [("前日高値", pdh), ("24H高値", hi24)]
    liq_lo = [("15M安値", p) for _, p in ls15[-12:]] + [("1H安値", p) for _, p in ls1h[-8:]] + [("前日安値", pdl), ("24H安値", lo24)]
    if asia_h:
        liq_hi.append(("アジア高値", asia_h))
        liq_lo.append(("アジア安値", asia_l))
    old = len(c15) - 20
    sweeps = detect_sweeps(
        c15,
        [p for i, p in hs15 if i < old] + [pdh] + ([asia_h] if asia_h else []),
        [p for i, p in ls15 if i < old] + [pdl] + ([asia_l] if asia_l else []),
    )
    wick = []
    for x in c15[-20:]:
        rng = float(x["high"]) - float(x["low"])
        if rng > 0:
            wick.append((rng - abs(float(x["close"]) - float(x["open"]))) / rng)
    return {
        "symbol": symbol, "current_price": round(price, 4), "atr15": round(a15, 4), "atr1h": round(a1h, 4),
        "bias_1h": structure_bias(c1h), "bias_4h": structure_bias(c4h, 2),
        "rsi_1h": round(wilder_rsi(closes_1h), 1),
        "range_pos_24h": round((price - lo24) / max(hi24 - lo24, 1e-9), 2),
        "pdh": round(pdh, 4), "pdl": round(pdl, 4),
        "asia_h": round(asia_h, 4) if asia_h else None, "asia_l": round(asia_l, 4) if asia_l else None,
        "wick_ratio": round(sum(wick) / len(wick), 2) if wick else 0.5,
        "sweeps_last_5h": sweeps[-4:],
        "chg_4h_pct": round((closes_1h[-1] - closes_1h[-5]) / closes_1h[-5] * 100, 3),
        "_zones": find_zones(c15, a15), "_liq_hi": liq_hi, "_liq_lo": liq_lo,
        "_spread": get_spread_buffer(symbol), "_tol": 0.1 * a1h,
    }


def usd_score(ctx):
    parts = []
    for sym, sign in (("EUR/USD", -1), ("GBP/USD", -1), ("USD/JPY", 1)):
        if "chg_4h_pct" in ctx.get(sym, {}):
            parts.append(sign * ctx[sym]["chg_4h_pct"])
    return round(sum(parts) / len(parts), 3) if parts else 0.0


# ------------------------------------------------------------------ 候補セットアップ生成
def build_candidates(d, is_gold, usd, now_utc):
    if "error" in d:
        return []
    price, a15, a1h, sp = d["current_price"], d["atr15"], d["atr1h"], d["_spread"]
    buf = max((0.7 if is_gold else 0.5) * a15, (0.25 if is_gold else 0.2) * a1h)
    buf *= 1 + 0.5 * max(0.0, d["wick_ratio"] - 0.45)   # ヒゲが多い局面はSLを広げる
    zones, out = d["_zones"], []
    tag = d["symbol"].replace("/", "")
    for z in zones:
        side = z["side"]
        up = "up" if side == "BUY" else "down"
        b1 = d["bias_1h"]
        if b1 not in (up, "range"):
            continue
        score, why = 0, []
        if b1 == up:
            score += 1; why.append("1H構造一致")
        if is_gold and d["bias_4h"] == up:
            score += 1; why.append("4H構造一致")
        if (side == "BUY" and d["range_pos_24h"] < 0.5) or (side == "SELL" and d["range_pos_24h"] > 0.5):
            score += 1; why.append("割安/割高ゾーン")
        sweep_ok = any(s["dir"] == side for s in d["sweeps_last_5h"])
        if sweep_ok:
            score += 1; why.append("ストップ狩り後の反転")
        if any(o is not z and o["side"] == side and o["type"] != z["type"] and o["lo"] <= z["hi"] and o["hi"] >= z["lo"] for o in zones):
            score += 1; why.append("OB+FVG重複")
        if is_gold:
            if (side == "BUY" and usd <= -0.08) or (side == "SELL" and usd >= 0.08):
                score += 1; why.append("米ドル強弱一致")
            if session_label(now_utc) in ("LONDON", "NY"):
                score += 1; why.append("主要時間帯")
        if score < MIN_SCORE:
            continue
        b_ok = score >= (5 if is_gold else 4) and sweep_ok and b1 == up and (not is_gold or d["bias_4h"] == up)
        for grade, frac, reach, min_rr in (("A", 0.3, REACH_A, RR_A), ("B", 0.5, REACH_B, RR_B)):
            if grade == "B" and not b_ok:
                continue
            lo, hi = z["lo"], z["hi"]
            if side == "BUY":
                entry, sl, dist = hi - frac * (hi - lo), lo - buf, price - (hi - frac * (hi - lo))
                targets = sorted([(n, p) for n, p in d["_liq_hi"] if p > entry], key=lambda x: x[1])
            else:
                entry, sl, dist = lo + frac * (hi - lo), hi + buf, (lo + frac * (hi - lo)) - price
                targets = sorted([(n, p) for n, p in d["_liq_lo"] if p < entry], key=lambda x: -x[1])
            risk = abs(entry - sl)
            if dist < 0.15 * a15 or dist > MAX_ENTRY_DIST_ATR1H * a1h or risk <= 0 or risk > SL_MAX_ATR1H * a1h:
                continue
            pick = None
            for name, lv in targets:
                tp = lv - 0.15 * a15 if side == "BUY" else lv + 0.15 * a15
                reward = abs(tp - entry)
                if reward > reach * a1h:
                    break
                rr = (reward - sp) / (risk + sp)
                if rr >= min_rr:
                    pick = (name, tp, rr)
                    break
            if not pick:
                continue
            out.append({
                "id": f"{tag}_{side[0]}{grade}{len(out) + 1}", "symbol": d["symbol"], "direction": side,
                "grade": grade, "setup": z["type"], "entry": round(entry, 4), "sl": round(sl, 4),
                "tp": round(pick[1], 4), "tp_target": pick[0], "rr": round(pick[2], 2),
                "dist_atr1h": round(dist / a1h, 2), "score": score, "confluence": why,
                "bias_1h": b1, "bias_4h": d["bias_4h"], "atr15": a15, "atr1h": a1h,
            })
    out.sort(key=lambda x: (-x["score"], -x["rr"]))
    return out[:2]


# ------------------------------------------------------------------ 仮想トレード追跡（15分足を時系列再生）
def ensure_utc_fields(pos):
    if "opened_at_utc" not in pos:
        try:
            dt = datetime.datetime.strptime(pos["opened_at"].replace(" JST", ""), "%Y-%m-%d %H:%M").replace(tzinfo=JST)
        except Exception:
            dt = NOW_UTC
        pos["opened_at_utc"] = dt.astimezone(UTC).isoformat()
    pos.setdefault("last_checked", pos["opened_at_utc"])
    pos.setdefault("expire_hours", 4)


def simulate_position(pos, candles, now_utc, spread):
    """bid基準の足と仮定。同一足でTP/SL両方触れたらLOSS（保守的）"""
    ensure_utc_fields(pos)
    d = pos["direction"]
    entry, tp, sl = float(pos["entry_price"]), float(pos["tp"]), float(pos["sl"])
    risk = abs(entry - sl)
    opened = datetime.datetime.fromisoformat(pos["opened_at_utc"])
    last = datetime.datetime.fromisoformat(pos["last_checked"])
    status = pos.get("status", "PENDING")
    pos.setdefault("mae", 0.0)
    pos.setdefault("mfe", 0.0)

    def close(result, price, t1, reason=""):
        pnl = (price - entry) if d == "BUY" else (entry - price)
        done = result in ("WIN", "LOSS")
        pos.update({
            "status": "CLOSED" if done else "CANCELLED", "result": result,
            "close_price": round(price, 4), "pnl": round(pnl, 4),
            "pnl_r": round(pnl / risk, 2) if done and risk else 0.0,
            "mae_r": round(pos["mae"] / risk, 2) if risk else 0.0,
            "mfe_r": round(pos["mfe"] / risk, 2) if risk else 0.0,
            "closed_at": t1.astimezone(JST).strftime("%Y-%m-%d %H:%M JST"), "cancel_reason": reason,
        })
        return result

    for c in candles:
        t0 = parse_td_dt(c["datetime"])
        t1 = t0 + datetime.timedelta(minutes=15)
        if t1 <= last:
            continue
        if t1 > now_utc:
            break
        hi, lo = float(c["high"]), float(c["low"])
        pos["last_checked"] = t1.isoformat()
        if status == "PENDING":
            if d == "BUY":
                filled, tp_first = lo + spread <= entry, hi >= tp
            else:
                filled, tp_first = hi >= entry, lo + spread <= tp
            if filled:
                status = pos["status"] = "OPEN"
                pos["filled_at"] = t1.astimezone(JST).strftime("%Y-%m-%d %H:%M JST")
                if (lo <= sl) if d == "BUY" else (hi + spread >= sl):
                    return close("LOSS", sl, t1)
                continue
            if tp_first:
                return close("CANCELLED", entry, t1, "未約定のままTP水準に到達")
            if (t1 - opened).total_seconds() > float(pos["expire_hours"]) * 3600:
                return close("CANCELLED", entry, t1, "有効期限切れ")
            continue
        if d == "BUY":
            pos["mae"] = max(pos["mae"], entry - lo)
            pos["mfe"] = max(pos["mfe"], hi - entry)
            hit_sl, hit_tp = lo <= sl, hi >= tp
        else:
            pos["mae"] = max(pos["mae"], hi - entry)
            pos["mfe"] = max(pos["mfe"], entry - lo)
            hit_sl, hit_tp = hi + spread >= sl, lo + spread <= tp
        if hit_sl:
            return close("LOSS", sl, t1)
        if hit_tp:
            return close("WIN", tp, t1)
    return None


def cancel_pos(pos, reason):
    pos.update({"status": "CANCELLED", "result": "CANCELLED", "cancel_reason": reason,
                "closed_at": NOW_JST.strftime("%Y-%m-%d %H:%M JST"), "pnl": 0.0, "pnl_r": 0.0})


def jp_side(direction):
    return "買い" if direction == "BUY" else "売り"


def today_key():
    return NOW_JST.strftime("%Y-%m-%d")


def daily_bucket(trade_log):
    day = trade_log["daily"].setdefault(today_key(), {"signals": 0, "wins": 0, "losses": 0, "net_r": 0.0})
    for k in sorted(trade_log["daily"])[:-14]:
        del trade_log["daily"][k]
    return day


def settle_positions(trade_log, blocked):
    reports, closed_now, still = [], [], []
    for pos in trade_log["open_positions"]:
        sym = pos["symbol"]
        candles = RAW_15M.get(sym)
        if not candles:
            still.append(pos)
            continue
        was = pos.get("status", "PENDING")
        res = simulate_position(pos, candles, NOW_UTC, get_spread_buffer(sym))
        if was == "PENDING" and pos["status"] == "OPEN":
            reports.append(f"✅【約定】{sym} {jp_side(pos['direction'])}（{pos['entry_price']}）")
        if res in ("WIN", "LOSS"):
            closed_now.append(pos)
            trade_log["closed_history"].append(pos)
            b = daily_bucket(trade_log)
            b["wins" if res == "WIN" else "losses"] += 1
            b["net_r"] = round(b["net_r"] + pos.get("pnl_r", 0.0), 2)
        elif res == "CANCELLED":
            trade_log["cancelled_history"].append(pos)
            reports.append(f"⏹【取消】{sym} {jp_side(pos['direction'])} 指値：{pos.get('cancel_reason', '')}")
        elif pos["status"] == "PENDING" and sym in blocked:
            cancel_pos(pos, f"指標前: {blocked[sym]}")
            trade_log["cancelled_history"].append(pos)
            reports.append(f"⏹【取消】{sym} {jp_side(pos['direction'])} 指値：指標前のため（{blocked[sym]}）")
        else:
            cur = float(candles[-1]["close"])
            e = float(pos["entry_price"])
            pos["current_price"] = round(cur, 4)
            if pos["status"] == "OPEN":
                pos["unrealized_pnl"] = round((cur - e) if pos["direction"] == "BUY" else (e - cur), 4)
            still.append(pos)
    trade_log["open_positions"] = still
    trade_log["closed_history"] = trade_log["closed_history"][-500:]
    trade_log["cancelled_history"] = trade_log["cancelled_history"][-200:]
    return reports, closed_now


# ------------------------------------------------------------------ 統計・進化
def compute_stats(closed):
    def agg(rows):
        n = len(rows)
        w = sum(1 for r in rows if r.get("result") == "WIN")
        return {"n": n, "win": w, "winrate": round(w / n, 3) if n else None,
                "exp_R": round(sum(r.get("pnl_r", 0) for r in rows) / n, 3) if n else None}
    out = {"all": agg(closed), "gold": agg([r for r in closed if r["symbol"] == GOLD]), "by_grade": {}, "by_session": {}}
    for key, fn in (("by_grade", lambda r: r.get("features", {}).get("grade")),
                    ("by_session", lambda r: r.get("features", {}).get("session"))):
        g = {}
        for r in closed:
            g.setdefault(str(fn(r)), []).append(r)
        out[key] = {k: agg(v) for k, v in g.items()}
    return out


def maybe_add_rule(evo, tag, text, min_evidence=3, cap=6):
    if not text or evo["tag_counts"].get(tag, 0) < min_evidence:
        return False
    if any(r["text"] == text[:50] for r in evo["learned_rules"]):
        return False
    evo["learned_rules"].append({"tag": tag, "text": text[:50], "evidence": evo["tag_counts"][tag]})
    evo["learned_rules"] = evo["learned_rules"][-cap:]
    evo["gold_short_rules"] = BASE_RULES + [r["text"] for r in evo["learned_rules"]]
    return True


EVO_PROMPT = """あなたはトレード検証官です。決着した取引を、データだけに基づいて分析してください（推測で物語を作らない）。

# 敗因タグの定義（LOSSのとき必ず1つ選ぶ。WINは NONE）
TAG_1: 上位足と逆行、またはHTFの壁(前日高安等)に衝突
TAG_2: 指標・急変ニュースによるスパイク
TAG_3: 引きつけ不足（浅い位置で約定し、さらに逆行。mae_rが大きい）
TAG_4: SLが狭すぎ／ヒゲ狩り（SL幅が1H ATRに対し小さい等）
TAG_5: レンジ内のダマシ（bias_1hがrangeで方向感なし）

# 取引データ（pnl_r=損益R倍数 / mae_r=最大逆行R / mfe_r=最大含み益R）
<<TRADES>>

# ニュース
<<NEWS>>

# ルール
- mfe_rが1.0以上あったのに負けなら「利確/建値移動の問題」と明記する。
- proposed_ruleは「次回から機械的に判定できる条件」で45文字以内（例:「bias_4hが逆ならBUY禁止」）。精神論は禁止。
- 根拠が弱い/1件だけで一般化できない場合、proposed_ruleは空文字にする。

# 出力（JSONのみ）
{"results":[{"trade_index":0,"tag":"TAG_3","reason":"40文字以内","proposed_rule":""}]}"""


def auto_tag(pos):
    f = pos.get("features", {})
    if pos["result"] == "WIN":
        return "NONE"
    d = "up" if pos["direction"] == "BUY" else "down"
    if f.get("bias_1h") not in (d, None) and f.get("bias_1h") != "range":
        return "TAG_1"
    if f.get("bias_1h") == "range":
        return "TAG_5"
    if f.get("atr1h") and abs(float(pos["entry_price"]) - float(pos["sl"])) < 0.25 * f["atr1h"]:
        return "TAG_4"
    return "TAG_3"


def learn_from_closed(closed_now, evo, news):
    """決着トレードを1回のGemini呼び出しでまとめて分析。失敗時はルールベースのタグ付け"""
    if not closed_now:
        return
    rows = [{"trade_index": i, "symbol": p["symbol"], "dir": p["direction"], "entry": p["entry_price"],
             "sl": p["sl"], "tp": p["tp"], "result": p["result"], "pnl_r": p.get("pnl_r"),
             "mae_r": p.get("mae_r"), "mfe_r": p.get("mfe_r"), "filled_at": p.get("filled_at"),
             "closed_at": p.get("closed_at"), "features": p.get("features", {}), "reason": p.get("reason", "")}
            for i, p in enumerate(closed_now)]
    results = {}
    try:
        prompt = EVO_PROMPT.replace("<<TRADES>>", json.dumps(rows, ensure_ascii=False)).replace("<<NEWS>>", news)
        for r in generate_json(prompt, evo).get("results", []):
            results[int(r.get("trade_index", -1))] = r
    except Exception as e:
        log(f"[Evolution] ルールベースで代替: {e}")
    for i, p in enumerate(closed_now):
        r = results.get(i, {})
        tag = r.get("tag") or auto_tag(p)
        if p["result"] == "WIN":
            tag = "NONE"
        p["failure_tag"] = tag
        p["post_analysis"] = (r.get("reason") or ("目標到達" if p["result"] == "WIN" else "自動分類"))[:60]
        if tag in evo["tag_counts"]:
            evo["tag_counts"][tag] += 1
        if p["result"] == "LOSS":
            evo["last_evolution_note"] = r.get("proposed_rule") or evo["last_evolution_note"]
            maybe_add_rule(evo, tag, r.get("proposed_rule", ""))


def settlement_text(p):
    r = p.get("pnl_r", 0)
    if p["result"] == "WIN":
        return f"🎉【利確】{p['symbol']} {jp_side(p['direction'])} +{r}R\n・勝因：{p.get('post_analysis', '')}"
    return (f"💥【損切】{p['symbol']} {jp_side(p['direction'])} {r}R\n・敗因：{p.get('post_analysis', '')}"
            f"\n・タグ：{p.get('failure_tag', '')}")


# ------------------------------------------------------------------ メイン分析プロンプト
MAIN_PROMPT = """あなたは機関投資家レベルのデイトレーダーです（SMC/MSNR・ATRリスク管理・期待値思考）。
現在 <<NOW>> JST / セッション: <<SESSION>> / 米ドル強弱スコア: <<USD>>（+はドル高、-はドル安）

# 役割
Pythonが計算した【候補セットアップ】から、実行する価値のあるものだけを選ぶ。
Entry/SL/TPは確定済み。自分で作る・変更することは禁止。返すのはcandidate_idだけ。
見送りは正当。ただし条件の揃った候補を理由なく捨てるのも機会損失。

# 候補の2タイプ
- grade A（堅実型, RR1.5〜）: 手前の流動性を狙う高勝率型。1日3回前後の利確を積む主力。
- grade B（大物狙い, RR2.8〜）: 上位足が揃いストップ狩り後の反転のみ。1日0〜1回で良い。

# 確認手順（候補ごと）
1. 構造: bias_1h/bias_4hが方向と一致するか。GOLDは4H一致を最優先。
2. 位置: 買いは割安(range_pos<0.5)、売りは割高(>0.5)。逆なら見送り寄り。
3. 流動性: confluenceに「ストップ狩り後の反転」があれば質が高い。
4. ゾーン質: OB+FVG重複 > 単独。dist_atr1hが大きいほど約定しにくい。
5. GOLD追加: 米ドル強弱と逆行する候補、ASIA/OFF時間帯は信頼度を1下げる。ヒゲ狩りが多い(wick_ratio高)ので、SLは確定値を絶対に動かさない。
6. 同一銘柄は1つ。全体で最大2件。confidenceは1〜5。3未満は出さない。5はscore5以上かつストップ狩り後のみ。
7. 本日の実績が悪い(損失が続いている)ときは、grade Bと信頼度4未満を見送る。

# 入力
## 候補セットアップ
<<CANDIDATES>>
## 銘柄コンテキスト
<<CONTEXT>>
## ニュース
<<NEWS>>
## 保有・待機中
<<POSITIONS>>
## 本日の実績 / 過去統計（nが小さいうちは参考程度。n<20で結論を出さない）
<<DAILY>>
<<STATS>>
## 守るべきルール
<<RULES>>

# 出力（JSONのみ）
{"decisions":[{"candidate_id":"...","confidence":4,"reason":"30文字以内・専門用語を避けて"}],
 "market_summary":"全体の地合い/見送り理由を40文字以内"}
全て不適切なら decisions を空配列にする。"""


def strip_internal(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def choose_with_llm(cands, ctx, usd, trade_log, evo, news):
    prompt = (MAIN_PROMPT
              .replace("<<NOW>>", NOW_JST.strftime("%m/%d %H:%M"))
              .replace("<<SESSION>>", session_label(NOW_UTC))
              .replace("<<USD>>", str(usd))
              .replace("<<CANDIDATES>>", json.dumps(cands, ensure_ascii=False))
              .replace("<<CONTEXT>>", json.dumps({s: strip_internal(c) for s, c in ctx.items() if "error" not in c}, ensure_ascii=False))
              .replace("<<NEWS>>", news)
              .replace("<<POSITIONS>>", json.dumps([{k: p[k] for k in ("symbol", "direction", "entry_price", "status")} for p in trade_log["open_positions"]], ensure_ascii=False))
              .replace("<<DAILY>>", json.dumps(trade_log["daily"].get(today_key(), {}), ensure_ascii=False))
              .replace("<<STATS>>", json.dumps(compute_stats(trade_log["closed_history"]), ensure_ascii=False))
              .replace("<<RULES>>", json.dumps(evo["gold_short_rules"], ensure_ascii=False)))
    return generate_json(prompt, evo)


def rule_based_choice(cands):
    """Gemini上限・障害時の代替: 最高スコアのgrade Aを1件だけ採用"""
    for c in cands:
        need = 4 if c["symbol"] == GOLD else 3
        if c["grade"] == "A" and c["score"] >= need:
            return {"decisions": [{"candidate_id": c["id"], "confidence": 3, "reason": "ルール判定: " + "・".join(c["confluence"][:2])}],
                    "market_summary": "ルールベース判定"}
    return {"decisions": [], "market_summary": "条件の揃う候補なし"}


def register_signals(decisions, cands, trade_log, usd):
    cmap = {c["id"]: c for c in cands}
    active = {p["symbol"] for p in trade_log["open_positions"]}
    day = daily_bucket(trade_log)
    accepted = []
    for dec in decisions.get("decisions", []):
        c = cmap.get(dec.get("candidate_id"))
        try:
            conf = int(dec.get("confidence", 0))
        except Exception:
            conf = 0
        if (not c or c["symbol"] in active or conf < 3 or len(trade_log["open_positions"]) >= MAX_ACTIVE_POSITIONS
                or day["signals"] >= MAX_SIGNALS_PER_DAY):
            continue
        trade_log["open_positions"].append({
            "symbol": c["symbol"], "direction": c["direction"], "entry_price": c["entry"], "tp": c["tp"],
            "sl": c["sl"], "rr_ratio": c["rr"], "status": "PENDING", "reason": str(dec.get("reason", ""))[:60],
            "opened_at": NOW_JST.strftime("%Y-%m-%d %H:%M JST"), "opened_at_utc": NOW_UTC.isoformat(),
            "last_checked": NOW_UTC.isoformat(), "expire_hours": EXPIRE_HOURS[c["grade"]],
            "features": {"grade": c["grade"], "setup": c["setup"], "score": c["score"], "confluence": c["confluence"],
                         "bias_1h": c["bias_1h"], "bias_4h": c["bias_4h"], "session": session_label(NOW_UTC),
                         "usd_score": usd, "atr15": c["atr15"], "atr1h": c["atr1h"], "tp_target": c["tp_target"],
                         "confidence": conf},
        })
        active.add(c["symbol"])
        day["signals"] += 1
        accepted.append((c, dec))
    return accepted


def signal_text(accepted, cur_prices):
    lines = [f"🧙‍♂️ AIサイン {NOW_JST.strftime('%m/%d %H:%M')}"]
    for c, dec in accepted:
        icon = "👑" if c["symbol"] == GOLD else "🎯"
        kind = "堅実型" if c["grade"] == "A" else "大物狙い"
        lines.append(
            f"\n{icon} {c['symbol']} {jp_side(c['direction'])}指値【{kind}】\n"
            f"・指値 {c['entry']}（現在 {cur_prices.get(c['symbol'], '-')}）\n"
            f"・利確 {c['tp']} ／ 損切 {c['sl']}（RR 1:{c['rr']}）\n"
            f"・理由：{dec.get('reason', '')}\n"
            f"・有効：{EXPIRE_HOURS[c['grade']]}時間以内に届かなければ取消")
    return "\n".join(lines)


# ------------------------------------------------------------------ LINE
def send_line(text):
    if DRY_RUN or not LINE_CHANNEL_ACCESS_TOKEN or not LINE_USER_ID:
        log("[LINE Skip]\n" + text)
        return
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}"}
    for i in range(0, len(text), 4500):
        payload = json.dumps({"to": LINE_USER_ID, "messages": [{"type": "text", "text": text[i:i + 4500]}]}).encode("utf-8")
        try:
            urllib.request.urlopen(
                urllib.request.Request("https://api.line.me/v2/bot/message/push", data=payload, headers=headers, method="POST"),
                timeout=15,
            )
            log("[LINE Sent] 送信成功")
        except Exception as e:
            log(f"[LINE Error] {e}")


# ------------------------------------------------------------------ 定時サマリー（Gemini不使用）
def summary_text(trade_log, ctx, usd, label):
    day = trade_log["daily"].get(today_key(), {"signals": 0, "wins": 0, "losses": 0, "net_r": 0.0})
    g = ctx.get(GOLD, {})
    lines = [f"🧙‍♂️ {label}サマリー {NOW_JST.strftime('%m/%d %H:%M')}",
             f"\n■ 本日：{day['wins']}勝{day['losses']}敗 / 累計 {day['net_r']:+}R / サイン{day['signals']}件"]
    if g and "error" not in g:
        trend = {"up": "上向き", "down": "下向き", "range": "横ばい"}
        lines += [f"\n■ GOLD {g['current_price']}",
                  f"・1時間足 {trend[g['bias_1h']]} / 4時間足 {trend[g['bias_4h']]}",
                  f"・ドル {'高' if usd >= 0.08 else '安' if usd <= -0.08 else '中立'}（スコア{usd:+}）",
                  f"・意識される価格：前日高値 {g['pdh']} / 前日安値 {g['pdl']}"]
    act = trade_log["open_positions"]
    lines.append(f"\n■ 保有・待機中：{len(act)}件")
    for p in act:
        lines.append(f"・{p['symbol']} {jp_side(p['direction'])} {p['entry_price']}（{'保有中' if p['status'] == 'OPEN' else '待機'}）")
    return "\n".join(lines)


# ------------------------------------------------------------------ 平日処理
def is_market_closed(now_utc):
    wd, h = now_utc.weekday(), now_utc.hour
    return wd == 5 or (wd == 4 and h >= 22) or (wd == 6 and h < 22)


def run_weekday(trade_log, evo):
    ctx = {}
    for sym in [GOLD] + SUB_PAIRS:
        ctx[sym] = analyze_symbol(sym)
        log(f"[Data] {sym}: {'OK' if 'error' not in ctx[sym] else ctx[sym]['error']}")
    usd = usd_score(ctx)
    events = fetch_calendar()
    blocked = blocked_symbols(events, NOW_UTC)

    reports, closed_now = settle_positions(trade_log, blocked)
    need_news = bool(closed_now)

    candidates = []
    day = daily_bucket(trade_log)
    friday_late = NOW_UTC.weekday() == 4 and NOW_UTC.hour >= 15
    can_signal = (day["signals"] < MAX_SIGNALS_PER_DAY and day["net_r"] > DAILY_LOSS_STOP_R
                  and len(trade_log["open_positions"]) < MAX_ACTIVE_POSITIONS and not friday_late)
    if friday_late:
        for p in list(trade_log["open_positions"]):
            if p["status"] == "PENDING":
                cancel_pos(p, "週末前の整理")
                trade_log["cancelled_history"].append(p)
                trade_log["open_positions"].remove(p)
                reports.append(f"⏹【取消】{p['symbol']} 指値：週末前の整理")
    if can_signal:
        active = {p["symbol"] for p in trade_log["open_positions"]}
        for sym, d in ctx.items():
            if sym in blocked or sym in active:
                continue
            candidates += build_candidates(d, sym == GOLD, usd, NOW_UTC)
        candidates.sort(key=lambda c: (c["symbol"] != GOLD, -c["score"], -c["rr"]))
        candidates = candidates[:6]
        log(f"[Candidates] {len(candidates)}件 / blocked={list(blocked)}")
        need_news = need_news or bool(candidates)

    news = fetch_news(["ゴールド 金価格 相場", "ドル円 為替 FRB"], 2) if need_news else "特になし"
    learn_from_closed(closed_now, evo, news)
    reports += [settlement_text(p) for p in closed_now]

    accepted = []
    if candidates:
        try:
            decisions = choose_with_llm(candidates, ctx, usd, trade_log, evo, news)
        except Exception as e:
            log(f"[LLM] ルールベースで代替: {e}")
            decisions = rule_based_choice(candidates)
        accepted = register_signals(decisions, candidates, trade_log, usd)

    msgs = []
    if reports:
        msgs.append("\n\n".join(reports))
    if accepted:
        msgs.append(signal_text(accepted, {s: c.get("current_price") for s, c in ctx.items()}))
    hr = NOW_JST.hour
    key = f"{today_key()}-{'am' if hr in (9, 10) else 'pm'}"
    if hr in (9, 10, 22, 23) and evo["last_summary_key"] != key:
        evo["last_summary_key"] = key
        msgs.append(summary_text(trade_log, ctx, usd, "朝の" if hr in (9, 10) else "夜の"))
    if msgs:
        send_line("\n\n━━━━━━━━\n\n".join(msgs))
    else:
        log("[Skip] 通知対象なし")


# ------------------------------------------------------------------ 週末研究
STUDY_PROMPT = """あなたは週末レビュー担当のストラテジストです。来週のGOLD・為替の戦略を、与えられたデータだけから作ります。

# データ
- 戦績統計: <<STATS>>
- 直近GOLD取引（features/pnl_r/mae_r/mfe_r付き）: <<GOLD_TRADES>>
- GOLD日足レベル: <<LEVELS>>
- 来週ニュース: <<NEWS>>
- 来週の重要指標: <<CALENDAR>>

# 方針
- 勝率・期待値(exp_R)をgrade別/時間帯別に比べ、勝てている条件と負けている条件を数字で指摘する（n<20は『サンプル不足』と明記）。
- GOLDの強気/弱気シナリオを「どの価格を終値で超える/割るか」「狙う反応位置」で書く。予言はしない。
- 指標前後（FOMC/NFP/CPI）の扱いを明記する。

# 出力（JSONのみ）
{"outlook":"60文字以内","bull_scenario":"80文字以内","bear_scenario":"80文字以内",
 "keep_doing":["数字根拠つき 最大2件"],"stop_doing":["数字根拠つき 最大2件"],
 "rule_proposals":[{"tag":"TAG_x","rule":"機械判定できる条件 45文字以内"}],
 "line_report":"スマホで30秒。箇条書き6行以内の日本語"}"""


def run_weekend(trade_log, evo, manual):
    wd, h = NOW_UTC.weekday(), NOW_UTC.hour
    key = f"{wd}-{NOW_UTC.strftime('%Y-%m-%d')}"
    if not manual and not (wd in (5, 6) and h in (12, 13, 14)):
        log("[Weekend] 報告時間外のため待機")
        return
    if not manual and evo["last_weekend_key"] == key:
        log("[Weekend] 本日分は送信済み")
        return
    daily = fetch_candles(GOLD, "1day", 10)
    levels = {}
    if daily:
        wk = daily[-5:]
        last = float(daily[-1]["close"])
        levels = {"last_close": last, "week_high": max(float(x["high"]) for x in wk),
                  "week_low": min(float(x["low"]) for x in wk), "round_50_near": round(last / 50) * 50}
    closed = trade_log["closed_history"]
    gold_tr = [{k: p.get(k) for k in ("direction", "entry_price", "result", "pnl_r", "mae_r", "mfe_r", "features", "failure_tag")}
               for p in closed if p["symbol"] == GOLD][-10:]
    news = fetch_news(["ゴールド 金相場 来週 予想", "ドル円 来週 見通し", "FRB 金利 見通し"], 3)
    cal = [f"{e.get('country')} {e.get('title')} {e.get('date')}" for e in fetch_calendar() if e.get("impact") == "High"][:12]
    stats = compute_stats(closed)
    prompt = (STUDY_PROMPT.replace("<<STATS>>", json.dumps(stats, ensure_ascii=False))
              .replace("<<GOLD_TRADES>>", json.dumps(gold_tr, ensure_ascii=False))
              .replace("<<LEVELS>>", json.dumps(levels, ensure_ascii=False))
              .replace("<<NEWS>>", news).replace("<<CALENDAR>>", "\n".join(cal) or "なし"))
    try:
        r = generate_json(prompt, evo)
        evo["weekend_market_outlook"] = str(r.get("outlook", ""))[:80]
        evo["alchemist_new_formula"] = str(r.get("bull_scenario", ""))[:90]
        for p in r.get("rule_proposals", []):
            maybe_add_rule(evo, p.get("tag", ""), p.get("rule", ""))
        text = f"🧙‍♂️ 週末研究レポート {NOW_JST.strftime('%m/%d')}\n\n{r.get('line_report', '')}\n\n" \
               f"🔼 強気：{r.get('bull_scenario', '')}\n🔽 弱気：{r.get('bear_scenario', '')}"
    except Exception as e:
        log(f"[Weekend] Python集計のみで代替: {e}")
        a = stats["all"]
        text = (f"🧙‍♂️ 週末研究レポート {NOW_JST.strftime('%m/%d')}\n・全体 {a['n']}戦 勝率 {a['winrate']} 期待値 {a['exp_R']}R\n"
                f"・GOLD {stats['gold']['n']}戦 勝率 {stats['gold']['winrate']}\n・来週の指標: {len(cal)}件（高影響）")
    evo["last_weekend_study"] = NOW_JST.strftime("%Y-%m-%d %H:%M JST")
    evo["last_weekend_key"] = key
    send_line(text)


# ------------------------------------------------------------------ エントリポイント
def main():
    trade_log = load_json(TRADE_LOG_FILE, DEFAULT_LOG)
    evo = load_json(EVOLUTION_FILE, DEFAULT_EVO)
    manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    try:
        if is_market_closed(NOW_UTC):
            log("[Mode] 休場: 週末研究")
            run_weekend(trade_log, evo, manual)
        else:
            log("[Mode] 平日分析")
            run_weekday(trade_log, evo)
    finally:
        save_json(TRADE_LOG_FILE, trade_log)
        save_json(EVOLUTION_FILE, evo)


if __name__ == "__main__":
    main()
