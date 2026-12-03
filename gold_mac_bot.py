import os
import json
import time
import math
import datetime
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from google import genai

# ==============================================================================
# 環境変数（GitHub Secrets に設定）
# ==============================================================================
TWELVE_DATA_API_KEY = os.environ.get("TWELVE_DATA_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LINE_CHANNEL_ACCESS_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")
LINE_USER_ID = os.environ.get("LINE_USER_ID", "")

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_CANDIDATES = [
    "gemini-omni-flash-preview",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
]

JST = datetime.timezone(datetime.timedelta(hours=9))
NOW_JST = datetime.datetime.now(JST)
NOW_UTC = datetime.datetime.now(datetime.timezone.utc)

GOLD_SYMBOL = "XAU/USD"
SUB_PAIRS = ["USD/JPY", "EUR/USD", "GBP/JPY", "GBP/USD", "EUR/JPY", "AUD/USD"]

TRADE_LOG_FILE = "trade_log.json"
EVOLUTION_FILE = "ai_evolution.json"


# ==============================================================================
# スプレッド誤差補正・時間帯判定
# ==============================================================================
def get_spread_buffer(symbol):
    if "XAU" in symbol:
        return 0.35
    if "JPY" in symbol:
        return 0.03
    return 0.0003


def is_night_quiet_hours(now_jst):
    """日本時間 深夜03:00〜朝06:59 は通知・新規エントリー完全停止"""
    return 3 <= now_jst.hour < 7


def is_weekend_closed(now_jst):
    """土曜朝07:00〜月曜朝06:59 JST を土日休場（アルケミスト研究期間）と判定"""
    wd = now_jst.weekday()
    hr = now_jst.hour
    if wd == 5 and hr >= 7:
        return True
    if wd == 6:
        return True
    if wd == 0 and hr < 7:
        return True
    return False


def get_market_session_info(now_jst):
    hr = now_jst.hour
    if 7 <= hr < 15:
        return {
            "session": "東京・アジア時間（07:00〜15:00 JST）",
            "advice": "実需中心の押し目・戻り目狙い。高値・安値への飛び乗りを避け、15M EMA20〜50およびMSNR節目付近の引きつけ指値を優先。",
        }
    elif 15 <= hr < 21:
        return {
            "session": "欧州・ロンドン市場時間（15:00〜21:00 JST）",
            "advice": "大口機関投資家が参入し東京時間の流動性スイープ（ストップ狩り）後に本命トレンドが出やすい時間帯。SMCのオーダーブロック反発を狙う。",
        }
    else:
        return {
            "session": "NY市場ゴールデンタイム（21:00〜02:59 JST）",
            "advice": "1日で最も出来高と値幅が出る時間帯。4H・1Hトレンドとドル強弱が一致した方向への順張りで確実に値幅を抜く。",
        }


# ==============================================================================
# Gemini 呼び出し（利用可能モデル自動探索・429レート制限時の自動切替付き）
# ==============================================================================
def get_available_models():
    candidates = []
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            if (
                ("flash" in name or "pro" in name)
                and "image" not in name
                and "tts" not in name
                and "audio" not in name
                and "embedding" not in name
            ):
                candidates.append(name)
    except Exception:
        pass
    ordered = [m for m in MODEL_CANDIDATES if m in candidates]
    for m in candidates:
        if m not in ordered:
            ordered.append(m)
    return ordered if ordered else MODEL_CANDIDATES


def generate_with_retry(prompt, retries=2):
    for model_name in get_available_models():
        for attempt in range(retries):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return resp.text.strip()
            except Exception as e:
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    break
                elif "PerDay" in err_str:
                    break
                elif "429" in err_str and attempt < retries - 1:
                    time.sleep(65)
                else:
                    break
    raise RuntimeError("利用可能なすべてのGeminiモデルの無料枠上限に達しました。")


# ==============================================================================
# 1. JSON データ読み書き
# ==============================================================================
def load_json(path, default_data):
    if not os.path.exists(path):
        save_json(path, default_data)
        return default_data
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ==============================================================================
# 2. マルチインジケーター（EMA・RSI・MACD・ボリンジャーバンド・ATR）計算
# ==============================================================================
def calc_ema(closes, period):
    if len(closes) < period:
        return closes[-1] if closes else 0.0
    k = 2 / (period + 1)
    ema = sum(closes[:period]) / period
    for price in closes[period:]:
        ema = price * k + ema * (1 - k)
    return ema


def calc_rsi(closes, period=14):
    if len(closes) <= period:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def calc_macd(closes):
    if len(closes) < 26:
        return {"macd": 0.0, "signal": 0.0, "histogram": 0.0}
    ema12 = calc_ema(closes, 12)
    ema26 = calc_ema(closes, 26)
    macd_line = ema12 - ema26
    # 直近9本分のMACD近似からシグナル算出
    macd_series = []
    for i in range(max(26, len(closes) - 9), len(closes) + 1):
        sub = closes[:i]
        macd_series.append(calc_ema(sub, 12) - calc_ema(sub, 26))
    signal_line = calc_ema(macd_series, min(9, len(macd_series)))
    return {
        "macd": round(macd_line, 4),
        "signal": round(signal_line, 4),
        "histogram": round(macd_line - signal_line, 4),
    }


def calc_bollinger(closes, period=20, num_std=2.0):
    if len(closes) < period:
        p = closes[-1] if closes else 0.0
        return {"upper": p, "middle": p, "lower": p}
    window = closes[-period:]
    mean = sum(window) / period
    variance = sum((x - mean) ** 2 for x in window) / period
    std = math.sqrt(variance)
    return {
        "upper": round(mean + num_std * std, 4),
        "middle": round(mean, 4),
        "lower": round(mean - num_std * std, 4),
    }


def calc_atr(candles, period=14):
    if len(candles) <= period:
        return 0.0
    trs = []
    for i in range(1, len(candles)):
        h = float(candles[i]["high"])
        l = float(candles[i]["low"])
        pc = float(candles[i - 1]["close"])
        tr = max(h - l, abs(h - pc), abs(l - pc))
        trs.append(tr)
    return sum(trs[-period:]) / period


def fetch_candles(symbol, interval, outputsize=60):
    url = (
        f"https://api.twelvedata.com/time_series?"
        f"symbol={urllib.parse.quote(symbol)}&interval={interval}"
        f"&outputsize={outputsize}&apikey={TWELVE_DATA_API_KEY}"
    )
    for attempt in range(2):
        try:
            req = urllib.request.urlopen(url, timeout=15)
            data = json.loads(req.read().decode("utf-8"))
            if "values" in data:
                return list(reversed(data["values"]))
            if data.get("code") == 429 and attempt == 0:
                time.sleep(62)
        except Exception as e:
            print(f"[Error] fetch_candles {symbol} {interval}: {e}")
    return []


def analyze_symbol_market(symbol, is_vip=False):
    c_4h = fetch_candles(symbol, "4h", 40) if is_vip else []
    if is_vip:
        time.sleep(8)
    c_1h = fetch_candles(symbol, "1h", 60)
    time.sleep(8)
    c_15m = fetch_candles(symbol, "15min", 60)
    time.sleep(8)
    c_5m = fetch_candles(symbol, "5min", 40) if is_vip else []
    if is_vip:
        time.sleep(8)

    if not c_1h or not c_15m:
        return {"symbol": symbol, "error": "データ取得失敗"}

    closes_1h = [float(x["close"]) for x in c_1h]
    highs_1h = [float(x["high"]) for x in c_1h]
    lows_1h = [float(x["low"]) for x in c_1h]

    closes_15m = [float(x["close"]) for x in c_15m]
    highs_15m = [float(x["high"]) for x in c_15m]
    lows_15m = [float(x["low"]) for x in c_15m]
    current_price = closes_15m[-1]

    recent_1h_high = max(highs_15m[-4:]) if len(highs_15m) >= 4 else max(highs_15m)
    recent_1h_low = min(lows_15m[-4:]) if len(lows_15m) >= 4 else min(lows_15m)

    recent_24h_high = max(highs_1h[-24:]) if len(highs_1h) >= 24 else max(highs_1h)
    recent_24h_low = min(lows_1h[-24:]) if len(lows_1h) >= 24 else min(lows_1h)
    swing_6h_high = max(highs_1h[-6:])
    swing_6h_low = min(lows_1h[-6:])

    swing_3h_high = max(highs_15m[-12:]) if len(highs_15m) >= 12 else max(highs_15m)
    swing_3h_low = min(lows_15m[-12:]) if len(lows_15m) >= 12 else min(lows_15m)

    step = 10.0 if "XAU" in symbol else (0.5 if "JPY" in symbol else 0.005)
    upper_round = math.ceil(current_price / step) * step
    lower_round = math.floor(current_price / step) * step

    ema20_1h = calc_ema(closes_1h, 20)
    ema50_1h = calc_ema(closes_1h, 50)
    rsi_1h = calc_rsi(closes_1h, 14)
    atr_1h = calc_atr(c_1h, 14)
    change_1h_pct = ((closes_1h[-1] - closes_1h[-2]) / closes_1h[-2] * 100) if len(closes_1h) >= 2 else 0.0

    ema20_15m = calc_ema(closes_15m, 20)
    ema50_15m = calc_ema(closes_15m, 50)
    rsi_15m = calc_rsi(closes_15m, 14)
    atr_15m = calc_atr(c_15m, 14)

    result = {
        "symbol": symbol,
        "current_price": round(current_price, 4),
        "spread_buffer": get_spread_buffer(symbol),
        "recent_1h_high": round(recent_1h_high, 4),
        "recent_1h_low": round(recent_1h_low, 4),
        "change_1h_percent": round(change_1h_pct, 3),
        "1H": {
            "trend": "上昇" if ema20_1h > ema50_1h else "下降",
            "ema20": round(ema20_1h, 4),
            "ema50": round(ema50_1h, 4),
            "rsi": round(rsi_1h, 1),
            "macd": calc_macd(closes_1h),
            "bollinger": calc_bollinger(closes_1h),
            "atr": round(atr_1h, 4),
        },
        "15M": {
            "trend": "上昇" if ema20_15m > ema50_15m else "下降",
            "ema20": round(ema20_15m, 4),
            "ema50": round(ema50_15m, 4),
            "rsi": round(rsi_15m, 1),
            "macd": calc_macd(closes_15m),
            "bollinger": calc_bollinger(closes_15m),
            "atr": round(atr_15m, 4),
            "swing_3h_high": round(swing_3h_high, 4),
            "swing_3h_low": round(swing_3h_low, 4),
            "optimal_pullback_zone": [round(min(ema20_15m, ema50_15m), 4), round(max(ema20_15m, ema50_15m), 4)],
            "last_3_candles": [
                {"t": x["datetime"], "o": x["open"], "h": x["high"], "l": x["low"], "c": x["close"]}
                for x in c_15m[-3:]
            ],
        },
        "walls_and_levels": {
            "24h_high": round(recent_24h_high, 4),
            "24h_low": round(recent_24h_low, 4),
            "6h_high": round(swing_6h_high, 4),
            "6h_low": round(swing_6h_low, 4),
            "upper_round_number": round(upper_round, 4),
            "lower_round_number": round(lower_round, 4),
            "dist_to_24h_high": round(recent_24h_high - current_price, 4),
            "dist_to_24h_low": round(current_price - recent_24h_low, 4),
        },
    }

    if c_4h:
        closes_4h = [float(x["close"]) for x in c_4h]
        ema20_4h = calc_ema(closes_4h, 20)
        ema50_4h = calc_ema(closes_4h, 50)
        result["4H"] = {
            "trend": "上昇" if ema20_4h > ema50_4h else "下降",
            "ema20": round(ema20_4h, 4),
            "ema50": round(ema50_4h, 4),
            "rsi": round(calc_rsi(closes_4h, 14), 1),
            "macd": calc_macd(closes_4h),
        }

    if c_5m:
        closes_5m = [float(x["close"]) for x in c_5m]
        result["5M"] = {
            "ema20": round(calc_ema(closes_5m, 20), 4),
            "rsi": round(calc_rsi(closes_5m, 14), 1),
            "last_4_candles": [
                {"t": x["datetime"], "o": x["open"], "h": x["high"], "l": x["low"], "c": x["close"]}
                for x in c_5m[-4:]
            ],
        }
    return result


# ==============================================================================
# 3. 米ドル強弱・ニュース・経済指標ロック
# ==============================================================================
def calc_usd_strength_index(fx_data_list):
    usdjpy_chg = 0.0
    eurusd_chg = 0.0
    for item in fx_data_list:
        if item.get("symbol") == "USD/JPY":
            usdjpy_chg = item.get("change_1h_percent", 0.0)
        elif item.get("symbol") == "EUR/USD":
            eurusd_chg = item.get("change_1h_percent", 0.0)

    usd_score = round((usdjpy_chg - eurusd_chg) / 2.0, 3)
    if usd_score >= 0.12:
        bias = "米ドル全面高（GOLDには逆風・売り優位）"
    elif usd_score <= -0.12:
        bias = "米ドル全面安（GOLDには強い追い風・買い優位）"
    else:
        bias = "米ドル方向感中立"

    return {"usd_strength_score_1h": usd_score, "gold_impact": bias}


def fetch_google_news(queries, limit_per_query=4):
    headlines = []
    for q in queries:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=ja&gl=JP&ceid=JP:ja"
        try:
            req = urllib.request.urlopen(url, timeout=10)
            root = ET.fromstring(req.read())
            for item in root.findall(".//item")[:limit_per_query]:
                headlines.append(f"- {item.findtext('title', '')}")
        except Exception:
            pass
    return "\n".join(headlines) if headlines else "最新ニュース取得なし"


def fetch_economic_calendar_and_lock():
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    lock_active = False
    lock_reason = ""
    high_events = []

    try:
        req = urllib.request.urlopen(url, timeout=10)
        events = json.loads(req.read().decode("utf-8"))
        for ev in events:
            impact = ev.get("impact", "")
            country = ev.get("country", "")
            date_str = ev.get("date", "")
            if impact in ["High", "Medium"] and country in ["USD", "JPY", "EUR", "GBP", "AUD"]:
                high_events.append(f"- [{country}] {ev.get('title')} ({date_str}) [{impact}]")
            if impact == "High" and country in ["USD", "JPY", "EUR"] and date_str:
                try:
                    ev_dt = datetime.datetime.fromisoformat(date_str)
                    diff_min = (ev_dt - NOW_UTC).total_seconds() / 60.0
                    if -15.0 <= diff_min <= 35.0:
                        lock_active = True
                        lock_reason = f"⚠️【重要指標ロック】[{country}] {ev.get('title')} 発表前後のため新規見送り"
                except Exception:
                    pass
    except Exception:
        pass

    return "\n".join(high_events[:20]), lock_active, lock_reason


# ==============================================================================
# 4. 注文約定（PENDING→OPEN）＆ 勝敗確定（TP/SL到達）＆ 敗因自己進化学習
# ==============================================================================
def check_positions_and_evolve(trade_log, evolution_data, market_snapshots, news_summary):
    open_positions = trade_log.get("open_positions", [])
    closed_history = trade_log.get("closed_history", [])
    still_active = []
    newly_closed = []
    event_notices = []

    for pos in open_positions:
        sym = pos["symbol"]
        snap = market_snapshots.get(sym)
        if not snap or "current_price" not in snap:
            still_active.append(pos)
            continue

        cur = float(snap["current_price"])
        high_1h = float(snap.get("recent_1h_high", cur))
        low_1h = float(snap.get("recent_1h_low", cur))
        spread = get_spread_buffer(sym)

        direction = pos["direction"]
        tp = float(pos["tp"])
        sl = float(pos["sl"])
        entry = float(pos["entry_price"])
        status = pos.get("status", "OPEN")

        if status == "PENDING":
            filled = False
            if direction == "BUY" and (low_1h <= entry or cur <= entry):
                filled = True
            elif direction == "SELL" and (high_1h >= entry or cur >= entry):
                filled = True

            if filled:
                pos["status"] = "OPEN"
                pos["filled_at"] = NOW_JST.strftime("%Y-%m-%d %H:%M JST")
                status = "OPEN"
                event_notices.append(f"✅【注文約定】{sym} ({direction}) が指値 {entry} に到達しエントリー成立しました。")
            else:
                try:
                    opened_dt = datetime.datetime.strptime(pos["opened_at"].replace(" JST", ""), "%Y-%m-%d %H:%M").replace(tzinfo=JST)
                    elapsed_min = (NOW_JST - opened_dt).total_seconds() / 60.0
                except Exception:
                    elapsed_min = 0
                if elapsed_min > 75:
                    continue
                pos["current_price"] = round(cur, 4)
                still_active.append(pos)
                continue

        result = None
        close_price = cur

        if direction == "BUY":
            if (high_1h - spread) >= tp or (cur - spread) >= tp:
                result = "WIN"
                close_price = tp
            elif low_1h <= sl or cur <= sl:
                result = "LOSS"
                close_price = sl
        elif direction == "SELL":
            if (low_1h + spread) <= tp or (cur + spread) <= tp:
                result = "WIN"
                close_price = tp
            elif (high_1h + spread) >= sl or (cur + spread) >= sl:
                result = "LOSS"
                close_price = sl

        if result:
            pnl = (close_price - entry) if direction == "BUY" else (entry - close_price)
            pos["status"] = "CLOSED"
            pos["result"] = result
            pos["close_price"] = round(close_price, 4)
            pos["pnl"] = round(pnl, 4)
            pos["closed_at"] = NOW_JST.strftime("%Y-%m-%d %H:%M JST")
            newly_closed.append(pos)
            closed_history.append(pos)
        else:
            unrealized = (cur - entry) if direction == "BUY" else (entry - cur)
            target_dist = abs(tp - entry)
            progress_pct = round((unrealized / target_dist) * 100, 1) if target_dist > 0 else 0.0

            if progress_pct >= 50.0 and not pos.get("breakeven_triggered", False):
                pos["breakeven_triggered"] = True
                pos["sl"] = round(entry, 4)
                event_notices.append(f"🛡️【建値保護発動】{sym} ({direction}) が利確目標の{progress_pct}%まで伸びたため、SLを建値({entry})へ引き上げました（負けゼロ確定）。")

            pos["current_price"] = round(cur, 4)
            pos["unrealized_pnl"] = round(unrealized, 4)
            pos["dist_to_tp"] = round(abs(tp - cur), 4)
            pos["dist_to_sl"] = round(abs(cur - float(pos["sl"])), 4)
            still_active.append(pos)

    trade_log["open_positions"] = still_active
    trade_log["closed_history"] = closed_history

    consecutive_losses = 0
    for item in reversed(closed_history):
        if item.get("result") == "LOSS":
            consecutive_losses += 1
        else:
            break
    evolution_data["consecutive_losses"] = consecutive_losses
    evolution_data["strict_mode"] = True if consecutive_losses >= 2 else False

    settlement_reports = list(event_notices)
    for closed_pos in newly_closed:
        evo_prompt = f"""
あなたは世界一のアルケミスト（錬金術師）AIトレーディングシステムの「勝敗判定・敗因解剖エンジン」です。
たった今、以下のトレードが利確（WIN）または損切り（LOSS）に到達して決着しました。

【決着データ】
- 銘柄：{closed_pos['symbol']} / 方向：{closed_pos['direction']}
- 注文価格 → 決着価格：{closed_pos['entry_price']} → {closed_pos['close_price']}
- 勝敗結果：{closed_pos['result']}（獲得/損失値幅：{closed_pos['pnl']:+}）
- 注文時の根拠：{closed_pos.get('reason', '')}
- 直近ニュース：{news_summary}
- 現在の進化ルール帳：{json.dumps(evolution_data, ensure_ascii=False)}

【敗因5分類タグ】
- TAG_1：上位足（4H・1H）のトレンド逆行、またはMSNR・直近壁のすぐ手前で入って跳ね返された
- TAG_2：経済指標・要人発言・ドル急変に巻き込まれた
- TAG_3：指値の引きつけが甘く、高値掴み・安値掴みの位置で注文してしまった
- TAG_4：方向は合っていたが、損切り（SL）幅が直近スイング高値/安値より内側で狭すぎてヒゲで刈られた
- TAG_5：方向感のないレンジ相場の端でブレイクと誤認して飛び乗った

【出力ルール（純粋なJSONのみ）】
負けた（LOSS）場合は、「なぜ負けたのか」と「次回から同じ負け方を二度とやらないための禁止ルール」を生成し、`gold_short_rules` に必ず反映してください。

{{
  "win_or_loss": "{closed_pos['result']}",
  "primary_failure_tag": "LOSSの場合は TAG_1〜TAG_5 のいずれか（WINの場合は NONE）",
  "why_lost_or_won": "なぜ勝てたか／なぜ負けたかの分かりやすい解説（2〜3文）",
  "never_do_again_rule": "次回から絶対にやらない禁止・改善ルール（1文）",
  "gold_short_rules": ["更新後のGOLD注文ルールリスト（最大6個）"],
  "fx_pairs_rules": ["更新後のサブ通貨ルールリスト（最大5個）"]
}}
"""
        try:
            raw = generate_with_retry(evo_prompt).replace("```json", "").replace("```", "").strip()
            parsed = json.loads(raw)

            tag = parsed.get("primary_failure_tag", "NONE")
            if tag in evolution_data.get("tag_counts", {}):
                evolution_data["tag_counts"][tag] += 1

            evolution_data["gold_short_rules"] = parsed.get("gold_short_rules", evolution_data.get("gold_short_rules", []))
            evolution_data["fx_pairs_rules"] = parsed.get("fx_pairs_rules", evolution_data.get("fx_pairs_rules", []))
            evolution_data["last_evolution_note"] = parsed.get("never_do_again_rule", "")

            closed_pos["failure_tag"] = tag
            closed_pos["post_analysis"] = parsed.get("why_lost_or_won", "")

            if closed_pos["result"] == "WIN":
                settlement_reports.append(
                    f"🎉【WIN・利確達成！】{closed_pos['symbol']} ({closed_pos['direction']})\n"
                    f"・注文 {closed_pos['entry_price']} → 利確 {closed_pos['close_price']}（利益：{closed_pos['pnl']:+}）\n"
                    f"・勝因：{parsed.get('why_lost_or_won')}"
                )
            else:
                settlement_reports.append(
                    f"💥【LOSS・損切り決着】{closed_pos['symbol']} ({closed_pos['direction']})\n"
                    f"・注文 {closed_pos['entry_price']} → 損切り {closed_pos['close_price']}（損失：{closed_pos['pnl']:+}）\n"
                    f"・敗因タグ：{tag}\n"
                    f"・なぜ負けたか：{parsed.get('why_lost_or_won')}\n"
                    f"・次回やらないこと（自動学習済み）：{parsed.get('never_do_again_rule')}"
                )
        except Exception as e:
            print(f"[Evolution Parse Error] {e}")

    save_json(TRADE_LOG_FILE, trade_log)
    save_json(EVOLUTION_FILE, evolution_data)
    return settlement_reports


# ==============================================================================
# 5. LINE プッシュ通知送信
# ==============================================================================
def send_line_message(text):
    if not LINE_CHANNEL_ACCESS_TOKEN or not LINE_USER_ID:
        print("[LINE Skip] トークン未設定\n", text)
        return
    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}",
    }
    chunks = [text[i:i + 4500] for i in range(0, len(text), 4500)]
    for chunk in chunks:
        payload = json.dumps({
            "to": LINE_USER_ID,
            "messages": [{"type": "text", "text": chunk}],
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            urllib.request.urlopen(req, timeout=15)
        except Exception as e:
            print(f"[LINE Push Error] {e}")


# ==============================================================================
# 6. 土日専用：世界一のアルケミスト養成・集中研究＆夜22:00報告モード
# ==============================================================================
def run_weekend_alchemist_study(trade_log, evolution_data):
    wd = NOW_JST.weekday()  # 5=土曜, 6=日曜
    hr = NOW_JST.hour

    # 土曜・日曜の夜22:00 JST（または手動実行時）のみ実行＆報告
    is_manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    if not is_manual and not (wd in [5, 6] and hr == 22):
        print(f"[Weekend] {NOW_JST.strftime('%m/%d %H:%M JST')} は土日22:00報告時間外のため待機します。")
        return

    day_label = "土曜夜" if wd == 5 else "日曜夜"

    # 最新のインジケーター手法・SMC/MSNR・来週の相場見通し・指標情報を広範に収集
    market_research = fetch_google_news(
        [
            "ゴールド 金相場 来週 予想 XAUUSD",
            "ドル円 来週 見通し 為替 FX",
            "FRB 金利 見通し 米国債 週間",
            "テクニカル分析 インジケーター 組み合わせ FX 勝率",
            "スマートマネーコンセプト SMC 流動性 トレード",
        ],
        limit_per_query=4,
    )
    calendar_data, _, _ = fetch_economic_calendar_and_lock()

    closed = trade_log.get("closed_history", [])
    wins = sum(1 for x in closed if x.get("result") == "WIN")
    losses = sum(1 for x in closed if x.get("result") == "LOSS")
    win_rate = round((wins / len(closed)) * 100, 1) if closed else 0.0

    study_prompt = f"""
あなたは「世界一のアルケミスト（相場錬金術師）」となるべく設計された最高峰のAIトレーディング研究官です。
現在、市場が休場している週末の夜22:00（{NOW_JST.strftime('%Y-%m-%d %H:%M JST')} / {day_label}）の定例報告の時間です。

あなたの使命は、休場時間を使って**「様々なインジケーター（EMA・RSI・MACD・ボリンジャーバンド・ATR）、SMC（スマートマネーコンセプト：流動性スイープ・オーダーブロック・FVG）、MSNR（マルチタイムフレーム・サポレジ）、ファンダメンタルズ相関」を深く研究・統合し、翌週からのトレード精度を飛躍的に高める新しい必勝法則を錬成してユーザーに報告すること**です。

================================================================
【BLOCK 1：研究用インプットデータ】
================================================================
- 累計戦績：{len(closed)}戦（{wins}勝 {losses}敗 / 勝率 {win_rate}%）
- 過去の取引履歴（直近30戦）：{json.dumps(closed[-30:], ensure_ascii=False)}
- 現在の進化ルール帳＆5分類敗因タグ累計：{json.dumps(evolution_data, ensure_ascii=False)}
- 金曜クローズ時点の持ち越しポジション：{json.dumps(trade_log.get('open_positions', []), ensure_ascii=False)}
- 週末に収集した最新の相場見通し・インジケーター・SMC関連情報：
{market_research}
- 来週の重要経済指標カレンダー：
{calendar_data}

================================================================
【BLOCK 2：世界一のアルケミストになるための4大研究テーマ】
================================================================
1. 【インジケーター＆SMC/MSNRの黄金融合（新手法の錬成）】
   - 単独インジケーターのダマシを消すため、「4H・1HのEMAトレンド＋MACDヒストグラムの勢い＋15MのRSIダイバージェンス/押し目＋MSNRの節目反発＋SMCのストップ狩り（流動性スイープ）後の反転」をどう組み合わせれば最も勝率とリスクリワード（RR 1:2以上）が高まるか、具体的なエントリー・損切り・利確の新法則を1〜2個錬成すること。
2. 【今週の敗因徹底解剖と弱点克服】
   - 過去の勝敗データと5分類敗因タグを分析し、今週うまくいかなかった原因を特定して「来週から絶対にやらない禁止ルール」へ昇華させること。
3. 【来週の相場テーマ・大口資金フロー予測】
   - 収集したニュースと来週の重要経済指標から、来週の世界のトレーダー・機関投資家が最も注目するテーマと、GOLD・ドル円等で意識される重要価格帯（壁・ターゲット）を整理すること。
4. 【月曜朝7:00からの具体的な攻め方（GOLD最優先＋サブ6通貨）】
   - 持ち越しポジションがある場合の月曜窓開け対策と、来週前半の最も期待値が高い狙い目を具体的に提示すること。

================================================================
【BLOCK 3：出力フォーマット（システム進化JSON ＋ 夜22:00 LINE研究報告）】
================================================================
最初に必ず `===EVOLUTION_JSON_START===` と `===EVOLUTION_JSON_END===` で囲んで、来週から平日の売買ロジックへ自動注入する「進化済みルールJSON」を出力し、その後にLINE送信用の「🧙‍♂️ 【週末アルケミスト研究報告】」を詳しく書いてください。

===EVOLUTION_JSON_START===
{{
  "weekend_market_outlook": "来週のメイン相場テーマ・意識価格帯・大口目線の要約（来週の平日分析プロンプトへ自動注入されます）",
  "alchemist_new_formula": "今週末の研究で錬成した『インジケーター×SMC/MSNR』の新必勝ルール要約",
  "gold_short_rules": ["来週から適用する進化済みGOLD注文ルール（最大6個）"],
  "fx_pairs_rules": ["来週から適用する進化済みサブ通貨ルール（最大5個）"]
}}
===EVOLUTION_JSON_END===

### 🧙‍♂️ 【週末アルケミスト研究報告】{NOW_JST.strftime('%m/%d')} 22:00 JST

**1. ⚗️ 今週末に研究・錬成した「新インジケーター＆SMC/MSNR必勝法」**
（EMA・MACD・RSI・ボリンジャーバンド・SMC/MSNRを掛け合わせた具体的な高勝率セットアップと、来週のトレードシステムへ組み込んだ新ルールを詳しく報告）

**2. 🔍 今週の戦績振り返り＆弱点克服アップデート**
（累計戦績、機能した勝ちパターン、負けた原因の解剖と来週から禁止するルールを詳しく報告）

**3. 🌍 来週の相場テーマ・重要指標＆大口資金の注目ポイント**
（FRB金利・ドル強弱・来週の重要指標スケジュールと、大口投資家が意識している価格帯マップを詳しく報告）

**4. 👑 来週のGOLD（XAU/USD）＆サブ6通貨の必勝作戦**
（持ち越しポジションの対応、月曜朝7時からの具体的な狙い目・注文位置の基準を詳しく報告）
"""
    full_text = generate_with_retry(study_prompt)

    report_text = full_text
    if "===EVOLUTION_JSON_START===" in full_text and "===EVOLUTION_JSON_END===" in full_text:
        json_part = full_text.split("===EVOLUTION_JSON_START===")[1].split("===EVOLUTION_JSON_END===")[0].strip()
        report_text = full_text.split("===EVOLUTION_JSON_END===")[1].strip()
        try:
            parsed_evo = json.loads(json_part)
            evolution_data["weekend_market_outlook"] = parsed_evo.get("weekend_market_outlook", "")
            evolution_data["alchemist_new_formula"] = parsed_evo.get("alchemist_new_formula", "")
            evolution_data["gold_short_rules"] = parsed_evo.get("gold_short_rules", evolution_data.get("gold_short_rules", []))
            evolution_data["fx_pairs_rules"] = parsed_evo.get("fx_pairs_rules", evolution_data.get("fx_pairs_rules", []))
            evolution_data["last_weekend_study"] = NOW_JST.strftime("%Y-%m-%d %H:%M JST")
            save_json(EVOLUTION_FILE, evolution_data)
        except Exception as e:
            print(f"[Weekend JSON Parse Error] {e}")

    send_line_message(report_text)


# ==============================================================================
# 7. 平日メイン分析（利益が取れるチャンス時のみ通知 ＋ 決着時は即通知）
# ==============================================================================
def run_weekday_analysis(trade_log, evolution_data):
    gold_data = analyze_symbol_market(GOLD_SYMBOL, is_vip=True)
    fx_data_list = [analyze_symbol_market(sym, is_vip=False) for sym in SUB_PAIRS]

    market_snapshots = {}
    if "current_price" in gold_data:
        market_snapshots[GOLD_SYMBOL] = gold_data
    for item in fx_data_list:
        if "current_price" in item:
            market_snapshots[item["symbol"]] = item

    usd_strength = calc_usd_strength_index(fx_data_list)
    session_info = get_market_session_info(NOW_JST)
    news_headlines = fetch_google_news(["ゴールド 金価格 相場", "ドル円 為替 FRB", "XAUUSD gold price news"], limit_per_query=3)
    calendar_data, indicator_lock, indicator_lock_reason = fetch_economic_calendar_and_lock()

    settlement_reports = check_positions_and_evolve(trade_log, evolution_data, market_snapshots, news_headlines)

    if is_night_quiet_hours(NOW_JST):
        print(f"[Quiet Hours] {NOW_JST.strftime('%H:%M JST')} は深夜停止時間帯のため新規分析をスキップします。")
        if settlement_reports:
            send_line_message(f"📊 【取引決着レポート】{NOW_JST.strftime('%m/%d %H:%M')} JST\n\n" + "\n\n".join(settlement_reports))
        return

    if indicator_lock:
        print(f"[Indicator Lock] {indicator_lock_reason}")
        if settlement_reports:
            send_line_message(f"📊 【取引決着レポート】{NOW_JST.strftime('%m/%d %H:%M')} JST\n\n" + "\n\n".join(settlement_reports))
        return

    closed = trade_log.get("closed_history", [])
    wins = sum(1 for x in closed if x.get("result") == "WIN")
    losses = sum(1 for x in closed if x.get("result") == "LOSS")
    win_rate = round((wins / len(closed)) * 100, 1) if closed else 0.0

    main_prompt = f"""
あなたは「世界一のアルケミスト（相場錬金術師）」レベルの専属FX・ゴールド（XAU/USD）ディーラーです。
現在時刻は {NOW_JST.strftime('%Y-%m-%d %H:%M JST')}（{session_info['session']}）です。

【最重要ミッション：週末研究の成果を活かした高勝率・高期待値トレード】
週末に研究した「マルチインジケーター（EMA・MACD・RSI・ボリンジャーバンド）× SMC/MSNR × 過去の敗因学習」を総動員し、以下の4鉄則をすべて満たす場面だけを「エントリーチャンスあり」と判定してください。1つでも欠ける場合は `[]`（見送り）にしてください。

1. **上位足と短期足の完全一致（逆張り禁止）**：
   - GOLDの `4H.trend` と `1H.trend` が同じ方向（両方上昇なら買いのみ、両方下降なら売りのみ）であること。
2. **「実際に刺さって利益が伸びる」現実的な注文位置（`optimal_pullback_zone` 活用）**：
   - **買い（BUY）**：15Mの `ema20`〜`ema50`（`optimal_pullback_zone`）のサポート帯へ引きつけた押し目に注文を置き、**SLは必ず直近3時間安値（`swing_3h_low`）の少し外側**に置くこと。
   - **売り（SELL）**：15Mの `ema20`〜`ema50` のレジスタンス帯へ引きつけた戻り目に注文を置き、**SLは必ず直近3時間高値（`swing_3h_high`）の少し外側**に置くこと。
3. **壁の手前で確実に利確できるリスクリワード（RR 1 : 1.5 以上）**：
   - 利確（TP）は必ず直近の壁（`walls_and_levels`）の少し手前に設定し、`利確幅 ÷ 損切り幅 ≧ 1.5` を満たすこと。
4. **週末研究ルール＆過去の敗因禁止ルールの絶対遵守**：
   - {json.dumps(evolution_data, ensure_ascii=False)}

【入力データ】
- 市場時間帯アドバイス：{session_info['advice']}
- 米ドル強弱スコア：{json.dumps(usd_strength, ensure_ascii=False)}
- GOLD（XAU/USD）最新マルチインジケーター：{json.dumps(gold_data, ensure_ascii=False)}
- サブ6通貨ペア最新データ：{json.dumps(fx_data_list, ensure_ascii=False)}
- 最新ニュース：{news_headlines}
- 現在の保有中・指値待ちポジション：{json.dumps(trade_log.get('open_positions', []), ensure_ascii=False)}
- これまでの確定戦績：{len(closed)}戦（{wins}勝 {losses}敗 / 勝率 {win_rate}%）

【出力フォーマット】
利益が取れる優位な新規チャンスがある場合のみ、`===SIGNALS_JSON_START===` と `===SIGNALS_JSON_END===` の間にJSON配列を出力し、その後にLINE通知用レポートを書いてください。見送り時は必ず `[]` にしてください。

===SIGNALS_JSON_START===
[
  {{
    "symbol": "XAU/USD または サブ最良1銘柄",
    "timeframe_type": "短期デイトレ（1〜3時間）",
    "direction": "BUY または SELL",
    "entry_price": 0.0,
    "tp": 0.0,
    "sl": 0.0,
    "reason": "インジケーター・SMC/MSNR・週末学習を踏まえた確実な根拠"
  }}
]
===SIGNALS_JSON_END===

### 🧙‍♂️ 【アルケミスト・チャンス到来】推奨レポート（{NOW_JST.strftime('%m/%d %H:%M')} JST）

**👑 1. GOLD（XAU/USD）の取引判断**
（保有中ポジションの損益状況 ／ 今回の新規注文価格・TP・SL・リスクリワード比 ／ インジケーター×SMC/MSNR×週末研究に基づく具体的根拠）

**🎯 2. サブ6通貨ペアの注目判断**
（最良1銘柄のチャンスがある場合のみ注文価格・TP・SL・根拠を記載。なければ「サブ通貨は見送り」と記載）
"""
    full_text = generate_with_retry(main_prompt)

    added_count = 0
    message_body = full_text
    if "===SIGNALS_JSON_START===" in full_text and "===SIGNALS_JSON_END===" in full_text:
        sig_raw = full_text.split("===SIGNALS_JSON_START===")[1].split("===SIGNALS_JSON_END===")[0].strip()
        message_body = full_text.split("===SIGNALS_JSON_END===")[1].strip()
        try:
            new_signals = json.loads(sig_raw)
            existing_keys = {(p["symbol"], p["direction"]) for p in trade_log.get("open_positions", [])}
            for sig in new_signals:
                key = (sig["symbol"], sig["direction"])
                entry_val = float(sig.get("entry_price", 0))
                tp_val = float(sig.get("tp", 0))
                sl_val = float(sig.get("sl", 0))

                reward = abs(tp_val - entry_val)
                risk = abs(entry_val - sl_val)
                rr_ratio = (reward / risk) if risk > 0 else 0.0

                if rr_ratio < 1.45 or entry_val <= 0 or key in existing_keys:
                    continue

                snap = market_snapshots.get(sig["symbol"], {})
                cur_val = float(snap.get("current_price", entry_val))
                high_1h = float(snap.get("recent_1h_high", cur_val))
                low_1h = float(snap.get("recent_1h_low", cur_val))

                is_already_filled = False
                if sig["direction"] == "BUY" and (cur_val <= entry_val or low_1h <= entry_val):
                    is_already_filled = True
                elif sig["direction"] == "SELL" and (cur_val >= entry_val or high_1h >= entry_val):
                    is_already_filled = True

                trade_log["open_positions"].append({
                    "symbol": sig["symbol"],
                    "timeframe_type": sig.get("timeframe_type", "短期デイトレ（1〜3時間）"),
                    "direction": sig["direction"],
                    "entry_price": round(entry_val, 4),
                    "current_price": round(cur_val, 4),
                    "tp": round(tp_val, 4),
                    "sl": round(sl_val, 4),
                    "rr_ratio": round(rr_ratio, 2),
                    "breakeven_triggered": False,
                    "unrealized_pnl": round((cur_val - entry_val) if sig["direction"] == "BUY" else (entry_val - cur_val), 4) if is_already_filled else 0.0,
                    "reason": sig.get("reason", ""),
                    "opened_at": NOW_JST.strftime("%Y-%m-%d %H:%M JST"),
                    "status": "OPEN" if is_already_filled else "PENDING",
                })
                existing_keys.add(key)
                added_count += 1
            save_json(TRADE_LOG_FILE, trade_log)
        except Exception as e:
            print(f"[Signal JSON Parse Error] {e}")

    if added_count > 0 or settlement_reports:
        final_msg = ""
        if settlement_reports:
            final_msg += "📊 【取引決着＆自己進化アップデート】\n" + "\n\n".join(settlement_reports) + "\n\n" + "=" * 24 + "\n\n"
        if added_count > 0:
            final_msg += message_body
        send_line_message(final_msg.strip())
    else:
        print(f"[Skip Notification] {NOW_JST.strftime('%H:%M JST')} 利益が確実に取れる優位なチャンスがないためLINE通知をスキップしました。")


# ==============================================================================
# エントリーポイント
# ==============================================================================
if __name__ == "__main__":
    default_trade_log = {"open_positions": [], "closed_history": []}
    default_evolution = {
        "consecutive_losses": 0,
        "strict_mode": False,
        "tag_counts": {"TAG_1": 0, "TAG_2": 0, "TAG_3": 0, "TAG_4": 0, "TAG_5": 0},
        "gold_short_rules": [
            "4Hと1Hのトレンド方向が完全一致している方向のみエントリーする（上位足逆行禁止）",
            "15MのEMA20〜50の押し目/戻り目ゾーンへ引きつけて注文し、SLは直近3時間スイング高値/安値の外側に置く",
            "利確（TP）は直近の壁の手前に置き、リスクリワード比 1:1.5 以上を必ず確保する",
        ],
        "fx_pairs_rules": [
            "通貨強弱の重複を避け、最も優位性が高い最良1銘柄のみ厳選する",
        ],
        "weekend_market_outlook": "",
        "alchemist_new_formula": "",
        "last_weekend_study": "",
        "last_evolution_note": "",
    }

    trade_log = load_json(TRADE_LOG_FILE, default_trade_log)
    evolution_data = load_json(EVOLUTION_FILE, default_evolution)

    if is_weekend_closed(NOW_JST):
        print("[Mode] 土日休場：世界一のアルケミスト研究モードを実行します")
        run_weekend_alchemist_study(trade_log, evolution_data)
    else:
        print("[Mode] 平日市場オープン：アルケミスト実戦分析を実行します")
        run_weekday_analysis(trade_log, evolution_data)
