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
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]

EXCLUDED_MODEL_KEYWORDS = (
    "lyria", "imagen", "veo", "embedding", "aqa",
    "tts", "audio", "vision", "image", "nano", "gemma"
)

JST = datetime.timezone(datetime.timedelta(hours=9))
NOW_JST = datetime.datetime.now(JST)
NOW_UTC = datetime.datetime.now(datetime.timezone.utc)

GOLD_SYMBOL = "XAU/USD"
SUB_PAIRS = ["USD/JPY", "EUR/USD", "GBP/JPY", "GBP/USD", "EUR/JPY", "AUD/USD"]

TRADE_LOG_FILE = "trade_log.json"
EVOLUTION_FILE = "ai_evolution.json"
WATCHLIST_FILE = "daytrade_watchlist.json"


# ==============================================================================
# スプレッド誤差・エントリー接近判定しきい値（デイトレード基準）
# ==============================================================================
def get_spread_buffer(symbol):
    if "XAU" in symbol:
        return 0.35
    if "JPY" in symbol:
        return 0.03
    return 0.0003


def get_approach_threshold(symbol):
    """エントリー水準からこの距離以内に入ったら『接近中』とみなす"""
    if "XAU" in symbol:
        return 3.00
    if "JPY" in symbol:
        return 0.15
    return 0.0015


# ==============================================================================
# セッション（市場時間帯）判定
# ==============================================================================
def get_market_session_info(now_jst):
    hr = now_jst.hour
    mn = now_jst.minute
    t_val = hr + mn / 60.0

    if 5.5 <= t_val < 7.5:
        return {
            "session": "早朝スプレッド拡大帯（05:30〜07:30 JST）",
            "entry_allowed": False,
            "advice": "スプレッド異常拡大のため新規見送り。",
        }
    elif 7.5 <= t_val < 15.5:
        return {
            "session": "東京時間（07:30〜15:30 JST）",
            "entry_allowed": True,
            "advice": "デイトレ向け：サポレジ引きつけの押し目・戻り目狙い。",
        }
    elif 15.5 <= t_val < 21.0:
        return {
            "session": "ロンドン時間（15:30〜21:00 JST）",
            "entry_allowed": True,
            "advice": "デイトレ向け：流動性スイープ後の本命方向狙い。",
        }
    elif 21.0 <= t_val or t_val < 2.0:
        return {
            "session": "NYゴールデンタイム（21:00〜02:00 JST）",
            "entry_allowed": True,
            "advice": "デイトレ向け：ボラティリティ優位・RR 1:1.5以上厳選。",
        }
    else:
        return {
            "session": "NY後半（02:00〜05:30 JST）",
            "entry_allowed": True,
            "advice": "デイトレ向け：ダマシ警戒で厳選。",
        }


# ==============================================================================
# Gemini 呼び出し（gemini- テキストモデル厳格フィルタ＋自動切替）
# ==============================================================================
def is_valid_gemini_text_model(model_name):
    low = model_name.lower()
    if not low.startswith("gemini-"):
        return False
    if any(k in low for k in EXCLUDED_MODEL_KEYWORDS):
        return False
    return "flash" in low or "pro" in low


def get_available_models():
    discovered = []
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            if is_valid_gemini_text_model(name):
                discovered.append(name)
    except Exception as e:
        print(f"[Model List Warning] {e}")

    ordered = [m for m in MODEL_CANDIDATES if m in discovered]
    for m in discovered:
        if m not in ordered:
            ordered.append(m)
    return ordered if ordered else MODEL_CANDIDATES


def generate_with_retry(prompt, retries=2):
    models = get_available_models()
    last_error = ""
    for model_name in models:
        for attempt in range(retries):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                if resp and getattr(resp, "text", None):
                    return resp.text.strip()
            except Exception as e:
                last_error = f"{model_name}: {e}"
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    print(f"[Gemini Skip] {model_name} は未対応のためスキップします...")
                    break
                elif "spending cap" in err_str.lower() or "PerDay" in err_str:
                    print(f"[Gemini Cap] {model_name} 上限到達。次のGeminiモデルへ切り替えます...")
                    break
                elif "429" in err_str and attempt < retries - 1:
                    print(f"[Gemini RateLimit] 1分上限のため65秒待機して再試行します... ({attempt + 1}/{retries})")
                    time.sleep(65)
                else:
                    break
    raise RuntimeError(f"利用可能なGeminiモデルで生成できませんでした。詳細: {last_error}")


# ==============================================================================
# JSON 読み書き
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
# テクニカル指標・チャート分析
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
                print(f"[RateLimit] {symbol} {interval} - 62秒待機します...")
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

    recent_2h_high = max(highs_15m[-8:]) if len(highs_15m) >= 8 else max(highs_15m)
    recent_2h_low = min(lows_15m[-8:]) if len(lows_15m) >= 8 else min(lows_15m)

    recent_24h_high = max(highs_1h[-24:]) if len(highs_1h) >= 24 else max(highs_1h)
    recent_24h_low = min(lows_1h[-24:]) if len(lows_1h) >= 24 else min(lows_1h)

    step = 10.0 if "XAU" in symbol else (0.5 if "JPY" in symbol else 0.005)
    upper_round = math.ceil(current_price / step) * step
    lower_round = math.floor(current_price / step) * step

    ema20_1h = calc_ema(closes_1h, 20)
    ema50_1h = calc_ema(closes_1h, 50)
    change_1h_pct = ((closes_1h[-1] - closes_1h[-2]) / closes_1h[-2] * 100) if len(closes_1h) >= 2 else 0.0

    result = {
        "symbol": symbol,
        "current_price": round(current_price, 4),
        "spread_buffer": get_spread_buffer(symbol),
        "recent_2h_high": round(recent_2h_high, 4),
        "recent_2h_low": round(recent_2h_low, 4),
        "change_1h_percent": round(change_1h_pct, 3),
        "1H": {
            "trend": "上昇" if ema20_1h > ema50_1h else "下降",
            "ema20": round(ema20_1h, 4),
            "ema50": round(ema50_1h, 4),
            "rsi": round(calc_rsi(closes_1h, 14), 1),
            "atr": round(calc_atr(c_1h, 14), 4),
        },
        "15M": {
            "ema20": round(calc_ema(closes_15m, 20), 4),
            "rsi": round(calc_rsi(closes_15m, 14), 1),
            "atr": round(calc_atr(c_15m, 14), 4),
        },
        "walls_and_levels": {
            "24h_high": round(recent_24h_high, 4),
            "24h_low": round(recent_24h_low, 4),
            "upper_round_number": round(upper_round, 4),
            "lower_round_number": round(lower_round, 4),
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
        }

    if c_5m:
        closes_5m = [float(x["close"]) for x in c_5m]
        result["5M"] = {
            "ema20": round(calc_ema(closes_5m, 20), 4),
            "rsi": round(calc_rsi(closes_5m, 14), 1),
        }

    return result


def calc_usd_strength_index(fx_data_list):
    usdjpy_chg = 0.0
    eurusd_chg = 0.0
    for item in fx_data_list:
        if item.get("symbol") == "USD/JPY":
            usdjpy_chg = item.get("change_1h_percent", 0.0)
        elif item.get("symbol") == "EUR/USD":
            eurusd_chg = item.get("change_1h_percent", 0.0)
    usd_score = round((usdjpy_chg - eurusd_chg) / 2.0, 3)
    return {
        "usd_strength_score_1h": usd_score,
        "usdjpy_1h_change_pct": usdjpy_chg,
        "eurusd_1h_change_pct": eurusd_chg,
    }


def fetch_google_news(queries, limit_per_query=3):
    headlines = []
    for q in queries:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=ja&gl=JP&ceid=JP:ja"
        try:
            req = urllib.request.urlopen(url, timeout=10)
            root = ET.fromstring(req.read())
            for item in root.findall(".//item")[:limit_per_query]:
                headlines.append(f"- {item.findtext('title', '')}")
        except Exception as e:
            print(f"[News Error] {q}: {e}")
    return "\n".join(headlines) if headlines else "最新ニュース取得なし"


def fetch_economic_calendar_and_lock():
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    lock_active = False
    lock_reason = "指標ロックなし"
    high_events = []

    try:
        req = urllib.request.urlopen(url, timeout=10)
        events = json.loads(req.read().decode("utf-8"))
        for ev in events:
            impact = ev.get("impact", "")
            country = ev.get("country", "")
            date_str = ev.get("date", "")
            if impact in ["High", "Medium"] and country in ["USD", "JPY", "EUR", "GBP", "AUD"]:
                high_events.append(f"- [{country}] {ev.get('title')} | {date_str} | {impact}")
            if impact == "High" and country in ["USD", "JPY", "EUR"] and date_str:
                try:
                    ev_dt = datetime.datetime.fromisoformat(date_str)
                    diff_min = (ev_dt - NOW_UTC).total_seconds() / 60.0
                    if -15.0 <= diff_min <= 35.0:
                        lock_active = True
                        lock_reason = f"⚠️指標ロック：[{country}] {ev.get('title')}（約{int(diff_min)}分前後）"
                except Exception:
                    pass
    except Exception as e:
        return f"指標取得エラー: {e}", False, lock_reason

    return "\n".join(high_events[:15]), lock_active, lock_reason


def is_weekend_closed(now_jst):
    wd = now_jst.weekday()
    hr = now_jst.hour
    if wd == 5 and hr >= 7:
        return True
    if wd == 6:
        return True
    if wd == 0 and hr < 7:
        return True
    return False


# ==============================================================================
# LINE プッシュ通知（エントリー接近時のみ呼ばれる）
# ==============================================================================
def send_line_message(text):
    if not LINE_CHANNEL_ACCESS_TOKEN or not LINE_USER_ID:
        print("[LINE Skip] トークンまたはUSER_ID未設定\n", text)
        return
    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}",
    }
    payload = json.dumps({
        "to": LINE_USER_ID,
        "messages": [{"type": "text", "text": text[:4500]}],
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        urllib.request.urlopen(req, timeout=15)
        print("[LINE Sent] エントリー接近アラートを送信しました。")
    except Exception as e:
        print(f"[LINE Push Error] {e}")


# ==============================================================================
# デイトレードのエントリー候補算出 ＆ 接近時のみ自動通知
# ==============================================================================
def run_daytrade_approach_monitor(trade_log, evolution_data, watchlist):
    if is_weekend_closed(NOW_JST):
        print("[Mode] 土日休場中のためスキップ")
        return

    session_info = get_market_session_info(NOW_JST)
    calendar_data, indicator_lock, indicator_lock_reason = fetch_economic_calendar_and_lock()

    if indicator_lock or not session_info["entry_allowed"]:
        print(f"[Skip] 新規見送り時間帯または指標ロック中: {indicator_lock_reason}")
        return

    # 監視対象を絞ってAPI節約しつつデイトレード分析
    gold_data = analyze_symbol_market(GOLD_SYMBOL, is_vip=True)
    sub_targets = ["USD/JPY", "EUR/USD", "GBP/JPY"]
    fx_data_list = [analyze_symbol_market(sym, is_vip=False) for sym in sub_targets]

    market_snapshots = {}
    if "current_price" in gold_data:
        market_snapshots[GOLD_SYMBOL] = gold_data
    for item in fx_data_list:
        if "current_price" in item:
            market_snapshots[item["symbol"]] = item

    usd_strength = calc_usd_strength_index(fx_data_list)
    news_headlines = fetch_google_news(
        ["ゴールド 金価格 相場", "ドル円 為替 FRB", "XAUUSD gold price news"],
        limit_per_query=2,
    )

    # 既存の監視エントリー候補のうち、期限切れ（3時間経過）を整理
    active_candidates = []
    for c in watchlist.get("candidates", []):
        try:
            created_dt = datetime.datetime.fromisoformat(c["created_at"])
            age_min = (NOW_JST - created_dt).total_seconds() / 60.0
            if age_min <= 180 and c.get("symbol") in market_snapshots:
                active_candidates.append(c)
        except Exception:
            pass

    # 候補が少ない場合はAIにデイトレードの狙い目エントリー水準を算出させる
    if len(active_candidates) < 2:
        prompt = f"""
あなたはプロ専属デイトレーダーです。
現在のデイトレード（1H/15M/5M・RR 1:1.5以上）で「利益を出せる押し目・戻り目エントリー水準」を最大2件算出してください。
無理なエントリーは出さず、優位性があるときのみ出力してください。

- 現在日時：{NOW_JST.strftime('%Y-%m-%d %H:%M JST')}
- セッション：{json.dumps(session_info, ensure_ascii=False)}
- 米ドル強弱：{json.dumps(usd_strength, ensure_ascii=False)}
- XAU/USD：{json.dumps(gold_data, ensure_ascii=False)}
- サブ通貨：{json.dumps(fx_data_list, ensure_ascii=False)}
- ニュース：{news_headlines}
- 指標：{calendar_data}
- 進化ルール：{json.dumps(evolution_data.get('gold_short_rules', []), ensure_ascii=False)}

必ず純粋なJSON配列のみ出力してください：
[
  {{
    "symbol": "XAU/USD または USD/JPY / EUR/USD / GBP/JPY",
    "direction": "BUY または SELL",
    "entry_target": 0.0,
    "tp": 0.0,
    "sl": 0.0,
    "reason": "1行の簡潔な理由"
  }}
]
"""
        try:
            raw = generate_with_retry(prompt).replace("```json", "").replace("```", "").strip()
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                for item in parsed:
                    sym = item.get("symbol")
                    direction = item.get("direction")
                    entry_t = float(item.get("entry_target", 0))
                    tp_v = float(item.get("tp", 0))
                    sl_v = float(item.get("sl", 0))
                    if sym not in market_snapshots or direction not in ("BUY", "SELL") or entry_t <= 0 or tp_v <= 0 or sl_v <= 0:
                        continue
                    rr = abs(tp_v - entry_t) / max(abs(entry_t - sl_v), 1e-6)
                    if rr < 1.45:
                        continue

                    dup = any(
                        x["symbol"] == sym and x["direction"] == direction and abs(x["entry_target"] - entry_t) < get_approach_threshold(sym) * 0.5
                        for x in active_candidates
                    )
                    if not dup:
                        active_candidates.append({
                            "symbol": sym,
                            "direction": direction,
                            "entry_target": round(entry_t, 4),
                            "tp": round(tp_v, 4),
                            "sl": round(sl_v, 4),
                            "rr_ratio": round(rr, 2),
                            "reason": item.get("reason", ""),
                            "created_at": NOW_JST.isoformat(),
                            "last_notified_at": None,
                        })
        except Exception as e:
            print(f"[Daytrade Candidate Parse Error] {e}")

    # エントリー水準に「接近」しているものだけを抽出してLINE通知
    alert_blocks = []
    for cand in active_candidates:
        sym = cand["symbol"]
        snap = market_snapshots.get(sym)
        if not snap or "current_price" not in snap:
            continue

        cur = float(snap["current_price"])
        target = float(cand["entry_target"])
        threshold = get_approach_threshold(sym)
        distance = abs(cur - target)

        # 方向に応じた接近判定（BUYはターゲット付近・上から降りてくる接近、SELLはターゲット付近・下から上がる接近）
        is_approaching = distance <= threshold
        if not is_approaching:
            continue

        # 同一候補の連続通知クールダウン（45分）
        should_notify = True
        if cand.get("last_notified_at"):
            try:
                last_dt = datetime.datetime.fromisoformat(cand["last_notified_at"])
                elapsed_since_alert = (NOW_JST - last_dt).total_seconds() / 60.0
                if elapsed_since_alert < 45:
                    should_notify = False
            except Exception:
                pass

        if should_notify:
            cand["last_notified_at"] = NOW_JST.isoformat()
            dir_jp = "買い" if cand["direction"] == "BUY" else "売り"
            alert_blocks.append(
                f"🎯 **エントリー接近（{sym} {dir_jp}）**\n"
                f"・現在値：{cur}（狙い目まであと {round(distance, 4)}）\n"
                f"・エントリー目安：{target} ／ TP：{cand['tp']} ／ SL：{cand['sl']}（RR 1:{cand['rr_ratio']}）\n"
                f"・理由：{cand['reason']}"
            )

    watchlist["candidates"] = active_candidates
    save_json(WATCHLIST_FILE, watchlist)

    if alert_blocks:
        msg = f"⚡ **デイトレ・エントリー接近アラート** ({NOW_JST.strftime('%m/%d %H:%M')} JST)\n\n" + "\n\n".join(alert_blocks)
        send_line_message(msg)
    else:
        print("[No Alert] 現在エントリー接近中の優位水準はありません（LINE通知なし）。")


if __name__ == "__main__":
    default_trade_log = {"open_positions": [], "closed_history": []}
    default_evolution = {
        "consecutive_losses": 0,
        "strict_mode": False,
        "gold_short_rules": [
            "デイトレ：1H/15Mトレンド方向と米ドル強弱の整合性、RR 1:1.5以上を重視する"
        ],
    }
    default_watchlist = {"candidates": []}

    trade_log = load_json(TRADE_LOG_FILE, default_trade_log)
    evolution_data = load_json(EVOLUTION_FILE, default_evolution)
    watchlist = load_json(WATCHLIST_FILE, default_watchlist)

    run_daytrade_approach_monitor(trade_log, evolution_data, watchlist)
