#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import datetime
import json
import os
import uuid
from config import ENGINE_VERSION, load_config
from data.normalizer import filter_closed_bars, resample_4h_closed
from data.quality import validate_candles
from data.twelve_data import TwelveDataClient
from execution.notifier import LineProximityNotifier
from research.backtest import run_backtest
from storage.migrations import apply_migrations, get_connection
from storage.trade_repository import TradeRepository
from strategy.breakout_engine import generate_breakout_candidates
from strategy.ranking_engine import rank_candidates
from strategy.regime_engine import classify_regime
from strategy.reversal_engine import generate_reversal_candidates


def save_candidates_to_db(db_path: str, candidates: list, now_iso: str) -> None:
    if not candidates:
        return
    conn = get_connection(db_path)
    try:
        with conn:
            for c in candidates:
                uid = f"{c['candidate_id']}_{uuid.uuid4().hex[:8]}"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO candidates (
                        candidate_id, created_at, symbol, strategy, direction, regime, session,
                        entry_price, stop_price, target_price, estimated_rr, score,
                        feature_snapshot_json, accepted_by_ai, ai_review_id, final_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 'GENERATED');
                    """,
                    (
                        uid,
                        now_iso,
                        c["symbol"],
                        c["strategy"],
                        c["direction"],
                        c.get("regime"),
                        c.get("session"),
                        c["entry_price"],
                        c["stop_price"],
                        c["target_price"],
                        c["estimated_rr"],
                        c["score"],
                        json.dumps(c.get("feature_snapshot", {}), ensure_ascii=False),
                    ),
                )
    finally:
        conn.close()


def run_live_scan(symbol: str, cfg, db_path: str, notify_line: bool = False) -> dict:
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_iso = now_utc.isoformat()
    client = TwelveDataClient()
    raw_15m = client.fetch_candles(symbol, "15min", outputsize=300)
    raw_1h = client.fetch_candles(symbol, "1h", outputsize=300)

    dq15 = validate_candles(raw_15m, 15, now_utc, cfg.params)
    dq1h = validate_candles(raw_1h, 60, now_utc, cfg.params)
    if not dq15["ok"] or not dq1h["ok"]:
        return {"status": "STALE_DATA_ABORT", "dq15": dq15, "dq1h": dq1h, "candidates": []}

    c15 = filter_closed_bars(raw_15m, 15, now_utc)
    c1h = filter_closed_bars(raw_1h, 60, now_utc)
    c4h = resample_4h_closed(c1h, now_utc, int(cfg.params.get("h4_origin_hour_utc", 0)))

    regime_info = classify_regime(c15, c1h, c4h, cfg.params)
    cands = []
    if cfg.params["features_enabled"].get("liquidity_reversal", True):
        cands.extend(generate_reversal_candidates(symbol, c15, regime_info, cfg.params))
    if cfg.params["features_enabled"].get("volatility_expansion", True):
        cands.extend(generate_breakout_candidates(symbol, c15, regime_info, cfg.params))

    ranked = rank_candidates(cands, cfg.get_spread(symbol), cfg.params)
    save_candidates_to_db(db_path, ranked, now_iso)

    current_price = float(c15[-1]["close"])
    notify_results = []
    if notify_line and ranked:
        notifier = LineProximityNotifier(db_path=db_path)
        notify_results = notifier.notify_if_ready(ranked, current_price, regime_info)

    return {
        "status": "OK",
        "timestamp_utc": now_iso,
        "current_price": current_price,
        "regime": regime_info,
        "candidates": ranked,
        "notifications": notify_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GOLD MAC BOT v5.0 CLI")
    parser.add_argument("--db", default=os.path.join("state_v5", "gold_bot_v5.db"))
    parser.add_argument("--migrate-v4", default=None)
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--notify-line", action="store_true")
    parser.add_argument("--symbol", default="XAU/USD")
    parser.add_argument("--backtest-json", default=None)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.db) or ".", exist_ok=True)
    cfg = load_config()
    applied = apply_migrations(args.db)
    print(f"[{ENGINE_VERSION}] DB ready: {args.db} (migrations: {applied}, config_hash={cfg.config_hash[:12]})")

    if args.migrate_v4:
        repo = TradeRepository(args.db)
        print("[Migration Report]", json.dumps(repo.import_v4_trade_log(args.migrate_v4), ensure_ascii=False, indent=2))
    if args.backtest_json:
        with open(args.backtest_json, encoding="utf-8") as f:
            data = json.load(f)
        print("[Backtest Metrics]", json.dumps(run_backtest(args.symbol, data["15m"], data["1h"], cfg)["metrics"], ensure_ascii=False, indent=2))
    if args.scan:
        print("[Live Scan]", json.dumps(run_live_scan(args.symbol, cfg, args.db, notify_line=args.notify_line), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
