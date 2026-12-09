#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, datetime, json, os
from config import ENGINE_VERSION, load_config
from data.normalizer import filter_closed_bars, resample_4h_closed
from data.quality import validate_candles
from data.twelve_data import TwelveDataClient
from research.backtest import run_backtest
from storage.migrations import apply_migrations
from storage.trade_repository import TradeRepository
from strategy.breakout_engine import generate_breakout_candidates
from strategy.ranking_engine import rank_candidates
from strategy.regime_engine import classify_regime
from strategy.reversal_engine import generate_reversal_candidates

def run_live_scan(symbol: str, cfg) -> dict:
    now_utc = datetime.datetime.now(datetime.timezone.utc)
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
    return {"status": "OK", "timestamp_utc": now_utc.isoformat(), "regime": regime_info, "candidates": ranked}

def main() -> None:
    parser = argparse.ArgumentParser(description="GOLD MAC BOT v5.0 CLI")
    parser.add_argument("--db", default=os.path.join("state_v5", "gold_bot_v5.db"))
    parser.add_argument("--migrate-v4", default=None)
    parser.add_argument("--scan", action="store_true")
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
        print("[Live Scan]", json.dumps(run_live_scan(args.symbol, cfg), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
