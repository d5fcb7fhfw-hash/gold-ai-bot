# -*- coding: utf-8 -*-
import datetime
from typing import Any, Dict, List
from config import ConfigSnapshot
from data.normalizer import filter_closed_bars, parse_timestamp_utc, resample_4h_closed
from execution.position_manager import PositionSimulator
from research.metrics import compute_portfolio_metrics
from strategy.breakout_engine import generate_breakout_candidates
from strategy.ranking_engine import rank_candidates
from strategy.regime_engine import classify_regime
from strategy.reversal_engine import generate_reversal_candidates


def run_backtest(
    symbol: str,
    candles_15m: List[Dict],
    candles_1h: List[Dict],
    cfg: ConfigSnapshot,
    warmup_bars: int = 120,
) -> Dict[str, Any]:
    params = cfg.params
    flags = params["features_enabled"]
    spread = cfg.get_spread(symbol)

    all_trades: List[Dict[str, Any]] = []
    open_sims: List[PositionSimulator] = []

    for i in range(warmup_bars, len(candles_15m)):
        cur_bar = candles_15m[i]
        as_of = parse_timestamp_utc(cur_bar["datetime"]) + datetime.timedelta(minutes=15)

        still_active: List[PositionSimulator] = []
        for sim in open_sims:
            res = sim.step_bars([cur_bar], as_of, bar_minutes=15, enable_dynamic_exit=flags.get("dynamic_exit", True))
            if res["status"] in ("PENDING", "OPEN"):
                still_active.append(sim)
            else:
                all_trades.append(res)
        open_sims = still_active

        if len(open_sims) >= 2:
            continue

        closed_15m = filter_closed_bars(candles_15m[: i + 1], 15, as_of)
        closed_1h = filter_closed_bars(candles_1h, 60, as_of)
        closed_4h = resample_4h_closed(closed_1h, as_of, origin_hour_utc=int(params.get("h4_origin_hour_utc", 0)))

        if len(closed_15m) < 80 or len(closed_1h) < 30 or len(closed_4h) < 10:
            continue

        regime_info = classify_regime(closed_15m, closed_1h, closed_4h, params)
        raw_cands: List[Dict[str, Any]] = []
        if flags.get("liquidity_reversal", True):
            raw_cands.extend(generate_reversal_candidates(symbol, closed_15m, regime_info, params))
        if flags.get("volatility_expansion", True):
            raw_cands.extend(generate_breakout_candidates(symbol, closed_15m, regime_info, params))

        if not raw_cands:
            continue

        ranked = rank_candidates(raw_cands, spread, params)
        top = ranked[0]
        trade_rec = {
            "trade_id": f"{top['candidate_id']}_{i}",
            "symbol": symbol,
            "strategy": top["strategy"],
            "direction": top["direction"],
            "grade": top["grade"],
            "regime": top["regime"],
            "session": top["session"],
            "entry_price": top["entry_price"],
            "initial_sl": top["stop_price"],
            "initial_tp": top["target_price"],
            "entry_signal_at": as_of.isoformat(),
            "expire_hours": 4,
            "atr1h": regime_info["metrics"].get("atr15", 5.0) * 2.0,
        }
        open_sims.append(PositionSimulator(trade_rec, cfg))

    metrics = compute_portfolio_metrics(all_trades)
    return {
        "symbol": symbol,
        "config_hash": cfg.config_hash,
        "metrics": metrics,
        "trades": all_trades,
    }
