# -*- coding: utf-8 -*-
import math
from typing import Any, Dict, List, Optional


def compute_portfolio_metrics(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    closed = [t for t in trades if t.get("status") == "CLOSED" and t.get("realized_net_r") is not None]
    n = len(closed)
    if n == 0:
        return {
            "trade_count": 0,
            "wins": 0,
            "losses": 0,
            "breakeven": 0,
            "win_rate": None,
            "net_expectancy_r": None,
            "total_net_r": 0.0,
            "profit_factor": None,
            "max_drawdown_r": 0.0,
            "avg_win_r": None,
            "avg_loss_r": None,
            "mfe_capture_ratio_mean": None,
        }

    rs = [float(t["realized_net_r"]) for t in closed]
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r < 0]
    be = [r for r in rs if r == 0]

    total_r = sum(rs)
    exp_r = total_r / n
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf: Optional[float] = round(gross_win / gross_loss, 4) if gross_loss > 0 else None

    peak = 0.0
    equity = 0.0
    mdd_r = 0.0
    for r in rs:
        equity += r
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > mdd_r:
            mdd_r = dd

    captures = [
        float(t["mfe_capture_ratio"])
        for t in closed
        if t.get("mfe_capture_ratio") is not None and math.isfinite(float(t["mfe_capture_ratio"]))
    ]

    return {
        "trade_count": n,
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": len(be),
        "win_rate": round(len(wins) / n, 4),
        "net_expectancy_r": round(exp_r, 4),
        "total_net_r": round(total_r, 4),
        "profit_factor": pf,
        "max_drawdown_r": round(mdd_r, 4),
        "avg_win_r": round(sum(wins) / len(wins), 4) if wins else None,
        "avg_loss_r": round(sum(losses) / len(losses), 4) if losses else None,
        "mfe_capture_ratio_mean": round(sum(captures) / len(captures), 4) if captures else None,
    }
