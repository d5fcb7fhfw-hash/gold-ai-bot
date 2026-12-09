# -*- coding: utf-8 -*-
import datetime
import math
from typing import Any, Dict, List, Optional


def _parse_utc_strict(ts_raw: Any, trade_id: Any, field_name: str = "exit_time") -> datetime.datetime:
    if ts_raw is None or not isinstance(ts_raw, str) or not ts_raw.strip():
        raise ValueError(f"Closed trade missing or non-string {field_name}: trade_id={trade_id!r}")
    s = ts_raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO timestamp for {field_name} in trade_id={trade_id!r}: {ts_raw!r}") from exc
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise ValueError(f"Naive timestamp without timezone offset rejected for {field_name} in trade_id={trade_id!r}: {ts_raw!r}")
    return dt.astimezone(datetime.timezone.utc)


def _optional_utc_strict(ts_raw: Any, trade_id: Any, field_name: str) -> datetime.datetime:
    if ts_raw is None or (isinstance(ts_raw, str) and not ts_raw.strip()):
        return datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
    return _parse_utc_strict(ts_raw, trade_id, field_name=field_name)


def _trade_chronological_key(t: Dict[str, Any]) -> tuple:
    tid = t.get("trade_id")
    exit_dt = _parse_utc_strict(t.get("exit_time"), tid, field_name="exit_time")
    entry_raw = t.get("entry_filled_at") or t.get("entry_signal_at")
    entry_dt = _optional_utc_strict(entry_raw, tid, field_name="entry_time")
    return (exit_dt, entry_dt, str(tid or ""))


def compute_portfolio_metrics(trades: List[Dict[str, Any]], require_exit_time: bool = True) -> Dict[str, Any]:
    """
    Compute portfolio metrics in strict UTC exit_time chronological order without mutating inputs.

    Consecutive loss definitions:
      - max_consecutive_losses: longest run of strictly losing trades (realized_net_r < 0).
        A breakeven trade (realized_net_r == 0) is non-negative and resets this streak.
      - max_consecutive_non_wins: longest run of non-winning trades (realized_net_r <= 0),
        where breakeven trades do not reset the streak.
    """
    closed_raw = [dict(t) for t in trades if t.get("status") == "CLOSED" and t.get("realized_net_r") is not None]
    n = len(closed_raw)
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
            "max_consecutive_losses": 0,
            "max_consecutive_non_wins": 0,
            "ordered_trade_ids": [],
        }

    if require_exit_time:
        closed = sorted(closed_raw, key=_trade_chronological_key)
    else:
        def _lenient_key(t: Dict[str, Any]) -> tuple:
            tid = t.get("trade_id")
            raw_ex = t.get("exit_time")
            if raw_ex is None or (isinstance(raw_ex, str) and not raw_ex.strip()):
                return (1, datetime.datetime.max.replace(tzinfo=datetime.timezone.utc), str(tid or ""))
            return (0, _parse_utc_strict(raw_ex, tid, "exit_time"), str(tid or ""))

        closed = sorted(closed_raw, key=_lenient_key)

    rs = [float(t["realized_net_r"]) for t in closed]
    for r_val in rs:
        if not math.isfinite(r_val):
            raise ValueError(f"Non-finite realized_net_r in closed trade: {r_val!r}")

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
    cur_loss_streak = 0
    max_loss_streak = 0
    cur_non_win_streak = 0
    max_non_win_streak = 0

    for r in rs:
        equity += r
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > mdd_r:
            mdd_r = dd

        if r < 0:
            cur_loss_streak += 1
            if cur_loss_streak > max_loss_streak:
                max_loss_streak = cur_loss_streak
        else:
            # r >= 0 (win or breakeven) resets strict loss streak
            cur_loss_streak = 0

        if r <= 0:
            cur_non_win_streak += 1
            if cur_non_win_streak > max_non_win_streak:
                max_non_win_streak = cur_non_win_streak
        else:
            cur_non_win_streak = 0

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
        "max_consecutive_losses": max_loss_streak,
        "max_consecutive_non_wins": max_non_win_streak,
        "ordered_trade_ids": [t.get("trade_id") for t in closed],
    }
