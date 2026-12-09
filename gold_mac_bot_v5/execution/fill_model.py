# -*- coding: utf-8 -*-
from typing import Any, Callable, Dict, List, Optional, Protocol
from config import ConfigSnapshot


class SubBarReplayProvider(Protocol):
    """Interface for replaying 1-minute or tick sub-bars on ambiguous coarse bars."""

    def fetch_sub_bars(
        self,
        symbol: str,
        start_utc_iso: str,
        end_utc_iso: str,
        target_minutes: int = 1,
    ) -> List[Dict[str, Any]]:
        ...


def bar_bid_ask(
    bar: Dict,
    spread: float,
    price_basis: str = "mid",
    dynamic_spread_fn: Optional[Callable[[str, str], float]] = None,
    symbol: str = "XAU/USD",
) -> Dict[str, float]:
    if all(k in bar for k in ("bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c")):
        out = {k: float(bar[k]) for k in ("bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c")}
        out["spread_used"] = max(0.0, out["ask_c"] - out["bid_c"])
        return out

    o, h, l, cl = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
    if bar.get("spread") is not None:
        bar_sp = float(bar["spread"])
    elif dynamic_spread_fn is not None and bar.get("datetime") is not None:
        bar_sp = float(dynamic_spread_fn(symbol, str(bar["datetime"])))
    else:
        bar_sp = float(spread)

    if price_basis == "bid":
        return {
            "bid_o": o, "bid_h": h, "bid_l": l, "bid_c": cl,
            "ask_o": o + bar_sp, "ask_h": h + bar_sp, "ask_l": l + bar_sp, "ask_c": cl + bar_sp,
            "spread_used": bar_sp,
        }
    hs = bar_sp / 2.0
    return {
        "bid_o": o - hs, "bid_h": h - hs, "bid_l": l - hs, "bid_c": cl - hs,
        "ask_o": o + hs, "ask_h": h + hs, "ask_l": l + hs, "ask_c": cl + hs,
        "spread_used": bar_sp,
    }


def evaluate_limit_fill_bar(
    direction: str,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    sides: Dict[str, float],
    symbol: str,
    cfg: ConfigSnapshot,
    granularity_minutes: int = 15,
    data_source: str = "SYNTHETIC_BAR",
) -> Dict:
    pen = cfg.get_penetration(symbol)
    entry_slip = cfg.get_entry_slippage(symbol)
    out = {
        "filled": False,
        "fill_price": None,
        "tp_touched_unfilled": False,
        "sl_hit": False,
        "tp_hit": False,
        "outcome": "NOT_FILLED",
        "ambiguity_flags": [],
        "mae_price": 0.0,
        "mfe_lower_price": 0.0,
        "mfe_upper_price": 0.0,
        "resolution_minutes": granularity_minutes,
        "data_source": data_source,
        "cost_assumptions": cfg.get_cost_metadata(symbol, spread_used=sides.get("spread_used")),
    }

    if direction == "BUY":
        if sides["ask_o"] <= entry_price:
            fill_px = sides["ask_o"] + entry_slip
        elif sides["ask_l"] <= entry_price - pen:
            fill_px = entry_price + entry_slip
        else:
            if sides["bid_h"] >= tp_price:
                out["tp_touched_unfilled"] = True
                out["outcome"] = "TP_TOUCHED_UNFILLED"
            return out

        sl_hit = sides["bid_l"] <= sl_price
        tp_hit = sides["bid_h"] >= tp_price
        mae = max(0.0, fill_px - sides["bid_l"])
        mfe_upper = max(0.0, sides["bid_h"] - fill_px)
        mfe_lower = max(0.0, sides["bid_c"] - fill_px)
    else:
        if sides["bid_o"] >= entry_price:
            fill_px = sides["bid_o"] - entry_slip
        elif sides["bid_h"] >= entry_price + pen:
            fill_px = entry_price - entry_slip
        else:
            if sides["ask_l"] <= tp_price:
                out["tp_touched_unfilled"] = True
                out["outcome"] = "TP_TOUCHED_UNFILLED"
            return out

        sl_hit = sides["ask_h"] >= sl_price
        tp_hit = sides["ask_l"] <= tp_price
        mae = max(0.0, sides["ask_h"] - fill_px)
        mfe_upper = max(0.0, fill_px - sides["ask_l"])
        mfe_lower = max(0.0, fill_px - sides["ask_c"])

    out.update({
        "filled": True,
        "fill_price": fill_px,
        "sl_hit": sl_hit,
        "tp_hit": tp_hit,
        "mae_price": mae,
        "mfe_lower_price": mfe_lower,
        "mfe_upper_price": mfe_upper,
    })

    if sl_hit:
        out["outcome"] = "FILLED_LOSS"
        if tp_hit:
            out["ambiguity_flags"].append("AMBIGUOUS_INTRABAR_FILL_SL_AND_TP")
    elif tp_hit:
        out["outcome"] = "FILLED_TP_TOUCHED_ORDER_UNKNOWN"
        out["ambiguity_flags"].append("AMBIGUOUS_INTRABAR_FILL_AND_TP_ORDER")
    else:
        out["outcome"] = "FILLED_OPEN"

    return out


def compute_stop_exit_price(
    direction: str,
    target_sl: float,
    sides: Dict[str, float],
    slippage: float,
) -> tuple[float, bool]:
    if direction == "BUY":
        if sides["bid_o"] <= target_sl:
            return sides["bid_o"] - slippage, True
        return target_sl - slippage, False
    else:
        if sides["ask_o"] >= target_sl:
            return sides["ask_o"] + slippage, True
        return target_sl + slippage, False


def compute_tp_exit_price(
    direction: str,
    target_tp: float,
    sides: Dict[str, float],
    tp_limit_policy: str = "EXACT_NO_POSITIVE_SLIPPAGE",
) -> tuple[float, bool]:
    if direction == "BUY":
        gap = sides["bid_o"] > target_tp
        if gap and tp_limit_policy == "GAP_FAVORABLE_OPEN":
            return sides["bid_o"], True
        return target_tp, gap
    else:
        gap = sides["ask_o"] < target_tp
        if gap and tp_limit_policy == "GAP_FAVORABLE_OPEN":
            return sides["ask_o"], True
        return target_tp, gap
