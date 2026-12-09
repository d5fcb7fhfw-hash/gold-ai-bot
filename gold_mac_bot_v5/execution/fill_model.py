# -*- coding: utf-8 -*-
import math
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


def _validate_finite_quote(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"Invalid non-finite quote value for '{name}': {val!r}")
    return float(val)


def bar_bid_ask(
    bar: Dict,
    spread: float,
    price_basis: str = "mid",
    dynamic_spread_fn: Optional[Callable[[str, str], float]] = None,
    symbol: str = "XAU/USD",
) -> Dict[str, float]:
    if all(k in bar for k in ("bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c")):
        out: Dict[str, Any] = {}
        for k in ("bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c"):
            out[k] = _validate_finite_quote(bar[k], k)
        for suffix in ("o", "h", "l", "c"):
            if out[f"ask_{suffix}"] < out[f"bid_{suffix}"]:
                raise ValueError(
                    f"Invalid real Bid/Ask quote: ask_{suffix}={out[f'ask_{suffix}']} < bid_{suffix}={out[f'bid_{suffix}']}"
                )
        out["spread_used"] = round(out["ask_c"] - out["bid_c"], 8)
        out["spread_used_basis"] = "REAL_CLOSE_ASK_MINUS_BID"
        return out

    o = _validate_finite_quote(bar["open"], "open")
    h = _validate_finite_quote(bar["high"], "high")
    l = _validate_finite_quote(bar["low"], "low")
    cl = _validate_finite_quote(bar["close"], "close")

    if bar.get("spread") is not None:
        bar_sp = _validate_finite_quote(bar["spread"], "bar.spread")
        sp_basis = "BAR_REPRESENTATIVE_SPREAD"
    elif dynamic_spread_fn is not None and bar.get("datetime") is not None:
        bar_sp = _validate_finite_quote(dynamic_spread_fn(symbol, str(bar["datetime"])), "dynamic_spread")
        sp_basis = "DYNAMIC_INJECTED_BAR_SPREAD"
    else:
        bar_sp = _validate_finite_quote(spread, "spread")
        sp_basis = "CONFIG_FIXED_FALLBACK_SPREAD"

    if bar_sp < 0.0:
        raise ValueError(f"Spread must be finite and >= 0, got {bar_sp!r}")

    if price_basis == "bid":
        return {
            "bid_o": o, "bid_h": h, "bid_l": l, "bid_c": cl,
            "ask_o": o + bar_sp, "ask_h": h + bar_sp, "ask_l": l + bar_sp, "ask_c": cl + bar_sp,
            "spread_used": bar_sp,
            "spread_used_basis": sp_basis,
        }
    if price_basis == "mid":
        hs = bar_sp / 2.0
        return {
            "bid_o": o - hs, "bid_h": h - hs, "bid_l": l - hs, "bid_c": cl - hs,
            "ask_o": o + hs, "ask_h": h + hs, "ask_l": l + hs, "ask_c": cl + hs,
            "spread_used": bar_sp,
            "spread_used_basis": sp_basis,
        }
    raise ValueError(f"Unsupported price_basis: {price_basis!r}")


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
    order_type: str = "LIMIT",
) -> Dict:
    """
    Evaluate entry fill on a bar.
    Order execution policy:
      - LIMIT orders enforce limit price protection:
          BUY LIMIT:  fill_price <= entry_price (gap down fills at favorable ask_o; no adverse slippage above limit)
          SELL LIMIT: fill_price >= entry_price (gap up fills at favorable bid_o; no adverse slippage below limit)
      - MARKET / STOP orders apply adverse entry_slippage:
          BUY MARKET/STOP:  fill_price = reference_ask + entry_slippage
          SELL MARKET/STOP: fill_price = reference_bid - entry_slippage
    """
    if order_type not in ("LIMIT", "MARKET", "STOP"):
        raise ValueError(f"Unsupported order_type: {order_type!r}")

    pen = cfg.get_penetration(symbol)
    raw_entry_slip = cfg.get_entry_slippage(symbol)
    spread_mode = (
        "DYNAMIC_INJECTED"
        if sides.get("spread_used_basis") == "DYNAMIC_INJECTED_BAR_SPREAD"
        else str(cfg.params.get("spread_mode", "FIXED_FALLBACK"))
    )
    out = {
        "filled": False,
        "order_type": order_type,
        "requested_entry_price": float(entry_price),
        "fill_price": None,
        "slippage_applied": 0.0,
        "price_improvement": 0.0,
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
        "cost_assumptions": cfg.get_cost_metadata(
            symbol,
            spread_used=sides.get("spread_used"),
            spread_mode=spread_mode,
        ),
    }

    if direction == "BUY":
        if order_type == "LIMIT":
            if sides["ask_o"] <= entry_price:
                fill_px = float(sides["ask_o"])
                improvement = max(0.0, float(entry_price) - fill_px)
                slip_applied = 0.0
            elif sides["ask_l"] <= entry_price - pen:
                fill_px = float(entry_price)
                improvement = 0.0
                slip_applied = 0.0
            else:
                if sides["bid_h"] >= tp_price:
                    out["tp_touched_unfilled"] = True
                    out["outcome"] = "TP_TOUCHED_UNFILLED"
                return out
            if fill_px > float(entry_price) + 1e-12:
                raise AssertionError(f"BUY LIMIT fill_px {fill_px} exceeded limit {entry_price}")
        else:
            ref_px = max(float(sides["ask_o"]), float(entry_price)) if order_type == "STOP" else float(sides["ask_o"])
            fill_px = ref_px + raw_entry_slip
            improvement = 0.0
            slip_applied = raw_entry_slip

        sl_hit = sides["bid_l"] <= sl_price
        tp_hit = sides["bid_h"] >= tp_price
        mae = max(0.0, fill_px - sides["bid_l"])
        mfe_upper = max(0.0, sides["bid_h"] - fill_px)
        mfe_lower = max(0.0, sides["bid_c"] - fill_px)
    elif direction == "SELL":
        if order_type == "LIMIT":
            if sides["bid_o"] >= entry_price:
                fill_px = float(sides["bid_o"])
                improvement = max(0.0, fill_px - float(entry_price))
                slip_applied = 0.0
            elif sides["bid_h"] >= entry_price + pen:
                fill_px = float(entry_price)
                improvement = 0.0
                slip_applied = 0.0
            else:
                if sides["ask_l"] <= tp_price:
                    out["tp_touched_unfilled"] = True
                    out["outcome"] = "TP_TOUCHED_UNFILLED"
                return out
            if fill_px < float(entry_price) - 1e-12:
                raise AssertionError(f"SELL LIMIT fill_px {fill_px} below limit {entry_price}")
        else:
            ref_px = min(float(sides["bid_o"]), float(entry_price)) if order_type == "STOP" else float(sides["bid_o"])
            fill_px = ref_px - raw_entry_slip
            improvement = 0.0
            slip_applied = raw_entry_slip

        sl_hit = sides["ask_h"] >= sl_price
        tp_hit = sides["ask_l"] <= tp_price
        mae = max(0.0, sides["ask_h"] - fill_px)
        mfe_upper = max(0.0, fill_px - sides["ask_l"])
        mfe_lower = max(0.0, fill_px - sides["ask_c"])
    else:
        raise ValueError(f"Unknown direction: {direction!r}")

    out.update({
        "filled": True,
        "fill_price": fill_px,
        "slippage_applied": slip_applied,
        "price_improvement": round(improvement, 8),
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
