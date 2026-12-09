# -*- coding: utf-8 -*-
import datetime
from typing import Any, Callable, Dict, List, Optional
from config import ConfigSnapshot, ENGINE_VERSION
from data.normalizer import ceil_to_bar_utc, ensure_utc, parse_timestamp_utc
from execution.fill_model import (
    SubBarReplayProvider,
    bar_bid_ask,
    compute_stop_exit_price,
    compute_tp_exit_price,
    evaluate_limit_fill_bar,
)


class PositionSimulator:
    def __init__(
        self,
        position: Dict[str, Any],
        cfg: ConfigSnapshot,
        dynamic_spread_fn: Optional[Callable[[str, str], float]] = None,
        data_source: str = "SYNTHETIC_BAR",
        sub_bar_provider: Optional[SubBarReplayProvider] = None,
    ):
        self.pos = position
        self.cfg = cfg
        self.dynamic_spread_fn = dynamic_spread_fn
        self.data_source = str(position.get("data_source") or data_source)
        self.sub_bar_provider = sub_bar_provider
        self.resolution_minutes = int(position.get("resolution_minutes", 15))
        self.order_type = str(position.get("order_type", "LIMIT")).upper()

        self.symbol = position["symbol"]
        self.direction = position["direction"]
        self.entry_price = float(position["entry_price"])
        self.requested_entry_price = float(position.get("requested_entry_price", self.entry_price))
        self.initial_sl = float(position["initial_sl"])
        self.initial_tp = float(position["initial_tp"])
        self.initial_risk_price = abs(self.entry_price - self.initial_sl)
        if self.initial_risk_price <= 0:
            raise ValueError("initial_risk_price must be positive")

        self.grade = position.get("grade", "A")
        self.status = position.get("status", "PENDING")
        self.remaining_fraction = float(position.get("remaining_fraction", 1.0))
        self.realized_gross_r = float(position.get("realized_gross_r", 0.0))
        self.realized_gross_price = float(position.get("realized_gross_price", 0.0))

        self.active_sl = float(position.get("active_sl", self.initial_sl))
        self.be_moved = bool(position.get("be_moved", False))
        self.partial_done = bool(position.get("partial_done", False))
        self.trailing_active = bool(position.get("trailing_active", False))
        self.fill_bar_tp_unresolved = bool(position.get("fill_bar_tp_unresolved", False))

        self.mae_price = float(position.get("mae_price", 0.0))
        self.mfe_price = float(position.get("mfe_price", 0.0))
        self.mfe_timestamp: Optional[str] = position.get("mfe_timestamp")
        self.mae_timestamp: Optional[str] = position.get("mae_timestamp")
        self.bars_in_trade = int(position.get("bars_in_trade", 0))

        self.events: List[Dict[str, Any]] = list(position.get("events", []))
        self.ambiguity_flags: List[str] = list(position.get("ambiguity_flags", []))
        self.last_cost_assumptions: Dict[str, Any] = self.cfg.get_cost_metadata(
            self.symbol,
            spread_mode="DYNAMIC_INJECTED" if self.dynamic_spread_fn else str(self.cfg.params.get("spread_mode", "FIXED_FALLBACK")),
        )

        sig_dt = parse_timestamp_utc(position["entry_signal_at"])
        self.sim_start_utc = parse_timestamp_utc(
            position.get("simulation_start_time") or ceil_to_bar_utc(sig_dt, 15).isoformat()
        )
        self.expire_at_utc = parse_timestamp_utc(
            position.get("expire_at") or (sig_dt + datetime.timedelta(hours=float(position.get("expire_hours", 4)))).isoformat()
        )
        self.last_checked_utc = (
            parse_timestamp_utc(position["last_checked"]) if position.get("last_checked") else self.sim_start_utc
        )

    def _add_ambiguity(self, flag: str) -> None:
        if flag not in self.ambiguity_flags:
            self.ambiguity_flags.append(flag)

    def _record_event(
        self,
        event_type: str,
        ts_iso: str,
        price: Optional[float],
        fraction: float,
        gross_r: float,
        reason: str,
        meta: Optional[Dict] = None,
    ) -> None:
        ev_idx = len(self.events) + 1
        trade_id = self.pos.get("trade_id", "sim_trade")
        merged_meta = dict(meta or {})
        merged_meta.setdefault("cost_assumptions", dict(self.last_cost_assumptions))
        merged_meta.setdefault("resolution_minutes", self.resolution_minutes)
        merged_meta.setdefault("data_source", self.data_source)
        self.events.append({
            "event_id": f"{trade_id}_ev_{ev_idx:03d}",
            "trade_id": trade_id,
            "event_type": event_type,
            "timestamp": ts_iso,
            "price": round(price, 5) if price is not None else None,
            "quantity": fraction,
            "quantity_fraction": fraction,
            "realized_pnl": round(gross_r * self.initial_risk_price, 5),
            "realized_r": round(gross_r, 4),
            "event_reason": reason,
            "metadata": merged_meta,
        })

    def _execute_partial_close(self, exit_price: float, fraction: float, ts_iso: str, reason: str) -> None:
        if self.partial_done or fraction <= 0 or fraction > self.remaining_fraction + 1e-9:
            return
        actual_frac = min(fraction, self.remaining_fraction)
        price_diff = (exit_price - self.entry_price) if self.direction == "BUY" else (self.entry_price - exit_price)
        gross_r = (price_diff / self.initial_risk_price) * actual_frac
        self.realized_gross_r += gross_r
        self.realized_gross_price += price_diff * actual_frac
        self.remaining_fraction = round(max(0.0, self.remaining_fraction - actual_frac), 6)
        self._record_event(
            "PARTIAL_CLOSE",
            ts_iso,
            exit_price,
            actual_frac,
            gross_r,
            reason,
            meta={"ambiguous_intrabar": self.resolution_minutes > 1},
        )

    def _finalize(self, terminal_status: str, exit_price: Optional[float], ts_iso: str, reason: str) -> Dict[str, Any]:
        if terminal_status == "CLOSED" and self.remaining_fraction > 0 and exit_price is not None:
            price_diff = (exit_price - self.entry_price) if self.direction == "BUY" else (self.entry_price - exit_price)
            rem_gross_r = (price_diff / self.initial_risk_price) * self.remaining_fraction
            self.realized_gross_r += rem_gross_r
            self.realized_gross_price += price_diff * self.remaining_fraction
            self._record_event("EXIT", ts_iso, exit_price, self.remaining_fraction, rem_gross_r, reason)
            self.remaining_fraction = 0.0
        elif terminal_status == "CANCELLED":
            self._record_event("ORDER_CANCEL", ts_iso, exit_price, 0.0, 0.0, reason)
        elif terminal_status == "AMBIGUOUS":
            self._record_event("AMBIGUOUS_EXIT", ts_iso, exit_price, self.remaining_fraction, 0.0, reason)

        comm_price = self.cfg.get_commission_in_price_units(self.symbol)
        comm_r = (comm_price / self.initial_risk_price) if terminal_status == "CLOSED" else 0.0
        net_r = round(self.realized_gross_r - comm_r, 4) if terminal_status == "CLOSED" else 0.0
        net_price = round(self.realized_gross_price - (comm_price if terminal_status == "CLOSED" else 0.0), 5)

        mae_r = round(self.mae_price / self.initial_risk_price, 4)
        mfe_r = round(self.mfe_price / self.initial_risk_price, 4)

        mfe_capture = None
        giveback_r = None
        if terminal_status == "CLOSED" and mfe_r > 0:
            mfe_capture = round(net_r / mfe_r, 4)
            giveback_r = round(max(0.0, mfe_r - net_r), 4)

        self.status = terminal_status
        self.pos.update({
            "status": terminal_status,
            "result": ("WIN" if net_r > 0 else "LOSS") if terminal_status == "CLOSED" else terminal_status,
            "order_type": self.order_type,
            "requested_entry_price": self.requested_entry_price,
            "close_price": round(exit_price, 5) if exit_price is not None else None,
            "exit_time": ts_iso,
            "exit_reason": reason,
            "remaining_fraction": self.remaining_fraction,
            "realized_gross_r": round(self.realized_gross_r, 4),
            "realized_net_r": net_r,
            "realized_net_pnl": net_price,
            "mae_price": round(self.mae_price, 5),
            "mfe_price": round(self.mfe_price, 5),
            "mae_r": mae_r,
            "mfe_r": mfe_r,
            "mfe_timestamp": self.mfe_timestamp,
            "mae_timestamp": self.mae_timestamp,
            "mfe_capture_ratio": mfe_capture,
            "giveback_r": giveback_r,
            "ambiguity_flags": self.ambiguity_flags,
            "resolution_minutes": self.resolution_minutes,
            "data_source": self.data_source,
            "cost_assumptions": dict(self.last_cost_assumptions),
            "events": self.events,
            "engine_version": ENGINE_VERSION,
        })
        return self.pos

    def _try_sub_bar_replay(
        self,
        t0: datetime.datetime,
        t1: datetime.datetime,
        enable_dynamic_exit: bool,
    ) -> Optional[Dict[str, Any]]:
        """
        Replay a single ambiguous coarse bar using 1-minute sub-bars from sub_bar_provider.
        Returns finalized/updated position dict if sub-bars were valid and processed;
        returns None after recording explicit ambiguity flags if sub-bars are unavailable/invalid.
        """
        if self.sub_bar_provider is None:
            return None
        try:
            raw_sub = self.sub_bar_provider.fetch_sub_bars(
                self.symbol,
                t0.isoformat(),
                t1.isoformat(),
                target_minutes=1,
            )
        except Exception:
            self._add_ambiguity("SUB_BAR_REPLAY_ERROR")
            self.data_source = f"{self.data_source}|SUB_BAR_ERROR_FALLBACK"
            return None

        if not raw_sub:
            self._add_ambiguity("SUB_BAR_REPLAY_UNAVAILABLE")
            self.data_source = f"{self.data_source}|SUB_BAR_MISSING_FALLBACK"
            return None

        # Normalize, deduplicate by timestamp, and sort chronologically
        dedup: Dict[datetime.datetime, Dict[str, Any]] = {}
        for sb in raw_sub:
            if not isinstance(sb, dict) or "datetime" not in sb:
                continue
            sdt = parse_timestamp_utc(sb["datetime"])
            if t0 <= sdt < t1 and sdt not in dedup:
                dedup[sdt] = sb

        ordered_times = sorted(dedup.keys())
        if not ordered_times:
            self._add_ambiguity("SUB_BAR_REPLAY_INSUFFICIENT_COVERAGE")
            self.data_source = f"{self.data_source}|SUB_BAR_COVERAGE_FALLBACK"
            return None

        ordered_sub_bars = [dedup[k] for k in ordered_times]
        saved_provider = self.sub_bar_provider
        self.sub_bar_provider = None
        self.data_source = "SUB_BAR_1M_REPLAY"
        try:
            res = self.step_bars(
                ordered_sub_bars,
                cutoff_utc=t1,
                bar_minutes=1,
                enable_dynamic_exit=enable_dynamic_exit,
            )
            self.resolution_minutes = 1
            res["resolution_minutes"] = 1
            res["data_source"] = "SUB_BAR_1M_REPLAY"
            return res
        finally:
            self.sub_bar_provider = saved_provider

    def step_bars(
        self,
        candles: List[Dict],
        cutoff_utc: datetime.datetime,
        bar_minutes: int = 15,
        enable_dynamic_exit: bool = True,
    ) -> Dict[str, Any]:
        cutoff = ensure_utc(cutoff_utc)
        spread = self.cfg.get_spread(self.symbol)
        slippage = self.cfg.get_slippage(self.symbol)
        basis = self.cfg.params.get("price_basis", "mid")
        tp_policy = self.cfg.params.get("tp_limit_policy", "EXACT_NO_POSITIVE_SLIPPAGE")
        delta = datetime.timedelta(minutes=bar_minutes)
        self.resolution_minutes = bar_minutes

        for bar in candles:
            t0 = parse_timestamp_utc(bar["datetime"])
            t1 = t0 + delta
            if t0 < self.sim_start_utc or t1 <= self.last_checked_utc:
                continue
            if t1 > cutoff:
                break

            ts_iso = t1.isoformat()
            sides = bar_bid_ask(bar, spread, basis, dynamic_spread_fn=self.dynamic_spread_fn, symbol=self.symbol)
            self.last_cost_assumptions = self.cfg.get_cost_metadata(
                self.symbol,
                spread_used=sides.get("spread_used", spread),
                spread_mode="DYNAMIC_INJECTED" if self.dynamic_spread_fn else str(self.cfg.params.get("spread_mode", "FIXED_FALLBACK")),
            )

            # Check if coarse bar has intrabar ambiguity and sub_bar_provider is attached
            if bar_minutes > 1 and self.sub_bar_provider is not None:
                coarse_ambiguous = False
                if self.status == "PENDING" and t1 <= self.expire_at_utc:
                    probe_fill = evaluate_limit_fill_bar(
                        self.direction,
                        self.entry_price,
                        self.initial_sl,
                        self.initial_tp,
                        sides,
                        self.symbol,
                        self.cfg,
                        granularity_minutes=bar_minutes,
                        data_source=self.data_source,
                        order_type=self.order_type,
                    )
                    if probe_fill["filled"] and (probe_fill["sl_hit"] or probe_fill["tp_hit"]):
                        coarse_ambiguous = True
                elif self.status == "OPEN":
                    if self.direction == "BUY":
                        c_sl = sides["bid_l"] <= self.active_sl
                        c_tp = sides["bid_h"] >= self.initial_tp
                    else:
                        c_sl = sides["ask_h"] >= self.active_sl
                        c_tp = sides["ask_l"] <= self.initial_tp
                    if c_sl and c_tp:
                        coarse_ambiguous = True

                if coarse_ambiguous:
                    replayed = self._try_sub_bar_replay(t0, t1, enable_dynamic_exit)
                    if replayed is not None:
                        self.last_checked_utc = t1
                        self.pos["last_checked"] = ts_iso
                        if self.status in ("CLOSED", "CANCELLED", "AMBIGUOUS"):
                            return replayed
                        continue

            self.last_checked_utc = t1
            self.pos["last_checked"] = ts_iso

            if self.status == "PENDING":
                if t1 > self.expire_at_utc:
                    return self._finalize("CANCELLED", self.entry_price, self.expire_at_utc.isoformat(), "ORDER_EXPIRED")

                fill_res = evaluate_limit_fill_bar(
                    self.direction,
                    self.entry_price,
                    self.initial_sl,
                    self.initial_tp,
                    sides,
                    self.symbol,
                    self.cfg,
                    granularity_minutes=bar_minutes,
                    data_source=self.data_source,
                    order_type=self.order_type,
                )
                if fill_res["filled"]:
                    self.status = "OPEN"
                    self.entry_price = float(fill_res["fill_price"])
                    self.initial_risk_price = abs(self.entry_price - self.initial_sl)
                    self.pos["entry_price"] = self.entry_price
                    self.pos["entry_filled_at"] = ts_iso
                    self.pos["status"] = "OPEN"
                    for flg in fill_res["ambiguity_flags"]:
                        self._add_ambiguity(flg)

                    if fill_res["mae_price"] > self.mae_price:
                        self.mae_price = fill_res["mae_price"]
                        self.mae_timestamp = ts_iso
                    if fill_res["mfe_lower_price"] > self.mfe_price:
                        self.mfe_price = fill_res["mfe_lower_price"]
                        self.mfe_timestamp = ts_iso

                    self._record_event(
                        "ENTRY_FILL",
                        ts_iso,
                        self.entry_price,
                        1.0,
                        0.0,
                        "LIMIT_FILLED" if self.order_type == "LIMIT" else f"{self.order_type}_FILLED",
                        meta={
                            "order_type": self.order_type,
                            "requested_entry_price": self.requested_entry_price,
                            "slippage_applied": fill_res["slippage_applied"],
                            "price_improvement": fill_res["price_improvement"],
                        },
                    )

                    if fill_res["outcome"] == "FILLED_TP_TOUCHED_ORDER_UNKNOWN":
                        self.fill_bar_tp_unresolved = True
                        self.pos["fill_bar_tp_unresolved"] = True

                    if fill_res["sl_hit"]:
                        px, _ = compute_stop_exit_price(self.direction, self.initial_sl, sides, slippage)
                        return self._finalize("CLOSED", px, ts_iso, "SL_IN_FILL_BAR")
                    continue

                if fill_res["tp_touched_unfilled"]:
                    return self._finalize("CANCELLED", self.entry_price, ts_iso, "TP_TOUCHED_UNFILLED")
                continue

            self.bars_in_trade += 1
            self.pos["bars_in_trade"] = self.bars_in_trade

            if self.direction == "BUY":
                bar_mae = max(0.0, self.entry_price - sides["bid_l"])
                bar_mfe = max(0.0, sides["bid_h"] - self.entry_price)
                hit_sl = sides["bid_l"] <= self.active_sl
                hit_tp = sides["bid_h"] >= self.initial_tp
            else:
                bar_mae = max(0.0, sides["ask_h"] - self.entry_price)
                bar_mfe = max(0.0, self.entry_price - sides["ask_l"])
                hit_sl = sides["ask_h"] >= self.active_sl
                hit_tp = sides["ask_l"] <= self.initial_tp

            if bar_mae > self.mae_price:
                self.mae_price = bar_mae
                self.mae_timestamp = ts_iso
            if bar_mfe > self.mfe_price:
                self.mfe_price = bar_mfe
                self.mfe_timestamp = ts_iso

            if self.fill_bar_tp_unresolved:
                if hit_sl:
                    px, _ = compute_stop_exit_price(self.direction, self.active_sl, sides, slippage)
                    return self._finalize("CLOSED", px, ts_iso, "SL_AFTER_UNRESOLVED_FILL")
                beyond_open = (
                    sides["bid_o"] >= self.initial_tp if self.direction == "BUY" else sides["ask_o"] <= self.initial_tp
                )
                dipped = (
                    sides["bid_l"] < self.initial_tp if self.direction == "BUY" else sides["ask_h"] > self.initial_tp
                )
                if beyond_open and not dipped:
                    self._add_ambiguity("AMBIGUOUS_TP_AFTER_FILL_NOT_CONFIRMABLE")
                    return self._finalize("AMBIGUOUS", self.initial_tp, ts_iso, "AMBIGUOUS_TP_AFTER_FILL")
                self.fill_bar_tp_unresolved = False
                self.pos["fill_bar_tp_unresolved"] = False
                if beyond_open and dipped:
                    hit_tp = False

            if hit_sl:
                if hit_tp:
                    self._add_ambiguity("AMBIGUOUS_INTRABAR_SL_AND_TP")
                px, gap = compute_stop_exit_price(self.direction, self.active_sl, sides, slippage)
                reason = "TRAIL_SL" if self.trailing_active else ("BE_SL" if self.be_moved else "SL")
                if gap:
                    reason += "_GAP"
                return self._finalize("CLOSED", px, ts_iso, reason)

            if hit_tp and not (self.grade == "B" and self.trailing_active):
                tp_px, _ = compute_tp_exit_price(self.direction, self.initial_tp, sides, tp_policy)
                return self._finalize("CLOSED", tp_px, ts_iso, "TP")

            if enable_dynamic_exit:
                bar_best_r = bar_mfe / self.initial_risk_price

                ts_bars = int(self.cfg.params.get("time_stop_bars", 12))
                ts_min_mfe = float(self.cfg.params.get("time_stop_min_mfe_r", 0.30))
                if self.bars_in_trade >= ts_bars and (self.mfe_price / self.initial_risk_price) < ts_min_mfe:
                    exit_px = sides["bid_c"] if self.direction == "BUY" else sides["ask_c"]
                    return self._finalize("CLOSED", exit_px, ts_iso, "TIME_STOP")

                if not self.partial_done:
                    trig_r = float(self.cfg.params["a_partial_r" if self.grade == "A" else "b_partial_r"])
                    p_frac = float(self.cfg.params["a_partial_frac" if self.grade == "A" else "b_partial_frac"])
                    if bar_best_r >= trig_r:
                        if bar_minutes > 1:
                            self._add_ambiguity("AMBIGUOUS_INTRABAR_PARTIAL_ORDER")
                        partial_px = (
                            self.entry_price + trig_r * self.initial_risk_price
                            if self.direction == "BUY"
                            else self.entry_price - trig_r * self.initial_risk_price
                        )
                        self._execute_partial_close(partial_px, p_frac, ts_iso, f"PARTIAL_AT_{trig_r}R")
                        self.partial_done = True
                        self.pos["partial_done"] = True

                if not self.be_moved and bar_best_r >= float(self.cfg.params["be_min_r"]):
                    if bar_minutes > 1:
                        self._add_ambiguity("AMBIGUOUS_INTRABAR_BE_NEXT_BAR_ACTIVE")
                    buf = float(self.cfg.params["be_buffer_r"]) * self.initial_risk_price
                    new_sl = self.entry_price + buf if self.direction == "BUY" else self.entry_price - buf
                    if (self.direction == "BUY" and new_sl > self.active_sl) or (
                        self.direction == "SELL" and new_sl < self.active_sl
                    ):
                        self.active_sl = new_sl
                        self.be_moved = True
                        self.pos["active_sl"] = self.active_sl
                        self.pos["be_moved"] = True
                        self._record_event("STOP_MOVE", ts_iso, self.active_sl, self.remaining_fraction, 0.0, "BE_MOVE")

                if self.grade == "B" and bar_best_r >= float(self.cfg.params["b_trail_start_r"]):
                    if bar_minutes > 1:
                        self._add_ambiguity("AMBIGUOUS_INTRABAR_TRAIL_NEXT_BAR_ACTIVE")
                    atr_val = float(self.pos.get("atr1h") or self.initial_risk_price)
                    mult = float(self.cfg.params["atr_trail_multiplier"])
                    if self.direction == "BUY":
                        cand_sl = sides["bid_h"] - mult * atr_val
                        if cand_sl > self.active_sl:
                            self.active_sl = cand_sl
                            self.trailing_active = True
                            self.pos["active_sl"] = self.active_sl
                            self.pos["trailing_active"] = True
                            self._record_event("TRAIL_UPDATE", ts_iso, self.active_sl, self.remaining_fraction, 0.0, "ATR_TRAIL")
                    else:
                        cand_sl = sides["ask_l"] + mult * atr_val
                        if cand_sl < self.active_sl:
                            self.active_sl = cand_sl
                            self.trailing_active = True
                            self.pos["active_sl"] = self.active_sl
                            self.pos["trailing_active"] = True
                            self._record_event("TRAIL_UPDATE", ts_iso, self.active_sl, self.remaining_fraction, 0.0, "ATR_TRAIL")

        if self.status == "PENDING" and cutoff >= self.expire_at_utc:
            return self._finalize("CANCELLED", self.entry_price, self.expire_at_utc.isoformat(), "ORDER_EXPIRED")

        self.pos.update({
            "status": self.status,
            "order_type": self.order_type,
            "requested_entry_price": self.requested_entry_price,
            "remaining_fraction": self.remaining_fraction,
            "realized_gross_r": round(self.realized_gross_r, 4),
            "mae_price": round(self.mae_price, 5),
            "mfe_price": round(self.mfe_price, 5),
            "mae_r": round(self.mae_price / self.initial_risk_price, 4),
            "mfe_r": round(self.mfe_price / self.initial_risk_price, 4),
            "ambiguity_flags": self.ambiguity_flags,
            "resolution_minutes": self.resolution_minutes,
            "data_source": self.data_source,
            "cost_assumptions": dict(self.last_cost_assumptions),
            "events": self.events,
        })
        return self.pos
