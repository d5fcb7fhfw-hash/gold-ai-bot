# -*- coding: utf-8 -*-
import copy
import datetime
import hashlib
import json
import os
import tempfile
import unittest
from config import load_config
from execution.fill_model import bar_bid_ask, evaluate_limit_fill_bar
from execution.position_manager import PositionSimulator
from research.metrics import compute_portfolio_metrics
from storage.trade_repository import TradeRepository


class _MockSubBarProvider:
    def __init__(self, bars=None, raise_exc=False):
        self.bars = bars if bars is not None else []
        self.raise_exc = raise_exc
        self.calls = []

    def fetch_sub_bars(self, symbol, start_utc_iso, end_utc_iso, target_minutes=1):
        self.calls.append((symbol, start_utc_iso, end_utc_iso, target_minutes))
        if self.raise_exc:
            raise RuntimeError("sub-bar feed timeout")
        return list(self.bars)


class TestPhase2AConfig(unittest.TestCase):
    def test_recursive_merge_preserves_siblings(self):
        cfg = load_config(overrides={"spread": {"XAU/USD": 0.5}})
        self.assertEqual(cfg.get_spread("XAU/USD"), 0.5)
        self.assertEqual(cfg.get_spread("USD/JPY"), 0.03)
        self.assertEqual(cfg.get_spread("EUR/USD"), 0.0003)

    def test_two_level_nested_partial_override(self):
        cfg = load_config(overrides={"cost_profiles": {"xm_zero_assumed": {"spread": {"XAU/USD": 0.15}}}})
        self.assertEqual(cfg.params["cost_profiles"]["xm_zero_assumed"]["spread"]["XAU/USD"], 0.15)
        self.assertEqual(cfg.params["cost_profiles"]["xm_zero_assumed"]["spread"]["JPY"], 0.010)
        self.assertEqual(cfg.params["cost_profiles"]["xm_zero_assumed"]["commission"]["amount"], 7.0)

    def test_active_cost_profile_actually_drives_getters_metadata_and_pnl(self):
        c_base = load_config(overrides={"active_cost_profile": "baseline_legacy"})
        c_kiwami = load_config(overrides={"active_cost_profile": "xm_kiwami_assumed"})
        c_zero = load_config(overrides={"active_cost_profile": "xm_zero_assumed"})

        self.assertEqual(c_base.get_spread("XAU/USD"), 0.40)
        self.assertEqual(c_kiwami.get_spread("XAU/USD"), 0.25)
        self.assertEqual(c_zero.get_spread("XAU/USD"), 0.12)

        self.assertEqual(c_base.get_entry_slippage("XAU/USD"), 0.0)
        self.assertEqual(c_zero.get_entry_slippage("XAU/USD"), 0.05)

        self.assertEqual(c_base.get_commission_in_price_units("XAU/USD"), 0.0)
        self.assertAlmostEqual(c_zero.get_commission_in_price_units("XAU/USD"), 0.07, places=6)

        meta_zero = c_zero.get_cost_metadata("XAU/USD")
        self.assertEqual(meta_zero["profile_name"], "xm_zero_assumed")
        self.assertEqual(meta_zero["spread"], c_zero.get_spread("XAU/USD"))
        self.assertEqual(meta_zero["entry_slippage"], c_zero.get_entry_slippage("XAU/USD"))
        self.assertEqual(meta_zero["stop_slippage"], c_zero.get_slippage("XAU/USD"))
        self.assertEqual(meta_zero["commission_amount"], 7.0)

        self.assertNotEqual(c_base.config_hash, c_kiwami.config_hash)
        self.assertNotEqual(c_kiwami.config_hash, c_zero.config_hash)
        self.assertEqual(c_zero.config_hash, load_config(overrides={"active_cost_profile": "xm_zero_assumed"}).config_hash)

        # Verify PositionSimulator PnL differs according to selected profile
        candles = [
            {"datetime": "2026-12-01T08:15:00+00:00", "open": 2650.0, "high": 2650.5, "low": 2649.0, "close": 2650.2},
            {"datetime": "2026-12-01T08:30:00+00:00", "open": 2650.2, "high": 2671.0, "low": 2650.0, "close": 2670.5},
        ]
        cutoff = datetime.datetime(2026, 12, 1, 10, 0, tzinfo=datetime.timezone.utc)
        pos_template = {
            "trade_id": "tr_prof_pnl",
            "symbol": "XAU/USD",
            "direction": "BUY",
            "grade": "A",
            "entry_price": 2650.0,
            "initial_sl": 2640.0,
            "initial_tp": 2670.0,
            "entry_signal_at": "2026-12-01T08:00:00+00:00",
        }
        res_base = PositionSimulator(copy.deepcopy(pos_template), c_base).step_bars(candles, cutoff)
        res_zero = PositionSimulator(copy.deepcopy(pos_template), c_zero).step_bars(candles, cutoff)
        # xm_zero_assumed deducts $7/lot (= 0.07 price = 0.007 R) commission, so net_r = 2.0 - 0.007 = 1.993
        self.assertAlmostEqual(res_base["realized_net_r"], 2.0, places=4)
        self.assertAlmostEqual(res_zero["realized_net_r"], 1.993, places=4)

    def test_rejects_unknown_key_and_invalid_types(self):
        with self.assertRaises(ValueError):
            load_config(overrides={"nonexistent_key": 123})
        with self.assertRaises(ValueError):
            load_config(overrides={"spread": {"BTC/USD": 10.0}})
        with self.assertRaises(ValueError):
            load_config(overrides={"active_cost_profile": "does_not_exist"})
        with self.assertRaises(ValueError):
            load_config(overrides={"spread": {"XAU/USD": True}})
        with self.assertRaises(ValueError):
            load_config(overrides={"spread": {"XAU/USD": "0.5"}})
        with self.assertRaises(ValueError):
            load_config(overrides={"spread": {"XAU/USD": float("nan")}})
        with self.assertRaises(ValueError):
            load_config(overrides={"spread": {"XAU/USD": float("inf")}})
        with self.assertRaises(ValueError):
            load_config(overrides={"spread": {"XAU/USD": -0.1}})
        with self.assertRaises(ValueError):
            load_config(overrides={"cost_profiles": {"xm_zero_assumed": {}}})
        with self.assertRaises(ValueError):
            load_config(overrides={"cost_profiles": {"xm_zero_assumed": {"commission": {"unit": "BAD_UNIT"}}}})

    def test_config_hash_determinism(self):
        c1 = load_config(overrides={"spread": {"XAU/USD": 0.5}})
        c2 = load_config(overrides={"spread": {"XAU/USD": 0.5}})
        c3 = load_config(overrides={"spread": {"XAU/USD": 0.45}})
        self.assertEqual(c1.config_hash, c2.config_hash)
        self.assertNotEqual(c1.config_hash, c3.config_hash)


class TestPhase2AMetricsChronological(unittest.TestCase):
    def test_mdd_is_chronological_independent_of_input_order_and_timezone_offsets(self):
        # +00:00 and +09:00 representing identical UTC instant (2026-12-01T10:00:00Z)
        t_utc = {"trade_id": "t_a", "status": "CLOSED", "exit_time": "2026-12-01T10:00:00+00:00", "realized_net_r": 2.0}
        t_jst = {"trade_id": "t_b", "status": "CLOSED", "exit_time": "2026-12-01T19:00:00+09:00", "realized_net_r": -1.0}
        t_later = {"trade_id": "t_c", "status": "CLOSED", "exit_time": "2026-12-01T19:30:00+09:00", "realized_net_r": -1.0}

        inp_1 = [t_later, t_jst, t_utc]
        inp_2 = [t_utc, t_jst, t_later]
        snap = copy.deepcopy(inp_1)

        m1 = compute_portfolio_metrics(inp_1)
        m2 = compute_portfolio_metrics(inp_2)

        self.assertEqual(m1["ordered_trade_ids"], ["t_a", "t_b", "t_c"])
        self.assertEqual(m2["ordered_trade_ids"], ["t_a", "t_b", "t_c"])
        self.assertEqual(m1["max_drawdown_r"], 2.0)
        self.assertEqual(m2["max_drawdown_r"], 2.0)
        self.assertEqual(inp_1, snap)

    def test_rejects_naive_or_invalid_timestamps(self):
        naive = [{"trade_id": "t_naive", "status": "CLOSED", "exit_time": "2026-12-01T10:00:00", "realized_net_r": 1.0}]
        with self.assertRaises(ValueError) as ctx:
            compute_portfolio_metrics(naive)
        self.assertIn("t_naive", str(ctx.exception))

        bad = [{"trade_id": "t_bad", "status": "CLOSED", "exit_time": "not-a-timestamp", "realized_net_r": 1.0}]
        with self.assertRaises(ValueError) as ctx2:
            compute_portfolio_metrics(bad)
        self.assertIn("t_bad", str(ctx2.exception))

    def test_consecutive_loss_definitions_with_breakeven(self):
        trades = [
            {"trade_id": "1", "status": "CLOSED", "exit_time": "2026-12-01T01:00:00Z", "realized_net_r": -1.0},
            {"trade_id": "2", "status": "CLOSED", "exit_time": "2026-12-01T02:00:00Z", "realized_net_r": 0.0},
            {"trade_id": "3", "status": "CLOSED", "exit_time": "2026-12-01T03:00:00Z", "realized_net_r": -1.0},
        ]
        m = compute_portfolio_metrics(trades)
        self.assertEqual(m["max_consecutive_losses"], 1)
        self.assertEqual(m["max_consecutive_non_wins"], 3)


class TestPhase2ACostAndAmbiguity(unittest.TestCase):
    def _base_pos(self, direction="BUY", grade="A", entry=2650.0, sl=2640.0, tp=2670.0, order_type="LIMIT"):
        return {
            "trade_id": "tr_p2a_test",
            "symbol": "XAU/USD",
            "direction": direction,
            "grade": grade,
            "order_type": order_type,
            "entry_price": entry,
            "initial_sl": sl,
            "initial_tp": tp,
            "entry_signal_at": "2026-12-01T08:00:00+00:00",
            "expire_at": "2026-12-01T14:00:00+00:00",
            "atr1h": 8.0,
        }

    def test_limit_orders_never_fill_worse_than_limit_and_support_favorable_gap(self):
        cfg = load_config(overrides={"active_cost_profile": "xm_zero_assumed", "penetration": {"XAU/USD": 0.0}})
        # Even when entry_slippage=0.05 in profile, LIMIT order must not violate limit price
        bar_touch = {"open": 2651.0, "high": 2652.0, "low": 2649.5, "close": 2650.5}
        sides_touch = bar_bid_ask(bar_touch, spread=0.20, price_basis="mid")
        res_buy = evaluate_limit_fill_bar("BUY", 2650.0, 2640.0, 2670.0, sides_touch, "XAU/USD", cfg, order_type="LIMIT")
        self.assertTrue(res_buy["filled"])
        self.assertLessEqual(res_buy["fill_price"], 2650.0)
        self.assertEqual(res_buy["slippage_applied"], 0.0)

        # Favorable gap down for BUY LIMIT: ask_o = 2648.1 <= 2650.0 -> fills at 2648.1 with price improvement
        bar_gap_buy = {"open": 2648.0, "high": 2651.0, "low": 2647.5, "close": 2650.5}
        sides_gap_buy = bar_bid_ask(bar_gap_buy, spread=0.20, price_basis="mid")
        res_gap_buy = evaluate_limit_fill_bar("BUY", 2650.0, 2640.0, 2670.0, sides_gap_buy, "XAU/USD", cfg, order_type="LIMIT")
        self.assertEqual(res_gap_buy["fill_price"], 2648.1)
        self.assertAlmostEqual(res_gap_buy["price_improvement"], 1.9, places=6)

        # SELL LIMIT: fill_price >= 2650.0 always; favorable gap up fills at bid_o
        bar_gap_sell = {"open": 2652.0, "high": 2653.0, "low": 2649.0, "close": 2649.5}
        sides_gap_sell = bar_bid_ask(bar_gap_sell, spread=0.20, price_basis="mid")
        res_gap_sell = evaluate_limit_fill_bar("SELL", 2650.0, 2660.0, 2630.0, sides_gap_sell, "XAU/USD", cfg, order_type="LIMIT")
        self.assertGreaterEqual(res_gap_sell["fill_price"], 2650.0)
        self.assertEqual(res_gap_sell["fill_price"], 2651.9)

        # MARKET order applies adverse entry_slippage (0.05)
        res_mkt = evaluate_limit_fill_bar("BUY", 2650.0, 2640.0, 2670.0, sides_touch, "XAU/USD", cfg, order_type="MARKET")
        self.assertAlmostEqual(res_mkt["fill_price"], sides_touch["ask_o"] + 0.05, places=6)
        self.assertEqual(res_mkt["slippage_applied"], 0.05)

    def test_bid_ask_and_dynamic_spread_validation(self):
        # ask < bid must raise ValueError
        bad_real = {
            "bid_o": 2650.5, "bid_h": 2651.0, "bid_l": 2650.0, "bid_c": 2650.5,
            "ask_o": 2650.0, "ask_h": 2651.0, "ask_l": 2650.0, "ask_c": 2650.5,
        }
        with self.assertRaises(ValueError):
            bar_bid_ask(bad_real, spread=0.2)

        # negative or NaN dynamic spread must raise ValueError
        bar = {"datetime": "2026-12-01T08:15:00+00:00", "open": 2650.0, "high": 2651.0, "low": 2649.0, "close": 2650.5}
        with self.assertRaises(ValueError):
            bar_bid_ask(bar, spread=0.2, dynamic_spread_fn=lambda s, t: -0.1)
        with self.assertRaises(ValueError):
            bar_bid_ask(bar, spread=0.2, dynamic_spread_fn=lambda s, t: float("nan"))

    def test_sub_bar_replay_resolves_ambiguous_15m_bar_and_handles_missing_data(self):
        cfg = load_config(overrides={"spread": {"XAU/USD": 0.0001}, "slippage_sl": {"XAU/USD": 0.0}, "penetration": {"XAU/USD": 0.0}})
        cutoff = datetime.datetime(2026, 12, 1, 10, 0, tzinfo=datetime.timezone.utc)

        # 15m bar touches both SL (2640) and TP (2670) after fill at 2650
        coarse_candles = [
            {"datetime": "2026-12-01T08:15:00+00:00", "open": 2650.5, "high": 2672.0, "low": 2638.0, "close": 2665.0},
        ]
        # 1m sub-bars show entry at 08:16, TP hit at 08:18 BEFORE SL drop at 08:25
        sub_1m = [
            {"datetime": "2026-12-01T08:16:00+00:00", "open": 2650.5, "high": 2651.0, "low": 2649.8, "close": 2650.5},
            {"datetime": "2026-12-01T08:16:00+00:00", "open": 2650.5, "high": 2651.0, "low": 2649.8, "close": 2650.5},  # duplicate timestamp
            {"datetime": "2026-12-01T08:18:00+00:00", "open": 2655.0, "high": 2671.0, "low": 2654.0, "close": 2670.5},
            {"datetime": "2026-12-01T08:25:00+00:00", "open": 2660.0, "high": 2660.0, "low": 2638.0, "close": 2640.0},
        ]
        provider = _MockSubBarProvider(bars=sub_1m)
        res_replayed = PositionSimulator(self._base_pos(), cfg, sub_bar_provider=provider).step_bars(coarse_candles, cutoff)
        self.assertEqual(res_replayed["status"], "CLOSED")
        self.assertEqual(res_replayed["exit_reason"], "TP")
        self.assertEqual(res_replayed["resolution_minutes"], 1)
        self.assertEqual(res_replayed["data_source"], "SUB_BAR_1M_REPLAY")
        self.assertEqual(len([e for e in res_replayed["events"] if e["event_type"] == "ENTRY_FILL"]), 1)

        # Empty sub-bar data falls back conservatively with explicit ambiguity flag
        empty_provider = _MockSubBarProvider(bars=[])
        res_missing = PositionSimulator(self._base_pos(), cfg, sub_bar_provider=empty_provider).step_bars(coarse_candles, cutoff)
        self.assertEqual(res_missing["exit_reason"], "SL_IN_FILL_BAR")
        self.assertIn("SUB_BAR_REPLAY_UNAVAILABLE", res_missing["ambiguity_flags"])

        # Exception in sub-bar provider records SUB_BAR_REPLAY_ERROR
        err_provider = _MockSubBarProvider(raise_exc=True)
        res_err = PositionSimulator(self._base_pos(), cfg, sub_bar_provider=err_provider).step_bars(coarse_candles, cutoff)
        self.assertIn("SUB_BAR_REPLAY_ERROR", res_err["ambiguity_flags"])


class TestPhase2AMigrationCounts(unittest.TestCase):
    def test_v4_migration_bucket_counts_sum_to_seen_and_preserve_source_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "test.db")
            v4_path = os.path.join(tmp, "trade_log.json")
            valid_rec = {
                "setup_id": "s1",
                "symbol": "XAU/USD",
                "direction": "BUY",
                "entry_price": 2650.0,
                "sl": 2640.0,
                "tp": 2670.0,
                "status": "CLOSED",
                "result": "WIN",
                "pnl_r": 2.0,
                "signal_generated_at": "2026-12-01T08:00:00+00:00",
                "closed_at_utc": "2026-12-01T10:00:00+00:00",
            }
            invalid_rec = {"setup_id": "bad1", "symbol": "XAU/USD"}  # missing direction/prices
            payload = {
                "closed_history": [valid_rec, invalid_rec],
                "open_positions": [valid_rec],  # duplicate setup_id + timestamp
                "cancelled_history": "not_a_list",
                "ambiguous_history": [],
            }
            with open(v4_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            with open(v4_path, "rb") as f:
                hash_before = hashlib.sha256(f.read()).hexdigest()

            repo = TradeRepository(db_path)
            rep1 = repo.import_v4_trade_log(v4_path)
            sb = rep1["source_buckets"]
            for b in ("open_positions", "closed_history", "ambiguous_history"):
                self.assertEqual(
                    sb["seen"][b],
                    sb["imported"][b] + sb["skipped_duplicate"][b] + sb["rejected"][b],
                )
            self.assertEqual(rep1["total_records"], 3)
            self.assertEqual(rep1["imported_records"], 1)
            self.assertEqual(rep1["skipped_duplicate_records"], 1)
            self.assertEqual(rep1["rejected_records"], 1)
            self.assertEqual(len(rep1["invalid_buckets"]), 1)

            rep2 = repo.import_v4_trade_log(v4_path)
            self.assertEqual(rep2["imported_records"], 0)
            self.assertEqual(rep2["skipped_duplicate_records"], 2)
            self.assertEqual(rep2["rejected_records"], 1)

            with open(v4_path, "rb") as f:
                hash_after = hashlib.sha256(f.read()).hexdigest()
            self.assertEqual(hash_before, hash_after)


if __name__ == "__main__":
    unittest.main()
