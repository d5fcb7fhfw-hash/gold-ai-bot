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

    def test_rejects_unknown_key(self):
        with self.assertRaises(ValueError):
            load_config(overrides={"nonexistent_key": 123})
        with self.assertRaises(ValueError):
            load_config(overrides={"spread": {"BTC/USD": 10.0}})

    def test_rejects_non_finite_or_invalid_values(self):
        with self.assertRaises(ValueError):
            load_config(overrides={"spread": {"XAU/USD": float("nan")}})
        with self.assertRaises(ValueError):
            load_config(overrides={"spread": {"XAU/USD": -0.1}})

    def test_config_hash_determinism(self):
        c1 = load_config(overrides={"spread": {"XAU/USD": 0.5}})
        c2 = load_config(overrides={"spread": {"XAU/USD": 0.5}})
        c3 = load_config(overrides={"spread": {"XAU/USD": 0.45}})
        self.assertEqual(c1.config_hash, c2.config_hash)
        self.assertNotEqual(c1.config_hash, c3.config_hash)


class TestPhase2AMetricsChronological(unittest.TestCase):
    def test_mdd_is_chronological_independent_of_input_order(self):
        t1 = {"trade_id": "t1", "status": "CLOSED", "exit_time": "2026-12-01T10:00:00+00:00", "realized_net_r": 2.0, "mfe_capture_ratio": 1.0}
        t2 = {"trade_id": "t2", "status": "CLOSED", "exit_time": "2026-12-01T11:00:00+00:00", "realized_net_r": -1.0}
        t3 = {"trade_id": "t3", "status": "CLOSED", "exit_time": "2026-12-01T12:00:00+00:00", "realized_net_r": -1.0}

        inp_a = [t1, t2, t3]
        inp_b = [t2, t1, t3]
        inp_b_copy = copy.deepcopy(inp_b)

        m_a = compute_portfolio_metrics(inp_a)
        m_b = compute_portfolio_metrics(inp_b)

        self.assertEqual(m_a["max_drawdown_r"], 2.0)
        self.assertEqual(m_b["max_drawdown_r"], 2.0)
        self.assertEqual(m_a["ordered_trade_ids"], ["t1", "t2", "t3"])
        self.assertEqual(m_b["ordered_trade_ids"], ["t1", "t2", "t3"])
        self.assertEqual(inp_b, inp_b_copy)

    def test_edge_cases_empty_all_win_all_loss_be(self):
        self.assertEqual(compute_portfolio_metrics([])["trade_count"], 0)
        wins = [
            {"trade_id": "w1", "status": "CLOSED", "exit_time": "2026-12-01T01:00:00+00:00", "realized_net_r": 1.5},
            {"trade_id": "w2", "status": "CLOSED", "exit_time": "2026-12-01T02:00:00+00:00", "realized_net_r": 0.0},
        ]
        self.assertEqual(compute_portfolio_metrics(wins)["max_drawdown_r"], 0.0)

        losses = [
            {"trade_id": "l1", "status": "CLOSED", "exit_time": "2026-12-01T01:00:00+00:00", "realized_net_r": -1.0},
            {"trade_id": "l2", "status": "CLOSED", "exit_time": "2026-12-01T02:00:00+00:00", "realized_net_r": -1.0},
        ]
        ml = compute_portfolio_metrics(losses)
        self.assertEqual(ml["max_drawdown_r"], 2.0)
        self.assertEqual(ml["max_consecutive_losses"], 2)


class TestPhase2ACostAndAmbiguity(unittest.TestCase):
    def _base_pos(self, direction="BUY", grade="A", entry=2650.0, sl=2640.0, tp=2670.0):
        return {
            "trade_id": "tr_p2a_test",
            "symbol": "XAU/USD",
            "direction": direction,
            "grade": grade,
            "entry_price": entry,
            "initial_sl": sl,
            "initial_tp": tp,
            "entry_signal_at": "2026-12-01T08:00:00+00:00",
            "expire_at": "2026-12-01T14:00:00+00:00",
            "atr1h": 8.0,
        }

    def test_buy_fills_on_ask_sell_fills_on_bid(self):
        cfg = load_config(overrides={"penetration": {"XAU/USD": 0.0}})
        bar = {"open": 2650.0, "high": 2650.5, "low": 2649.5, "close": 2650.1}
        sides = bar_bid_ask(bar, spread=0.40, price_basis="mid")
        # Mid low=2649.5 -> Ask low=2649.7 <= 2650.0 (BUY fills)
        res_buy = evaluate_limit_fill_bar("BUY", 2650.0, 2640.0, 2670.0, sides, "XAU/USD", cfg)
        self.assertTrue(res_buy["filled"])
        # Mid high=2650.5 -> Bid high=2650.3 >= 2650.0 (SELL fills)
        res_sell = evaluate_limit_fill_bar("SELL", 2650.0, 2660.0, 2630.0, sides, "XAU/USD", cfg)
        self.assertTrue(res_sell["filled"])

    def test_wider_spread_never_improves_net_r(self):
        candles = [
            {"datetime": "2026-12-01T08:15:00+00:00", "open": 2650.5, "high": 2651.0, "low": 2649.0, "close": 2650.2},
            {"datetime": "2026-12-01T08:30:00+00:00", "open": 2650.2, "high": 2671.0, "low": 2650.0, "close": 2670.5},
        ]
        cutoff = datetime.datetime(2026, 12, 1, 10, 0, tzinfo=datetime.timezone.utc)
        cfg_narrow = load_config(overrides={"spread": {"XAU/USD": 0.10}, "slippage_sl": {"XAU/USD": 0.0}, "penetration": {"XAU/USD": 0.0}})
        cfg_wide = load_config(overrides={"spread": {"XAU/USD": 0.80}, "slippage_sl": {"XAU/USD": 0.0}, "penetration": {"XAU/USD": 0.0}})

        r_narrow = PositionSimulator(self._base_pos(), cfg_narrow).step_bars(candles, cutoff)
        r_wide = PositionSimulator(self._base_pos(), cfg_wide).step_bars(candles, cutoff)
        self.assertLessEqual(r_wide["realized_net_r"], r_narrow["realized_net_r"])

    def test_commission_deducted_once_across_partial_and_final_exit(self):
        cfg = load_config(overrides={
            "spread": {"XAU/USD": 0.0001},
            "slippage_sl": {"XAU/USD": 0.0},
            "penetration": {"XAU/USD": 0.0},
            "commission_price": 10.0,
            "commission_unit": "USD_PER_LOT",
            "commission_leg": "ROUND_TURN",
        })
        # $10/lot round-turn / 100 contract_size = 0.10 price unit -> 0.01 R on 10.0 risk
        candles = [
            {"datetime": "2026-12-01T08:15:00+00:00", "open": 2650.0, "high": 2650.5, "low": 2649.8, "close": 2650.2},
            {"datetime": "2026-12-01T08:30:00+00:00", "open": 2650.2, "high": 2665.0, "low": 2650.0, "close": 2664.5},
            {"datetime": "2026-12-01T08:45:00+00:00", "open": 2664.5, "high": 2664.5, "low": 2650.5, "close": 2651.0},
        ]
        cutoff = datetime.datetime(2026, 12, 1, 10, 0, tzinfo=datetime.timezone.utc)
        res = PositionSimulator(self._base_pos(grade="A"), cfg).step_bars(candles, cutoff)
        # Gross R = 0.35*1.4 + 0.65*0.1 = 0.555; commission = 0.01 -> net_r = 0.545
        self.assertAlmostEqual(res["realized_net_r"], 0.545, places=4)
        self.assertIn("cost_assumptions", res)

    def test_ambiguity_flags_and_expiry_boundary(self):
        cfg = load_config(overrides={"spread": {"XAU/USD": 0.0001}, "slippage_sl": {"XAU/USD": 0.2}, "penetration": {"XAU/USD": 0.0}})
        cutoff = datetime.datetime(2026, 12, 1, 15, 0, tzinfo=datetime.timezone.utc)

        # 1. Partial threshold + same bar old SL -> SL wins on bar 2
        candles_conflict = [
            {"datetime": "2026-12-01T08:15:00+00:00", "open": 2650.0, "high": 2650.5, "low": 2649.8, "close": 2650.2},
            {"datetime": "2026-12-01T08:30:00+00:00", "open": 2650.2, "high": 2665.0, "low": 2639.0, "close": 2640.0},
        ]
        res1 = PositionSimulator(self._base_pos(grade="A"), cfg).step_bars(candles_conflict, cutoff)
        self.assertEqual(res1["status"], "CLOSED")
        self.assertEqual(res1["exit_reason"], "SL")

        # 2. Grade B trail ambiguity flag + gap SL
        candles_trail = [
            {"datetime": "2026-12-01T08:15:00+00:00", "open": 2650.0, "high": 2650.5, "low": 2649.8, "close": 2650.2},
            {"datetime": "2026-12-01T08:30:00+00:00", "open": 2650.2, "high": 2672.0, "low": 2650.0, "close": 2671.0},
            {"datetime": "2026-12-01T08:45:00+00:00", "open": 2655.0, "high": 2656.0, "low": 2654.0, "close": 2655.0},
        ]
        res2 = PositionSimulator(self._base_pos(grade="B", tp=2680.0), cfg).step_bars(candles_trail, cutoff)
        self.assertIn("AMBIGUOUS_INTRABAR_TRAIL_NEXT_BAR_ACTIVE", res2["ambiguity_flags"])
        self.assertIn("GAP", res2["exit_reason"])

        # 3. Order expiry boundary (expire_at=14:00 -> bar 13:45-14:00 active, bar 14:00-14:15 expired)
        candles_exp = [
            {"datetime": "2026-12-01T13:45:00+00:00", "open": 2660.0, "high": 2661.0, "low": 2659.0, "close": 2660.0},
            {"datetime": "2026-12-01T14:00:00+00:00", "open": 2650.0, "high": 2650.0, "low": 2649.0, "close": 2649.5},
        ]
        res3 = PositionSimulator(self._base_pos(), cfg).step_bars(candles_exp, cutoff)
        self.assertEqual(res3["status"], "CANCELLED")
        self.assertEqual(res3["exit_reason"], "ORDER_EXPIRED")


class TestPhase2AMigrationCounts(unittest.TestCase):
    def test_v4_migration_counts_duplicates_accurately(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "test.db")
            v4_path = os.path.join(tmp, "trade_log.json")
            payload = {
                "closed_history": [
                    {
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
                ],
                "open_positions": [],
                "cancelled_history": [],
                "ambiguous_history": [],
            }
            with open(v4_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            with open(v4_path, "rb") as f:
                hash_before = hashlib.sha256(f.read()).hexdigest()

            repo = TradeRepository(db_path)
            rep1 = repo.import_v4_trade_log(v4_path)
            self.assertEqual(rep1["total_records"], 1)
            self.assertEqual(rep1["imported_records"], 1)
            self.assertEqual(rep1["skipped_duplicate_records"], 0)

            rep2 = repo.import_v4_trade_log(v4_path)
            self.assertEqual(rep2["total_records"], 1)
            self.assertEqual(rep2["imported_records"], 0)
            self.assertEqual(rep2["skipped_duplicate_records"], 1)
            self.assertEqual(rep2["skipped_count"], 1)

            with open(v4_path, "rb") as f:
                hash_after = hashlib.sha256(f.read()).hexdigest()
            self.assertEqual(hash_before, hash_after)


if __name__ == "__main__":
    unittest.main()
