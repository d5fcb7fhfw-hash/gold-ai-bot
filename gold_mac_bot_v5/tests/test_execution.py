# -*- coding: utf-8 -*-
import unittest
from config import load_config
from data.normalizer import parse_timestamp_utc
from execution.position_manager import PositionSimulator
from research.metrics import compute_portfolio_metrics


class TestExecutionAndAccounting(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cfg.params["commission_price"] = 0.0
        self.cfg.params["slippage_sl"]["XAU/USD"] = 0.0
        self.cfg.params["spread"]["XAU/USD"] = 0.40
        self.cfg.params["penetration"]["XAU/USD"] = 0.10

    def test_intrabar_sl_tp_conflict_is_pessimistic(self):
        pos = {
            "trade_id": "t_conflict",
            "symbol": "XAU/USD",
            "direction": "BUY",
            "grade": "A",
            "entry_price": 2650.0,
            "initial_sl": 2640.0,
            "initial_tp": 2670.0,
            "entry_signal_at": "2026-12-09T10:00:00+00:00",
            "expire_hours": 4,
        }
        candles = [
            {"datetime": "2026-12-09 10:00:00", "open": 2652.0, "high": 2653.0, "low": 2649.6, "close": 2651.0},
            {"datetime": "2026-12-09 10:15:00", "open": 2651.0, "high": 2671.2, "low": 2639.2, "close": 2665.0},
        ]
        sim = PositionSimulator(pos, self.cfg)
        res = sim.step_bars(candles, parse_timestamp_utc("2026-12-09 11:00:00"), enable_dynamic_exit=False)
        self.assertEqual(res["result"], "LOSS")
        self.assertEqual(res["realized_net_r"], -1.0)

    def test_partial_close_and_be_weighted_r_calculation(self):
        pos = {
            "trade_id": "t_partial",
            "symbol": "XAU/USD",
            "direction": "BUY",
            "grade": "A",
            "entry_price": 2650.0,
            "initial_sl": 2640.0,
            "initial_tp": 2680.0,
            "entry_signal_at": "2026-12-09T10:00:00+00:00",
            "expire_hours": 4,
        }
        candles = [
            {"datetime": "2026-12-09 10:00:00", "open": 2652.0, "high": 2653.0, "low": 2649.6, "close": 2651.0},
            {"datetime": "2026-12-09 10:15:00", "open": 2651.0, "high": 2665.2, "low": 2650.5, "close": 2660.0},
            {"datetime": "2026-12-09 10:30:00", "open": 2660.0, "high": 2661.0, "low": 2650.8, "close": 2652.0},
        ]
        sim = PositionSimulator(pos, self.cfg)
        res = sim.step_bars(candles, parse_timestamp_utc("2026-12-09 11:00:00"), enable_dynamic_exit=True)
        self.assertAlmostEqual(res["realized_net_r"], 0.555, places=4)
        metrics = compute_portfolio_metrics([res])
        self.assertAlmostEqual(metrics["total_net_r"], 0.555, places=4)


if __name__ == "__main__":
    unittest.main()
