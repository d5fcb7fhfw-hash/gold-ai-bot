# -*- coding: utf-8 -*-
import datetime
import json
import unittest
from ai.schema import validate_evo_json, validate_main_decision_json
from config import load_config
from research.backtest import run_backtest
from strategy.regime_engine import classify_regime


class TestStrategyRegimeAndAI(unittest.TestCase):
    def test_regime_and_backtest_pipeline(self):
        cfg = load_config()
        base_dt = datetime.datetime(2026, 11, 1, 0, 0, tzinfo=datetime.timezone.utc)
        c1h = []
        for h in range(120):
            t = base_dt + datetime.timedelta(hours=h)
            px = 2600.0 + h * 0.8
            c1h.append({"datetime": t.strftime("%Y-%m-%d %H:%M:%S"), "open": px, "high": px + 2.0, "low": px - 1.5, "close": px + 1.2})

        c15m = []
        for m in range(300):
            t = base_dt + datetime.timedelta(minutes=15 * m)
            px = 2600.0 + m * 0.2
            c15m.append({"datetime": t.strftime("%Y-%m-%d %H:%M:%S"), "open": px, "high": px + 1.2, "low": px - 0.8, "close": px + 0.5})

        reg = classify_regime(c15m[-100:], c1h[-50:], c1h[-50:], cfg.params)
        self.assertIn(reg["regime"], ("TREND", "RANGE", "SQUEEZE", "EXPANSION", "TRANSITION"))

        bt = run_backtest("XAU/USD", c15m, c1h, cfg, warmup_bars=120)
        self.assertIn("metrics", bt)

    def test_ai_schema_validation_blocks_unknown_ids_and_params(self):
        raw_main = json.dumps({
            "decisions": [
                {
                    "candidate_id": "XAUUSD_BUY_A_01",
                    "action": "ACCEPT",
                    "confidence": 4,
                    "reason_codes": ["SWEEP_CONFIRMED"],
                    "contradictions": [],
                    "reason": "整合確認",
                    "entry_price": 9999.0,
                }
            ],
            "market_summary": {"regime": "TREND"},
        })
        clean = validate_main_decision_json(raw_main, {"XAUUSD_BUY_A_01"}, max_accepted=2)
        self.assertEqual(len(clean["decisions"]), 1)
        self.assertNotIn("entry_price", clean["decisions"][0])

        with self.assertRaises(ValueError):
            validate_main_decision_json(raw_main, {"OTHER_ID"}, max_accepted=2)

        raw_evo = json.dumps({
            "hypotheses": [
                {
                    "hypothesis_id": "HYP_1",
                    "target_strategy": "ENGINE_A",
                    "parameter_changes": [{"parameter": "a_min_rr", "current_value": 1.8, "proposed_value": 2.2}],
                },
                {
                    "hypothesis_id": "HYP_BAD",
                    "target_strategy": "ENGINE_A",
                    "parameter_changes": [{"parameter": "forbidden_param", "current_value": 1, "proposed_value": 99}],
                },
            ]
        })
        evo_res = validate_evo_json(raw_evo)
        self.assertEqual(len(evo_res["hypotheses"]), 1)
        self.assertTrue(evo_res["hypotheses"][0]["requires_human_approval"])
        self.assertEqual(len(evo_res["quarantined_hypotheses"]), 1)


if __name__ == "__main__":
    unittest.main()
