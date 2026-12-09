# -*- coding: utf-8 -*-
import json
import os
import tempfile
import unittest
from storage.trade_repository import TradeRepository, file_sha256


class TestStateMigration(unittest.TestCase):
    def test_idempotent_v4_import_preserves_source(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            v4_path = os.path.join(tmpdir, "trade_log.json")
            db_path = os.path.join(tmpdir, "v5.db")
            sample_v4 = {
                "open_positions": [],
                "closed_history": [
                    {
                        "symbol": "XAU/USD",
                        "direction": "BUY",
                        "entry_price": 2650.0,
                        "sl": 2640.0,
                        "tp": 2668.0,
                        "status": "CLOSED",
                        "result": "WIN",
                        "close_price": 2668.0,
                        "pnl": 18.0,
                        "pnl_r": 1.8,
                        "mae_r": 0.2,
                        "mfe_r": 1.9,
                        "setup_id": "XAUUSD-B-OB-2026-12-08T10:00",
                        "signal_generated_at": "2026-12-08T10:00:00+00:00",
                        "filled_at": "2026-12-08 19:30 JST",
                        "closed_at_utc": "2026-12-08T12:00:00+00:00",
                        "exit_reason": "TP",
                        "features": {"grade": "A", "session": "LONDON"},
                    }
                ],
                "cancelled_history": [],
            }
            with open(v4_path, "w", encoding="utf-8") as f:
                json.dump(sample_v4, f, ensure_ascii=False)

            before_hash = file_sha256(v4_path)
            repo = TradeRepository(db_path)

            rep1 = repo.import_v4_trade_log(v4_path)
            self.assertEqual(rep1["imported_records"], 1)
            rep2 = repo.import_v4_trade_log(v4_path)
            self.assertEqual(rep2["imported_records"], 0)
            self.assertEqual(before_hash, file_sha256(v4_path))


if __name__ == "__main__":
    unittest.main()
