# -*- coding: utf-8 -*-
import datetime
import unittest
from data.normalizer import filter_closed_bars, parse_timestamp_utc, resample_4h_closed, session_label_utc


class TestNoLookaheadAndTime(unittest.TestCase):
    def test_filter_closed_bars_excludes_unclosed(self):
        candles = [
            {"datetime": "2026-12-09 10:00:00", "open": 2650, "high": 2655, "low": 2648, "close": 2652},
            {"datetime": "2026-12-09 10:15:00", "open": 2652, "high": 2658, "low": 2651, "close": 2657},
            {"datetime": "2026-12-09 10:30:00", "open": 2657, "high": 2660, "low": 2655, "close": 2659},
        ]
        closed = filter_closed_bars(candles, 15, parse_timestamp_utc("2026-12-09 10:29:00"))
        self.assertEqual(len(closed), 1)
        closed2 = filter_closed_bars(candles, 15, parse_timestamp_utc("2026-12-09 10:30:00"))
        self.assertEqual(len(closed2), 2)

    def test_resample_4h_requires_all_4_closed_1h_bars(self):
        c1h = [
            {"datetime": f"2026-12-09 0{h}:00:00", "open": 2650 + h, "high": 2660 + h, "low": 2640 + h, "close": 2655 + h}
            for h in range(4)
        ]
        self.assertEqual(len(resample_4h_closed(c1h, parse_timestamp_utc("2026-12-09 03:59:00"))), 0)
        res = resample_4h_closed(c1h, parse_timestamp_utc("2026-12-09 04:00:00"))
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["high"], 2663.0)

    def test_dst_session_label(self):
        winter = datetime.datetime(2026, 12, 9, 13, 30, tzinfo=datetime.timezone.utc)
        self.assertEqual(session_label_utc(winter), "LONDON_NEW_YORK_OVERLAP")


if __name__ == "__main__":
    unittest.main()
