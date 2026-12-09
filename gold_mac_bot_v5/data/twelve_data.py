# -*- coding: utf-8 -*-
import json
import os
import time
import urllib.parse
import urllib.request
from typing import Dict, List, Optional


class TwelveDataClient:
    BASE_URL = "https://api.twelvedata.com/time_series"

    def __init__(self, api_key: Optional[str] = None, timeout: int = 15):
        self.api_key = api_key or os.getenv("TWELVEDATA_API_KEY", "")
        self.timeout = timeout

    def fetch_candles(self, symbol: str, interval: str, outputsize: int = 300) -> List[Dict]:
        if not self.api_key:
            raise RuntimeError("TWELVEDATA_API_KEY is not configured")
        params = {
            "symbol": symbol,
            "interval": interval,
            "outputsize": outputsize,
            "timezone": "UTC",
            "order": "ASC",
            "apikey": self.api_key,
        }
        url = f"{self.BASE_URL}?{urllib.parse.urlencode(params)}"
        last_err = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "GoldMacBotV5/1.0"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("status") == "error":
                    raise RuntimeError(f"TwelveData API error: {payload.get('message')}")
                values = payload.get("values", [])
                out = []
                for v in reversed(values) if len(values) >= 2 and values[0]["datetime"] > values[-1]["datetime"] else values:
                    out.append({
                        "datetime": v["datetime"],
                        "open": float(v["open"]),
                        "high": float(v["high"]),
                        "low": float(v["low"]),
                        "close": float(v["close"]),
                        "volume": float(v["volume"]) if v.get("volume") not in (None, "") else None,
                    })
                return out
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed to fetch TwelveData {symbol} {interval}: {last_err}")
