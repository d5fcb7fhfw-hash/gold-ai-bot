# -*- coding: utf-8 -*-
import copy, hashlib, json, os
from dataclasses import dataclass, field
from typing import Any, Dict

ENGINE_VERSION = "5.0.0-full"
CONFIG_VERSION = "v5.0-full-init"

PARAMS_V5_DEFAULT: Dict[str, Any] = {
    "config_version": CONFIG_VERSION,
    "engine_version": ENGINE_VERSION,
    "features_enabled": {
        "regime_engine": True,
        "liquidity_reversal": True,
        "volatility_expansion": True,
        "dynamic_exit": True,
        "ev_ranking": True,
        "macro_fred": False,
        "pyramiding": False,
    },
    "price_basis": "mid",
    "spread": {"XAU/USD": 0.40, "JPY": 0.03, "OTHER": 0.0003},
    "slippage_sl": {"XAU/USD": 0.20, "JPY": 0.015, "OTHER": 0.00015},
    "commission_price": 0.0,
    "penetration": {"XAU/USD": 0.12, "JPY": 0.01, "OTHER": 0.0001},
    "contract_size": {"XAU/USD": 100.0, "JPY": 100000.0, "OTHER": 100000.0},
    "dq_stale_minutes": 35,
    "dq_missing_window": 24,
    "dq_missing_max": 2,
    "dq_jump_atr_fatal": 15.0,
    "h4_origin_hour_utc": 0,
    "dq_close_fri_hour_utc": 21,
    "dq_open_sun_hour_utc": 23,
    "dq_daily_break_utc": [21, 23],
    "er_period_15m": 32,
    "er_period_1h": 24,
    "er_trend_min": 0.35,
    "er_range_max": 0.20,
    "adx_period": 14,
    "adx_trend_min": 22.0,
    "adx_range_max": 18.0,
    "bbw_period": 20,
    "bbw_std": 2.0,
    "bbw_squeeze_pct": 15.0,
    "atr_ratio_low": 0.65,
    "atr_ratio_high": 1.50,
    "atr_ratio_extreme": 2.00,
    "shock_rv_pct": 99.0,
    "a_min_rr": 1.8,
    "a_max_sweep_age_bars": 4,
    "a_sweep_min_atr": 0.08,
    "a_disp_body_atr": 0.65,
    "a_zone_entry_ratio": 0.30,
    "a_sl_buffer_atr": 0.20,
    "b_min_rr": 2.5,
    "b_donchian_period": 20,
    "b_break_buffer_atr": 0.10,
    "b_sl_buffer_atr": 0.25,
    "a_partial_r": 1.4,
    "a_partial_frac": 0.35,
    "b_partial_r": 1.8,
    "b_partial_frac": 0.25,
    "be_min_r": 1.0,
    "be_buffer_r": 0.10,
    "b_trail_start_r": 2.0,
    "atr_trail_multiplier": 1.5,
    "time_stop_bars": 12,
    "time_stop_min_mfe_r": 0.30,
    "ev_shrinkage_lambda": 30.0,
    "max_candidates_to_ai": 6,
    "max_accepted_signals": 2,
}

@dataclass
class ConfigSnapshot:
    params: Dict[str, Any] = field(default_factory=lambda: copy.deepcopy(PARAMS_V5_DEFAULT))

    @property
    def config_hash(self) -> str:
        raw = json.dumps(self.params, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get_spread(self, symbol: str) -> float:
        s = self.params["spread"]
        return float(s["XAU/USD"] if "XAU" in symbol else (s["JPY"] if "JPY" in symbol else s["OTHER"]))

    def get_slippage(self, symbol: str) -> float:
        s = self.params["slippage_sl"]
        return float(s["XAU/USD"] if "XAU" in symbol else (s["JPY"] if "JPY" in symbol else s["OTHER"]))

    def get_penetration(self, symbol: str) -> float:
        p = self.params["penetration"]
        return float(p["XAU/USD"] if "XAU" in symbol else (p["JPY"] if "JPY" in symbol else p["OTHER"]))

    def get_contract_size(self, symbol: str) -> float:
        c = self.params["contract_size"]
        return float(c["XAU/USD"] if "XAU" in symbol else (c["JPY"] if "JPY" in symbol else c["OTHER"]))

def load_config(path: str = None) -> ConfigSnapshot:
    params = copy.deepcopy(PARAMS_V5_DEFAULT)
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            params.update(json.load(f))
    return ConfigSnapshot(params=params)
