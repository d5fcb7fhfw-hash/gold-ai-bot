# -*- coding: utf-8 -*-
import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

ENGINE_VERSION = "5.0.0-full"
CONFIG_VERSION = "v5.0-full-init"

DEFAULT_COST_PROFILES: Dict[str, Dict[str, Any]] = {
    "baseline_legacy": {
        "price_basis": "mid",
        "spread_mode": "FIXED_FALLBACK",
        "spread": {"XAU/USD": 0.40, "JPY": 0.03, "OTHER": 0.0003},
        "entry_slippage": {"XAU/USD": 0.0, "JPY": 0.0, "OTHER": 0.0},
        "stop_slippage": {"XAU/USD": 0.20, "JPY": 0.015, "OTHER": 0.00015},
        "tp_limit_policy": "EXACT_NO_POSITIVE_SLIPPAGE",
        "commission": {
            "amount": 0.0,
            "unit": "PRICE_PER_UNIT",
            "leg": "ROUND_TURN",
            "lot_size": 100.0,
        },
        "assumptions_note": "Assumed baseline parameters (not verified against live XM tick history)",
    },
    "xm_kiwami_assumed": {
        "price_basis": "mid",
        "spread_mode": "DYNAMIC_OR_FALLBACK",
        "spread": {"XAU/USD": 0.25, "JPY": 0.018, "OTHER": 0.00018},
        "entry_slippage": {"XAU/USD": 0.05, "JPY": 0.005, "OTHER": 0.00005},
        "stop_slippage": {"XAU/USD": 0.20, "JPY": 0.020, "OTHER": 0.00020},
        "tp_limit_policy": "EXACT_NO_POSITIVE_SLIPPAGE",
        "commission": {
            "amount": 0.0,
            "unit": "USD_PER_LOT",
            "leg": "ROUND_TURN",
            "lot_size": 100.0,
        },
        "assumptions_note": "Assumed XM KIWAMI profile (placeholder until verified with live XM account export)",
    },
    "xm_zero_assumed": {
        "price_basis": "mid",
        "spread_mode": "DYNAMIC_OR_FALLBACK",
        "spread": {"XAU/USD": 0.12, "JPY": 0.010, "OTHER": 0.00010},
        "entry_slippage": {"XAU/USD": 0.05, "JPY": 0.005, "OTHER": 0.00005},
        "stop_slippage": {"XAU/USD": 0.20, "JPY": 0.020, "OTHER": 0.00020},
        "tp_limit_policy": "EXACT_NO_POSITIVE_SLIPPAGE",
        "commission": {
            "amount": 7.0,
            "unit": "USD_PER_LOT",
            "leg": "ROUND_TURN",
            "lot_size": 100.0,
        },
        "assumptions_note": "Assumed XM Zero $7/lot round-turn profile (placeholder until verified with live XM account export)",
    },
}

PARAMS_V5_DEFAULT: Dict[str, Any] = {
    "config_version": CONFIG_VERSION,
    "engine_version": ENGINE_VERSION,
    "active_cost_profile": "baseline_legacy",
    "cost_profiles": copy.deepcopy(DEFAULT_COST_PROFILES),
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
    "slippage_entry": {"XAU/USD": 0.0, "JPY": 0.0, "OTHER": 0.0},
    "commission_price": 0.0,
    "commission_unit": "PRICE_PER_UNIT",
    "commission_leg": "ROUND_TURN",
    "tp_limit_policy": "EXACT_NO_POSITIVE_SLIPPAGE",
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

REQUIRED_NESTED_SECTIONS = {
    "features_enabled": ("regime_engine", "liquidity_reversal", "volatility_expansion", "dynamic_exit"),
    "spread": ("XAU/USD", "JPY", "OTHER"),
    "slippage_sl": ("XAU/USD", "JPY", "OTHER"),
    "penetration": ("XAU/USD", "JPY", "OTHER"),
    "contract_size": ("XAU/USD", "JPY", "OTHER"),
}


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _recursive_merge(
    base: Dict[str, Any],
    override: Dict[str, Any],
    allow_unknown_keys: bool = False,
    path: str = "",
) -> Dict[str, Any]:
    if not isinstance(override, dict):
        raise ValueError(f"Configuration at '{path or 'root'}' must be a JSON object")
    out = copy.deepcopy(base)
    for k, v in override.items():
        cur_path = f"{path}.{k}" if path else str(k)
        if k not in out:
            if allow_unknown_keys:
                out[k] = copy.deepcopy(v)
                continue
            raise ValueError(f"Unknown configuration key: '{cur_path}'")
        bv = out[k]
        if isinstance(bv, dict):
            if not isinstance(v, dict):
                raise ValueError(f"Configuration key '{cur_path}' must be a dict, got {type(v).__name__}")
            child_allow = allow_unknown_keys or (cur_path == "cost_profiles")
            out[k] = _recursive_merge(bv, v, allow_unknown_keys=child_allow, path=cur_path)
        else:
            if _is_number(bv):
                if not _is_number(v) or not math.isfinite(float(v)):
                    raise ValueError(f"Configuration key '{cur_path}' must be a finite number, got {v!r}")
            elif isinstance(bv, bool):
                if not isinstance(v, bool):
                    raise ValueError(f"Configuration key '{cur_path}' must be a bool")
            elif isinstance(bv, str):
                if not isinstance(v, str) or not v.strip():
                    raise ValueError(f"Configuration key '{cur_path}' must be a non-empty string")
            out[k] = copy.deepcopy(v)
    return out


def validate_config_params(params: Dict[str, Any]) -> None:
    for sec, keys in REQUIRED_NESTED_SECTIONS.items():
        if sec not in params or not isinstance(params[sec], dict):
            raise ValueError(f"Missing required configuration section: '{sec}'")
        for sk in keys:
            if sk not in params[sec]:
                raise ValueError(f"Missing required nested configuration key: '{sec}.{sk}'")

    for sym_key in ("XAU/USD", "JPY", "OTHER"):
        sp = params["spread"][sym_key]
        if not _is_number(sp) or not math.isfinite(float(sp)) or float(sp) <= 0.0:
            raise ValueError(f"Configuration key 'spread.{sym_key}' must be finite and > 0, got {sp!r}")
        slp = params["slippage_sl"][sym_key]
        if not _is_number(slp) or not math.isfinite(float(slp)) or float(slp) < 0.0:
            raise ValueError(f"Configuration key 'slippage_sl.{sym_key}' must be finite and >= 0, got {slp!r}")
        cs = params["contract_size"][sym_key]
        if not _is_number(cs) or not math.isfinite(float(cs)) or float(cs) <= 0.0:
            raise ValueError(f"Configuration key 'contract_size.{sym_key}' must be finite and > 0, got {cs!r}")

    comm = params.get("commission_price", 0.0)
    if not _is_number(comm) or not math.isfinite(float(comm)) or float(comm) < 0.0:
        raise ValueError(f"Configuration key 'commission_price' must be finite and >= 0, got {comm!r}")

    if params.get("commission_unit", "PRICE_PER_UNIT") not in ("PRICE_PER_UNIT", "USD_PER_LOT"):
        raise ValueError(f"Unsupported commission_unit: {params.get('commission_unit')!r}")
    if params.get("commission_leg", "ROUND_TURN") not in ("ROUND_TURN", "ONE_WAY"):
        raise ValueError(f"Unsupported commission_leg: {params.get('commission_leg')!r}")
    if params.get("active_cost_profile", "baseline_legacy") not in params.get("cost_profiles", {}):
        raise ValueError(f"Unknown active_cost_profile: {params.get('active_cost_profile')!r}")


@dataclass
class ConfigSnapshot:
    params: Dict[str, Any] = field(default_factory=lambda: copy.deepcopy(PARAMS_V5_DEFAULT))

    def _bucket(self, symbol: str) -> str:
        return "XAU/USD" if "XAU" in symbol else ("JPY" if "JPY" in symbol else "OTHER")

    @property
    def config_hash(self) -> str:
        raw = json.dumps(self.params, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get_spread(self, symbol: str) -> float:
        return float(self.params["spread"][self._bucket(symbol)])

    def get_slippage(self, symbol: str) -> float:
        return float(self.params["slippage_sl"][self._bucket(symbol)])

    def get_entry_slippage(self, symbol: str) -> float:
        s = self.params.get("slippage_entry", {"XAU/USD": 0.0, "JPY": 0.0, "OTHER": 0.0})
        return float(s[self._bucket(symbol)])

    def get_penetration(self, symbol: str) -> float:
        return float(self.params["penetration"][self._bucket(symbol)])

    def get_contract_size(self, symbol: str) -> float:
        return float(self.params["contract_size"][self._bucket(symbol)])

    def get_commission_in_price_units(self, symbol: str) -> float:
        amt = float(self.params.get("commission_price", 0.0))
        if amt <= 0.0:
            return 0.0
        leg = self.params.get("commission_leg", "ROUND_TURN")
        unit = self.params.get("commission_unit", "PRICE_PER_UNIT")
        mult = 2.0 if leg == "ONE_WAY" else 1.0
        total = amt * mult
        if unit == "PRICE_PER_UNIT":
            return total
        if unit == "USD_PER_LOT":
            return total / self.get_contract_size(symbol)
        raise ValueError(f"Unsupported commission_unit: {unit!r}")

    def get_cost_metadata(self, symbol: str, spread_used: Optional[float] = None, spread_mode: str = "FIXED_FALLBACK") -> Dict[str, Any]:
        return {
            "profile_name": self.params.get("active_cost_profile", "baseline_legacy"),
            "price_basis": self.params.get("price_basis", "mid"),
            "spread_mode": spread_mode,
            "spread": float(spread_used) if spread_used is not None else self.get_spread(symbol),
            "entry_slippage": self.get_entry_slippage(symbol),
            "stop_slippage": self.get_slippage(symbol),
            "tp_limit_policy": self.params.get("tp_limit_policy", "EXACT_NO_POSITIVE_SLIPPAGE"),
            "commission_amount": float(self.params.get("commission_price", 0.0)),
            "commission_unit": self.params.get("commission_unit", "PRICE_PER_UNIT"),
            "commission_leg": self.params.get("commission_leg", "ROUND_TURN"),
            "contract_size": self.get_contract_size(symbol),
        }


def load_config(
    path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    allow_unknown_keys: bool = False,
) -> ConfigSnapshot:
    params = copy.deepcopy(PARAMS_V5_DEFAULT)
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            params = _recursive_merge(params, json.load(f), allow_unknown_keys=allow_unknown_keys)
    if overrides is not None:
        params = _recursive_merge(params, overrides, allow_unknown_keys=allow_unknown_keys)
    validate_config_params(params)
    return ConfigSnapshot(params=params)
