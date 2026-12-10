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

ALLOWED_PRICE_BASES = ("mid", "bid")
ALLOWED_SPREAD_MODES = ("FIXED_FALLBACK", "DYNAMIC_OR_FALLBACK", "DYNAMIC_INJECTED")
ALLOWED_TP_POLICIES = ("EXACT_NO_POSITIVE_SLIPPAGE", "GAP_FAVORABLE_OPEN")
ALLOWED_COMM_UNITS = ("PRICE_PER_UNIT", "USD_PER_LOT")
ALLOWED_COMM_LEGS = ("ROUND_TURN", "ONE_WAY")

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
    "spread_mode": "FIXED_FALLBACK",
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
    "slippage_entry": ("XAU/USD", "JPY", "OTHER"),
    "penetration": ("XAU/USD", "JPY", "OTHER"),
    "contract_size": ("XAU/USD", "JPY", "OTHER"),
}


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _require_finite_number(val: Any, path: str, strictly_positive: bool = False, non_negative: bool = False) -> float:
    if not _is_number(val) or not math.isfinite(float(val)):
        raise ValueError(f"Configuration key '{path}' must be a finite number (not bool/NaN/Inf), got {val!r}")
    fv = float(val)
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Configuration key '{path}' must be > 0, got {val!r}")
    if non_negative and fv < 0.0:
        raise ValueError(f"Configuration key '{path}' must be >= 0, got {val!r}")
    return fv


def _recursive_merge(
    base: Dict[str, Any],
    override: Dict[str, Any],
    allow_unknown_keys: bool = False,
    path: str = "",
) -> Dict[str, Any]:
    if not isinstance(override, dict):
        raise ValueError(f"Configuration at '{path or 'root'}' must be a JSON object, got {type(override).__name__}")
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
            if cur_path == "cost_profiles" and isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, dict) and len(sub_v) == 0:
                        raise ValueError(f"Configuration 'cost_profiles.{sub_k}' cannot be empty")
            if cur_path == "cost_profiles" and isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, dict) and len(sub_v) == 0:
                        raise ValueError(f"Configuration 'cost_profiles.{sub_k}' cannot be empty")
            child_allow = allow_unknown_keys or (cur_path == "cost_profiles")
            out[k] = _recursive_merge(bv, v, allow_unknown_keys=child_allow, path=cur_path)
        else:
            if _is_number(bv):
                _require_finite_number(v, cur_path)
            elif isinstance(bv, bool):
                if not isinstance(v, bool):
                    raise ValueError(f"Configuration key '{cur_path}' must be a bool, got {type(v).__name__}")
            elif isinstance(bv, str):
                if not isinstance(v, str) or not v.strip():
                    raise ValueError(f"Configuration key '{cur_path}' must be a non-empty string, got {v!r}")
            out[k] = copy.deepcopy(v)
    return out


def _validate_single_cost_profile(prof_name: str, prof: Any) -> None:
    prefix = f"cost_profiles.{prof_name}"
    if not isinstance(prof, dict) or not prof:
        raise ValueError(f"Configuration '{prefix}' must be a non-empty dict")

    for req_dict in ("spread", "entry_slippage", "stop_slippage", "commission"):
        if req_dict not in prof or not isinstance(prof[req_dict], dict):
            raise ValueError(f"Missing or invalid dict '{prefix}.{req_dict}'")

    for sym_key in ("XAU/USD", "JPY", "OTHER"):
        if sym_key not in prof["spread"]:
            raise ValueError(f"Missing required key '{prefix}.spread.{sym_key}'")
        _require_finite_number(prof["spread"][sym_key], f"{prefix}.spread.{sym_key}", strictly_positive=True)

        if sym_key not in prof["entry_slippage"]:
            raise ValueError(f"Missing required key '{prefix}.entry_slippage.{sym_key}'")
        _require_finite_number(prof["entry_slippage"][sym_key], f"{prefix}.entry_slippage.{sym_key}", non_negative=True)

        if sym_key not in prof["stop_slippage"]:
            raise ValueError(f"Missing required key '{prefix}.stop_slippage.{sym_key}'")
        _require_finite_number(prof["stop_slippage"][sym_key], f"{prefix}.stop_slippage.{sym_key}", non_negative=True)

    comm = prof["commission"]
    if "amount" not in comm:
        raise ValueError(f"Missing required key '{prefix}.commission.amount'")
    _require_finite_number(comm["amount"], f"{prefix}.commission.amount", non_negative=True)

    unit = comm.get("unit")
    if unit not in ALLOWED_COMM_UNITS:
        raise ValueError(f"Invalid '{prefix}.commission.unit': {unit!r}")
    leg = comm.get("leg")
    if leg not in ALLOWED_COMM_LEGS:
        raise ValueError(f"Invalid '{prefix}.commission.leg': {leg!r}")
    if "lot_size" in comm:
        _require_finite_number(comm["lot_size"], f"{prefix}.commission.lot_size", strictly_positive=True)

    pb = prof.get("price_basis")
    if pb not in ALLOWED_PRICE_BASES:
        raise ValueError(f"Invalid '{prefix}.price_basis': {pb!r}")
    sm = prof.get("spread_mode")
    if sm not in ALLOWED_SPREAD_MODES:
        raise ValueError(f"Invalid '{prefix}.spread_mode': {sm!r}")
    tp_pol = prof.get("tp_limit_policy")
    if tp_pol not in ALLOWED_TP_POLICIES:
        raise ValueError(f"Invalid '{prefix}.tp_limit_policy': {tp_pol!r}")


def validate_config_params(params: Dict[str, Any]) -> None:
    if not isinstance(params, dict):
        raise ValueError("Configuration root must be a dict")

    for sec, keys in REQUIRED_NESTED_SECTIONS.items():
        if sec not in params or not isinstance(params[sec], dict):
            raise ValueError(f"Missing required configuration section: '{sec}'")
        for sk in keys:
            if sk not in params[sec]:
                raise ValueError(f"Missing required nested configuration key: '{sec}.{sk}'")

    for sym_key in ("XAU/USD", "JPY", "OTHER"):
        _require_finite_number(params["spread"][sym_key], f"spread.{sym_key}", strictly_positive=True)
        _require_finite_number(params["slippage_sl"][sym_key], f"slippage_sl.{sym_key}", non_negative=True)
        _require_finite_number(params["slippage_entry"][sym_key], f"slippage_entry.{sym_key}", non_negative=True)
        _require_finite_number(params["penetration"][sym_key], f"penetration.{sym_key}", non_negative=True)
        _require_finite_number(params["contract_size"][sym_key], f"contract_size.{sym_key}", strictly_positive=True)

    _require_finite_number(params.get("commission_price", 0.0), "commission_price", non_negative=True)

    if params.get("commission_unit") not in ALLOWED_COMM_UNITS:
        raise ValueError(f"Unsupported commission_unit: {params.get('commission_unit')!r}")
    if params.get("commission_leg") not in ALLOWED_COMM_LEGS:
        raise ValueError(f"Unsupported commission_leg: {params.get('commission_leg')!r}")
    if params.get("price_basis") not in ALLOWED_PRICE_BASES:
        raise ValueError(f"Unsupported price_basis: {params.get('price_basis')!r}")
    if params.get("spread_mode") not in ALLOWED_SPREAD_MODES:
        raise ValueError(f"Unsupported spread_mode: {params.get('spread_mode')!r}")
    if params.get("tp_limit_policy") not in ALLOWED_TP_POLICIES:
        raise ValueError(f"Unsupported tp_limit_policy: {params.get('tp_limit_policy')!r}")

    profiles = params.get("cost_profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("Configuration 'cost_profiles' must be a non-empty dict")
    for pname, pval in profiles.items():
        _validate_single_cost_profile(str(pname), pval)

    active_prof = params.get("active_cost_profile")
    if not isinstance(active_prof, str) or not active_prof.strip():
        raise ValueError(f"Configuration 'active_cost_profile' must be a non-empty string, got {active_prof!r}")
    if active_prof not in profiles:
        raise ValueError(f"Unknown active_cost_profile: {active_prof!r}")


def _resolve_active_cost_profile(params: Dict[str, Any], explicit_top_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Priority order (lowest to highest):
      1. PARAMS_V5_DEFAULT
      2. Selected cost_profiles[active_cost_profile]
      3. Explicit top-level overrides passed in config file / overrides dict
    """
    resolved = copy.deepcopy(params)
    active_name = resolved["active_cost_profile"]
    prof = copy.deepcopy(resolved["cost_profiles"][active_name])
    exp = explicit_top_overrides or {}

    if "price_basis" not in exp:
        resolved["price_basis"] = prof["price_basis"]
    if "spread_mode" not in exp:
        resolved["spread_mode"] = prof["spread_mode"]
    if "tp_limit_policy" not in exp:
        resolved["tp_limit_policy"] = prof["tp_limit_policy"]

    if "spread" not in exp:
        resolved["spread"] = copy.deepcopy(prof["spread"])
    else:
        resolved["spread"] = _recursive_merge(prof["spread"], exp["spread"], path="spread")

    if "slippage_entry" not in exp:
        resolved["slippage_entry"] = copy.deepcopy(prof["entry_slippage"])
    else:
        resolved["slippage_entry"] = _recursive_merge(prof["entry_slippage"], exp["slippage_entry"], path="slippage_entry")

    if "slippage_sl" not in exp:
        resolved["slippage_sl"] = copy.deepcopy(prof["stop_slippage"])
    else:
        resolved["slippage_sl"] = _recursive_merge(prof["stop_slippage"], exp["slippage_sl"], path="slippage_sl")

    comm = prof["commission"]
    if "commission_price" not in exp:
        resolved["commission_price"] = float(comm["amount"])
    if "commission_unit" not in exp:
        resolved["commission_unit"] = str(comm["unit"])
    if "commission_leg" not in exp:
        resolved["commission_leg"] = str(comm["leg"])

    return resolved


@dataclass
class ConfigSnapshot:
    params: Dict[str, Any] = field(default_factory=lambda: _resolve_active_cost_profile(copy.deepcopy(PARAMS_V5_DEFAULT)))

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
        return float(self.params["slippage_entry"][self._bucket(symbol)])

    def get_penetration(self, symbol: str) -> float:
        return float(self.params["penetration"][self._bucket(symbol)])

    def get_contract_size(self, symbol: str) -> float:
        return float(self.params["contract_size"][self._bucket(symbol)])

    def get_commission_in_price_units(self, symbol: str) -> float:
        amt = float(self.params["commission_price"])
        if amt <= 0.0:
            return 0.0
        leg = self.params["commission_leg"]
        unit = self.params["commission_unit"]
        mult = 2.0 if leg == "ONE_WAY" else 1.0
        total = amt * mult
        if unit == "PRICE_PER_UNIT":
            return total
        if unit == "USD_PER_LOT":
            return total / self.get_contract_size(symbol)
        raise ValueError(f"Unsupported commission_unit: {unit!r}")

    def get_cost_metadata(
        self,
        symbol: str,
        spread_used: Optional[float] = None,
        spread_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        eff_mode = spread_mode or str(self.params.get("spread_mode", "FIXED_FALLBACK"))
        return {
            "profile_name": self.params["active_cost_profile"],
            "price_basis": self.params["price_basis"],
            "spread_mode": eff_mode,
            "spread": float(spread_used) if spread_used is not None else self.get_spread(symbol),
            "entry_slippage": self.get_entry_slippage(symbol),
            "stop_slippage": self.get_slippage(symbol),
            "tp_limit_policy": self.params["tp_limit_policy"],
            "commission_amount": float(self.params["commission_price"]),
            "commission_unit": self.params["commission_unit"],
            "commission_leg": self.params["commission_leg"],
            "contract_size": self.get_contract_size(symbol),
        }


def load_config(
    path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    allow_unknown_keys: bool = False,
) -> ConfigSnapshot:
    """
    Load and validate configuration.
    Note: allow_unknown_keys=True is intended ONLY for forward-compatible experimental research scripts;
    production runs MUST keep allow_unknown_keys=False.
    """
    params = copy.deepcopy(PARAMS_V5_DEFAULT)
    explicit_top: Dict[str, Any] = {}

    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            file_data = json.load(f)
        params = _recursive_merge(params, file_data, allow_unknown_keys=allow_unknown_keys)
        explicit_top.update(file_data)

    if overrides is not None:
        params = _recursive_merge(params, overrides, allow_unknown_keys=allow_unknown_keys)
        explicit_top.update(overrides)

    validate_config_params(params)
    params = _resolve_active_cost_profile(params, explicit_top_overrides=explicit_top)
    validate_config_params(params)
    return ConfigSnapshot(params=params)
