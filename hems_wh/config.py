"""
config.py — load and validate the editable parameter file (params.json)
=======================================================================

ROLE IN THE PIPELINE
    First block of every run. Turns the user-editable JSON file into a validated parameter object
    `p` that every other module reads (e.g. `p.water_heater.t_min_c`).

INPUT
    Path to params.json (or None to use only the built-in defaults).

OUTPUT
    A nested `SimpleNamespace` with all parameters, plus `p._raw` (the merged plain dict).
    Any problem raises `ConfigError` with a message that names the offending key.

HOW THE FILE IS PROCESSED
    1. read the JSON text                          -> syntax errors are reported with line/column
    2. drop "comment" keys (keys starting with "_") -> lets the user annotate the file
    3. deep-merge the user values over DEFAULTS    -> missing keys keep their default value,
                                                      unknown keys are rejected (catches typos),
                                                      every value is type-checked against its default
    4. cross-field validation (_validate)          -> e.g. t_min < t_max, 24 profile values, ...
    5. convert to a namespace for attribute access
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd


class ConfigError(ValueError):
    """Raised for any problem in a user-editable input file (JSON or CSV).

    run_pipeline.py catches this exception, prints "INPUT ERROR: <message>" and exits with code 2,
    so the user sees a clear message instead of a Python traceback.
    """


# =====================================================================================================
# DEFAULTS — the complete list of parameters and their default values.
# The structure of params.json must follow this structure; every key the user omits takes this value.
# Units are part of the key names (kw, kwh, eur, c = degrees Celsius, h = hours, l = litres).
# =====================================================================================================
DEFAULTS: dict[str, Any] = {
    "site": {
        "timezone": "Europe/Helsinki",      # used for local hours, price publication and naive timestamps
        "time_step_minutes": 15,            # model step Δt; all CSVs are resampled to this
    },
    "tariff": {
        # import price = (1 + vat) * (spot + margin + network fee + tax)    [EUR/kWh]
        # export price = spot - export deduction                             [EUR/kWh]
        "vat": 0.255,
        "retail_margin_eur_kwh": 0.005,
        "network_fee_eur_kwh": 0.035,       # a number, or a list of 24 hourly values (local time)
        "electricity_tax_eur_kwh": 0.0283,
        "export_deduction_eur_kwh": 0.003,
        "price_publication_time": "14:00",  # day-D prices become known at this local time on day D-1
    },
    "grid": {
        "import_limit_kw": 17.3,            # main-fuse / connection limit
        "export_limit_kw": 10.0,            # export limit of the connection (0 = zero-export site)
    },
    "pv": {
        "allow_curtailment": True,          # can the controller reduce PV output (negative export prices)?
    },
    "water_heater": {
        "volume_l": 300.0,                  # tank volume -> heat capacity C = 1.163e-3 * volume  [kWh/K]
        "control_mode": "continuous",       # continuous (thyristor/PWM) | staged (one relay per element)
                                            # | relay (all elements switched together)
        "element_power_kw": [1.0, 1.0, 1.0],# power of each heating element; their sum is the max power
        "standby_loss_resistance_k_per_kw": 500.0,  # R: standby loss = (T - T_amb) / R  [kW]
        "ambient_temp_c": 20.0,             # temperature of the room where the tank stands
        "cold_water_temp_c": 8.0,           # physical lower limit of the tank temperature
        "t_min_c": 55.0,                    # minimum service temperature (hot water must be available)
        "t_max_c": 85.0,                    # maximum temperature (tank thermostat / safety)
        "t_initial_c": 60.0,                # tank temperature at the start of the simulation
        "diverter_enabled": True,           # real-time layer: send unplanned PV export into the tank
        # default hot-water use profile: thermal energy drawn per hour of the day [kWh/h]
        "draw_profile_kwh_per_hour": [0.1, 0.05, 0.05, 0.05, 0.05, 0.2, 1.0, 2.0, 1.0, 0.3, 0.2, 0.2,
                                      0.3, 0.2, 0.2, 0.2, 0.3, 0.5, 0.6, 0.5, 0.8, 1.5, 0.8, 0.2],
        "legionella": {
            "enabled": True,
            "temp_c": 65.0,                 # temperature that must be reached ...
            "interval_days": 7.0,           # ... at least once per this interval
            "days_since_last_at_start": 3.0,# how long ago it was last reached when the simulation starts
        },
    },
    "base_load": {
        # default hourly base-load profile [kW]: used when no load_realized.csv is given,
        # and as the fallback forecast
        "default_profile_kw": [0.35, 0.3, 0.3, 0.3, 0.3, 0.35, 0.5, 0.6, 0.5, 0.4, 0.4, 0.4,
                               0.45, 0.4, 0.4, 0.45, 0.55, 0.7, 0.8, 0.8, 0.7, 0.6, 0.5, 0.4],
    },
    "forecast": {
        "pv_mode": "file",                  # file (pv_forecast.csv) | perfect (use realized PV)
        "load_mode": "naive",               # profile | naive (same time last week / yesterday)
                                            # | perfect | file (load_forecast.csv)
        "dhw_mode": "profile",              # profile | naive | perfect
    },
    "optimizer": {
        "horizon_max_hours": 36.0,          # horizon = to the end of published prices, at most this ...
        "horizon_min_hours": 24.0,          # ... and at least this (extended with naive price forecasts)
        "mip_gap": 0.01,                    # relative optimality gap for HiGHS
        "time_limit_s": 10.0,               # solver time limit per solve
        "threads": 1,
        "wh_backoff_k": 2.0,                # plan with t_min + back-off as a margin against
                                            # hot-water forecast errors
    },
    "penalties": {
        "wh_shortfall_eur_per_k_h": 1.0,    # cost of 1 K below the (planned) minimum for 1 hour
        "legionella_miss_eur": 2.0,         # cost of missing the legionella deadline inside the horizon
    },
    "terminal_values": {
        # value of heat left in the tank at the horizon end:
        # lambda = wh_loss_factor * quantile(import price over the horizon, price_quantile)
        "price_quantile": 0.25,
        "wh_loss_factor": 0.9,
    },
    "baselines": {
        "b0_thermostat_setpoint_c": 65.0,   # B0: classic thermostat set-point ...
        "b0_thermostat_deadband_k": 5.0,    # ... switches on below set-point - deadband
        "b1_wh_margin_k": 2.0,              # B1: keep at least t_min + margin
        "b1_lookahead_hours": 24.0,         # B1: how far ahead it looks for cheap hours
    },
}

# Allowed values for the "choice" parameters.
_CHOICES = {
    ("water_heater", "control_mode"): {"continuous", "staged", "relay"},
    ("forecast", "pv_mode"): {"file", "perfect"},
    ("forecast", "load_mode"): {"profile", "naive", "perfect", "file"},
    ("forecast", "dhw_mode"): {"profile", "naive", "perfect"},
}


# =====================================================================================================
# helpers
# =====================================================================================================
def _read_json(path: Path) -> Any:
    """Read a JSON file; translate low-level errors into a readable ConfigError."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        raise ConfigError(f"File not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}") from None


def _strip_comments(obj: Any) -> Any:
    """Remove every dictionary key that starts with "_" (recursively). Such keys are free-text comments."""
    if isinstance(obj, dict):
        return {k: _strip_comments(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_comments(v) for v in obj]
    return obj


def _merge(default: Any, user: Any, path: str) -> Any:
    """Deep-merge a user value over a default value, checking that the types match.

    `path` is the dotted key name (e.g. "water_heater.t_min_c") used in error messages.
    """
    if isinstance(default, dict):
        if not isinstance(user, dict):
            raise ConfigError(f"params: '{path}' must be an object")
        out = copy.deepcopy(default)
        for key, val in user.items():
            sub = f"{path}.{key}" if path else key
            if key not in default:            # unknown key -> most likely a typo
                raise ConfigError(f"params: unknown key '{sub}' (check spelling; keys starting with '_' are comments)")
            out[key] = _merge(default[key], val, sub)
        return out
    if isinstance(default, bool):             # check bool before int: True is also an int in Python
        if not isinstance(user, bool):
            raise ConfigError(f"params: '{path}' must be true or false, got {user!r}")
        return user
    if isinstance(default, (int, float)):
        if isinstance(user, bool) or not isinstance(user, (int, float)):
            # the network fee may also be given as 24 hourly values
            if path.endswith("network_fee_eur_kwh") and isinstance(user, list):
                return user
            raise ConfigError(f"params: '{path}' must be a number, got {user!r}")
        return user
    if isinstance(default, list):
        if not isinstance(user, list):
            raise ConfigError(f"params: '{path}' must be a list, got {user!r}")
        return user
    if isinstance(default, str):
        if not isinstance(user, str):
            raise ConfigError(f"params: '{path}' must be a string, got {user!r}")
        return user
    return user


def _validate(p: dict) -> None:
    """Checks that involve more than one key or the content of lists."""
    for (sec, key), allowed in _CHOICES.items():
        if p[sec][key] not in allowed:
            raise ConfigError(f"params: '{sec}.{key}' must be one of {sorted(allowed)}, got {p[sec][key]!r}")
    if p["site"]["time_step_minutes"] not in (5, 10, 15, 30, 60):
        raise ConfigError("params: 'site.time_step_minutes' must be one of 5, 10, 15, 30, 60")
    try:
        pd.Timestamp.now(tz=p["site"]["timezone"])
    except Exception:
        raise ConfigError(f"params: unknown time zone '{p['site']['timezone']}'") from None
    try:
        hh, mm = (int(x) for x in p["tariff"]["price_publication_time"].split(":"))
        assert 0 <= hh < 24 and 0 <= mm < 60
    except Exception:
        raise ConfigError("params: 'tariff.price_publication_time' must look like '14:00'") from None
    wh = p["water_heater"]
    if len(wh["draw_profile_kwh_per_hour"]) != 24:
        raise ConfigError("params: 'water_heater.draw_profile_kwh_per_hour' must have 24 values")
    if len(p["base_load"]["default_profile_kw"]) != 24:
        raise ConfigError("params: 'base_load.default_profile_kw' must have 24 values")
    nf = p["tariff"]["network_fee_eur_kwh"]
    if isinstance(nf, list) and len(nf) != 24:
        raise ConfigError("params: 'tariff.network_fee_eur_kwh' must be a number or a list of 24 values")
    if not wh["element_power_kw"] or any(x <= 0 for x in wh["element_power_kw"]):
        raise ConfigError("params: 'water_heater.element_power_kw' must be a non-empty list of positive numbers")
    if not wh["cold_water_temp_c"] < wh["t_min_c"] < wh["t_max_c"]:
        raise ConfigError("params: water_heater temperatures must satisfy cold_water < t_min < t_max")
    if wh["legionella"]["enabled"] and not wh["legionella"]["temp_c"] <= wh["t_max_c"]:
        raise ConfigError("params: legionella temp_c must not exceed water_heater.t_max_c")
    o = p["optimizer"]
    if o["horizon_min_hours"] > o["horizon_max_hours"]:
        raise ConfigError("params: optimizer.horizon_min_hours must not exceed horizon_max_hours")


def _to_namespace(obj: Any) -> Any:
    """dict -> SimpleNamespace recursively, so values can be read as p.section.key."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    return obj


# =====================================================================================================
# public entry point
# =====================================================================================================
def load_params(path: str | Path | None) -> SimpleNamespace:
    """Load params.json (or only the defaults if path is None) and return the parameter namespace."""
    user = {} if path is None else _strip_comments(_read_json(Path(path)))
    merged = _merge(DEFAULTS, user, "")
    _validate(merged)
    ns = _to_namespace(merged)
    ns._raw = merged
    return ns


def tank_capacity_kwh_per_k(p: SimpleNamespace) -> float:
    """Heat capacity of the tank, C = c_water * V.

    c_water = 4.186 kJ/(kg K) = 1.163e-3 kWh/(kg K) and 1 litre of water ~ 1 kg,
    so a 300 L tank has C ~ 0.349 kWh/K: heating it by 1 K takes 0.349 kWh.
    """
    return 1.163e-3 * p.water_heater.volume_l
