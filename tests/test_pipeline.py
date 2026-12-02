"""
Tests for the simplified pipeline:   python -m pytest -q tests

Groups
    configuration   defaults, unknown keys, comment keys, types and choices
    data            CSV format errors, resampling and naive timestamps, price publication, forecast vintages
    model           a single solve respects the tank limits; staged/relay produce only achievable powers
    closed loop     energy balance; hot-water service; PI is the lower bound; MPC beats the thermostat;
                    no decision depends on future data (non-anticipativity)
    command line    validation mode, error exit code, end-to-end run
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import make_example_data  # noqa: E402
import run_pipeline  # noqa: E402
from hems_wh.config import ConfigError, load_params  # noqa: E402
from hems_wh.data import InformationProvider, load_inputs  # noqa: E402
from hems_wh.kpi import kpis  # noqa: E402
from hems_wh.model import solve  # noqa: E402
from hems_wh.plant import Plant  # noqa: E402
from hems_wh.policies import MPCPolicy, observe  # noqa: E402
from hems_wh.simulate import run_policy  # noqa: E402

TZ = "Europe/Helsinki"


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    make_example_data.main(d, seed=3)
    return d


@pytest.fixture(scope="session")
def params():
    return load_params(ROOT / "config" / "params.json")


def _k(inp, ts):
    """Grid index of a local time string."""
    return inp.grid.searchsorted(pd.Timestamp(ts, tz=TZ).tz_convert("UTC"))


def _write_json(path, obj):
    path.write_text(json.dumps(obj))
    return path


def _params_with(tmp_path, section, values):
    base = json.loads((ROOT / "config" / "params.json").read_text())
    base[section].update(values)
    return load_params(_write_json(tmp_path / "p.json", base))


# ---------------------------------------------------------------------------------------------- configuration
def test_defaults_without_file():
    p = load_params(None)
    assert p.water_heater.t_min_c == 55 and p.site.time_step_minutes == 15


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown key 'water_heater.volume_litres'"):
        load_params(_write_json(tmp_path / "p.json", {"water_heater": {"volume_litres": 200}}))


def test_comment_keys_and_override(tmp_path):
    p = load_params(_write_json(tmp_path / "p.json", {"_c": "x", "water_heater": {"_n": "y", "volume_l": 200}}))
    assert p.water_heater.volume_l == 200


def test_wrong_type_and_choice(tmp_path):
    with pytest.raises(ConfigError, match="must be a number"):
        load_params(_write_json(tmp_path / "a.json", {"grid": {"import_limit_kw": "17"}}))
    with pytest.raises(ConfigError, match="control_mode"):
        load_params(_write_json(tmp_path / "b.json", {"water_heater": {"control_mode": "pwm"}}))
    with pytest.raises(ConfigError, match="cold_water < t_min < t_max"):
        load_params(_write_json(tmp_path / "c.json", {"water_heater": {"t_min_c": 90}}))


# ---------------------------------------------------------------------------------------------- data
def _copy_data(src, dst):
    dst.mkdir()
    for f in src.glob("*.csv"):
        (dst / f.name).write_text(f.read_text())
    return dst


def test_missing_column_message(tmp_path, data_dir, params):
    d = _copy_data(data_dir, tmp_path / "d")
    (d / "spot_prices.csv").write_text("timestamp,price\n2026-10-05T00:00,50\n")
    with pytest.raises(ConfigError, match=r"missing column\(s\) \['price_eur_mwh'\]"):
        load_inputs(params, d)


def test_hourly_prices_and_naive_timestamps(tmp_path, data_dir, params):
    """Hourly prices without UTC offset must be read in local time and repeated on the 15-min grid."""
    d = _copy_data(data_dir, tmp_path / "d")
    sp = pd.read_csv(d / "spot_prices.csv")
    sp["timestamp"] = pd.to_datetime(sp["timestamp"], format="ISO8601", utc=True).dt.tz_convert(TZ)
    hourly = sp.set_index("timestamp")["price_eur_mwh"].resample("1h").mean()
    pd.DataFrame({"timestamp": hourly.index.strftime("%Y-%m-%d %H:%M"), "price_eur_mwh": hourly.values}) \
        .to_csv(d / "spot_prices.csv", index=False)
    inp, _, _ = load_inputs(params, d)
    k = _k(inp, "2026-10-05 10:00")
    assert np.allclose(inp.spot[k:k + 4], hourly.loc[pd.Timestamp("2026-10-05 10:00", tz=TZ)] / 1000)


def test_price_publication_rule(data_dir, params):
    """Tomorrow's prices are unknown at 13:45 and known from 14:00; the horizon then reaches to the end
    of tomorrow (34 h from 14:00)."""
    inp, _, _ = load_inputs(params, data_dir)
    prov = InformationProvider(inp)
    k1345 = _k(inp, "2026-10-05 13:45")
    tomorrow = _k(inp, "2026-10-06 12:00")
    assert not prov.known_mask(k1345)[tomorrow]
    assert prov.known_mask(k1345 + 1)[tomorrow]
    assert prov.horizon(k1345).n_known_prices == 41            # until midnight
    assert prov.horizon(k1345 + 1).H == int(round(34 / inp.dt))


def test_forecast_vintage_selection(data_dir, params):
    """At 10:00 the controller must use the 06:00 forecast, not the 18:00 one."""
    inp, _, _ = load_inputs(params, data_dir)
    k = _k(inp, "2026-10-05 10:00")
    hd = InformationProvider(inp).horizon(k)
    raw = pd.read_csv(data_dir / "pv_forecast.csv")
    raw["issued_at"] = pd.to_datetime(raw["issued_at"], format="ISO8601", utc=True)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], format="ISO8601", utc=True)
    latest = raw[raw["issued_at"] <= inp.grid[k]]["issued_at"].max()
    assert latest == pd.Timestamp("2026-10-05 06:00", tz=TZ).tz_convert("UTC")
    row = raw[(raw["issued_at"] == latest) & (raw["timestamp"] == inp.grid[k])]
    assert np.isclose(hd.pv[0], row["pv_kw"].iloc[0])


# ---------------------------------------------------------------------------------------------- model
def test_single_solve_respects_limits(data_dir, params):
    inp, _, _ = load_inputs(params, data_dir)
    k = _k(inp, "2026-10-05 12:00")
    plant = Plant(inp, k)
    prob, _ = MPCPolicy(inp, plant, InformationProvider(inp)).build_problem(observe(plant, k))
    plan = solve(prob, params)
    wh = params.water_heater
    assert plan.status == "Optimal"
    assert plan.T.max() <= wh.t_max_c + 1e-6
    assert ((plan.pwh >= -1e-9) & (plan.pwh <= sum(wh.element_power_kw) + 1e-9)).all()
    assert (plan.imp * plan.exp < 1e-6).all()                  # never import and export at once


@pytest.mark.parametrize("mode,levels", [("staged", {0.0, 1.0, 2.0, 3.0}), ("relay", {0.0, 3.0})])
def test_actuation_modes(tmp_path, data_dir, mode, levels):
    p = _params_with(tmp_path, "water_heater", {"control_mode": mode})
    inp, _, _ = load_inputs(p, data_dir)
    res = run_policy("mpc", inp, _k(inp, "2026-10-05 10:00"), _k(inp, "2026-10-05 16:00"))
    assert res.n_fallbacks == 0
    assert set(np.round(res.timeseries["pwh_cmd_kw"], 6)) <= levels


# ---------------------------------------------------------------------------------------------- closed loop
@pytest.fixture(scope="session")
def loop(data_dir, params):
    inp, _, _ = load_inputs(params, data_dir)
    k0, k1 = _k(inp, "2026-10-04 06:00"), _k(inp, "2026-10-06 06:00")
    return inp, {pol: run_policy(pol, inp, k0, k1) for pol in ("mpc", "mpc_pf", "b1", "b0", "pi")}


@pytest.mark.parametrize("pol", ["mpc", "mpc_pf", "b1", "b0", "pi"])
def test_energy_balance_and_bounds(loop, params, pol):
    df = loop[1][pol].timeseries
    lhs = df["pv_kw"] - df["curt_kw"] + df["imp_kw"] - df["exp_kw"]
    rhs = df["load_kw"] + df["pwh_kw"]
    assert np.allclose(lhs, rhs, atol=1e-6)                    # power balance closes every step
    assert df["T_wh_end"].max() <= params.water_heater.t_max_c + 1e-6
    assert (df["imp_kw"] * df["exp_kw"] < 1e-9).all()


@pytest.mark.parametrize("pol,tol", [("mpc", 0.5), ("mpc_pf", 1e-3), ("pi", 1e-3), ("b1", 2.0)])
def test_hot_water_service(loop, params, pol, tol):
    k = kpis(loop[1][pol], loop[0].dt)
    assert k["wh_min_temp_c"] >= params.water_heater.t_min_c - tol
    assert k["wh_unmet_kwh"] == 0


def test_benchmark_ordering(loop):
    inp, res = loop
    c = {pol: kpis(r, inp.dt)["cost_adjusted_eur"] for pol, r in res.items()}
    tol = 0.01 * abs(c["pi"]) + 0.01
    assert c["pi"] <= c["mpc"] + tol and c["pi"] <= c["b1"] + tol and c["pi"] <= c["mpc_pf"] + tol
    assert c["mpc"] < c["b0"]


def test_non_anticipativity(data_dir, params):
    """Change realized PV, load and hot-water draw from step kc on: no decision up to kc may change."""
    inp, _, _ = load_inputs(params, data_dir)
    k0, k1 = _k(inp, "2026-10-05 08:00"), _k(inp, "2026-10-05 16:00")
    kc = k0 + 16
    alt = copy.copy(inp)
    rng = np.random.default_rng(0)
    for name in ("pv_real", "load_real", "dhw_real"):
        arr = getattr(inp, name).copy()
        arr[kc:] = arr[kc:] * rng.uniform(0.0, 2.0, len(arr) - kc)
        setattr(alt, name, arr)
    for pol in ("mpc", "b1", "b0"):
        a = run_policy(pol, inp, k0, k1).timeseries
        b = run_policy(pol, alt, k0, k1).timeseries
        n = kc - k0 + 1
        assert np.allclose(a["pwh_cmd_kw"].iloc[:n], b["pwh_cmd_kw"].iloc[:n]), pol


# ---------------------------------------------------------------------------------------------- command line
def test_cli_validate_and_errors(tmp_path, data_dir):
    assert run_pipeline.main(["--data-dir", str(data_dir), "--validate-only", "--quiet"]) == 0
    bad = _write_json(tmp_path / "p.json", {"grid": {"phase_limit_kw": 5}})
    assert run_pipeline.main(["--data-dir", str(data_dir), "--params", str(bad), "--validate-only", "--quiet"]) == 2


def test_cli_end_to_end(tmp_path, data_dir):
    rc = run_pipeline.main(["--data-dir", str(data_dir), "--start", "2026-10-05T10:00", "--end", "2026-10-05T14:00",
                            "--policies", "mpc,b0", "--out", str(tmp_path), "--name", "t", "--quiet"])
    assert rc == 0
    out = tmp_path / "t"
    assert set(pd.read_csv(out / "kpis.csv")["policy"]) == {"mpc", "b0"}
    for f in ("comparison.png", "plot_mpc.png", "timeseries_b0.csv", "kpis.json", "inputs/params.json"):
        assert (out / f).exists(), f
