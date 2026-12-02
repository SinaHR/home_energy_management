#!/usr/bin/env python3
"""
run_pipeline.py — command-line entry point of the pilot pipeline (PV + grid + one water heater)
==================================================================================================

Examples
    python run_pipeline.py                                    # config/params.json + data/*.csv, all policies
    python run_pipeline.py --start 2026-10-05T00:00 --end 2026-10-07T00:00 --policies mpc,b1,b0,pi
    python run_pipeline.py --validate-only                    # only check the input files

What a run does
    1. read and validate params.json                       (config.load_params)
    2. read and validate the CSV files, build the grid     (data.load_inputs)
    3. for each selected policy: closed-loop simulation    (simulate.run_policy)
       and its KPIs                                        (kpi.kpis)
    4. comparison columns                                  (kpi.compare)
    5. write results/<name>/: timeseries_<policy>.csv, kpis.csv, kpis.json, plot_<policy>.png,
       comparison.png, inputs/params.json

Exit codes: 0 success, 1 no policy completed, 2 input error.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # make the package importable without installation

from hems_wh.config import ConfigError, load_params  # noqa: E402
from hems_wh.data import load_inputs  # noqa: E402
from hems_wh.kpi import compare, kpis  # noqa: E402
from hems_wh.simulate import POLICIES, run_policy  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=str(HERE / "config" / "params.json"), help="parameter file (JSON)")
    ap.add_argument("--data-dir", default=str(HERE / "data"), help="folder with the CSV files (standard names)")
    for kind in ("spot_prices", "pv_forecast", "pv_realized", "load_realized", "load_forecast", "dhw_realized"):
        ap.add_argument(f"--{kind.replace('_', '-')}", dest=kind, default=None, help=f"override path of {kind}.csv")
    ap.add_argument("--start", default=None, help="simulation start, ISO 8601 (default: start of realized data)")
    ap.add_argument("--end", default=None, help="simulation end, exclusive (default: end of realized data)")
    ap.add_argument("--policies", default="mpc,mpc_pf,b1,b0,pi", help="comma-separated: " + ", ".join(POLICIES))
    ap.add_argument("--out", default=str(HERE / "results"), help="output folder")
    ap.add_argument("--name", default=None, help="run name (default: time stamp)")
    ap.add_argument("--pi-time-limit", type=float, default=300.0, help="time limit of the PI benchmark MILP [s]")
    ap.add_argument("--pi-gap", type=float, default=0.001, help="relative MIP gap of the PI benchmark")
    ap.add_argument("--validate-only", action="store_true", help="check the inputs and stop")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    say = (lambda *x: None) if a.quiet else print

    # ---- 1-2. inputs (any problem -> clear message, exit code 2)
    try:
        p = load_params(a.params)
        files = {k: getattr(a, k) for k in ("spot_prices", "pv_forecast", "pv_realized", "load_realized",
                                             "load_forecast", "dhw_realized") if getattr(a, k)}
        inp, t_start, t_end = load_inputs(p, a.data_dir, files, a.start, a.end)
    except ConfigError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2
    policies = [x.strip() for x in a.policies.split(",") if x.strip()]
    unknown = [x for x in policies if x not in POLICIES]
    if unknown:
        print(f"INPUT ERROR: unknown policy {unknown}; choose from {sorted(POLICIES)}", file=sys.stderr)
        return 2

    tz = p.site.timezone
    k_start, k_end = inp.grid.searchsorted(t_start), inp.grid.searchsorted(t_end)
    loc = lambda ts: ts.tz_convert(tz).strftime("%Y-%m-%d %H:%M")
    say(f"Simulation window : {loc(t_start)} -> {loc(t_end)} ({tz}), {k_end - k_start} steps of "
        f"{p.site.time_step_minutes} min")
    say(f"Water heater      : {p.water_heater.volume_l:g} L, {sum(p.water_heater.element_power_kw):g} kW, "
        f"{p.water_heater.control_mode}; {p.water_heater.t_min_c:g}-{p.water_heater.t_max_c:g} °C")
    say(f"Forecasts         : PV {p.forecast.pv_mode} ({len(inp.pv_vintages)} vintage(s)), "
        f"load {p.forecast.load_mode}, hot water {p.forecast.dhw_mode}")
    for w in inp.warnings:
        say(f"  note: {w}")
    if a.validate_only:
        say("Inputs OK.")
        return 0

    # ---- output folder, with a copy of the parameters used
    out = Path(a.out) / (a.name or time.strftime("run_%Y%m%d_%H%M%S"))
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    if Path(a.params).exists():
        shutil.copy(a.params, out / "inputs" / Path(a.params).name)

    tty = sys.stdout.isatty()

    def progress(pol, i, n):
        if a.quiet:
            return
        if tty and (i == n or i % max(1, n // 50) == 0):
            print(f"\r  {pol:7s} {i:5d}/{n} steps", end="" if i < n else "\n", flush=True)
        elif not tty and (i == n or i % max(1, n // 4) == 0):
            print(f"  {pol:7s} {i:5d}/{n} steps", flush=True)

    # ---- 3. one closed-loop simulation per policy
    results, rows = {}, []
    for pol in policies:
        say(f"Running '{pol}': {POLICIES[pol]}")
        try:
            res = run_policy(pol, inp, k_start, k_end, progress, a.pi_time_limit, a.pi_gap)
        except Exception as exc:                 # one failing policy must not stop the others
            print(f"  policy '{pol}' failed: {exc}", file=sys.stderr)
            continue
        results[pol] = res
        res.timeseries.to_csv(out / f"timeseries_{pol}.csv", float_format="%.5g")
        rows.append(kpis(res, inp.dt))
    if not rows:
        print("No policy completed.", file=sys.stderr)
        return 1

    # ---- 4-5. comparison and outputs
    table = compare(pd.DataFrame(rows))
    table.to_csv(out / "kpis.csv", index=False)
    with open(out / "kpis.json", "w") as fh:
        json.dump(json.loads(table.to_json(orient="records")), fh, indent=1)
    if not a.no_plots:
        from hems_wh.plots import comparison_figure, policy_figure
        for pol, res in results.items():
            policy_figure(pol, res.timeseries, p, out / f"plot_{pol}.png")
        comparison_figure(results, table, out / "comparison.png")

    show = ["policy", "total_cost_eur", "cost_adjusted_eur", "import_kwh", "export_kwh", "self_consumption_ratio",
            "wh_energy_kwh", "wh_avg_cost_eur_kwh", "wh_min_temp_c", "solve_time_mean_s", "wall_time_s"]
    show += [c for c in ("savings_vs_b0_eur", "share_of_pi_savings") if c in table]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        say("\n" + table[show].to_string(index=False))
    say(f"\nResults written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
