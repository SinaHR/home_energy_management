"""
simulate.py — the closed loop: observe -> decide -> plant step, for every step of the window
=========================================================================================

ROLE IN THE PIPELINE
    `run_policy` simulates ONE policy over the whole window. run_pipeline.py calls it once per policy,
    always with the same inputs, so the policies are compared on identical conditions.

INPUT   policy name, the Inputs container, first and last (exclusive) step index of the window.
OUTPUT  `PolicyResult`: a time series (one row per step) and the final plant state.

THE LOOP (one iteration = one step of simulated time)
        obs  = observe(plant, k)       measured state at the start of step k
        cmd  = policy.decide(obs)      controller decision (uses forecasts only)
        row  = plant.step(k, cmd)      house advances with REALIZED data, state updated
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd

from .data import InformationProvider, Inputs
from .plant import Plant
from .policies import B0Policy, B1Policy, MPCPolicy, PIPolicy, observe

# name -> short description (printed by the command line tool)
POLICIES = {
    "mpc": "rolling-horizon MILP, re-planned every step",
    "mpc_pf": "rolling-horizon MILP with perfect PV/load/hot-water forecasts (cost-of-uncertainty diagnostic)",
    "b1": "rule-based: PV diverter + heating in the cheapest hours",
    "b0": "uncontrolled: ordinary thermostat",
    "pi": "perfect-information benchmark (one MILP over the whole window)",
}


@dataclass
class PolicyResult:
    name: str
    timeseries: pd.DataFrame       # one row per step, indexed by local time
    plant: Plant                   # final plant (state at the end of the window)
    wall_time_s: float
    n_solves: int
    n_fallbacks: int


def make_policy(name: str, inp: Inputs, plant: Plant, k_start: int, k_end: int,
                pi_time_limit: float = 300.0, pi_gap: float = 0.001):
    """Create the policy object, each with its own information provider."""
    if name == "mpc":
        return MPCPolicy(inp, plant, InformationProvider(inp), name="mpc")
    if name == "mpc_pf":
        return MPCPolicy(inp, plant, InformationProvider(inp, perfect_forecast=True), name="mpc_pf")
    if name == "b1":
        return B1Policy(inp, plant, InformationProvider(inp))
    if name == "b0":
        return B0Policy(inp, plant, InformationProvider(inp))
    if name == "pi":
        return PIPolicy(inp, plant, InformationProvider(inp, perfect_forecast=True), k_start, k_end,
                        pi_time_limit, pi_gap)
    raise ValueError(f"unknown policy '{name}' (choose from {sorted(POLICIES)})")


def run_policy(name: str, inp: Inputs, k_start: int, k_end: int, progress=None,
               pi_time_limit: float = 300.0, pi_gap: float = 0.001) -> PolicyResult:
    plant = Plant(inp, k_start)                       # fresh house for every policy
    t0 = time.perf_counter()
    policy = make_policy(name, inp, plant, k_start, k_end, pi_time_limit, pi_gap)
    rows = []
    for k in range(k_start, k_end):
        obs = observe(plant, k)                       # 1. measure
        cmd = policy.decide(obs)                      # 2. decide
        rows.append(plant.step(k, cmd))               # 3. advance the house with realized data
        if progress:
            progress(name, k - k_start + 1, k_end - k_start)
    df = pd.DataFrame(rows).set_index("time")
    df.index = df.index.tz_convert(inp.p.site.timezone)
    return PolicyResult(name, df, plant, time.perf_counter() - t0, policy.n_solves, policy.n_fallbacks)
