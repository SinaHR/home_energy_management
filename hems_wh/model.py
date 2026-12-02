"""
model.py — the optimisation problem solved at every step (PV + grid + one water heater)
=====================================================================================

ROLE IN THE PIPELINE
    `solve(problem, p)` builds a mixed-integer linear program (MILP) for the coming H steps and solves
    it with the open-source solver HiGHS (through PuLP). The MPC controller calls it at every step; the
    perfect-information benchmark calls it once for the whole window.

INPUT   `WHProblem`: prices, PV / load / hot-water forecasts, initial tank temperature, legionella deadline,
        terminal value, planning margin.  `p`: parameter namespace.
OUTPUT  `Plan`: optimal water-heater power, curtailment, import, export and tank temperature for every
        step of the horizon (index 0 = now), plus solver status and timing.

THE MODEL (all indices relative: k = 0 .. H-1 decisions, k = 0 .. H states)

  Decision variables
      P_wh[k]    water-heater power                          0 .. P_max          [kW]
      curt[k]    curtailed PV                                0 .. PV forecast    [kW]
      imp[k]     grid import                                 0 .. import limit   [kW]
      exp[k]     grid export                                 0 .. export limit   [kW]
      T[k]       tank temperature (state)                    <= t_max            [°C]
      s[k]       shortfall below the planned minimum (slack) >= 0                [K]
      binaries   only for staged/relay heaters and the legionella cycle

  Power balance (every step)
      PV[k] - curt[k] + imp[k] = load[k] + P_wh[k] + exp[k]

  Tank (single fully mixed node, explicit Euler with step dt hours)
      T[k+1] = T[k] - (dt / (R C)) (T[k] - T_amb) + (dt / C) P_wh[k] - Q_dhw[k] / C
        standby loss to the room through resistance R; heating by the element; heat taken by the draw

  Hot-water availability (soft, so the problem is always feasible)
      T[k+1] >= t_min + backoff - s[k+1],   cost  penalty * dt * s[k+1]

  Legionella (only if its deadline falls inside the horizon; soft)
      T[k] >= T_leg - M (1 - l[k]) for k = 1..deadline,  sum(l) + miss >= 1,  cost penalty * miss
      M = T_leg - T_cold, so that with l[k] = 0 the constraint is always satisfied.

  Objective (minimise)
      sum_k dt * (import_price[k] * imp[k] - export_price[k] * exp[k])   energy cost
    + penalties                                                           soft constraints
    - lambda * C * (T[H] - t_min)                                         value of heat left at the end

  The terminal value matters: without it, the optimiser would let the tank run down to t_min at the end
  of every horizon, because heat left over has no value inside the horizon.

  Why there is no import/export binary: the import price is always higher than the export price (fees,
  tax and VAT), so importing and exporting at the same time can never be optimal; the LP relaxation
  already behaves correctly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pulp

from .config import tank_capacity_kwh_per_k


@dataclass
class WHProblem:
    """All data of one optimisation problem (arrays of length H, index 0 = the current step)."""
    dt: float                      # step length [h]
    H: int                         # number of steps
    pimp: np.ndarray               # import price [EUR/kWh]
    pexp: np.ndarray               # export price [EUR/kWh]
    pv: np.ndarray                 # PV forecast [kW]
    load: np.ndarray               # base-load forecast [kW]
    dhw: np.ndarray                # hot-water draw forecast [kWh per step]
    T0: float                      # tank temperature now (measured) [°C]
    leg_deadline: int | None       # step (1..H) by which T >= T_leg must be reached; None = not in horizon
    lam_wh: float = 0.0            # value of stored heat at the horizon end [EUR/kWh_th]
    wh_backoff: float = 0.0        # planning margin added to t_min [K]


@dataclass
class Plan:
    """Solution of a WHProblem. All power arrays have length H, the temperature array H+1."""
    status: str                    # "Optimal", or a failure status
    objective: float               # objective value (NaN if no solution)
    solve_time: float              # solver time [s]
    build_time: float              # model-building time [s]
    n_vars: int
    n_bin: int
    pwh: np.ndarray                # water-heater power [kW]
    curt: np.ndarray               # curtailment [kW]
    imp: np.ndarray                # import [kW]
    exp: np.ndarray                # export [kW]
    T: np.ndarray                  # tank temperature [°C], T[0] = T0

    @property
    def ok(self) -> bool:
        return not np.isnan(self.objective)


def element_levels(element_power_kw) -> np.ndarray:
    """All power levels a staged heater can produce: every subset sum of the element powers.
    E.g. elements [1, 1, 1] -> levels [0, 1, 2, 3] kW."""
    sums = {0.0}
    for pw in element_power_kw:
        sums |= {s + pw for s in sums}
    return np.array(sorted(sums))


def solve(prob: WHProblem, p: SimpleNamespace, gap: float | None = None, time_limit: float | None = None) -> Plan:
    """Build the MILP for `prob`, solve it with HiGHS and return the plan."""
    t_build = time.perf_counter()
    H, dt = prob.H, prob.dt
    wh, grid, pen = p.water_heater, p.grid, p.penalties
    K = range(H)            # decision steps
    KS = range(H + 1)       # state steps (temperature at the start of each step + the end)
    C = tank_capacity_kwh_per_k(p)
    Pmax = float(sum(wh.element_power_kw))

    m = pulp.LpProblem("water_heater", pulp.LpMinimize)
    cost_terms = []   # all objective terms are collected here and summed at the end

    # ------------------------------------------------------------------ grid exchange and PV curtailment
    imp = pulp.LpVariable.dicts("imp", K, 0, grid.import_limit_kw)
    exp_ = pulp.LpVariable.dicts("exp", K, 0, grid.export_limit_kw)
    if p.pv.allow_curtailment:
        # each curtailment variable is bounded by that step's PV forecast
        curt = {k: pulp.LpVariable(f"curt_{k}", 0, max(float(prob.pv[k]), 0.0)) for k in K}
    else:
        curt = {k: 0.0 for k in K}

    # ------------------------------------------------------------------ water-heater power (actuation mode)
    pwh = pulp.LpVariable.dicts("pwh", K, 0, Pmax)
    if wh.control_mode == "staged":
        # one binary per element and step; the power is the sum of the elements switched on
        u = pulp.LpVariable.dicts("u", [(e, k) for e in range(len(wh.element_power_kw)) for k in K], cat="Binary")
        for k in K:
            m += pwh[k] == pulp.lpSum(wh.element_power_kw[e] * u[(e, k)] for e in range(len(wh.element_power_kw)))
    elif wh.control_mode == "relay":
        # one binary per step: all elements on (P_max) or off
        u = pulp.LpVariable.dicts("u", K, cat="Binary")
        for k in K:
            m += pwh[k] == Pmax * u[k]
    # continuous mode: pwh is free between 0 and P_max (thyristor / PWM controller) -> no binaries

    # ------------------------------------------------------------------ tank temperature dynamics
    T = pulp.LpVariable.dicts("T", KS, None, wh.t_max_c)        # upper bound = thermostat / safety limit
    s = pulp.LpVariable.dicts("s", KS, 0)                        # shortfall slack
    m += T[0] == prob.T0                                         # start from the measured temperature
    a = dt / (C * wh.standby_loss_resistance_k_per_kw)           # fraction of (T - T_amb) lost per step
    for k in K:
        m += T[k + 1] == T[k] * (1 - a) + a * wh.ambient_temp_c + (dt / C) * pwh[k] - prob.dhw[k] * (1.0 / C)
        # soft minimum: falling below t_min + back-off costs `penalty` EUR per K and hour
        m += T[k + 1] >= wh.t_min_c + prob.wh_backoff - s[k + 1]
        cost_terms.append(pen.wh_shortfall_eur_per_k_h * dt * s[k + 1])

    # ------------------------------------------------------------------ legionella cycle (if due in horizon)
    lg = wh.legionella
    if lg.enabled and prob.leg_deadline is not None and 1 <= prob.leg_deadline <= H:
        steps = range(1, prob.leg_deadline + 1)
        ell = pulp.LpVariable.dicts("leg", steps, cat="Binary")  # ell[k] = 1: T >= T_leg at step k
        miss = pulp.LpVariable("leg_miss", 0, 1)                  # slack: deadline missed
        M = lg.temp_c - wh.cold_water_temp_c                      # big-M; never binds when ell[k] = 0
        for k in steps:
            m += T[k] >= lg.temp_c - M * (1 - ell[k])
        m += pulp.lpSum(ell.values()) + miss >= 1                 # at least once before the deadline
        cost_terms.append(pen.legionella_miss_eur * miss)

    # ------------------------------------------------------------------ power balance and energy cost
    for k in K:
        m += float(prob.pv[k]) - curt[k] + imp[k] == float(prob.load[k]) + pwh[k] + exp_[k]
        cost_terms.append(dt * (float(prob.pimp[k]) * imp[k] - float(prob.pexp[k]) * exp_[k]))

    # ------------------------------------------------------------------ terminal value of stored heat
    cost_terms.append(-prob.lam_wh * C * (T[H] - wh.t_min_c))

    m += pulp.lpSum(cost_terms)

    # ------------------------------------------------------------------ solve
    t_solve = time.perf_counter()
    solver = pulp.HiGHS(msg=False,
                        timeLimit=time_limit if time_limit is not None else p.optimizer.time_limit_s,
                        gapRel=gap if gap is not None else p.optimizer.mip_gap,
                        threads=p.optimizer.threads)
    try:
        m.solve(solver)
        status = pulp.LpStatus[m.status]
    except Exception as exc:                                     # the caller falls back to another plan
        status = f"Error: {exc}"
    t_end = time.perf_counter()

    def values(var, n=H):
        """Read solution values as a numpy array (constants such as curt = 0.0 are passed through)."""
        return np.array([float(var[k]) if isinstance(var[k], (int, float)) else float(pulp.value(var[k]) or 0.0)
                         for k in range(n)])

    n_bin = sum(1 for v in m.variables() if v.cat in ("Integer", "Binary"))
    solved = status == "Optimal" or (status == "Not Solved" and pulp.value(m.objective) is not None)
    if not solved or pulp.value(pwh[0]) is None:
        zeros = np.zeros(H)
        return Plan(status if status != "Optimal" else "NoSolution", float("nan"), t_end - t_solve,
                    t_solve - t_build, len(m.variables()), n_bin, zeros, zeros, zeros, zeros, np.full(H + 1, prob.T0))
    return Plan(status, float(pulp.value(m.objective)), t_end - t_solve, t_solve - t_build, len(m.variables()),
                n_bin, values(pwh), values(curt), values(imp), values(exp_), values(T, H + 1))
