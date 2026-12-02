"""
policies.py — the controllers that decide the water-heater power at every step
===========================================================================

ROLE IN THE PIPELINE
    At every step the simulation calls `policy.decide(obs)`. A policy may use
      * the Observation  (what the sensors report now: tank temperature, legionella timer), and
      * its InformationProvider (prices and forecasts available now — see data.py).
    It must NOT read realized future data; the test `test_non_anticipativity` checks this.

POLICIES
    mpc     rolling-horizon MILP (certainty-equivalent MPC): at every step, solve the MILP with the current
            forecasts, apply only the first step, repeat. Diverter active underneath.
    mpc_pf  the same with perfect PV / load / hot-water forecasts -> shows the cost of forecast errors
    b1      rule-based reference: diverter + "heat in the cheapest hours before the tank would get too cold"
    b0      uncontrolled reference: ordinary thermostat (on below set-point - deadband, off at set-point)
    pi      perfect-information benchmark: ONE MILP over the whole simulation window with realized data,
            then replayed. No real controller can do better (up to the MIP gap).

OUTPUT of decide(): a `Command` (see plant.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import tank_capacity_kwh_per_k
from .data import InformationProvider, Inputs
from .model import WHProblem, element_levels, solve
from .plant import Command, Plant


# =====================================================================================================
# Observation: what the controller measures at the start of step k
# =====================================================================================================
@dataclass
class Observation:
    k: int                    # current step (absolute index on the data grid)
    T_wh: float               # measured tank temperature [°C]
    leg_deadline_abs: int     # step by which the legionella temperature must be reached again


def observe(plant: Plant, k: int) -> Observation:
    """Read the 'sensors' of the house. Only the plant STATE is used (no future data)."""
    st = plant.state
    return Observation(k=k, T_wh=st.T_wh, leg_deadline_abs=st.last_leg_k + plant.leg_steps)


def quantize(p, P: float) -> float:
    """Round a planned power to something the heater can actually do.
    continuous: any value; staged: nearest element combination; relay: 0 or P_max."""
    wh = p.water_heater
    Pmax = float(sum(wh.element_power_kw))
    if wh.control_mode == "continuous":
        return float(np.clip(P, 0.0, Pmax))
    if wh.control_mode == "relay":
        return Pmax if P >= 0.5 * Pmax else 0.0
    lv = element_levels(wh.element_power_kw)
    return float(lv[np.argmin(np.abs(lv - P))])


class Policy:
    """Base class. Subclasses implement decide(obs) -> Command."""
    name = "policy"

    def __init__(self, inp: Inputs, plant: Plant, provider: InformationProvider):
        self.inp, self.p, self.plant, self.prov = inp, inp.p, plant, provider
        self.n_solves = 0          # number of MILP solves (for the KPIs)
        self.n_fallbacks = 0       # number of failed solves handled by a fallback

    def decide(self, obs: Observation) -> Command:
        raise NotImplementedError


# =====================================================================================================
# MPC: rolling-horizon MILP
# =====================================================================================================
class MPCPolicy(Policy):
    """At every step: forecasts -> WHProblem -> solve -> apply the first step of the plan.

    If a solve fails (no solution within the time limit), the previous plan is used, shifted by the
    number of steps since it was made; if there is no usable previous plan, the B1 rule decides.
    """
    name = "mpc"

    def __init__(self, inp, plant, provider, name: str = "mpc"):
        super().__init__(inp, plant, provider)
        self.name = name
        self.plan, self.plan_k = None, None      # last successful plan and the step it was made at
        self.b1 = B1Policy(inp, plant, provider) # fallback rule

    def build_problem(self, obs: Observation):
        """Translate the observation and the forecasts into a WHProblem (indices relative to now)."""
        p, inp, k = self.p, self.inp, obs.k
        hd = self.prov.horizon(k)                 # only information available at step k
        wh = p.water_heater

        # legionella deadline relative to now; if already overdue, ask for it as soon as physically possible
        dl = obs.leg_deadline_abs - k
        if dl <= 0:
            C = tank_capacity_kwh_per_k(p)
            steps_needed = max(0.0, wh.legionella.temp_c - obs.T_wh) * C / (sum(wh.element_power_kw) * inp.dt)
            dl = min(hd.H, int(math.ceil(steps_needed)) + 2)

        # value of heat left at the end: a low quantile of the import prices in the horizon, discounted for
        # standby losses (heat left in the tank will replace heating at some later, typically cheap, hour)
        lam = p.terminal_values.wh_loss_factor * float(np.quantile(hd.pimp, p.terminal_values.price_quantile))

        prob = WHProblem(dt=inp.dt, H=hd.H, pimp=hd.pimp, pexp=hd.pexp, pv=hd.pv, load=hd.load, dhw=hd.dhw,
                         T0=obs.T_wh, leg_deadline=dl if dl <= hd.H else None, lam_wh=lam,
                         wh_backoff=p.optimizer.wh_backoff_k)
        return prob, hd

    def decide(self, obs: Observation) -> Command:
        k = obs.k
        prob, hd = self.build_problem(obs)
        plan = solve(prob, self.p)
        self.n_solves += 1
        info = dict(status=plan.status, solve_s=round(plan.solve_time, 4), H=prob.H,
                    known_prices=hd.n_known_prices, pv_fc_kw=float(hd.pv[0]), load_fc_kw=float(hd.load[0]),
                    forecast_fallbacks=hd.fallbacks)
        if plan.ok:
            self.plan, self.plan_k = plan, k
            i = 0
        else:
            self.n_fallbacks += 1
            info["fallback"] = 1
            if self.plan is None or k - self.plan_k >= len(self.plan.pwh):
                cmd = self.b1.decide(obs)                     # no usable plan -> rule-based decision
                cmd.info.update(info)
                return cmd
            i = k - self.plan_k                               # previous plan, shifted
        pl = self.plan
        return Command(pwh=quantize(self.p, pl.pwh[i]), curt=pl.curt[i], planned_export=pl.exp[i],
                       diverter=True, info=info)


# =====================================================================================================
# B0: uncontrolled baseline (ordinary thermostat)
# =====================================================================================================
class B0Policy(Policy):
    """Heats at full power when T < set-point - deadband, stops at the set-point (hysteresis).
    No price or PV awareness, no diverter. This is how most water heaters run today."""
    name = "b0"

    def __init__(self, inp, plant, provider):
        super().__init__(inp, plant, provider)
        self.on = False            # thermostat state (hysteresis needs memory)

    def decide(self, obs: Observation) -> Command:
        b = self.p.baselines
        if obs.T_wh < b.b0_thermostat_setpoint_c - b.b0_thermostat_deadband_k:
            self.on = True
        elif obs.T_wh >= b.b0_thermostat_setpoint_c:
            self.on = False
        pwh = float(sum(self.p.water_heater.element_power_kw)) if self.on else 0.0
        return Command(pwh=pwh, diverter=False)


# =====================================================================================================
# B1: rule-based reference (diverter + cheapest hours)
# =====================================================================================================
class B1Policy(Policy):
    """A good rule-based controller, as a fair reference for the MPC.

    1. Predict the tank temperature over the look-ahead WITHOUT heating (only losses and forecast draw).
    2. Find the first step j* where it would fall below t_min + margin.
    3. Compute the energy needed and how many full-power steps n that takes.
    4. Heat now if the current step is among the n cheapest steps before j*.
    5. Same logic for the legionella deadline.
    6. The diverter (planned_export = 0) puts ALL PV surplus into the tank on top of that.
    """
    name = "b1"

    def decide(self, obs: Observation) -> Command:
        p, inp, k = self.p, self.inp, obs.k
        wh, b = p.water_heater, p.baselines
        L = int(round(b.b1_lookahead_hours / inp.dt))
        hd = self.prov.horizon(k, H_max=L, H_min=L)
        H, dt = hd.H, inp.dt
        C = tank_capacity_kwh_per_k(p)
        Pmax = float(sum(wh.element_power_kw))
        a = dt / (C * wh.standby_loss_resistance_k_per_kw)

        # 1. temperature prediction without heating
        Tp = np.empty(H + 1)
        Tp[0] = obs.T_wh
        for j in range(H):
            Tp[j + 1] = Tp[j] * (1 - a) + a * wh.ambient_temp_c - hd.dhw[j] / C

        heat = obs.T_wh < wh.t_min_c                          # already too cold -> heat now
        threshold = wh.t_min_c + b.b1_wh_margin_k
        below = np.where(Tp[1:] < threshold)[0]
        if not heat and len(below):
            j_star = int(below[0]) + 1                        # 2. first step below the threshold
            n = int(math.ceil(C * (threshold - Tp[j_star]) / (Pmax * dt)))   # 3. full-power steps needed
            heat = 0 in np.argsort(hd.pimp[:j_star], kind="stable")[:n]      # 4. now among the cheapest?

        dl = obs.leg_deadline_abs - k                         # 5. legionella
        if wh.legionella.enabled and not heat and dl <= H:
            dl = max(dl, 1)
            n = int(math.ceil(C * max(0.0, wh.legionella.temp_c - Tp[min(dl, H)]) / (Pmax * dt)))
            heat = 0 in np.argsort(hd.pimp[:dl], kind="stable")[:n]

        return Command(pwh=Pmax if heat else 0.0, planned_export=0.0, diverter=True)   # 6. diverter on


# =====================================================================================================
# PI: perfect-information benchmark
# =====================================================================================================
class PIPolicy(Policy):
    """Solve ONE MILP over the whole simulation window with the realized PV, load, hot-water draw and
    the true prices, then replay it. It is a lower bound on the cost any real controller can reach.

    Simplification: only the first legionella deadline inside the window is enforced.
    """
    name = "pi"

    def __init__(self, inp, plant, provider, k_start: int, k_end: int, time_limit: float = 300.0,
                 gap: float = 0.001):
        super().__init__(inp, plant, provider)
        p, dt = self.p, inp.dt
        self.k0 = k_start
        idx = np.arange(k_start, k_end)
        H = len(idx)
        dl = plant.state.last_leg_k + plant.leg_steps - k_start
        lam = p.terminal_values.wh_loss_factor * float(np.quantile(inp.pimp[idx], p.terminal_values.price_quantile))
        prob = WHProblem(dt=dt, H=H, pimp=inp.pimp[idx], pexp=inp.pexp[idx], pv=inp.pv_real[idx],
                         load=inp.load_real[idx], dhw=inp.dhw_real[idx], T0=plant.state.T_wh,
                         leg_deadline=max(dl, 1) if dl <= H else None, lam_wh=lam, wh_backoff=0.0)
        self.plan = solve(prob, p, gap=gap, time_limit=time_limit)
        self.n_solves = 1
        if not self.plan.ok:
            raise RuntimeError(f"PI benchmark MILP failed: {self.plan.status}")

    def decide(self, obs: Observation) -> Command:
        i = obs.k - self.k0
        info = {"status": self.plan.status, "solve_s": round(self.plan.solve_time, 3)} if i == 0 else {}
        return Command(pwh=quantize(self.p, self.plan.pwh[i]), curt=self.plan.curt[i], diverter=False, info=info)
