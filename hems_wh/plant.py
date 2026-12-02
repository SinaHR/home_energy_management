"""
plant.py — simulation of the real house with REALIZED data (PV + grid + one water heater)
=======================================================================================

ROLE IN THE PIPELINE
    The controller decides with forecasts; the plant then advances one step with what really happened.
    The plant is the only block that reads realized data of the current step.

INPUT   step k, a `Command` from the controller, the realized PV / base load / hot-water draw at step k.
OUTPUT  the updated `PlantState` (tank temperature, legionella timer) and one record (dict) for the
        output time series.

ORDER OF OPERATIONS IN `Plant.step` (the order matters)
    1. PV and base load       realized PV minus commanded curtailment, realized base load
    2. Diverter               real-time layer: realized export above the planned export goes into the tank
                              (this is what a commercial "PV surplus diverter" does)
    3. Thermostat             the tank's own thermostat cuts the power so that T never exceeds t_max
    4. Tank update            same equation as in the MILP, with the REALIZED hot-water draw
    5. Grid                   net load -> import or export; export above the limit is curtailed
    6. Cost and record        cost = dt * (import price * import - export price * export)

The plant uses exactly the same tank equation as the MILP (model.py). Therefore the perfect-information
benchmark, which plans with realized data, is reproduced exactly by the plant.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import tank_capacity_kwh_per_k
from .data import Inputs
from .model import element_levels


@dataclass
class Command:
    """What a controller sends to the house for one step."""
    pwh: float = 0.0               # water-heater power set-point [kW]
    curt: float = 0.0              # PV curtailment [kW]
    planned_export: float = 0.0    # export the controller planned for; the diverter absorbs anything above it
    diverter: bool = False         # real-time layer active? (False for the uncontrolled baseline and PI)
    info: dict = field(default_factory=dict)   # controller information, logged with prefix "ctl_"


@dataclass
class PlantState:
    """Everything that carries over from one step to the next in the house."""
    T_wh: float                    # tank temperature at the start of the next step [°C]
    last_leg_k: int                # last step at whose end T >= legionella temperature


class Plant:
    def __init__(self, inp: Inputs, k_start: int):
        self.inp, self.p = inp, inp.p
        wh = self.p.water_heater
        self.C = tank_capacity_kwh_per_k(self.p)
        self.Pmax = float(sum(wh.element_power_kw))
        self.levels = element_levels(wh.element_power_kw)          # achievable powers (staged mode)
        self.leg_steps = int(round(wh.legionella.interval_days * 24 / inp.dt))
        since = int(round(wh.legionella.days_since_last_at_start * 24 / inp.dt))
        self.state = PlantState(T_wh=wh.t_initial_c, last_leg_k=k_start - since)

    def _quantize_up(self, current: float, target: float) -> float:
        """Highest achievable heater power between `current` and `target` (diverter in staged/relay mode)."""
        mode = self.p.water_heater.control_mode
        if mode == "continuous":
            return target
        levels = self.levels if mode == "staged" else np.array([0.0, self.Pmax])
        cand = levels[(levels <= target + 1e-9) & (levels >= current - 1e-9)]
        return float(cand.max()) if len(cand) else current

    def step(self, k: int, cmd: Command) -> dict:
        inp, p, st = self.inp, self.p, self.state
        dt, wh, grid = inp.dt, p.water_heater, p.grid

        # 1. realized PV (minus curtailment) and base load ------------------------------------------------
        pv = float(inp.pv_real[k])
        curt = min(max(cmd.curt, 0.0), pv) if p.pv.allow_curtailment else 0.0
        load = float(inp.load_real[k])

        # 2. diverter: absorb realized export beyond what the plan expected -------------------------------
        pwh = min(max(cmd.pwh, 0.0), self.Pmax)
        diverted = 0.0
        if cmd.diverter and wh.diverter_enabled:
            export_now = max(0.0, (pv - curt) - load - pwh)            # export with the commanded power
            extra = max(0.0, export_now - max(cmd.planned_export, 0.0))
            new = self._quantize_up(pwh, min(pwh + extra, self.Pmax))
            diverted, pwh = new - pwh, new

        # 3. thermostat: largest power that keeps T_next <= t_max with the realized draw ----------------
        a = dt / (self.C * wh.standby_loss_resistance_k_per_kw)
        dhw = float(inp.dhw_real[k])
        T = st.T_wh
        p_cap = (wh.t_max_c - T * (1 - a) - a * wh.ambient_temp_c + dhw / self.C) * self.C / dt
        pwh_applied = float(np.clip(pwh, 0.0, max(p_cap, 0.0)))

        # 4. tank update (same equation as the MILP) --------------------------------------------------------
        T_next = T * (1 - a) + a * wh.ambient_temp_c + dt / self.C * pwh_applied - dhw / self.C
        unmet = 0.0
        if T_next < wh.cold_water_temp_c:          # tank fully cold: the rest of the demand is not served
            unmet = (wh.cold_water_temp_c - T_next) * self.C
            T_next = wh.cold_water_temp_c
        st.T_wh = T_next
        if T_next >= wh.legionella.temp_c - 1e-6:  # legionella temperature reached -> reset the timer
            st.last_leg_k = k + 1

        # 5. grid exchange ---------------------------------------------------------------------------------
        net = load + pwh_applied - (pv - curt)      # > 0 import, < 0 export
        imp, exp_ = max(net, 0.0), max(-net, 0.0)
        if exp_ > grid.export_limit_kw:             # inverter limits the export -> extra curtailment
            curt += exp_ - grid.export_limit_kw
            exp_ = grid.export_limit_kw
            net = -exp_
        imp_violation = max(0.0, imp - grid.import_limit_kw)

        # 6. cost and record -------------------------------------------------------------------------------
        cost = dt * (inp.pimp[k] * imp - inp.pexp[k] * exp_)
        rec = dict(time=inp.grid[k], spot_eur_kwh=inp.spot[k], pimp=inp.pimp[k], pexp=inp.pexp[k],
                   pv_kw=pv, curt_kw=curt, load_kw=load, dhw_kwh=dhw,
                   pwh_cmd_kw=cmd.pwh, pwh_kw=pwh_applied, diverted_kw=diverted,
                   imp_kw=imp, exp_kw=exp_, net_kw=net, T_wh_start=T, T_wh_end=T_next, wh_unmet_kwh=unmet,
                   imp_violation_kw=imp_violation, cost_eur=cost)
        rec.update({f"ctl_{key}": v for key, v in cmd.info.items()})
        return rec
