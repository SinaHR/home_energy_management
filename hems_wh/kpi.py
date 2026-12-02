"""
kpi.py — key performance indicators per policy and the comparison between policies
================================================================================

INPUT   `PolicyResult` (time series + final plant state) of each policy.
OUTPUT  one dictionary of KPIs per policy (`kpis`), and a table with savings columns (`compare`).

WHY AN "ADJUSTED" COST
    Policies end the window with different tank temperatures. A policy that leaves a hot tank has paid
    for heat that will be used after the window; one that leaves the tank cold will have to pay later.
    To compare fairly, the change of stored heat (end temperature minus initial temperature) is valued at
        lambda = wh_loss_factor * quantile(import price over the window, price_quantile)
    and added:  cost_adjusted = total_cost - lambda * C * (T_end - T_initial).
    All savings columns use the adjusted cost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import tank_capacity_kwh_per_k
from .simulate import PolicyResult


def kpis(res: PolicyResult, dt: float) -> dict:
    df, plant = res.timeseries, res.plant
    p = plant.p
    wh = p.water_heater
    C = tank_capacity_kwh_per_k(p)

    # ---- energy and cost
    cost = float(df["cost_eur"].sum())
    pv_kwh = float(df["pv_kw"].sum() * dt)
    curt_kwh = float(df["curt_kw"].sum() * dt)
    exp_kwh = float(df["exp_kw"].sum() * dt)
    pv_used = pv_kwh - curt_kwh
    out = {
        "policy": res.name,
        "total_cost_eur": round(cost, 4),
        "import_kwh": round(float(df["imp_kw"].sum() * dt), 3),
        "export_kwh": round(exp_kwh, 3),
        "pv_kwh": round(pv_kwh, 3),
        "pv_curtailed_kwh": round(curt_kwh, 3),
        # share of the (non-curtailed) PV energy used in the house
        "self_consumption_ratio": round((pv_used - exp_kwh) / pv_used, 4) if pv_used > 0 else np.nan,
        "wh_energy_kwh": round(float(df["pwh_kw"].sum() * dt), 3),
        "wh_diverted_kwh": round(float(df["diverted_kw"].clip(lower=0).sum() * dt), 3),
    }
    # share of the water-heater energy that came from PV in the same step
    # (PV left after the base load, compared step by step with the heater power)
    pv_avail = (df["pv_kw"] - df["curt_kw"] - df["load_kw"]).clip(lower=0)
    wh_total = float(df["pwh_kw"].sum())
    out["wh_energy_from_pv_share"] = (round(float(np.minimum(pv_avail, df["pwh_kw"]).sum() / wh_total), 4)
                                      if wh_total > 0 else np.nan)
    # average price paid per kWh of water-heater energy, valuing PV energy at the export price
    # (exporting it was the alternative) and grid energy at the import price
    from_grid = (df["pwh_kw"] - np.minimum(pv_avail, df["pwh_kw"]))
    paid = (from_grid * df["pimp"] + np.minimum(pv_avail, df["pwh_kw"]) * df["pexp"]).sum()
    out["wh_avg_cost_eur_kwh"] = round(float(paid / wh_total), 4) if wh_total > 0 else np.nan

    # ---- hot-water service
    out.update(
        wh_min_temp_c=round(float(df["T_wh_end"].min()), 2),
        wh_max_temp_c=round(float(df["T_wh_end"].max()), 2),
        wh_degree_hours_below_min=round(float((wh.t_min_c - df["T_wh_end"]).clip(lower=0).sum() * dt), 3),
        wh_unmet_kwh=round(float(df["wh_unmet_kwh"].sum()), 3),
    )
    # legionella: longest time without reaching the temperature (including the time before the window)
    hit = (df["T_wh_end"] >= wh.legionella.temp_c - 1e-6).to_numpy()
    gap = longest = wh.legionella.days_since_last_at_start * 24
    for h in hit:
        gap = 0.0 if h else gap + dt
        longest = max(longest, gap)
    out["legionella_longest_gap_h"] = round(longest, 2)
    out["legionella_missed"] = bool(wh.legionella.enabled and longest > wh.legionella.interval_days * 24 + 1e-6)

    # ---- end-of-window adjustment (see module docstring)
    lam = p.terminal_values.wh_loss_factor * float(np.quantile(df["pimp"], p.terminal_values.price_quantile))
    adj = -lam * C * (float(df["T_wh_end"].iloc[-1]) - wh.t_initial_c)
    out.update(end_adjustment_eur=round(adj, 4), cost_adjusted_eur=round(cost + adj, 4))

    # ---- limits and computation
    out.update(
        import_limit_violation_steps=int((df["imp_violation_kw"] > 1e-6).sum()),
        n_solves=res.n_solves, n_fallbacks=res.n_fallbacks,
        solve_time_mean_s=round(float(df["ctl_solve_s"].mean()), 4) if "ctl_solve_s" in df else np.nan,
        solve_time_max_s=round(float(df["ctl_solve_s"].max()), 4) if "ctl_solve_s" in df else np.nan,
        wall_time_s=round(res.wall_time_s, 2),
    )
    return out


def compare(table: pd.DataFrame) -> pd.DataFrame:
    """Add comparison columns, all based on cost_adjusted_eur:
        savings_vs_b0_eur     B0 - policy           (positive = cheaper than the uncontrolled heater)
        savings_vs_b1_eur     B1 - policy
        gap_to_pi_eur         policy - PI           (what better forecasts / control could still gain)
        share_of_pi_savings   (B0 - policy) / (B0 - PI)   (1.0 = as good as perfect information)
    A column is only added when its reference policy was run."""
    t = table.set_index("policy").copy()
    c = "cost_adjusted_eur"
    if "b0" in t.index:
        t["savings_vs_b0_eur"] = (t.loc["b0", c] - t[c]).round(4)
        if "pi" in t.index:
            span = t.loc["b0", c] - t.loc["pi", c]
            t["share_of_pi_savings"] = ((t.loc["b0", c] - t[c]) / span).round(4) if abs(span) > 1e-9 else np.nan
    if "b1" in t.index:
        t["savings_vs_b1_eur"] = (t.loc["b1", c] - t[c]).round(4)
    if "pi" in t.index:
        t["gap_to_pi_eur"] = (t[c] - t.loc["pi", c]).round(4)
    return t.reset_index()
