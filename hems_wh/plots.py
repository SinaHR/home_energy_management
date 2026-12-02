"""
plots.py — PNG figures of a run (matplotlib, no display needed)
=============================================================

policy_figure      4 stacked panels for one policy: prices, PV & base load, water-heater power & grid,
                   tank temperature with its limits.
comparison_figure  adjusted cost per policy (bars) and cumulative energy cost over time (lines).

Colours: a fixed colour per policy (the colour follows the policy, not its rank), validated for colour-
vision deficiency; line styles differ as well, so the lines are distinguishable without colour.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                    # render to files, no window
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
POLICY_COLOR = {"mpc": SERIES[0], "mpc_pf": SERIES[2], "b1": SERIES[3], "b0": SERIES[4], "pi": "#008300"}
POLICY_STYLE = {"mpc": "-", "mpc_pf": "-.", "b1": ":", "b0": (0, (5, 1, 1, 1)), "pi": "--"}
TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def _style(ax, title: str, unit: str):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.set_title(title, loc="left", fontsize=9.5, color=TEXT, fontweight="bold")
    ax.set_ylabel(unit, fontsize=8, color=TEXT2)
    leg = ax.legend(loc="lower right", fontsize=7.5, frameon=False, ncol=4, bbox_to_anchor=(1.0, 1.0),
                    borderaxespad=0.1)
    for t in leg.get_texts():
        t.set_color(TEXT)


def policy_figure(name: str, df: pd.DataFrame, p, path: Path):
    wh = p.water_heater
    fig, ax = plt.subplots(4, 1, figsize=(11, 9.5), sharex=True, facecolor=SURFACE, layout="constrained")
    x = df.index
    ax[0].step(x, df["pimp"], where="post", color=SERIES[0], lw=1.4, label="import price")
    ax[0].step(x, df["pexp"], where="post", color=SERIES[1], lw=1.4, label="export price")
    _style(ax[0], "Electricity prices", "EUR/kWh")

    ax[1].plot(x, df["pv_kw"], color=SERIES[3], lw=1.4, label="PV realized")
    if "ctl_pv_fc_kw" in df:
        ax[1].plot(x, df["ctl_pv_fc_kw"].astype(float), color=SERIES[0], lw=1.2, ls="--", label="PV forecast used")
    ax[1].plot(x, df["load_kw"], color=SERIES[4], lw=1.2, label="base load")
    _style(ax[1], "PV and base load", "kW")

    ax[2].step(x, df["pwh_kw"], where="post", color=SERIES[2], lw=1.5, label="water heater")
    ax[2].step(x, df["imp_kw"], where="post", color=SERIES[1], lw=1.1, label="grid import")
    ax[2].step(x, -df["exp_kw"], where="post", color=SERIES[0], lw=1.1, label="grid export (negative)")
    ax[2].axhline(0, color=TEXT2, lw=0.8)
    _style(ax[2], "Water heater and grid", "kW")

    ax[3].plot(x, df["T_wh_end"], color=SERIES[2], lw=1.6, label="tank temperature")
    ax[3].axhline(wh.t_min_c, color=TEXT2, lw=0.9, ls="--", label=f"min {wh.t_min_c:g} °C")
    ax[3].axhline(wh.t_max_c, color=TEXT2, lw=0.9, ls=":", label=f"max {wh.t_max_c:g} °C")
    if wh.legionella.enabled:
        ax[3].axhline(wh.legionella.temp_c, color=TEXT2, lw=0.9, ls="-.", label=f"legionella {wh.legionella.temp_c:g} °C")
    _style(ax[3], "Tank", "°C")
    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M", tz=df.index.tz))

    fig.suptitle(f"Policy '{name}': energy cost {df['cost_eur'].sum():.2f} EUR "
                 f"({df.index[0]:%d.%m %H:%M} - {df.index[-1]:%d.%m %H:%M})",
                 x=0.01, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def comparison_figure(results: dict, kpi_table: pd.DataFrame, path: Path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE, layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1.6]})
    t = kpi_table.sort_values("cost_adjusted_eur")
    y = list(range(len(t)))
    a1.barh(y, t["cost_adjusted_eur"], color=[POLICY_COLOR.get(n, SERIES[0]) for n in t["policy"]], height=0.6)
    a1.set_yticks(y)
    a1.set_yticklabels(t["policy"], fontsize=9, color=TEXT)
    a1.invert_yaxis()
    for i, v in zip(y, t["cost_adjusted_eur"]):
        a1.text(v, i, f"  {v:.2f}", va="center", fontsize=8.5, color=TEXT)   # value labels
    a1.set_xlim(min(0, t["cost_adjusted_eur"].min() * 1.15), t["cost_adjusted_eur"].max() * 1.25 + 1e-9)
    a1.set_facecolor(SURFACE)
    a1.grid(True, axis="x", color=GRID, linewidth=0.6)
    a1.set_axisbelow(True)                       # gridlines behind the bars
    for s in ("top", "right"):
        a1.spines[s].set_visible(False)
    a1.set_title("Cost per policy (end-of-window adjusted)", loc="left", fontsize=9.5, color=TEXT, fontweight="bold")
    a1.set_xlabel("EUR", fontsize=8, color=TEXT2)

    for name, res in results.items():
        c = res.timeseries["cost_eur"].cumsum()
        a2.plot(c.index, c, color=POLICY_COLOR.get(name, SERIES[0]), ls=POLICY_STYLE.get(name, "-"), lw=1.6, label=name)
    _style(a2, "Cumulative energy cost (unadjusted)", "EUR")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M",
                                                      tz=next(iter(results.values())).timeseries.index.tz))
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)
