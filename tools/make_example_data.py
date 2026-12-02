#!/usr/bin/env python3
"""
make_example_data.py — write SYNTHETIC example CSV files in the pipeline's input format
====================================================================================

    python tools/make_example_data.py [--out data] [--seed 1]

The files show the expected format and let you try the pipeline. They are made up: replace them with
your own measured and downloaded data before drawing any conclusion.

Written files (all 15-minute resolution, timestamps = interval start with UTC offset):
    spot_prices.csv     timestamp, price_eur_mwh         7 days (2026-10-02 .. 2026-10-08)
    pv_realized.csv     timestamp, pv_kw                 2026-10-03 00:00 .. 2026-10-08 12:00
    pv_forecast.csv     issued_at, timestamp, pv_kw      a 48 h forecast issued every day at 06:00 and 18:00
    load_realized.csv   timestamp, load_kw               same span as pv_realized
    dhw_realized.csv    timestamp, dhw_kwh               same span as pv_realized
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Helsinki"


def iso(ix: pd.DatetimeIndex) -> pd.Index:
    """Timestamps as ISO 8601 strings with a +03:00 style offset."""
    return ix.strftime("%Y-%m-%dT%H:%M:%S%z").str.replace(r"(\d\d)(\d\d)$", r"\1:\2", regex=True)


def clear_sky(local: pd.DatetimeIndex, peak_kw=4.5, sunrise=7.8, sunset=18.3) -> np.ndarray:
    """A simple clear-sky PV curve (October-like day length) evaluated at the interval mid-points."""
    h = (local.hour + local.minute / 60 + 7.5 / 60).to_numpy()
    x = (h - sunrise) / (sunset - sunrise)
    return np.where((x > 0) & (x < 1), peak_kw * np.clip(np.sin(np.pi * x), 0, None) ** 1.3, 0.0)


def main(out: Path, seed: int, start="2026-10-02", days_prices=7, real_start="2026-10-03",
         real_end="2026-10-08 12:00"):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range(pd.Timestamp(start, tz=TZ), periods=days_prices * 96, freq="15min")
    h = (idx.hour + idx.minute / 60).to_numpy()
    day = (idx.normalize() - idx[0].normalize()).days.to_numpy()

    # ---- spot prices [EUR/MWh]: smooth day-to-day level + morning/evening peaks, cheap nights,
    #      a midday dip, noise, and one day with negative prices around noon
    t_h = ((idx - idx[0]) / pd.Timedelta(hours=1)).to_numpy()
    level = np.interp(t_h, 24 * np.arange(days_prices) + 12, rng.uniform(35, 90, days_prices))
    shape = (25 * np.exp(-((h - 8) / 1.6) ** 2) + 45 * np.exp(-((h - 18.5) / 2.0) ** 2)
             - 25 * np.exp(-((h - 3.5) / 2.0) ** 2) - 15 * np.exp(-((h - 13) / 2.0) ** 2))
    spot = np.asarray(level + shape + rng.normal(0, 6, len(idx)))
    neg = (day == 3) & (h >= 11) & (h < 14)
    spot[neg] = rng.uniform(-15, -2, neg.sum())
    pd.DataFrame({"timestamp": iso(idx), "price_eur_mwh": spot.round(2)}).to_csv(out / "spot_prices.csv", index=False)

    # ---- realized PV [kW] = clear sky x daily cloudiness x short-term variability
    ridx = pd.date_range(pd.Timestamp(real_start, tz=TZ), pd.Timestamp(real_end, tz=TZ), freq="15min", inclusive="left")
    rday = (ridx.normalize() - idx[0].normalize()).days.to_numpy()
    cloud = rng.uniform(0.25, 0.95, days_prices)
    intraday = np.clip(1 + 0.25 * np.convolve(rng.normal(0, 1, len(ridx)), np.ones(4) / 4, mode="same"), 0.2, 1.3)
    pv_real = np.clip(clear_sky(ridx) * cloud[rday] * intraday, 0, None)
    pd.DataFrame({"timestamp": iso(ridx), "pv_kw": pv_real.round(3)}).to_csv(out / "pv_realized.csv", index=False)

    # ---- PV forecasts: several vintages; the daily cloudiness is forecast with an error that grows with
    #      lead time, short-term variability is not forecast at all
    rows = []
    issues = pd.date_range(pd.Timestamp(real_start, tz=TZ) - pd.Timedelta(hours=6), pd.Timestamp(real_end, tz=TZ),
                           freq="12h")
    for iss in issues:
        fidx = pd.date_range(iss.ceil("15min"), iss + pd.Timedelta(hours=48), freq="15min", inclusive="left")
        fday = np.clip((fidx.normalize() - idx[0].normalize()).days.to_numpy(), 0, days_prices - 1)
        lead_days = ((fidx - iss) / pd.Timedelta(hours=24)).to_numpy()
        err = rng.normal(0, 1, days_prices)[fday] * (0.08 + 0.10 * lead_days)
        fc = clear_sky(fidx) * np.clip(cloud[fday] + err, 0.05, 1.0)
        rows.append(pd.DataFrame({"issued_at": iso(pd.DatetimeIndex([iss] * len(fidx))), "timestamp": iso(fidx),
                                  "pv_kw": fc.round(3)}))
    pd.concat(rows).to_csv(out / "pv_forecast.csv", index=False)

    # ---- realized base load [kW]: evening and morning peaks, noise, occasional spikes (kettle, oven ...)
    rh = (ridx.hour + ridx.minute / 60).to_numpy()
    load = (0.3 + 0.35 * np.exp(-((rh - 19) / 2.2) ** 2) + 0.2 * np.exp(-((rh - 7.5) / 1.0) ** 2)
            + 0.08 * rng.random(len(ridx)) + (rng.random(len(ridx)) < 0.03) * rng.uniform(0.5, 2.0, len(ridx)))
    pd.DataFrame({"timestamp": iso(ridx), "load_kw": load.round(3)}).to_csv(out / "load_realized.csv", index=False)

    # ---- realized hot-water draw [kWh per 15 min]: small continuous use + 1-2 showers morning and evening
    dhw = np.full(len(ridx), 0.02) + 0.03 * rng.random(len(ridx))
    for d in np.unique(rday):
        for lo, hi in ((6.25, 8.0), (20.0, 22.5)):
            for _ in range(rng.integers(1, 3)):
                t = rng.uniform(lo, hi)
                j = np.where((rday == d) & (rh >= t) & (rh < t + 0.25))[0]
                dhw[j] += rng.uniform(1.2, 2.0)        # one shower ~ 1.2-2.0 kWh of heat
    pd.DataFrame({"timestamp": iso(ridx), "dhw_kwh": dhw.round(3)}).to_csv(out / "dhw_realized.csv", index=False)
    print(f"Example data written to {out} (synthetic; replace with your own data)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    main(Path(a.out), a.seed)
