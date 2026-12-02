"""
data.py — CSV inputs, the time grid, and the InformationProvider (what the controller may know)
==============================================================================================

ROLE IN THE PIPELINE
    1. `load_inputs` reads the CSV files once at the start of a run and puts every time series on one
       common time grid (the model step, e.g. 15 min). The result is the `Inputs` container, which holds
       BOTH realized data (what really happened) and forecast data (what was predicted).
    2. `InformationProvider.horizon(k)` is called by the controllers at every step k. It returns only
       information that would really be available at the start of step k:
         - prices that have already been published,
         - the latest PV forecast issued before step k,
         - realized measurements from steps BEFORE k (for naive forecasts).
       This is the mechanism that keeps the simulation honest ("non-anticipative").

CSV FILES (column names are fixed; extra columns are ignored; lines starting with '#' are comments)
    spot_prices.csv     timestamp, price_eur_mwh [, published_at]   required
    pv_forecast.csv     [issued_at,] timestamp, pv_kw                required if forecast.pv_mode = "file"
    pv_realized.csv     timestamp, pv_kw                             required
    load_realized.csv   timestamp, load_kw                           optional (else default profile)
    load_forecast.csv   [issued_at,] timestamp, load_kw              optional (forecast.load_mode = "file")
    dhw_realized.csv    timestamp, dhw_kwh                           optional (else default profile)

TIME CONVENTIONS
    * `timestamp` is the START of the interval (ISO 8601, e.g. 2026-10-05T14:15:00+03:00).
    * Timestamps without a UTC offset are interpreted in site.timezone.
    * Internally everything is in UTC; local time is used only for hour-of-day profiles,
      the price publication rule and the output.
    * Power values (kW) are averages over the interval; dhw_kwh is energy within the interval.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import ConfigError

# For each CSV: name of the value column, how to resample it ("mean" for power/price,
# "energy" for energy per interval) and which optional time columns it may have.
CSV_SPECS = {
    "spot_prices":   {"value": "price_eur_mwh", "kind": "mean",   "optional_cols": ["published_at"]},
    "pv_forecast":   {"value": "pv_kw",         "kind": "mean",   "optional_cols": ["issued_at"]},
    "pv_realized":   {"value": "pv_kw",         "kind": "mean",   "optional_cols": []},
    "load_realized": {"value": "load_kw",       "kind": "mean",   "optional_cols": []},
    "load_forecast": {"value": "load_kw",       "kind": "mean",   "optional_cols": ["issued_at"]},
    "dhw_realized":  {"value": "dhw_kwh",       "kind": "energy", "optional_cols": []},
}


# =====================================================================================================
# CSV reading and resampling
# =====================================================================================================
def _parse_times(col: pd.Series, tz: str, fname: str, colname: str) -> pd.DatetimeIndex:
    """Parse a column of timestamps and return them in UTC.

    Offset-less timestamps are localised to the site time zone. `ambiguous="infer"` resolves the repeated
    hour at the end of daylight-saving time from the order of the rows.
    """
    try:
        parsed = pd.to_datetime(col, utc=False, format="ISO8601")
    except Exception:
        try:
            parsed = pd.to_datetime(col, utc=False)
        except Exception:
            raise ConfigError(f"{fname}: cannot parse column '{colname}' as timestamps (use ISO 8601)") from None
    if parsed.dt.tz is None:
        parsed = parsed.dt.tz_localize(tz, ambiguous="infer" if len(parsed) > 2 else "NaT",
                                       nonexistent="shift_forward")
    return pd.DatetimeIndex(parsed.dt.tz_convert("UTC"))


def read_csv(path: Path, kind: str, tz: str) -> pd.DataFrame:
    """Read and validate one input CSV.

    Returns a DataFrame with columns: timestamp (UTC), value [, issued_at | published_at (UTC)],
    sorted by time. Raises ConfigError for missing columns, non-numeric values or duplicates.
    """
    spec = CSV_SPECS[kind]
    fname = path.name
    try:
        df = pd.read_csv(path, comment="#", skipinitialspace=True)
    except FileNotFoundError:
        raise ConfigError(f"File not found: {path}") from None
    except Exception as exc:
        raise ConfigError(f"{fname}: cannot read CSV ({exc})") from None
    df.columns = [c.strip() for c in df.columns]

    required = ["timestamp", spec["value"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ConfigError(f"{fname}: missing column(s) {missing}; expected "
                          f"{required + ['(optional) ' + c for c in spec['optional_cols']]}, found {list(df.columns)}")
    if df.empty:
        raise ConfigError(f"{fname}: no rows")

    out = pd.DataFrame({"timestamp": _parse_times(df["timestamp"], tz, fname, "timestamp")})
    vals = pd.to_numeric(df[spec["value"]], errors="coerce")
    bad = vals.isna() & df[spec["value"]].notna()          # text that is not a number
    if bad.any():
        raise ConfigError(f"{fname}: non-numeric value(s) in '{spec['value']}' at row(s) {list(np.where(bad)[0][:5] + 2)}")
    out["value"] = vals.to_numpy()
    for c in spec["optional_cols"]:
        if c in df.columns:
            out[c] = _parse_times(df[c], tz, fname, c)

    # a forecast file may contain the same timestamp once per forecast issue time
    key = ["issued_at", "timestamp"] if "issued_at" in out.columns else ["timestamp"]
    dup = out.duplicated(subset=key)
    if dup.any():
        raise ConfigError(f"{fname}: duplicate timestamp(s), e.g. {out.loc[dup, 'timestamp'].iloc[0]}")
    return out.sort_values(key).reset_index(drop=True)


def _source_step(ts: pd.DatetimeIndex) -> pd.Timedelta:
    """Typical spacing of a series (median of the differences)."""
    if len(ts) < 2:
        return pd.Timedelta(hours=1)
    return pd.Series(ts).diff().dropna().median()


def to_grid(df: pd.DataFrame, grid: pd.DatetimeIndex, step: pd.Timedelta, kind: str, col: str = "value") -> np.ndarray:
    """Put a series onto the model grid.

    * finer source (e.g. 5-min PV on a 15-min grid): average (power, price) or sum (energy) within each step
    * coarser source (e.g. hourly prices on a 15-min grid): repeat the value inside its source interval;
      energy is split evenly over the sub-steps
    * steps not covered by the source stay NaN
    """
    s = pd.Series(df[col].to_numpy(dtype=float), index=pd.DatetimeIndex(df["timestamp"]))
    src = _source_step(s.index)
    if src <= step:
        agg = "sum" if kind == "energy" else "mean"
        res = s.resample(step, origin=grid[0]).agg(agg)
        if kind == "energy":                      # an empty bin must be "missing", not "0 kWh"
            cnt = s.resample(step, origin=grid[0]).count()
            res[cnt == 0] = np.nan
        return res.reindex(grid).to_numpy()
    ratio = src / step
    # forward-fill, but never further than the end of the source interval
    filled = s.reindex(grid, method="ffill", tolerance=src - pd.Timedelta(seconds=1)).to_numpy()
    return filled / ratio if kind == "energy" else filled


# =====================================================================================================
# the Inputs container
# =====================================================================================================
@dataclass
class Inputs:
    """All time series of a run on one common grid. Index k of every array = grid step k."""
    p: SimpleNamespace                 # parameters
    grid: pd.DatetimeIndex             # UTC start of every step
    step: pd.Timedelta                 # step length
    dt: float                          # step length in hours (0.25 for 15 min)
    local_hour: np.ndarray             # local fractional hour of day of every step (for profiles)
    spot: np.ndarray                   # spot price [EUR/kWh]
    published_at: np.ndarray           # publication time of each step's price [ns since epoch, UTC]
    pimp: np.ndarray                   # import price [EUR/kWh]
    pexp: np.ndarray                   # export price [EUR/kWh]
    pv_real: np.ndarray                # realized PV [kW]
    load_real: np.ndarray              # realized base load [kW]
    dhw_real: np.ndarray               # realized hot-water draw [kWh per step]
    load_profile: np.ndarray           # default base-load profile mapped onto the grid [kW]
    dhw_profile: np.ndarray            # default hot-water profile mapped onto the grid [kWh per step]
    pv_vintages: list = field(default_factory=list)    # [(issued_ns, array on the grid)], oldest first
    load_vintages: list = field(default_factory=list)
    has_load_file: bool = False
    has_dhw_file: bool = False
    warnings: list = field(default_factory=list)

    @property
    def steps_per_day(self) -> int:
        return int(round(24 / self.dt))

    def t_ns(self, k: int) -> int:
        """Start time of step k in nanoseconds (UTC), comparable with published_at / issued_at."""
        return self.grid[k].value


def _hourly_profile(values, local_hour: np.ndarray) -> np.ndarray:
    """Map a 24-value hourly profile onto every step using the local hour of the step."""
    return np.asarray(values, dtype=float)[np.floor(local_hour).astype(int) % 24]


def retail_prices(p: SimpleNamespace, spot: np.ndarray, local_hour: np.ndarray):
    """Import and export price from the spot price (both EUR/kWh).

        import = (1 + VAT) * (spot + retail margin + network fee + electricity tax)
        export = spot - export deduction

    The gap between them (fees, tax, VAT) is the reason why using your own PV is worth more than
    exporting it.
    """
    t = p.tariff
    fee = t.network_fee_eur_kwh
    fee_arr = _hourly_profile(fee, local_hour) if isinstance(fee, list) else np.full(len(spot), float(fee))
    pimp = (1 + t.vat) * (spot + t.retail_margin_eur_kwh + fee_arr + t.electricity_tax_eur_kwh)
    pexp = spot - t.export_deduction_eur_kwh
    return pimp, pexp


def load_inputs(p: SimpleNamespace, data_dir: str | Path | None = None, files: dict | None = None,
                start: str | None = None, end: str | None = None) -> tuple[Inputs, pd.Timestamp, pd.Timestamp]:
    """Read all CSV files, build the grid and determine the simulation window.

    Returns (inputs, sim_start, sim_end) with UTC timestamps; sim_end is exclusive.
    """
    tz = p.site.timezone
    step = pd.Timedelta(minutes=p.site.time_step_minutes)

    # ---- 1. locate the files: explicit overrides first, then the standard names in data_dir
    files = dict(files or {})
    d = Path(data_dir) if data_dir else None
    paths = {}
    for kind in CSV_SPECS:
        if files.get(kind):
            paths[kind] = Path(files[kind])
        elif d is not None and (d / f"{kind}.csv").exists():
            paths[kind] = d / f"{kind}.csv"
    for req in ("spot_prices", "pv_realized"):
        if req not in paths:
            raise ConfigError(f"Required input '{req}.csv' not found" + (f" in {d}" if d else ""))
    if p.forecast.pv_mode == "file" and "pv_forecast" not in paths:
        raise ConfigError("forecast.pv_mode is 'file' but pv_forecast.csv was not found (or set pv_mode to 'perfect')")
    if p.forecast.load_mode == "file" and "load_forecast" not in paths:
        raise ConfigError("forecast.load_mode is 'file' but load_forecast.csv was not found")

    # ---- 2. read and validate every file
    raw = {k: read_csv(v, k, tz) for k, v in paths.items()}
    warnings: list[str] = []

    # ---- 3. the grid spans all data, aligned to the step
    t0 = min(df["timestamp"].min() for df in raw.values()).floor(step)
    t1 = max(df["timestamp"].max() + _source_step(pd.DatetimeIndex(df["timestamp"])) for df in raw.values()).ceil(step)
    grid = pd.date_range(t0, t1, freq=step, inclusive="left", tz="UTC")
    dt = step / pd.Timedelta(hours=1)
    local = grid.tz_convert(tz)
    local_hour = (local.hour + local.minute / 60.0).to_numpy()

    # ---- 4. prices and the time at which each price becomes known
    sp = raw["spot_prices"]
    spot = to_grid(sp, grid, step, "mean") / 1000.0                    # EUR/MWh -> EUR/kWh
    if "published_at" in sp.columns:                                   # explicit publication times
        pub_ns = pd.DatetimeIndex(sp["published_at"]).as_unit("ns").asi8.astype(float)
        pub = to_grid(sp.assign(pub=pub_ns), grid, step, "mean", "pub")
        pub = np.where(np.isnan(pub), np.inf, pub)                     # unknown -> never published
    else:                                                              # rule: day D known on D-1 at hh:mm
        hh, mm = (int(x) for x in p.tariff.price_publication_time.split(":"))
        pub_local = local.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=hh, minutes=mm)
        # NB: pandas 3 may store datetimes in microseconds -> convert to ns explicitly
        pub = pd.DatetimeIndex(pub_local).tz_convert("UTC").as_unit("ns").asi8.astype(float)
    pimp, pexp = retail_prices(p, spot, local_hour)

    # ---- 5. realized series (with default profiles where no file is given)
    pv_real = to_grid(raw["pv_realized"], grid, step, "mean")
    if np.nanmin(pv_real) < -1e-6:
        warnings.append("pv_realized.csv contains negative values; clipped to 0")
    pv_real = np.clip(pv_real, 0, None)
    load_profile = _hourly_profile(p.base_load.default_profile_kw, local_hour)
    dhw_profile = _hourly_profile(p.water_heater.draw_profile_kwh_per_hour, local_hour) * dt   # kWh/h -> kWh/step
    if "load_realized" in raw:
        load_real = to_grid(raw["load_realized"], grid, step, "mean")
    else:
        load_real = load_profile.copy()
        warnings.append("load_realized.csv not given: base load = default profile from params")
    if "dhw_realized" in raw:
        dhw_real = to_grid(raw["dhw_realized"], grid, step, "energy")
    else:
        dhw_real = dhw_profile.copy()
        warnings.append("dhw_realized.csv not given: hot-water draw = default profile from params")

    # ---- 6. forecast vintages: one grid array per issue time
    def vintages(df):
        if df is None:
            return []
        if "issued_at" not in df.columns:                  # single forecast, always available
            return [(-np.inf, np.clip(to_grid(df, grid, step, "mean"), 0, None))]
        out = [(float(pd.Timestamp(issued).value), np.clip(to_grid(g, grid, step, "mean"), 0, None))
               for issued, g in df.groupby("issued_at")]
        return sorted(out, key=lambda x: x[0])

    inp = Inputs(p=p, grid=grid, step=step, dt=dt, local_hour=local_hour, spot=spot, published_at=pub,
                 pimp=pimp, pexp=pexp, pv_real=pv_real, load_real=load_real, dhw_real=dhw_real,
                 load_profile=load_profile, dhw_profile=dhw_profile,
                 pv_vintages=vintages(raw.get("pv_forecast")), load_vintages=vintages(raw.get("load_forecast")),
                 has_load_file="load_realized" in raw, has_dhw_file="dhw_realized" in raw, warnings=warnings)

    # ---- 7. simulation window: user-given, or the span where all realized data exist
    real_ok = ~np.isnan(pv_real)
    if inp.has_load_file:
        real_ok &= ~np.isnan(load_real)
    if inp.has_dhw_file:
        real_ok &= ~np.isnan(dhw_real)
    if not real_ok.any():
        raise ConfigError("No step has all realized data (PV, and load/DHW if given)")
    first, last = int(np.argmax(real_ok)), len(real_ok) - int(np.argmax(real_ok[::-1]))
    s = pd.Timestamp(start) if start else grid[first]
    e = pd.Timestamp(end) if end else grid[last - 1] + step
    s = s.tz_localize(tz) if s.tzinfo is None else s
    e = e.tz_localize(tz) if e.tzinfo is None else e
    s, e = s.tz_convert("UTC"), e.tz_convert("UTC")
    if s >= e:
        raise ConfigError("Simulation start must be before end")
    ks, ke = grid.searchsorted(s), grid.searchsorted(e)
    if ks >= len(grid) or ke <= ks:
        raise ConfigError(f"Simulation window {s} - {e} lies outside the data ({grid[0]} - {grid[-1]})")
    if not real_ok[ks:ke].all():
        raise ConfigError(f"Realized data missing inside the simulation window, first gap at "
                          f"{grid[ks:ke][~real_ok[ks:ke]][0]}")
    if np.isnan(spot[ks:ke]).any():
        raise ConfigError(f"spot_prices.csv does not cover the simulation window, first missing step "
                          f"{grid[ks:ke][np.isnan(spot[ks:ke])][0]}")
    return inp, grid[ks], grid[ke - 1] + step


# =====================================================================================================
# InformationProvider: forecasts with only the information available at step k
# =====================================================================================================
@dataclass
class HorizonData:
    """What a controller may use when it decides at step k (arrays of length H, index 0 = step k)."""
    k: int
    H: int                       # horizon length (steps)
    n_known_prices: int          # how many of the H prices are actually published (the rest are forecasts)
    pimp: np.ndarray             # import price
    pexp: np.ndarray             # export price
    pv: np.ndarray               # PV forecast [kW]
    load: np.ndarray             # base-load forecast [kW]
    dhw: np.ndarray              # hot-water draw forecast [kWh/step]
    fallbacks: int = 0           # number of PV steps without any forecast (filled from past data)


class InformationProvider:
    """Builds the controller's view of the future at step k.

    perfect_forecast=True replaces PV, load and hot-water forecasts by the realized values (prices are
    still only known once published). Comparing a policy with and without it isolates the cost of
    forecast errors.
    """

    def __init__(self, inp: Inputs, perfect_forecast: bool = False):
        self.inp = inp
        self.perfect = perfect_forecast
        self.spd = inp.steps_per_day

    # ---- prices -------------------------------------------------------------------------------------
    def known_mask(self, k: int) -> np.ndarray:
        """True for every step whose price has been published by the start of step k."""
        return (self.inp.published_at <= self.inp.t_ns(k)) & ~np.isnan(self.inp.spot)

    def spot_forecast(self, k: int, idx: np.ndarray) -> np.ndarray:
        """Spot price for the absolute steps `idx`, as known at step k:
        published value if available, otherwise the same quarter-hour on the most recent day with a
        published price (up to 7 days back), otherwise the mean of the known prices."""
        inp, known, n = self.inp, self.known_mask(k), len(self.inp.spot)
        out = np.full(len(idx), np.nan)
        for i, j in enumerate(idx):
            if j < n and known[j]:
                out[i] = inp.spot[j]
                continue
            for m in range(1, 8):
                jj = j - m * self.spd
                if 0 <= jj < n and known[jj]:
                    out[i] = inp.spot[jj]
                    break
        if np.isnan(out).any():
            hist = inp.spot[known]
            out[np.isnan(out)] = np.nanmean(hist) if len(hist) else 0.1
        return out

    # ---- generic forecast helpers -------------------------------------------------------------------
    def _from_vintages(self, vintages, k: int, idx: np.ndarray) -> np.ndarray:
        """Latest forecast issued at or before step k; older vintages fill steps the latest one lacks."""
        t = self.inp.t_ns(k)
        out = np.full(len(idx), np.nan)
        for issued, arr in reversed(vintages):              # newest first
            if issued > t:
                continue                                    # not issued yet -> must not be used
            vals = np.full(len(idx), np.nan)
            ok = idx < len(arr)
            vals[ok] = arr[idx[ok]]
            fill = np.isnan(out) & ~np.isnan(vals)
            out[fill] = vals[fill]
            if not np.isnan(out).any():
                break
        return out

    def _naive(self, real: np.ndarray, k: int, idx: np.ndarray, days=(7, 1, 2, 3, 4, 5, 6)) -> np.ndarray:
        """Naive forecast: the realized value m days earlier, trying the given m in order.
        Only steps BEFORE k are used (jj < k), so no future information leaks in."""
        out = np.full(len(idx), np.nan)
        for i, j in enumerate(idx):
            for m in days:
                jj = j - m * self.spd
                if 0 <= jj < k and not np.isnan(real[jj]):
                    out[i] = real[jj]
                    break
        return out

    def _perfect(self, real: np.ndarray, idx: np.ndarray) -> np.ndarray:
        out = np.full(len(idx), np.nan)
        ok = idx < len(real)
        out[ok] = real[idx[ok]]
        return out

    # ---- main entry ---------------------------------------------------------------------------------
    def horizon(self, k: int, H_max: int | None = None, H_min: int | None = None) -> HorizonData:
        """Forecasts for steps k .. k+H-1.

        Horizon length: run to the end of the published prices, but at least H_min and at most H_max
        steps (and never past the end of the data grid). Steps beyond the published prices get naive
        price forecasts.
        """
        inp, p = self.inp, self.inp.p
        n = len(inp.grid)
        Hmax = H_max if H_max is not None else int(round(p.optimizer.horizon_max_hours / inp.dt))
        Hmin = H_min if H_min is not None else int(round(p.optimizer.horizon_min_hours / inp.dt))
        known = self.known_mask(k)
        j = k
        while j < n and known[j]:                    # count contiguous published prices from step k
            j += 1
        n_known = j - k
        H = max(1, min(max(n_known, Hmin), Hmax, n - k))
        idx = np.arange(k, k + H)

        # prices
        pimp, pexp = retail_prices(p, self.spot_forecast(k, idx), inp.local_hour[idx])

        # PV: latest forecast vintage; missing steps -> realized PV of 1/2/3/7 days earlier
        fallbacks = 0
        if self.perfect or p.forecast.pv_mode == "perfect":
            pv = self._perfect(inp.pv_real, idx)
        else:
            pv = self._from_vintages(inp.pv_vintages, k, idx)
        miss = np.isnan(pv)
        if miss.any():
            fallbacks = int(miss.sum())
            pv[miss] = np.nan_to_num(self._naive(inp.pv_real, k, idx[miss], days=(1, 2, 3, 7)), nan=0.0)

        # base load
        mode = "perfect" if self.perfect else p.forecast.load_mode
        if mode == "perfect":
            load = self._perfect(inp.load_real, idx)
        elif mode == "profile":
            load = inp.load_profile[idx].copy()
        elif mode == "file":
            load = self._from_vintages(inp.load_vintages, k, idx)
        else:
            load = self._naive(inp.load_real, k, idx)
        miss = np.isnan(load)
        load[miss] = inp.load_profile[idx[miss]]

        # hot-water draw
        mode = "perfect" if self.perfect else p.forecast.dhw_mode
        if mode == "perfect":
            dhw = self._perfect(inp.dhw_real, idx)
        elif mode == "naive":
            dhw = self._naive(inp.dhw_real, k, idx)
        else:
            dhw = inp.dhw_profile[idx].copy()
        miss = np.isnan(dhw)
        dhw[miss] = inp.dhw_profile[idx[miss]]

        return HorizonData(k=k, H=H, n_known_prices=min(n_known, H), pimp=pimp, pexp=pexp,
                           pv=np.clip(pv, 0, None), load=np.clip(load, 0, None), dhw=np.clip(dhw, 0, None),
                           fallbacks=fallbacks)
