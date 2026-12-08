# Home electricity consumption optimization (cost): pilot study for a minimal system of PV, grid export/import, and one water heater

This is a closed-loop simulator for the simplest case of a home energy management system (hems). It covers:

- rooftop **PV**, which can be curtailed (considering negative electricty price);
- the **grid** connection for import and export, with spot prices;
- one electric **water heater** whose power the controller sets. The control can be continuous, staged (one relay per element) or a single relay.

This simple pipeline (formulated as a rolling-horizon mixed-integer linear program under uncertainty using `PuLP` and solved in `HiGHS`) is a base for developing more useful systems that include, on top of water heater, floor heating, battery storage, and EV (future commits). The input data can be synthetic (using the data generator scripts) or user-provided files. Note that usefullness of the current pipeline (version 0.1.0) is quite limited. The reasons are: (a) capacity of a sole water heater for affecting the full consumption of a buidling is limited, (b) for a home located in southern Finland, this limited capacity itself is only meaningful during autumn or spring. This is because during summer we have abundant surplus PV and a simple diverter to the water heater alone covers most of the benefit (no real need for an optimizer); and during winter there is no PV, so a simple rule-based plan (turn heater on only when spot price is cheap) is enough. The current synthetic data generator creates realized data (PV, base load, hot-water draw) for 2026-10-03 00:00 – 2026-10-08 12:00 (local time, end exclusive), which is also the pipeline's default simulation window. Spot prices cover 2026-10-02 – 2026-10-08 and PV forecasts are issued every 12 h within that span.

## How it works

The simulation runs in 15-minute steps. At each step:

1. The controller **observes** the measured state: the tank temperature and the legionella timer.
2. It **decides** the heater power. It may only use information that is available at that moment: prices already published, the latest PV forecast, and past measurements.
3. The **plant** (the simulated house) advances one step with what really happened: realized PV, base load and hot-water draw. It also applies the real-time layer:
   - the PV **diverter**, which puts unplanned export into the tank;
   - the tank **thermostat**, which keeps the temperature at or below `t_max`.

Several controllers ("policies") run on exactly the same data:

| Policy | Description |
|---|---|
| `mpc` | Rolling-horizon MILP (a model predictive control under uncertainty). At every step it optimizes the next 24–36 h with forecasts and applies only the first step. |
| `mpc_pf` | The same with perfect PV, load and hot-water forecasts. The gap between `mpc` and `mpc_pf` is the cost of forecast errors. |
| `b1` | Good rule-based reference: the diverter, plus heating in the cheapest hours before the tank would get too cold. |
| `b0` | Uncontrolled reference: an ordinary thermostat. |
| `pi` | Perfect-information benchmark: one deterministic MILP over the whole window using realized data (not realistic, but gives us an idea of the upper bond of benefits) |

![Control Flow](assets/control_flow.png)


## Quick start

```bash
pip install -r requirements.txt
python tools/make_example_data.py        # SYNTHETIC example CSVs -> data/
python run_pipeline.py --validate-only   # check the inputs
python run_pipeline.py                   # all policies on the whole realized-data window
python run_pipeline.py --start 2026-10-05T00:00 --end 2026-10-07T00:00 --policies mpc,b1,b0,pi --name test1
python -m pytest -q tests                # 24 tests
```
**Note:** you can generate different synthetic data by choosing different seed values
```bash
python tools/make_example_data.py [--seed <seed>]
```
Running the pipeline for a squence of different seeds, currently hardcoded as `SEEDS=($(seq 2 20))`, is also automated with
```bash
bash seed_sweep.sh
```
The generated data with different seeds is saved into `data_seeds/seed_<seed>`, and the corresponding optimization result in `results/seed_sweep/seed_<seed>`.
## The optimization formulation (`hems_wh/model.py`)

The opimization problem $\rm{P}_t$ is linear. Mixed-integer side comes only from a legionella due in the horizon and a heater element being staged (set of discrete values instead of continous power range). At each step the MPC solves the following problem for the next H steps (Δt = step length in hours, C = tank heat capacity).

Minimize the objective function (sum over the steps within the current horizon)

> Σ Δt·(import price·import − export price·export) + penalties − λ·C·(T_end − T_min)

subject to:

- **Power balance:** PV − curtailment + import = base load + heater power + export
- **Tank:** T[k+1] = T[k] − Δt/(R·C)·(T[k] − T_ambient) + Δt/C·P_heater[k] − hot-water draw[k]/C
- **Temperature limits:** t_min + back-off − slack ≤ T ≤ t_max (the slack is penalized)
- **Legionella:** if the deadline falls inside the horizon, T ≥ T_leg at least once before it (soft)
- **Heater power:** continuous between 0 and P_max, or element combinations (staged), or 0 / P_max (relay)

The last objective term is the **terminal value** of the heat left in the tank. λ is a low quantile of the import prices in the horizon, discounted for standby losses. Without this term the optimizer would empty the tank at the end of every horizon. The penalities capture missing legionella deadlines and comfortable temperature range.

No import/export binary is needed: the import price is always above the export price, so importing and exporting at the same time is never optimal. 

## Input files

### `config/params.json`

The sections are `site`, `tariff`, `grid`, `pv`, `water_heater` (including `legionella`), `base_load`, `forecast`, `optimizer`, `penalties`, `terminal_values` and `baselines`. Every key and its meaning is listed in `DEFAULTS` in `hems_wh/config.py`.

- Keys you leave out keep their default.
- Unknown keys are rejected.
- Keys starting with `_` are comments.

### CSV files (`data/`)

Column names are fixed. Extra columns are ignored.

| File | Required | Columns | Unit |
|---|---|---|---|
| `spot_prices.csv` | yes | `timestamp, price_eur_mwh` [, `published_at`] | EUR/MWh |
| `pv_forecast.csv` | if `forecast.pv_mode = file` | [`issued_at`,] `timestamp, pv_kw` | kW |
| `pv_realized.csv` | yes | `timestamp, pv_kw` | kW |
| `load_realized.csv` | no | `timestamp, load_kw` | kW (base load without the water heater) |
| `load_forecast.csv` | if `forecast.load_mode = file` | [`issued_at`,] `timestamp, load_kw` | kW |
| `dhw_realized.csv` | no | `timestamp, dhw_kwh` | kWh of hot-water heat drawn in the interval |

**Timestamps**
- A timestamp is the **start** of its interval, in ISO 8601.
- Timestamps without an offset are read in `site.timezone`.

**Resolution**
- Any regular resolution is resampled to the model step.

**Price publication**
- Prices for local day D become known at `price_publication_time` (default 14:00) on day D−1.
- A `published_at` column overrides this rule per row.

**Forecast vintages**
- With `issued_at`, the controller uses the latest forecast issued at or before the current time.

**Missing optional files**
- Without `load_realized.csv` or `dhw_realized.csv`, the default profiles in `params.json` are used.

### Simulation window

The input data may cover any period, as long as the files are consistent:

- **Default window:** the span where all given realized data (`pv_realized`, and `load_realized` / `dhw_realized` if given) exist. `--start` / `--end` select a sub-window; `--end` is exclusive.
- **No gaps:** realized data must have no missing steps inside the window.
- **Prices:** `spot_prices.csv` must cover every step of the window. Prices beyond the window are not needed: where the MPC horizon reaches past the known prices, it uses the same quarter-hour on earlier days.
- **PV forecasts:** with `forecast.pv_mode = file`, `pv_forecast.csv` must have vintages for the window; otherwise set `pv_mode` to `perfect`.
- **Season:** `cold_water_temp_c`, `ambient_temp_c` and the default load and hot-water profiles in `params.json` are constants; adjust them to the season of your data.

## Outputs (`results/<name>/`)

| File | Content |
|---|---|
| `kpis.csv`, `kpis.json` | One row per policy. |
| `timeseries_<policy>.csv` | One row per step: prices, PV, curtailment, load, hot-water draw, commanded, applied and diverted heater power, import/export, tank temperature, cost, and controller information (`ctl_*`). |
| `plot_<policy>.png` | Prices, PV and load, heater and grid, tank temperature. |
| `comparison.png` | Adjusted cost per policy and cumulative cost over time. |
| `inputs/params.json` | Copy of the parameters used. |

### Main KPIs

**Cost**
- `total_cost_eur`: the energy cost.
- `cost_adjusted_eur`: the cost corrected for the heat left in the tank at the end of the window, compared with the initial temperature. **All comparisons use this column.**
- `savings_vs_b0_eur`, `savings_vs_b1_eur`, `gap_to_pi_eur`.
- `share_of_pi_savings` = (B0 − policy) / (B0 − PI). A value of 1.0 means as good as perfect information.

**Water heater**
- `wh_energy_kwh`, `wh_diverted_kwh`.
- `wh_energy_from_pv_share`: share of the heater's energy that came directly from PV.
- `wh_avg_cost_eur_kwh`: average cost of the heater's energy. Energy from PV is valued at the export price, because exporting it was the alternative.

**Hot-water service**
- `wh_min_temp_c`, `wh_degree_hours_below_min`, `wh_unmet_kwh`, `legionella_missed`.

**Computation**
- `solve_time_mean_s`, `n_fallbacks`.

## Limitations

Besides the natural limitation of this pilot study mentioned at the start, I should I also note:
- The tank is modelled as a volume with unified temperature (ignoring local temperature differences).
- The PI benchmark enforces only the first legionella deadline in the window.
- The PI benchmark is one MILP over the whole window (time limit `--pi-time-limit`, default 300 s), so it is meant for windows of days to a few weeks.
- Forecasts that use "the same quarter-hour on earlier days" (price fallback, naive load and hot-water forecasts) are shifted by one hour for a few days after a daylight-saving change, so avoid windows that cross one.
- The example data are just synthetic.

## Real data (work in progress)

Real measurements from a house in southern Finland, for 2026-10-01 – 2026-10-05:

| Folder | Content |
|---|---|
| `data_real_raw/` | Raw exports: PV production (`PV_*.csv`, W, 5 min) and grid consumption / exported excess production (`Grid_*.csv`, kWh, 15 min). |
| `data_real_validating/validating.ipynb` | Converts the raw data into the pipeline format, builds the PV forecasts and fetches the spot prices. |
| `data_real/` | Output of the notebook, with the standard file names of `data/`. |

```bash
python run_pipeline.py --params config/params_real.json --data-dir data_real
```

`config/params_real.json` sets only what differs from the defaults: the tariff (network fee: Caruna Oy General Distribution, 4.19 c/kWh; electricity tax class I 2.325 c/kWh; retail margin −0.3 c/kWh; all without VAT) and the water heater (280 L, three 1 kW elements, staged; typical-day hot-water profile). Sources are listed in the file.

### Data preparation: main points (done by Claude)

The data preparation below, and the notebook `data_real_validating/validating.ipynb` that implements it, were done by **Claude** (Anthropic's AI assistant, in Claude Code). The repository owner made the decisions and provided the PV system details (size, tilt, orientation, inverter limit, heavy shading).

- **Timestamps:** the raw files have naive local times; they are localized to `Europe/Helsinki` and written as ISO 8601 interval starts with offset (`2026-10-01T00:00:00+03:00`), like the example data.
- **PV realized:** five daily 5-min files (W) stacked in time order and averaged to 15 min in kW (480 steps, no gaps).
- **Spot prices:** FI day-ahead, 15 min, EUR/MWh without VAT. They match the exchange price in the retailer export exactly.
- **PV forecast (`pv_forecast.csv`):** archived ECMWF IFS runs (00 and 12 UTC, treated as issued 8 h after the run) of tilted irradiance, converted with `kWp × GTI / 1000 × PR × shading`. The system is ~6.5 kWp, about 15° tilt, facing south-west-west; PR = 0.85.
- **Shading:** the measured PV is about half of what the panel specs predict. Orientation alone does not explain it (even facing west the gap stays at ~1.6×), so an hourly shading factor is fitted against satellite irradiance (EUMETSAT SARAH-3). It is 0.4–0.55 in the morning, 1.0 around 13–15 h and 0.3–0.35 after 17 h. With it, PV computed from satellite irradiance is within 11 % of the measured energy (hourly correlation 0.90).
- **Forecast quality:** the forecast still over-predicts energy by ~1.45× (correlation 0.78), because ECMWF forecast ~1.6× the irradiance the satellite measured in these days. This is real forecast error and is left in. Fitting the shading on the same five days barely flatters the result (leave-one-day-out gives the same scores). Other models were less biased in this window (ICON-EU, MET Nordic ~1.2×), but five days are too few to choose between them.
- **Hot-water draw (`dhw_realized.csv`, synthetic):** not measured, so generated in the notebook with a fixed random seed: small draws (toilet, kitchen) during the day and one day with showers. The controller's forecast is a typical day without showers (`draw_profile_kwh_per_hour`), so the shower day is a genuine surprise.
- **Pipeline check:** the pipeline runs on `data_real/` with `config/params_real.json`. Base load is not provided yet, so it still comes from the default profile.

Weather data: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), based on ECMWF and EUMETSAT data.

**Spot prices are not included in this repository.** The FI day-ahead prices come from the [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE), whose licence allows private and internal use only. Run the notebook to download them into `data_real/spot_prices.csv`, which is git-ignored. Notebook outputs are stripped on commit by `nbstripout` (see `.gitattributes`) so that no prices end up in the repository through them either.

## Next step

The next natural dev is to test the pipeline on real data.
