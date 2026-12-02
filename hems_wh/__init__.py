"""Pilot pipeline: PV + grid import/export + one controllable water heater.

Module map (in the order a run uses them):
    config    -> params.json  -> parameter namespace p
    data      -> CSV files    -> Inputs (time grid, prices, realized data, forecast vintages)
                 InformationProvider: forecasts with only the information available at step k
    simulate  -> closed loop per policy: observe -> decide -> plant step
    policies  -> controllers (mpc, mpc_pf, b1, b0, pi)
    model     -> the MILP solved by the MPC and the PI benchmark
    plant     -> the house simulated with realized data (incl. diverter and thermostat)
    kpi       -> indicators and comparison
    plots     -> figures
"""
__version__ = "0.1.0"
