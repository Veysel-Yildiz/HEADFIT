"""
HEADFIT: Hydropower Model Calibration and Efficiency Analysis
-------------------------------------------------------------
This script calibrates a hydraulic model for the Ice Harbour hydropower plant
using observed discharge, head, and energy data. It performs the following steps:

1. Load and clean raw plant and reservoir data.
2. Compute derived hydraulic quantities (gross head, discharge, energy).
3. Fit a tailwater–discharge relationship.
4. Calibrate the HEADFIT hydraulic model using differential evolution.
5. Evaluate annual energy generation and efficiency.
6. Visualize results:
   - Efficiency check
   - Annual generation comparison
   - Modeled turbine efficiency curve
   - Head loss curve

Author: V. Yildiz @ Duke University
Date: 2025-10-29
"""

# %% --------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import pandas as pd
from model_functions import (
    plot_efficiency_check,
    hydraulic_fitting,
    plot_annual_generation_comparison,
    plot_modeled_efficiency_curve,
    plot_head_loss_curve,
    fit_tailwater
)

# %% --------------------------------------------------------------------------
# 1. Load operational data
# ------------------------------------------------------------------------------

print("Loading operational dataset...")

# Load Ice Harbour operational dataset (2002 onward)
df_raw = pd.read_csv("Datasets/ice_harbour_merged_by_date_2002_onward.csv")

# Rename columns for clarity
df_raw.columns = ["Date", "TailWater", "FlowGen", "FlowIn", "FlowOut", "FlowSpill", "Power"]
df = df_raw.copy()

# %% --------------------------------------------------------------------------
# 2. Load and process reservoir elevation data
# ------------------------------------------------------------------------------

print("Processing elevation data...")

# Load reservoir elevation time series (in feet)
IHR_el = pd.read_csv("ice_harbour_elevation.txt")
IHR_el.columns = ["Date", "ResElevation"]

# Convert datetime and group by date to remove hourly duplicates
IHR_el["Date"] = pd.to_datetime(IHR_el["Date"])
IHR_el["Date_only"] = IHR_el["Date"].dt.date
IHR_daily = IHR_el.groupby("Date_only", as_index=False)["ResElevation"].mean()

# Merge daily reservoir elevation into the operational dataset
df["elevation"] = IHR_daily["ResElevation"]

# %% --------------------------------------------------------------------------
# 3. Compute derived hydraulic quantities
# ------------------------------------------------------------------------------

print("Computing derived quantities...")

# Convert discharge and elevations to consistent metric units
df["Discharge"] = df["FlowGen"] * 28.3168        # cfs → m³/s
df["elevation"] = df["elevation"] * 0.3048       # ft → m
df["TailWater"] = df["TailWater"] * 0.3048       # ft → m

# Fit tailwater–discharge power-law relationship
params, TW_fit = fit_tailwater(df)

# Compute fitted tailwater for all discharge values
df["TailWater_fit"] = params[0] * (df["Discharge"] ** params[1]) + params[2]

# Compute gross head (m)
df["Real_Gross_head"] = df["elevation"] - df["TailWater"]       # from observed tailwater
df["Gross_head"] = df["elevation"] - df["TailWater_fit"]        # from fitted tailwater

# Convert power (MW) to energy (kWh/day)
df["Energy"] = df["Power"] * 1000

# Create modeling dataset
PQH_inputs = df[["Date", "Discharge", "Energy", "Gross_head", "Real_Gross_head"]]
PQH_inputs = PQH_inputs.dropna().reset_index(drop=True)

# Design head (m)
H_design = 89 * 0.3048

# %% --------------------------------------------------------------------------
# 4. Efficiency check
# ------------------------------------------------------------------------------

print("\nPerforming efficiency check...")
eff_series = plot_efficiency_check(PQH_inputs)

# %% --------------------------------------------------------------------------
# 5. Model calibration (Differential Evolution)
# ------------------------------------------------------------------------------

print("\nStarting HEADFIT model calibration...")
Energy_sim, best_params = hydraulic_fitting(PQH_inputs, H_design, n_iterations=1000)

print("\nCalibration complete.")
print("Optimal parameters (a1, b1, a2, eff_a, eff_b, eff_c):")
print(best_params)

# %% --------------------------------------------------------------------------
# 6. Annual generation comparison
# ------------------------------------------------------------------------------

print("\nGenerating annual comparison plot...")
TT_Yearly = plot_annual_generation_comparison(PQH_inputs, Energy_sim)

# %% --------------------------------------------------------------------------
# 7. Efficiency and head loss visualization
# ------------------------------------------------------------------------------

print("\nPlotting modeled turbine efficiency curve...")
curve_data = plot_modeled_efficiency_curve(best_params, H_design)

print("\nPlotting modeled head loss curve...")
loss_data = plot_head_loss_curve(best_params, PQH_inputs)

# %% --------------------------------------------------------------------------
# 8. Completion message
# ------------------------------------------------------------------------------

print("\nAnalysis complete.")
print("All figures generated successfully.")
print("----------------------------------------------------------")
