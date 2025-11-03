import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution


def hydraulic_fitting(PQH_inputs, H_design, n_iterations=3000):
    """
    Calibrates a hydropower model using head correction and polynomial efficiency.

    Minimizes the mean absolute error between observed and modeled power,
    with physical penalties for efficiency range, monotonicity,
    curve realism, and minimum head loss.
    """

    # Inputs
    Qr = PQH_inputs["Discharge"].values
    Hr = PQH_inputs["Gross_head"].values
    P_real = PQH_inputs["Energy"].values
    penalize = 1e4

    # --- Model definitions ---
    def H_loss(p, Q):
        return p[0] * Q**p[1] + p[2]

    def Hnet_fun(p, Q, H):
        return H - H_loss(p, Q)

    def eff_fun(p, Hnet):
        return p[3]*(Hnet/H_design)**2 + p[4]*(Hnet/H_design) + p[5]

    def model_fun(p):
        Hnet = Hnet_fun(p, Qr, Hr)
        return 0.98 * 9.81 * Qr * Hnet * 24 * eff_fun(p, Hnet)

    # --- Penalty helpers ---
    x_mono = np.linspace(0.5, 1.0, 20)

    def mono_penalty(p):
        d_eta = 2*p[3]*x_mono + p[4]
        return np.sum(np.maximum(0, -d_eta)**2)

    # --- Objective function ---
    def objective(p):
        P_model = model_fun(p)
        eff_vals = eff_fun(p, Hnet_fun(p, Qr, Hr))

        # Base model fitting error (MWh scale)
        term = np.mean(np.abs(P_real - P_model)) / 1000

        # --- Efficiency-related penalties ---
        term += penalize * max(0, np.max(eff_vals) - 0.95)**2  # upper bound
        eta_min = np.min(eff_vals)
        term += penalize * max(0, eta_min - 0.75)**2           # low-end limit
        term += penalize * mono_penalty(p)                     # monotonicity
        term += penalize * max(0, p[3])**2                     # concavity
        eta_max = np.max(eff_vals)
        term += penalize * max(0, 0.85 - eta_max)**2           # minimum peak efficiency

        # Efficiency decline beyond design head
        eta_125 = eff_fun(p, 1.25 * H_design)
        eta_100 = eff_fun(p, 1.0 * H_design)
        term += penalize * max(0, eta_125 - eta_100)**2

        # Efficiency near 0.6 × H_design must be 0.65–0.70
        eta_060 = eff_fun(p, 0.6 * H_design)
        term += penalize * max(0, 0.65 - eta_060)**2
        term += penalize * max(0, eta_060 - 0.70)**2

        # --- New physical constraint ---
        # Minimum head loss (m) must be > 1
        H_loss_vals = H_loss(p, Qr)
        min_loss = np.min(H_loss_vals)
        term += penalize * max(0, 1.0 - min_loss)**2

        return term

    # --- Parameter bounds ---
    bounds = [
        (1e-6, 0.01),  # a1: head-loss coefficient
        (0.1, 2.0),    # b1: flow exponent
        (-10, 10),     # a2: offset term
        (-3, 3),       # eff_a
        (-3, 3),       # eff_b
        (-3, 3)        # eff_c
    ]

    # --- Progress tracking ---
    cost_history = []

    def callback(xk, convergence):
        fval = objective(xk)
        cost_history.append(fval)
        if len(cost_history) % 25 == 0:
            print(f"differential_evolution step {len(cost_history)}: f(x)= {fval:.6f}")
        return False

    # --- Optimization ---
    print(f"Starting optimization for {n_iterations} iterations...")
    result = differential_evolution(
        objective,
        bounds,
        maxiter=n_iterations,
        tol=1e-8,
        polish=True,
        disp=False,
        callback=callback
    )

    best_params = result.x
    P_model_corr = model_fun(best_params)

    print("Optimization complete.")
    print(f"Best value: {result.fun:.4f}")

    # --- Convergence plot ---
    if cost_history:
        plt.rcParams.update({
            "axes.labelsize": 22,
            "xtick.labelsize": 20,
            "ytick.labelsize": 20
        })

        plt.figure(figsize=(8, 5))
        plt.plot(cost_history, lw=2.5, color="tab:blue")
        plt.xlabel("Iteration")
        plt.ylabel("Objective function (ΔAE [MWh])")
        plt.title("Differential Evolution Convergence", fontsize=22, pad=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return P_model_corr, best_params





# %%

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

def plot_efficiency_check(PQH_inputs):
    """
    Computes and plots the hydropower efficiency check as a time series.

    Efficiency is calculated as:
        Effcheck = Energy * 1000 / (Gross_head * Discharge * 9.81 * 0.98 * 24)

    A dashed line at η = 1 represents the theoretical maximum efficiency.

    Parameters
    ----------
    PQH_inputs : pandas.DataFrame
        Must contain columns ['Date', 'Discharge', 'Gross_head', 'Energy'].
        Rows with NaN values in these columns should be removed beforehand.

    Returns
    -------
    eff_series : pandas.Series
        Calculated efficiency values (η).
    """

    # Ensure Date column is datetime
    PQH_inputs["Date"] = pd.to_datetime(PQH_inputs["Date"], errors="coerce")

    # Compute efficiency (unitless)
    PQH_inputs["Effcheck"] = (
        PQH_inputs["Energy"]  / (PQH_inputs["Real_Gross_head"] * PQH_inputs["Discharge"] * 9.81 * 0.98 * 24)   )

    # Drop rows with invalid or missing data
    PQH_inputs = PQH_inputs.dropna(subset=["Date", "Effcheck"]).reset_index(drop=True)

    # Plot styling
    plt.rcParams.update({
        "axes.labelsize": 22,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20
    })

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(PQH_inputs["Date"], PQH_inputs["Effcheck"],
            color="tab:green", lw=2, label="Derived Efficiency")
    ax.axhline(y=1.0, color="black", linestyle="--", lw=2,
               label="Max Efficiency (η = 1)")

    # Axis labels and title
    ax.set_xlabel("Year")
    ax.set_ylabel("Efficiency (η)")
    ax.set_title("Hydropower Efficiency Check", fontsize=22, pad=12)
    ax.legend(fontsize=18)
    ax.grid(True, alpha=0.3)

    # Define year ticks within your actual data range
    start_year = PQH_inputs["Date"].min().year
    end_year = PQH_inputs["Date"].max().year

    ax.set_xlim(PQH_inputs["Date"].min(), PQH_inputs["Date"].max())
    ax.xaxis.set_major_locator(mdates.YearLocator(base=max(1, (end_year - start_year)//8)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()
    plt.show()

    return PQH_inputs["Effcheck"]

# %%


from sklearn.metrics import r2_score, mean_squared_error

def plot_annual_generation_comparison(PQH_inputs, Energy_sim):
    """
    Plots annual total energy generation for observed (real) and simulated data,
    computes long-term annual averages, and calculates R² from daily data.

    Parameters
    ----------
    PQH_inputs : pandas.DataFrame
        Must contain columns ['Date', 'Energy'] (MWh or Wh).
    Energy_sim : array-like
        Simulated daily energy values (same units as PQH_inputs["Energy"]).

    Returns
    -------
    TT_Yearly : pandas.DataFrame
        Table of yearly total energy values (GWh) for both series.
    """

    # --- Ensure proper Date type ---
    PQH_inputs["Date"] = pd.to_datetime(PQH_inputs["Date"], errors="coerce")

    # --- Add energy simulation column  ---
    PQH_inputs["Energy_sim"] = np.array(Energy_sim) 
   
    # --- Compute R² and RMSE from daily data ---
    R2_daily = r2_score(PQH_inputs["Energy"], PQH_inputs["Energy_sim"])
    MAE = np.mean(np.abs(PQH_inputs["Energy"]/1000 - PQH_inputs["Energy_sim"]/1000))
    
    N_MAE =  MAE / np.mean(PQH_inputs["Energy"]/1000) * 100  # multiply by 100 for percentage
    #RMSE_daily = np.sqrt(mean_squared_error(PQH_inputs["Energy"]/1000, PQH_inputs["Energy_sim"]/1000)) # convert MWh
    
    PQH_inputs["Energy"] /= 1e6
    PQH_inputs["Energy_sim"] /= 1e6
    # --- Compute annual totals (GWh per year) ---
    TT_Yearly = (
        PQH_inputs.groupby(PQH_inputs["Date"].dt.year)[["Energy", "Energy_sim"]]
        .sum()
        .reset_index()
    )
    TT_Yearly.rename(
        columns={"Date": "Year", "Energy": "E_energy", "Energy_sim": "P_model_corr"},
        inplace=True,
    )

    # --- Compute annual averages (GWh/yr) ---
    annual_actual = TT_Yearly["E_energy"].mean()
    annual_sim = TT_Yearly["P_model_corr"].mean()

    # --- Plot styling ---
    plt.rcParams.update({
        "axes.labelsize": 22,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18
    })

    color_actual = "tab:orange"
    color_sim = "tab:blue"
    bgColor = "white"

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(TT_Yearly["Year"], TT_Yearly["E_energy"], "-", color=color_actual, lw=2.5)
    ax.plot(TT_Yearly["Year"], TT_Yearly["P_model_corr"], "-", color=color_sim, lw=2.5)

    # --- Appearance ---
    ax.grid(True, alpha=0.3)
    ax.set_facecolor(bgColor)
    ax.set_xlabel("Time (Years)", fontsize=24)
    ax.set_ylabel("Annual Energy Generation (GWh)", fontsize=24)
    ax.set_title("Annual Generation Comparison", fontsize=26, weight="bold", pad=12)

    # --- Dynamic legend with annual averages and R² (from daily) ---
    # --- Dynamic legend with averages, R², and RMSE (two-line format) ---
    legend_labels = [
       f"Actual Generation ({annual_actual:.0f} GWh/yr)",
    (
        f"HEADFIT Simulation ({annual_sim:.0f} GWh/yr)\n"
        f"$R^2 = {R2_daily:.2f}$, $N_{{MAE}} = {N_MAE:.2f}$ %"
    )]

    ax.legend(legend_labels, fontsize=16, loc="best")

    plt.tight_layout()
    plt.show()

    return TT_Yearly


# %%

def plot_modeled_efficiency_curve(best_params, H_design):
    """
    Plots the modeled turbine efficiency curve based on fitted parameters.

    The efficiency function is defined as:
        η = p[3]*(Hnet/H_design)^2 + p[4]*(Hnet/H_design) + p[5]

    Parameters
    ----------
    best_params : array-like
        Optimized parameter vector from hydraulic_fitting()
        [a1, b1, a2, eff_a, eff_b, eff_c]
    H_design : float
        Design head (m).

    Returns
    -------
    curve_data : dict
        Dictionary containing normalized head values (Hnet/H_design)
        and corresponding modeled efficiencies.
    """

    # Normalized net head domain
    x = np.linspace(0.5, 1.25, 200)  # Normalized head range

    # Extract coefficients for efficiency function
    eff_a, eff_b, eff_c = best_params[3], best_params[4], best_params[5]

    # Modeled efficiency (dimensionless)
    eta = eff_a * x**2 + eff_b * x + eff_c

    # --- Plot styling ---
    plt.rcParams.update({
        "axes.labelsize": 22,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18
    })

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, eta, color="tab:blue", lw=3, label="Modeled Efficiency Curve")
    ax.axhline(y=1.0, color="black", linestyle="--", lw=1.8, label="Max Efficiency (η = 1)")

    # --- Labels and appearance ---
    ax.set_xlabel(r"Head ratio ($H_{net} / H_{design}$)", fontsize=22)
    ax.set_ylabel("Efficiency (η)", fontsize=22)
    ax.set_title("Modeled Turbine Efficiency Curve", fontsize=26, weight="bold", pad=12)
    ax.legend(fontsize=18, loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.5, 1.25)
    ax.set_ylim(0, max(1.05, np.max(eta) + 0.05))

    plt.tight_layout()
    plt.show()

    return {"Hnet_H_design": x, "Efficiency": eta}

# %%


def plot_head_loss_curve(best_params, PQH_inputs):
    """
    Plots the modeled head loss curve (H_loss vs Discharge).

    Head loss is computed as:
        H_loss = p[0] * Q^p[1] + p[2]

    Parameters
    ----------
    best_params : array-like
        Calibrated parameters from hydraulic_fitting().
        Only the first three parameters are used (a1, b1, a2).
    PQH_inputs : pandas.DataFrame
        Must contain column ['Discharge'] (m³/s).

    Returns
    -------
    loss_data : dict
        Dictionary containing discharge and head loss arrays.
    """

    # Extract discharge range and parameters
    Q = np.linspace(PQH_inputs["Discharge"].min(),
                    PQH_inputs["Discharge"].max(), 200)
    a1, b1, a2 = best_params[0], best_params[1], best_params[2]

    # Compute head loss (m)
    H_loss = a1 * Q**b1 + a2

    # --- Plot styling ---
    plt.rcParams.update({
        "axes.labelsize": 22,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18
    })

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(Q, H_loss, color="tab:red", lw=2.5, label="Modeled Head Loss")

    # --- Labels and appearance ---
    ax.set_xlabel("Discharge (m³/s)", fontsize=22)
    ax.set_ylabel("Head Loss (m)", fontsize=22)
    ax.set_title("System Head Loss Curve", fontsize=26, weight="bold", pad=12)
    ax.legend(fontsize=18, loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return {"Discharge": Q, "Head_Loss": H_loss}


# %%


from scipy.optimize import curve_fit

def fit_tailwater(df, plot=True):
    """
    Fits a power-law regression between TailWater elevation and Discharge.

    Model form:
        TailWater = a * (Discharge ** b) + c

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain columns ['Discharge', 'TailWater'].
    plot : bool, optional
        If True, plots observed vs fitted curve.

    Returns
    -------
    popt : tuple
        Optimal parameters (a, b, c).
    tailwater_pred : ndarray
        Fitted tailwater elevations for the observed discharge values.
    """

    # Clean input data
    data = df.dropna(subset=["Discharge", "TailWater"]).copy()
    Q = data["Discharge"].values
    TW = data["TailWater"].values

    # Define power-law function
    def power_law(Q, a, b, c):
        return a * (Q ** b) + c

    # Initial parameter guesses
    a0 = 0.001
    b0 = 0.5
    c0 = np.min(TW)
    p0 = [a0, b0, c0]

    # Fit power-law model using nonlinear least squares
    popt, pcov = curve_fit(power_law, Q, TW, p0=p0, maxfev=10000)
    a, b, c = popt

    # Predict fitted tailwater elevations
    tailwater_pred = power_law(Q, a, b, c)

    # Optional plot
    if plot:
        Q_sorted = np.linspace(Q.min(), Q.max(), 300)
        TW_fit = power_law(Q_sorted, a, b, c)

        plt.figure(figsize=(8, 5))
        plt.scatter(Q, TW, color="tab:gray", alpha=0.6, label="Observed data")
        plt.plot(Q_sorted, TW_fit, color="tab:red", lw=2.5, label="TailWater curve fit")
        plt.xlabel("Discharge (m³/s)", fontsize=20)
        plt.ylabel("Tailwater Elevation (m)", fontsize=20)
        plt.title("Tailwater–Discharge Relationship", fontsize=20, weight="bold")
        plt.legend(fontsize=18, loc="best", frameon=True)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # Print coefficients
    print(f"Fitted Parameters: a = {a:.5f}, b = {b:.3f}, c = {c:.3f}")

    return popt, tailwater_pred
