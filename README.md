# HEADFIT: Hydraulic-Energy Analysis and Dynamic Fitting Framework

  
This repository hosts Python code for **HEADFIT (Hydraulic-Energy Analysis and Dynamic Fitting)** — a physics-informed framework developed to analyze and calibrate hydropower system performance.  

Built entirely in Python, HEADFIT integrates hydraulic and efficiency models to simulate  performance, quantify hydraulic losses, and dynamically fit turbine efficiency using observed operational data.  
The framework was developed by **V. Yildiz @ Duke University (2025)**.

---

## Overview

HEADFIT uses a daily time step to simulate and calibrate the performance of hydropower plants by combining hydraulic equations, measured discharge and head data, and optimization-based parameter fitting.  

The framework performs:
- Hydraulic-energy balance modeling  
- Dynamic turbine efficiency estimation  
- Parameter optimization using **differential evolution**  
- Performance validation and visualization  

HEADFIT supports:
- **Variable head and discharge conditions**
- **Flow-dependent head losses**
- **Polynomial efficiency curves**
- **Physical and operational constraints** (e.g., realistic efficiency bounds, declining efficiency after design head, and minimum head loss limits)

---

## Contents

- **`run_HEADFIT_calibration.py`** — Main driver script for full model calibration and analysis.  
- **`model_functions.py`** — Contains all sub-functions, including:
  - Head loss and efficiency models  
  - Objective and penalty functions  
  - Plotting utilities (efficiency, annual generation, head loss)  
- **`Datasets/`** — Contains the input time series:
   — plant operation data  
- **`figures/`** *(optional)* — Output directory for plots and results.  
- **`README.md`** — Documentation (this file).

---

## Getting Started

### Prerequisites

1. **Project Folder:**  
   Create a working folder, for example:  
   ```
   HEADFIT_Project/
   ```

2. **Input Data:**  
   Inside your project directory, create a subfolder named `Datasets/` and place all required input files:  
   ```
   HEADFIT_Project/Datasets/
       ├── ice_harbour_merged_by_date_2002_onward.csv
       └── ice_harbour_elevation.txt
   ```

3. **Python Environment:**  
   Create and activate a virtual environment:
   ```bash
   # Windows
   py -m venv .venv
   .venv\Scripts\activate

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. **Install Required Packages:**  
   ```bash
   pip install numpy pandas matplotlib scipy scikit-learn
   ```

---

## Usage

### Run the Full Calibration Pipeline
To execute the complete model workflow:
```bash
python run_HEADFIT_calibration.py
```

This script will:
1. Load and clean raw hydropower and reservoir data.  
2. Compute derived hydraulic quantities (gross head, discharge, and energy).  
3. Calibrate the **HEADFIT** model using differential evolution.  
4. Generate all diagnostic plots automatically:
   - Efficiency time series check  
   - Annual generation comparison  
   - Modeled efficiency curve  
   - Head loss curve  

---

## Outputs

### Key Results
| Output | Description |
|---------|--------------|
| **`Energy_sim`** | Simulated daily energy (kWh/day) |
| **`best_params`** | Calibrated parameters `[a1, b1, a2, eff_a, eff_b, eff_c]` |
| **`TT_Yearly`** | Annual energy generation summary (GWh/yr) |
| **`curve_data`** | Modeled turbine efficiency curve (η–H/H_design) |
| **`loss_data`** | Modeled head loss curve (H_loss–Q) |

### Figures Generated
| Figure | Description |
|---------|--------------|
| **Efficiency Check** | Observed operational efficiency over time |
| **Annual Comparison** | Observed vs. modeled annual energy with R², RMSE, and N<sub>MAE</sub> |
| **Efficiency Curve** | Modeled turbine efficiency vs. normalized head |
| **Head Loss Curve** | Hydraulic loss vs. discharge relationship |

---

## Model Formulation

### Head Loss
\[
H_{loss} = a_1 Q^{b_1} + a_2
\]

### Net Head
\[
H_{net} = H_{gross} - H_{loss}
\]

### Efficiency Function
\[
\eta = a_4 \left(\frac{H_{net}}{H_{design}}\right)^2
     + a_5 \left(\frac{H_{net}}{H_{design}}\right)
     + a_6
\]

### Power Model
\[
P_{model} = 0.98 \, \rho g Q H_{net} \eta
\]

---

## Example Console Output
```
Loading operational dataset...
Processing elevation data...
Computing derived quantities...

Performing efficiency check...
Starting HEADFIT model calibration...
differential_evolution step 975: f(x)= 2.347621
Calibration complete.
Optimal parameters: [0.0021 1.21 -0.53 -0.67 1.38 0.34]

Generating annual comparison plot...
Plotting modeled turbine efficiency curve...
Plotting modeled head loss curve...

Analysis complete.
All figures generated successfully.
```

---

## License

This project is licensed under the **MIT License**.  
See the `LICENSE` file for full details.

---



---

## Contact

For questions, collaborations, or dataset access:  
 **veysel.yildiz@duke.edu**
