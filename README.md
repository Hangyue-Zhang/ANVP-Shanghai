# Comprehensive Assessment of Achievable Natural Ventilation Potential by Integrating Climate, Building Performance and Control Optimization

- `01_simulation/` contains two EnergyPlus Input Data File (IDF) templates with embedded Energy Management System (EMS) programs, weather data, schedules, room areas and the dual-model simulation script.

- `02_data/` contains 2,500 simulated cases with a fixed training/test split and the April–November search bounds. Each case has 16 temperature thresholds (°C), annual thermal comfort hours (h) and annual load intensity (kWh/(m²·a)).

- `03_examples/workflow.py` demonstrates Extreme Gradient Boosting (XGBoost) training with a reduced hyperparameter grid and five-fold cross-validation, multi-objective optimization using the Non-dominated Sorting Genetic Algorithm II (NSGA-II), and balanced solution selection using the Technique for Order Preference by Similarity to Ideal Solution (TOPSIS) with equal weights.

## Setup

Use Python 3.9.13 and EnergyPlus 23.2.0. Run these commands from the repository root in Windows PowerShell. Adjust the EnergyPlus path if needed.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

Recalculate one case from `02_data/samples.csv` by its `sample_id`.

```powershell
.\.venv\Scripts\python.exe 01_simulation/simulate.py lhs_0001 --energyplus C:/EnergyPlusV23-2-0/energyplus.exe
```

Train and optimize directly from the supplied dataset. This step writes `outputs/candidates.csv`.

```powershell
.\.venv\Scripts\python.exe 03_examples/workflow.py
```

Run EnergyPlus for `balanced`, `max_comfort` or `min_load`.

```powershell
.\.venv\Scripts\python.exe 01_simulation/simulate.py balanced --data outputs/candidates.csv --energyplus C:/EnergyPlusV23-2-0/energyplus.exe
```

Each simulation writes `annual.csv` and `rooms.csv` to `outputs/<sample_id>/`.
