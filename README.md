# Surrogate-Assisted Distillation Optimization

Live app: [Streamlit Cloud](https://surrogate-distillation-opt.streamlit.app/)

This repository implements a stage-by-stage Methanol-Water distillation simulator in Python, trains surrogate models on Latin Hypercube samples of its operating space, and runs NSGA-II to find the energy-purity Pareto front. Every optimal operating point returned by the optimizer is re-evaluated on the original stage-by-stage solver to check convergence, constraint satisfaction, and prediction error.

## Why surrogate modeling here

Running multi-objective evolutionary optimization directly on a tray-by-tray MESH simulator is slow and fragile. Even for a 14-stage binary column, thousands of evaluations take minutes and extreme combinations of reflux ratio, pressure, and feed tray regularly stall the iterative solver. Training a Gaussian Process Regression (GPR) surrogate on a single Latin Hypercube design lets NSGA-II run 9,600 evaluations in seconds while giving uncertainty estimates alongside each prediction.

## Physical model (`src/simulator.py`)

The reference process is a 14-stage Methanol-Water column (stage 1 total condenser, stage 14 partial reboiler) with a feed of 100 kmol/h at 0.50 mole fraction Methanol, 1.15 m column diameter, and 0.007 bar pressure drop per tray.

- Vapor-liquid equilibrium uses modified Raoult's law with NIST Antoine parameters and DECHEMA Wilson activity coefficients. Bubble points are solved on each stage with damped Newton-Raphson.
- Component material balances are solved as tridiagonal systems (Wang-Henke) via `scipy.linalg.solve_banded`.
- Because Methanol and Water latent heats differ by about 15%, constant molar overflow is not assumed. Internal vapor and liquid flows are updated from stage-by-stage enthalpy balances.
- Tray hydraulics are checked with the Souders-Brown flooding correlation on all internal stages, with an upper limit of 0.85.

Five manipulated variables define the design space: reflux ratio `R` (0.8 to 5.0), distillate-to-feed ratio `D/F` (0.42 to 0.58), top pressure `P_top` (1.0 to 3.0 bar), feed thermal quality `q` (0.8 to 1.2), and integer feed stage `N_F` (stages 4 to 11).

## Surrogate benchmark (`src/generate_data.py`, `src/train_surrogates.py`)

I sampled 1,200 points with Latin Hypercube Sampling (`scipy.stats.qmc.LatinHypercube`) and evaluated them on the MESH solver. All converged runs were split 80/20 into training and holdout test sets. Four model families were compared on four primary outputs: reboiler duty (`Q_R_MW`), distillate purity (`x_D`), Methanol recovery, and maximum flooding factor.

The rigorous MESH solver averaged 45.15 ms per evaluation on 50 test points.

| Model | Mean test R² (4 outputs) | Q_R MAE (MW) | x_D MAE (mol frac) | Batch speedup (1,000 pts) | Uncertainty |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GPR (Matérn 5/2 ARD) | 0.99988 | 0.00198 | 0.00032 | 951x | Yes (92.9%-95.8% at 95% CI) |
| LightGBM | 0.99478 | 0.03702 | 0.00127 | 1,400x | No |
| XGBoost | 0.99152 | 0.04328 | 0.00226 | 6,897x | No |
| MLP | 0.96927 | 0.02742 | 0.00961 | 10,226x | No |

Tree models and the MLP were faster in large batches, but GPR with an anisotropic Matérn 5/2 kernel had an order of magnitude lower error on reboiler duty (about 2 kW MAE) and produced well-calibrated 95% confidence intervals, so I selected GPR for optimization.

![Surrogate parity and 95% confidence intervals](reports/figures/02_surrogate_parity_and_uncertainty.png)

![Model accuracy and batch speedup comparison](reports/figures/03_surrogate_comparison_speedup.png)

## Multi-objective optimization and physics verification (`src/optimize_pareto.py`)

Using `pymoo`, NSGA-II (population 120, 80 generations, 9,600 evaluations) minimized reboiler duty (`Q_R_MW`) and distillate impurity (`1 - x_D`) subject to `flood_factor <= 0.85` and `meoh_recovery >= 0.90`.

NSGA-II returned 119 non-dominated operating points. Re-running all 119 points through the rigorous MESH simulator gave the following audit:

- Convergence: 119 / 119 (100%)
- Flooding constraint (`<= 0.85`): 119 / 119 satisfied
- Recovery constraint (`>= 0.90`): 106 / 119 strictly satisfied (the remaining 13 sit just below the boundary, down to 0.8963, due to small surrogate error near the constraint edge)
- Mean absolute / relative verification errors: `Q_R` 3.81 kW (0.384%), `x_D` 0.00075 mol frac (0.077%), recovery 0.00072 (0.080%), flooding factor 0.00163 (0.464%)

Three representative verified points along the front:

| Regime | R | D/F | P_top (bar) | q | Feed stage | Q_R (MW) | x_D | Recovery | Flooding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Min energy | 0.812 | 0.469 | 1.18 | 0.80 | 11 | 0.610 | 0.9548 | 89.63% | 0.302 |
| Balanced knee | 1.509 | 0.452 | 1.07 | 0.81 | 11 | 0.888 | 0.9958 | 90.07% | 0.429 |
| Max purity | 4.998 | 0.467 | 2.09 | 0.80 | 10 | 2.458 | 0.9995 | 93.28% | 0.780 |

At lower reflux ratios, the optimizer stays near 1.1 bar where Methanol-Water relative volatility is higher and energy demand is lower. Near `x_D = 0.9995` (`R = 5.0`), the higher vapor traffic would flood the column at 1.1 bar, so the optimizer raises pressure to 2.09 bar to increase vapor density and hold the flooding factor at 0.78.

![Verified Pareto front and surrogate residuals](reports/figures/04_pareto_front_verification.png)

![Optimal manipulated variables along the Pareto front](reports/figures/05_pareto_decision_variables.png)

## Interactive app (`app/streamlit_app.py`)

The Streamlit interface has three tabs:

1. Pareto Front Explorer: filter the 119 verified points by minimum purity, maximum reboiler duty, recovery, and flooding limit, then inspect the corresponding setpoints and surrogate vs. MESH residuals.
2. Live Surrogate vs. Physics Sandbox: move sliders for the five manipulated variables and compare the GPR prediction (with 95% CI) against a live MESH run side by side, including latency and flooding status.
3. Benchmarks & Verification Audit: view the accuracy/speedup tables and all diagnostic plots.

## Repository layout

```text
surrogate-distillation-opt/
├── app/
│   └── streamlit_app.py
├── data/
│   └── processed/
│       ├── distillation_dataset.csv
│       └── pareto_verified.csv
├── models/
│   └── surrogate_bundle.joblib
├── reports/
│   ├── figures/
│   ├── pareto_verification_summary.csv
│   ├── surrogate_benchmark.csv
│   └── surrogate_speedup.csv
├── src/
│   ├── generate_data.py
│   ├── optimize_pareto.py
│   ├── simulator.py
│   └── train_surrogates.py
├── requirements.txt
└── README.md