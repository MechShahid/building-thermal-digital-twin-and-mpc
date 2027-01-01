# Building Thermal Digital Twin and Model Predictive Control

A Python-based simulation and control framework for residential heat pump systems, combining reduced-order thermal modelling, Kalman state estimation, parameter identification and economic model predictive control (MPC).

The objective is to investigate how building thermal dynamics and time-varying electricity prices can be exploited to reduce heating costs while maintaining thermal comfort.

## 1. Key Results

A 48-hour synthetic closed-loop simulation compares a conventional hysteresis thermostat with an economic MPC-based heating strategy.

| Performance metric | Thermostat | MPC | Reduction |
|---|---:|---:|---:|
| Electricity consumption (kWh) | 46.675 | 45.659 | 2.18% |
| Electricity cost (EUR) | 11.110 | 10.687 | 3.81% |
| Delivered thermal energy (kWh) | 161.250 | 157.713 | 2.19% |
| Accumulated comfort violation (K h) | 8.167 | 1.131 | 86.15% |
| Maximum comfort violation (K) | 1.566 | 0.459 | 70.67% |
| Peak electrical power (kW) | 1.645 | 1.638 | 0.40% |

The Kalman filter reduces indoor temperature RMSE from 0.2115 K to 0.0467 K, an improvement of approximately 78%.

All 21 final closed-loop numerical consistency checks passed.

![Controller performance](results/demo_performance_comparison.png)

These results demonstrate the potential of predictive heating control under controlled synthetic simulation conditions. They do not represent validated real-world energy savings.

## 2. System Architecture

The framework integrates building thermal dynamics, heat pump performance, state estimation and predictive control.

```mermaid
flowchart TD
    A[Weather and Electricity Tariff] --> B[Economic MPC]
    A --> D[Building Thermal Model]
    A --> C[Heat Pump Model]
    B --> C
    C -->|Delivered Heat| D
    D -->|Indoor Temperature| E[Noisy Measurement]
    E --> F[Kalman Filter]
    C -->|Known Heating Input| F
    A --> F
    F -->|Estimated Thermal States| B
    C --> G[Energy and Cost Metrics]
    D --> G
```

The baseline thermostat uses indoor temperature measurements and hysteresis-based on/off control.

The MPC uses estimated indoor and envelope temperatures, outdoor temperature forecasts and electricity tariffs to determine future heating demand.

## 3. Building Thermal Modelling

Three resistance-capacitance (RC) model structures are implemented:

| Model | Thermal states | Application |
|---|---|---|
| 1R1C | Indoor temperature | Basic lumped thermal model |
| 2R2C | Indoor and envelope temperatures | Main closed-loop demonstrator |
| 4R3C | Indoor, envelope and floor temperatures | Higher-order thermal modelling |

The models are derived from conservation of energy using thermal resistances and effective thermal capacitances.

### 2R2C Thermal Network

```mermaid
flowchart LR
    Q[Heating Power] --> A[Indoor Node]
    A ---|R_ae| E[Envelope Node]
    E ---|R_eo| O[Outdoor Temperature]
    A --- CA[Capacitance C_a]
    E --- CE[Capacitance C_e]
```

The governing energy balance equations are:

```math
C_a \frac{dT_a}{dt} = Q_h-\frac{T_a-T_e}{R_{ae}}
```

```math
C_e \frac{dT_e}{dt} = \frac{T_a-T_e}{R_{ae}} - \frac{T_e-T_o}{R_{eo}}
```

where:

- $T_a$: indoor temperature
- $T_e$: effective envelope temperature
- $T_o$: outdoor temperature
- $Q_h$: delivered heating power
- $R_{ae}$, $R_{eo}$: thermal resistances
- $C_a$, $C_e$: effective thermal capacitances

The parameters used in the main demonstrator are:

| Parameter | Value | Unit |
|---|---:|---|
| R_ae | 0.002 | K/W |
| R_eo | 0.003 | K/W |
| C_a | 2.0e6 | J/K |
| C_e | 8.0e6 | J/K |

### State-Space Formulation

The thermal models are expressed in continuous state-space form:

```math
\dot{x}=Ax+Bu+Ed
```

```math
y=Hx
```

For the 2R2C model:

```math
x= \begin{bmatrix} T_a\\ T_e \end{bmatrix}
```

The discrete-time formulation is:

```math
x_{k+1}=A_dx_k+B_du_k+E_dd_k
```

Exact zero-order hold (ZOH) discretization is used in the integrated demonstrator.

Forward Euler and Crank-Nicolson methods are also implemented for numerical comparison and verification.

## 4. Kalman State Estimation

A discrete linear Kalman filter estimates the internal thermal states using noisy indoor temperature measurements.

The envelope temperature is treated as an unmeasured state.

### Prediction

```math
\hat{x}_{k|k-1} = A_d\hat{x}_{k-1|k-1} +B_du_{k-1} +E_dd_{k-1}
```

```math
P_{k|k-1} = A_dP_{k-1|k-1}A_d^T+Q
```

### Measurement Update

```math
K_k= P_{k|k-1}H^T (HP_{k|k-1}H^T+R)^{-1}
```

```math
\hat{x}_{k|k} = \hat{x}_{k|k-1} + K_k(y_k-H\hat{x}_{k|k-1})
```

The covariance update uses the Joseph formulation for numerical robustness.

Observability and controllability analysis are implemented for the thermal model structures.

### Estimation Performance

| Quantity | RMSE (K) |
|---|---:|
| Noisy indoor measurement | 0.2115 |
| Estimated indoor temperature | 0.0467 |
| Estimated envelope temperature | 0.1161 |

![Kalman filter estimation](results/demo_kalman_estimation.png)

The initial envelope temperature estimate differs from the true simulated state by 2 K. The Kalman filter progressively corrects this error using indoor temperature measurements and known model inputs.

## 5. Thermal Parameter Identification

An offline parameter identification framework estimates thermal resistances and capacitances from temperature measurements and known heating inputs.

The identification problem is formulated as constrained nonlinear least squares:

```math
\theta^* = \arg\min_{\theta} \sum_{k=1}^{N} \left( T_{a,k}^{\mathrm{meas}} - T_{a,k}^{\mathrm{pred}}(\theta) \right)^2
```

The implementation includes:

- Positive parameter bounds.
- Logarithmic parameter scaling.
- Hidden initial-state estimation.
- Multi-start optimization.
- Chronological training and validation datasets.
- Jacobian-based identifiability diagnostics.
- AIC and BIC model comparison.

Synthetic identification experiments demonstrate parameter recovery under ideal conditions and investigate practical identifiability under measurement noise.

Higher-order models can improve predictive accuracy while introducing greater parameter uncertainty.

The parameter identification module is implemented and evaluated separately. Online parameter adaptation is not yet integrated into the closed-loop demonstrator.

## 6. Heat Pump Performance Modelling

Heat pump performance is represented using manufacturer catalogue data for the Carrier 30AWH015 heat pump family.

The performance map interpolates heating capacity and coefficient of performance (COP) as functions of:

- Outdoor air temperature.
- Supply water temperature.
- Catalogue operating load points.

The integrated demonstrator uses nominal COP:

```math
COP=\frac{Q_h}{P_{el}}
```

```math
P_{el}=\frac{Q_h}{COP}
```

Electrical energy consumption is calculated as:

```math
E_{el,k} = \frac{P_{el,k}\Delta t}{3.6\times10^6}
```

where electrical power is expressed in watts, time in seconds and energy in kWh.

A separate, more detailed heat pump model supports:

- Minimum, nominal and maximum operating points.
- Piecewise-linear electrical power interpolation.
- Idealized cycling below minimum heating capacity.
- Heating capacity saturation.
- Operating regime identification.

The simplified nominal-COP representation is retained in the main MPC demonstrator to maintain a transparent convex optimization problem.

## 7. Heating Control Strategies

### Conventional Thermostat

The baseline controller uses hysteresis-based on/off heating control.

- Temperature setpoint: 21.0 degrees C.
- Deadband: 1.0 K.
- Maximum heating power: 5 kW.

Heating is activated below the lower threshold and deactivated above the upper threshold.

### Economic Model Predictive Control

The MPC predicts future building temperatures over a 24-hour horizon and optimizes the heating schedule using forecast electricity prices and outdoor temperatures.

The objective minimizes electricity cost and penalizes thermal comfort violations:

```math
\min_{q,s} \sum_{k=0}^{N-1} \left[ p_k\frac{q_k\Delta t_h}{COP_k} + \lambda s_k^2 \right]
```

where:

- $q_k$: heating power in kW.
- $p_k$: electricity price in EUR/kWh.
- $\Delta t_h$: control interval in hours.
- $COP_k$: forecast nominal heat pump COP.
- $s_k$: nonnegative comfort slack variable.
- $\lambda$: comfort penalty weight.

Subject to the discrete building dynamics:

```math
x_{k+1} = A_dx_k+B_d(1000q_k)+E_dd_k
```

Heating capacity constraints:

```math
0\leq q_k\leq q_{max,k}
```

Soft thermal comfort constraints:

```math
T_{min}-s_k \leq T_{a,k+1} \leq T_{max}+s_k
```

```math
s_k\geq0
```

With forecast COP and electricity prices treated as known parameters, the optimization is a convex quadratic programming problem.

The controller is implemented using CVXPY and the OSQP solver.

Only the first optimized heating action is applied before the optimization is repeated using updated state estimates.

## 8. Simulation Configuration

| Setting | Value |
|---|---|
| Simulation duration | 48 hours |
| Building simulation time step | 5 minutes |
| Kalman filter time step | 5 minutes |
| Controller update interval | 15 minutes |
| MPC prediction horizon | 24 hours |
| Prediction intervals | 96 |
| Comfort range | 20.5 to 21.5 degrees C |
| Maximum heating power | 5 kW |
| Supply water temperature | 35 degrees C |
| Measurement noise standard deviation | 0.2 K |
| Random seed | 2027 |
| Comfort penalty weight | 10 |

Both controllers use identical initial building states, outdoor temperatures, electricity tariffs and measurement noise sequences.

The weather and tariff profiles are synthetic and repeat every 24 hours.

## 9. Closed-Loop Results

### Thermal Comfort

![Thermal comfort comparison](results/demo_thermal_comfort.png)

The MPC substantially reduces the amplitude of indoor temperature oscillations and the accumulated severity of comfort violations.

| Comfort metric | Thermostat | MPC |
|---|---:|---:|
| Mean indoor temperature (C) | 20.889 | 20.579 |
| Minimum indoor temperature (C) | 18.934 | 20.041 |
| Maximum indoor temperature (C) | 22.464 | 21.592 |
| Time within comfort range (%) | 52.78 | 44.27 |
| Accumulated violation (K h) | 8.167 | 1.131 |

The MPC frequently operates near the lower comfort boundary. Consequently, it produces smaller temperature violations but spends less time strictly within the specified comfort range.

This illustrates the importance of evaluating both the duration and magnitude of comfort violations.

### Tariff-Aware Heating

![Heating schedule](results/demo_heating_schedule.png)

The MPC adjusts heating demand in response to future electricity prices.

Preheating during lower-price periods allows the building's thermal mass to store energy and reduce heating demand during expensive periods.

### Energy Consumption and Operating Cost

![Cumulative energy and cost](results/demo_energy_cost.png)

Over the 48-hour simulation, the MPC-based strategy achieves:

- 2.18% lower electricity consumption.
- 3.81% lower electricity cost.
- 86.15% lower accumulated comfort violation.

The energy-weighted average electricity price is also lower for MPC, indicating improved timing of electricity consumption.

## 10. Verification and Validation

The framework includes numerical verification and synthetic benchmark experiments covering:

| Component | Verification approach |
|---|---|
| Thermal models | Analytical solutions, steady states and energy balances |
| Numerical integration | Temporal convergence and discretization comparisons |
| State estimation | Synthetic state recovery and consistency diagnostics |
| Parameter identification | Parameter recovery and identifiability analysis |
| Heat pump maps | Catalogue reproduction and interpolation checks |
| Heat pump model | Capacity limits and operating regime checks |
| Closed-loop simulation | Numerical consistency and scenario equivalence |

The final integrated demonstrator passed all 21 closed-loop consistency checks:

| Verification category | Passed |
|---|---:|
| Thermostat simulation | 8/8 |
| MPC simulation | 8/8 |
| Common simulation conditions | 5/5 |
| Total | 21/21 |

The checks include:

- Simulation completeness.
- Finite numerical values.
- Heating power constraints.
- Nonnegative electrical power.
- Electrical energy consistency.
- Electricity cost consistency.
- Thermal state continuity.
- Identical weather, tariffs, measurement noise and initial conditions.

The detailed report is available in:

[Closed-loop verification report](results/closed_loop_verification.csv)

Earlier component-level assessments also identify limitations related to sampling resolution, hidden-state estimation, parameter identifiability and heat pump interpolation accuracy.

Numerical verification and synthetic benchmark testing should not be confused with physical validation against measured residential data.

## 11. Repository Structure

```text
building-thermal-digital-twin-and-mpc/
|
|-- src/
|   |-- thermal/
|   |-- estimation/
|   |-- identification/
|   |-- heatpump/
|   |-- control/
|
|-- examples/
|   |-- run_closed_loop.py
|   |-- compare_controllers.py
|   |-- verify_closed_loop.py
|
|-- data/
|-- docs/
|-- results/
|-- README.md
```

The repository contains additional component-level verification scripts and supporting technical documentation.

## 12. Installation and Execution

### Requirements

- Python 3
- NumPy
- SciPy
- Pandas
- Matplotlib
- CVXPY
- OSQP

### Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install numpy scipy pandas matplotlib cvxpy osqp
```

Run the following commands from the repository root.

**Data prerequisite:** The manufacturer-derived file `data/carrier_30aw015_performance.csv` is currently retained locally pending redistribution review. A fresh clone requires this file before the heat pump simulations can run. The existing demonstration figures and summary reports can be viewed without it.

### Run the Closed-Loop Simulation

```bash
python -m examples.run_closed_loop
```

### Generate Performance Metrics and Figures

```bash
python -m examples.compare_controllers
```

### Run Final Verification

```bash
python -m examples.verify_closed_loop
```

Simulation outputs, comparison metrics, verification reports and figures are saved in the `results/` directory.

## 13. Current Limitations

This project is an independent simulation-based engineering demonstrator.

The following limitations define its current scope:

- Synthetic weather, electricity tariffs and temperature measurements.
- Matching thermal model structures and parameters in the simulated plant and controller.
- Perfect knowledge of future weather and electricity tariffs.
- Fixed thermal parameters during closed-loop operation.
- Fixed heat pump supply water temperature.
- Simplified nominal COP and ideal heating power modulation.
- No explicit startup, standby, defrost or auxiliary power dynamics.
- Soft comfort constraints allow small temperature violations.
- Different measurement processing between the thermostat and MPC strategies.
- No terminal thermal energy matching constraint.

The thermostat finishes the simulation with approximately 0.778 kWh more stored thermal energy than the MPC case. This difference is reported separately and is not included in an assumed electricity cost correction.

The reported savings therefore reflect the complete simulated control strategies, including differences in temperature trajectories and terminal thermal states.

## 14. Future Development

Potential extensions include:

- Calibration using measured residential temperature and heat pump data.
- Online thermal parameter adaptation.
- Independent plant benchmarking using BOPTEST.
- Forecast uncertainty and model mismatch assessment.
- Detailed heat pump operating constraints.
- Improved comfort and terminal-state treatment.

These extensions are outside the scope of the current demonstrator.

## 15. Technical Skills Demonstrated

- Physics-based reduced-order modelling.
- Heat transfer and thermal energy balances.
- Numerical integration and state-space modelling.
- Kalman filtering and hidden-state estimation.
- Nonlinear parameter identification.
- Convex optimization and model predictive control.
- Heat pump performance modelling.
- Scientific Python programming.
- Numerical verification and reproducible simulation.

## Project Status

The integrated simulation-based demonstrator is complete.

This is an independent portfolio project developed to demonstrate engineering capabilities in residential thermal digital twins, heat pump modelling, state estimation and predictive heating control. It is not affiliated with or developed on behalf of any heat pump manufacturer.
