# Building Thermal Digital Twin and Economic MPC

A simulation-based engineering demonstrator for residential heat pump
control, combining physics-based thermal modelling, state estimation,
system identification and economic model predictive control (MPC).

**Status:** Portfolio demonstrator complete. Independent physical
validation and production deployment remain future work.

## 1. Key Results

A revised 48-hour synthetic comparison investigates how predictive heating
control can balance electricity cost and thermal comfort.

Using the publicly available illustrative heat pump dataset:

- Economic MPC with a 0.1°C internal comfort margin achieved
  approximately 3.5% lower electricity cost than a filtered thermostat.
- The MPC remained within the prescribed comfort band for 95.2% of
  the simulated time.
- Tariff-aware MPC achieved approximately 1% lower cost than an
  otherwise equivalent flat-price MPC.
- All 16 targeted independent numerical verification checks passed.

These findings are specific to the tested scenario and model assumptions.
They are not predictions of real-world household energy savings.

![Controller comparison](results/review_illustrative/review_performance.png)

## 2. System Architecture

```mermaid
flowchart TD
    A["Outdoor temperature and electricity tariff"] --> B["Building thermal model"]
    B --> C["Indoor temperature measurement"]
    C --> D["Kalman state estimator"]
    D --> E["Economic MPC"]
    A --> E
    F["Heat pump performance map"] --> E
    E --> G["Requested heating power"]
    G --> F
    F --> B
```

The software is organised into modular components for:

- Building thermal modelling and discretisation.
- State estimation.
- Thermal parameter identification.
- Heat pump performance interpolation.
- Thermostat and predictive control.
- Closed-loop simulation and verification.

## 3. Building Thermal Modelling

Three resistance-capacitance (RC) thermal models were implemented.

| Model | Thermal states | Purpose |
|---|---|---|
| 1R1C | Indoor temperature | Analytical and numerical reference |
| 2R2C | Indoor and envelope temperatures | Main control demonstrator |
| 4R3C | Indoor, envelope and floor temperatures | Higher-order model investigation |

The models are derived from first-principles energy balances.

### 2R2C governing equations

Indoor energy balance:

```math
C_a\frac{dT_a}{dt}
=
Q_h-\frac{T_a-T_e}{R_{ae}}
```

Envelope energy balance:

```math
C_e\frac{dT_e}{dt}
=
\frac{T_a-T_e}{R_{ae}}
-
\frac{T_e-T_o}{R_{eo}}
```

Where:

- T_a is indoor temperature.
- T_e is envelope temperature.
- T_o is outdoor temperature.
- R represents thermal resistance in K/W.
- C represents thermal capacitance in J/K.
- Q_h represents delivered heating power in W.

The corresponding continuous state-space representation is:

```math
\dot{x}=Ax+Bu+Ed
```

The discrete-time system uses exact zero-order-hold discretisation:

```math
x_{k+1}=A_dx_k+B_du_k+E_dd_k
```

Forward Euler and Crank-Nicolson methods were also implemented for
numerical convergence investigations.

The 2R2C model was selected for the final demonstrator because it provides
a transparent two-state representation, relatively well-conditioned
identification and low computational complexity.

The 4R3C model is retained for higher-order thermal modelling studies.

## 4. Kalman State Estimation

A discrete linear Kalman filter estimates the indoor and unmeasured
envelope temperatures using noisy indoor temperature measurements.

### Prediction

```math
\hat{x}_{k|k-1}
=
A_d\hat{x}_{k-1|k-1}
+B_du_{k-1}
+E_dd_{k-1}
```

```math
P_{k|k-1}
=
A_dP_{k-1|k-1}A_d^T+Q
```

### Measurement correction

```math
K_k
=
P_{k|k-1}H^T
\left(HP_{k|k-1}H^T+R\right)^{-1}
```

```math
\hat{x}_{k|k}
=
\hat{x}_{k|k-1}
+
K_k\left(y_k-H\hat{x}_{k|k-1}\right)
```

The Joseph covariance update is used for numerical reliability.

For the revised matched-model simulation, the indoor estimation RMSE
was approximately 0.0275 K and the envelope estimation RMSE approximately
0.0892 K.

The corresponding open-loop prediction errors were approximately
0.4428 K and 0.4790 K.

These results apply to the tested synthetic conditions and initial-state
error. The simulated plant does not contain process noise.

## 5. Thermal Parameter Identification

Thermal resistances and capacitances were estimated using constrained
nonlinear least squares.

```math
\theta^*
=
\arg\min_{\theta}
\sum_{k=1}^{N}
\left(
T_{a,k}^{meas}
-
T_{a,k}^{pred}(\theta)
\right)^2
```

The identification framework includes:

- Noise-free parameter recovery.
- Noisy synthetic observations.
- Multistart optimisation.
- Parameter uncertainty assessment.
- Training and held-out validation.
- Model complexity and prediction-error comparison.

Noise-free recovery was successful for the tested initialisation.
Practical identifiability deteriorated for the 4R3C model under noisy
conditions.

Accurate temperature prediction does not necessarily imply unique
or physically accurate parameter estimates.

## 6. Heat Pump Performance Modelling

A bilinear performance map represents heating capacity and coefficient
of performance as functions of outdoor and supply-water temperatures.

```math
COP=f(T_o,T_s)
```

Electrical power is calculated from delivered thermal power:

```math
P_{el}=\frac{Q_h}{COP}
```

Electrical energy over a simulation interval is:

```math
E_{el,k}
=
\frac{P_{el,k}\Delta t}{3.6\times10^6}
```

Here, electrical power is expressed in watts, time in seconds and
electrical energy in kWh.

Two datasets are supported:

| Dataset | Purpose |
|---|---|
| Illustrative performance map | Public reproducible demonstration |
| Private Carrier catalogue-based map | Manufacturer-data engineering investigation |

The public dataset contains synthetic, illustrative values. It is not
manufacturer test data and does not represent a validated commercial
heat pump.

The detailed operational model includes part-load interpolation and
capacity saturation. The simplified closed-loop model uses nominal
COP and ideal continuous heating modulation.

## 7. Economic Model Predictive Control

The controller calculates an optimal heating schedule over a 24-hour
prediction horizon.

The optimisation objective combines electricity cost and a quadratic
thermal comfort penalty:

```math
J=
\sum_{k=0}^{N-1}
\left(
p_k\frac{q_k\Delta t_h}{COP_k}
+
\lambda s_k^2
\right)
```

Where:

- p_k is the electricity tariff in EUR/kWh.
- q_k is requested thermal power in kW.
- Delta t_h is the prediction interval in hours.
- s_k is the thermal comfort slack variable.
- lambda is the comfort penalty weight.

Heating power is constrained:

```math
0\leq q_k\leq q_{max,k}
```

Temperature comfort is represented by soft constraints:

```math
T_{min}-s_k\leq T_{a,k}\leq T_{max}+s_k
```

The model is formulated using CVXPY and solved with OSQP as a convex
quadratic programme.

Only the first optimised heating action is applied. The optimisation
is repeated at the next control interval.

## 8. Revised Simulation Configuration

| Parameter | Value |
|---|---|
| Plant and controller model | 2R2C |
| Simulation duration | 48 hours |
| Plant simulation interval | 1 minute |
| Thermostat control interval | 1 minute |
| MPC control interval | 15 minutes |
| MPC prediction horizon | 24 hours |
| Maximum requested heating power | 5 kW |
| Thermostat setpoint | 21°C |
| Evaluation comfort band | 20.5–21.5°C |
| MPC comfort margin | 0.1°C in the revised cases |
| Supply-water temperature | 35°C |
| Indoor sensor noise standard deviation | 0.2 K |
| Random seed | 2027 |
| Initial true indoor/envelope temperatures | 20°C / 15°C |

All five cases use the same plant, weather profile, actual electricity
tariff, initial conditions and sensor noise sequence.

Two thermostat cases distinguish raw measurement control from
Kalman-filtered measurement control.

The flat-price MPC uses an average electricity price of approximately
0.24792 EUR/kWh in its optimisation. Its actual operating cost is still
evaluated using the dynamic electricity tariff.

## 9. Closed-Loop Results

### Public illustrative dataset

| Controller | Electricity (kWh) | Cost (EUR) | Mean indoor (°C) | Comfort time (%) | Violation (K h) |
|---|---:|---:|---:|---:|---:|
| Raw thermostat | 48.4703 | 11.5586 | 20.9594 | 94.06 | 0.2358 |
| Filtered thermostat | 48.5570 | 11.5963 | 21.0017 | 91.84 | 0.1783 |
| Original MPC | 47.0988 | 11.1042 | 20.5744 | 52.50 | 0.6438 |
| MPC with margin | 47.4059 | 11.1928 | 20.6677 | 95.21 | 0.1609 |
| Flat-price MPC with margin | 47.1833 | 11.3041 | 20.5946 | 97.99 | 0.1499 |

![Temperature, heating schedule and tariff](results/review_illustrative/review_temperature_heating.png)

### Engineering interpretation

The original MPC operated close to the lower comfort boundary, making
it sensitive to small estimation and prediction errors.

Introducing a 0.1°C internal comfort margin improved time within the
evaluation comfort band from 52.5% to approximately 95.2%, with a
small increase in electricity cost.

The dynamic-price MPC achieved lower electricity cost than the
flat-price MPC despite consuming slightly more electrical energy.
This demonstrates the contribution of tariff-aware heating decisions
in the tested scenario.

The dynamic-price MPC also operated at a lower mean indoor temperature
than the filtered thermostat. Consequently, the overall cost difference
cannot be attributed solely to tariff-aware load shifting.

The terminal thermal states also differ between controllers, and the
comparison does not impose equal terminal stored thermal energy.

### Private catalogue-based comparison

The private dataset produced approximately 3.5% lower electricity
cost for MPC with margin compared with the filtered thermostat.

The dynamic-price MPC cost approximately 1% less than the
flat-price MPC with margin.

The private catalogue is not distributed with this repository.
The illustrative and catalogue-based results are kept separate.

## 10. Verification and Validation

The project follows a structured engineering verification approach.

| Verification area | Assessment |
|---|---|
| Governing energy balances | Verified numerically |
| Analytical equilibrium | Passed in tested cases |
| Temporal convergence | Expected numerical orders recovered |
| Exact ZOH | Verified against reference solutions |
| Thermal stability | Verified for tested parameters |
| Observability and controllability | Evaluated |
| Kalman statistical consistency | Assessed under matched-model assumptions |
| Parameter identification | Investigated with known synthetic parameters |
| Practical identifiability | Limitations observed for higher-order models |
| Heat pump performance interpolation | Numerically verified |
| Physical system validation | Pending |

### Independent closed-loop verification

The revised demonstrator includes four targeted independent checks.

| Check | Number passed |
|---|---:|
| Thermal energy balance and independently reconstructed state prediction | 5/5 |
| Heat pump capacity and electrical power consistency | 5/5 |
| Kalman estimation versus open-loop prediction | 5/5 |
| Independently formulated MPC optimisation | 1/1 |
| Total | 16/16 |

For the public illustrative dataset, the relative difference between
the original and independently condensed MPC objective functions was
approximately 1.0e-6.

The original 21 closed-loop logging and scenario consistency checks
are retained as historical verification results. They are not equivalent
to independent verification of the full physical model or controller.

Earlier failed or conditional tests remain documented in the
verification reports.

Detailed documentation:

- [Engineering decisions](docs/decisions.md)
- [Project tracker](docs/tracker.md)
- [Verification matrix](docs/vv_matrix.md)
- [Verification report](docs/vv_report.md)

## 11. Repository Structure

```text
building-thermal-digital-twin-and-mpc/
├── data/
│   └── illustrative_heat_pump.csv
├── docs/
├── examples/
│   ├── run_review_comparison.py
│   ├── verify_review_comparison.py
│   ├── plot_review_comparison.py
│   └── other verification scripts
├── results/
│   └── review_illustrative/
├── src/
│   ├── thermal/
│   ├── estimation/
│   ├── identification/
│   ├── heatpump/
│   └── control/
├── requirements.txt
├── pyproject.toml
└── README.md
```

## 12. Installation and Execution

Use a compatible Python 3.12 or newer environment.

```bash
git clone https://github.com/MechShahid/building-thermal-digital-twin-and-mpc.git

cd building-thermal-digital-twin-and-mpc

python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

Run the public illustrative demonstration:

```bash
export HEATPUMP_DATA_FILE=data/illustrative_heat_pump.csv

python -m examples.run_review_comparison \
    && python -m examples.verify_review_comparison \
    && python -m examples.plot_review_comparison
```

Generated outputs are saved in:

```text
results/review_illustrative/
```

The private catalogue file is optional. When available locally, it may
be selected explicitly using the `HEATPUMP_DATA_FILE` environment
variable. Without an explicit selection, the simulation uses the
private catalogue if present, otherwise the illustrative dataset.

Manufacturer-specific calibration and verification scripts require
the relevant original catalogue data.

## 13. Current Limitations

This project is a simulation-based digital twin prototype and does
not represent a deployed residential control product.

The principal limitations are:

- No live building telemetry or independent measured building data.
- Matched plant, estimator and controller models.
- Perfect outdoor-temperature and electricity-price forecasts.
- Synthetic sensor noise but no simulated plant process noise.
- Fixed supply-water temperature.
- Simplified direct heat input into the indoor thermal state.
- No solar or internal heat gains.
- Ideal modulation, including requests below the physical minimum
  heat pump capacity.
- No explicit compressor cycling, defrost, standby or start-up losses.
- One random seed for the revised controller comparison.
- No production embedded deployment or solver-failure fallback.
- No equal terminal-energy constraint in the controller comparison.

These limitations define the scope within which the numerical
results should be interpreted.

## 14. Future Development

- Independent benchmark or measured-data validation.
- Robustness assessment under model mismatch and forecast uncertainty.
- Online thermal parameter adaptation using field telemetry.
- Hydronic heating and realistic compressor operation.
- Hardware-aware control, safety and embedded implementation.

These extensions are deliberately outside the scope of the current
portfolio demonstrator.

## 15. Technical Skills Demonstrated

- First-principles thermal modelling.
- Reduced-order physical systems.
- Continuous and discrete state-space modelling.
- Numerical discretisation and convergence analysis.
- Kalman state estimation.
- Constrained nonlinear parameter identification.
- Heat pump performance interpolation.
- Convex optimisation and economic MPC.
- Python scientific programming.
- Engineering verification and technical documentation.

## Project Status

The simulation-based portfolio demonstrator is complete.

The earlier controller comparison was revised following an independent
technical review, addressing thermostat sampling, measurement
comparability, tariff-awareness interpretation, comfort margin,
independent verification and public reproducibility.

The project is an independent engineering portfolio contribution.
It is not affiliated with or developed on behalf of any heat pump
manufacturer.
