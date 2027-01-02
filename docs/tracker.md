
# Project Progress Tracker

## Building Thermal Digital Twin and Model Predictive Control
### For Residential Heat Pump Systems

## 1. Project Objective

Develop a physics-based building thermal digital twin
integrated with state estimation, parameter identification,
heat pump modelling and model predictive control.

The project emphasizes:

- Reduced-order thermal modelling.
- Numerical verification and validation.
- Kalman filtering and state estimation.
- Thermal parameter identification.
- Heat pump performance modelling.
- Electricity price-aware predictive control.
- Independent benchmark assessment.
- Reproducible scientific software development.

## 2. Project Roadmap

| Milestone | Description | Planned hours | Status |
|---|---|---:|---|
| M0 | Project setup | 2 | COMPLETE |
| M1 | Thermal models and verification | 4 | COMPLETE |
| M2 | State estimation and Kalman filtering | 7 | NEXT |
| M3 | Parameter identification | 3 | PENDING |
| M4 | Heat pump modelling | 7 | PENDING |
| M5 | Baseline controllers and MPC | 10 | PENDING |
| M6 | External benchmark and performance assessment | 6 | PENDING |

Total initial planned development time: 39 hours.

Actual development hours have not been recorded.

The planned hours are estimates and may be revised
as technical requirements become clearer.

## 3. M0: Project Setup

Status: COMPLETE for the working development environment.

- [x] Establish project directory.
- [x] Create Python virtual environment.
- [x] Install required Python packages.
- [x] Verify dependency imports.
- [x] Establish source code directory structure.
- [x] Establish documentation directory.
- [x] Establish examples directory.
- [x] Establish results directory.
- [x] Establish test directory structure.
- [x] Generate requirements.txt.
- [ ] Confirm Git initialization and repository configuration.
- [ ] Confirm .gitignore configuration.
- [ ] Finalize README.md.
- [ ] Select project license.

### Development environment

- WSL Ubuntu.
- Python virtual environment.
- Nano text editor.
- NumPy.
- SciPy.
- Pandas.
- Matplotlib.
- CVXPY.
- pytest.
- requests.

## 4. M1: Thermal Models and Verification

Status: COMPLETE for planned numerical verification.

### M1.1: 1R1C model

- [x] Derive governing energy balance.
- [x] Derive analytical solution.
- [x] Implement thermal resistance and capacitance.
- [x] Implement steady-state solution.
- [x] Implement state-space representation.
- [x] Implement Forward Euler.
- [x] Implement Crank-Nicolson.
- [x] Implement exact ZOH.
- [x] Verify against analytical solution.
- [x] Verify temporal convergence.
- [x] Verify energy conservation.
- [x] Verify thermal stability.
- [x] Verify physical limiting cases.

### M1.2: General state-space discretization

- [x] Derive augmented matrix exponential formulation.
- [x] Implement general ZOH discretization.
- [x] Verify analytical discrete matrices.
- [x] Verify single-step prediction.
- [x] Verify long-duration prediction.
- [x] Verify singular state matrix handling.
- [x] Verify multiple coupled thermal states.

### M1.3: 2R2C model

- [x] Define indoor and envelope thermal states.
- [x] Derive coupled energy balances.
- [x] Implement state-space representation.
- [x] Implement steady-state solution.
- [x] Implement numerical integration methods.
- [x] Verify against independent numerical reference.
- [x] Verify energy conservation.
- [x] Verify temporal convergence.
- [x] Investigate initial Euler convergence failure.
- [x] Establish asymptotic convergence region.
- [x] Verify thermal stability.
- [x] Verify physical limiting cases.

### M1.4: 4R3C model

- [x] Define indoor, envelope and floor thermal states.
- [x] Include direct indoor-to-outdoor heat loss.
- [x] Introduce floor heating input.
- [x] Derive three coupled energy balances.
- [x] Implement state-space representation.
- [x] Implement steady-state solution.
- [x] Implement numerical integration methods.
- [x] Investigate initial reference solver failure.
- [x] Verify against analytical eigenvalue solution.
- [x] Refine independent DOP853 reference.
- [x] Verify energy conservation.
- [x] Verify temporal convergence.
- [x] Verify thermal stability.
- [x] Verify physical limiting cases.

### M1.5: Sampling interval sensitivity

- [x] Define synthetic outdoor temperature profile.
- [x] Define aligned heating schedule.
- [x] Verify one-minute reference against ten-second reference.
- [x] Investigate multiple sampling intervals.
- [x] Verify 15-minute aligned-input sampling.
- [x] Define nonaligned heating transitions.
- [x] Investigate asynchronous input sampling.
- [x] Quantify temperature prediction errors.
- [x] Quantify heating energy discrepancies.
- [x] Identify 15-minute failure for 2R2C.
- [x] Verify five-minute sampling for all three models.
- [x] Propose multirate estimation and control architecture.

### M1.6: Documentation

- [x] Generate verification CSV files.
- [x] Generate verification figures.
- [x] Review numerical results.
- [x] Document failed tests and corrective actions.
- [x] Complete M1 verification report.
- [x] Update master verification matrix.
- [x] Update project tracker.
- [ ] Consolidate theory, assumptions and decision documentation.
- [ ] Convert verification scripts into automated regression tests.

### M1 verification summary

| Requirement | Status |
|---|---|
| V01: Exact ZOH accuracy | PASS |
| V02: Steady-state equilibrium | PASS |
| V03: Energy conservation | PASS |
| V04: Forward Euler convergence | PASS |
| V05: Crank-Nicolson convergence | PASS |
| V06: Thermal stability | PASS |
| V07a: Aligned sampling at 15 min | PASS |
| V07b: Nonaligned sampling at 15 min | PARTIAL |
| V07b: Nonaligned sampling at 5 min | PASS |
| V08: Physical limiting cases | PASS |

The 15-minute nonaligned sampling failure is retained
in the verification documentation.

### M1 principal engineering decisions

1. Retain all three thermal model configurations
   until parameter identification and benchmark assessment.

2. Use exact ZOH discretization for subsequent
   state estimation and predictive control.

3. Adopt a provisional five-minute thermal state
   and Kalman filter update interval.

4. Retain a provisional fifteen-minute MPC control
   interval and twenty-four-hour prediction horizon.

5. Verify the multirate architecture during
   closed-loop controller development.

6. Do not claim physical validation based solely
   on synthetic numerical verification.

## 5. M2: State Estimation and Kalman Filtering

Status: NEXT.

### M2.1: State-space system analysis

- [ ] Review continuous and discrete state-space models.
- [ ] Define measured and unmeasured thermal states.
- [ ] Construct observability matrices.
- [ ] Evaluate observability rank.
- [ ] Evaluate observability conditioning.
- [ ] Construct controllability matrices.
- [ ] Evaluate controllability rank.
- [ ] Evaluate controllability conditioning.
- [ ] Interpret results for all three thermal models.

### M2.2: Kalman filter formulation

- [ ] Define stochastic state-space model.
- [ ] Define process noise.
- [ ] Define measurement noise.
- [ ] Define initial state estimate.
- [ ] Define initial covariance.
- [ ] Derive state prediction equation.
- [ ] Derive covariance prediction equation.
- [ ] Derive measurement innovation.
- [ ] Derive innovation covariance.
- [ ] Derive Kalman gain.
- [ ] Derive state update equation.
- [ ] Implement Joseph covariance update.

### M2.3: Kalman filter implementation

- [ ] Implement reusable linear Kalman filter.
- [ ] Validate matrix dimensions.
- [ ] Avoid explicit matrix inversion where possible.
- [ ] Verify covariance symmetry.
- [ ] Verify positive semidefinite covariance.
- [ ] Implement prediction and correction methods.

### M2.4: Synthetic state estimation

- [ ] Generate ground-truth thermal trajectories.
- [ ] Generate synthetic temperature measurements.
- [ ] Introduce initial state estimation errors.
- [ ] Verify noise-free state recovery.
- [ ] Introduce process and measurement noise.
- [ ] Compare open-loop and Kalman filter predictions.
- [ ] Estimate unmeasured envelope temperature.
- [ ] Estimate unmeasured floor temperature.
- [ ] Quantify state estimation RMSE.

### M2.5: Statistical consistency

- [ ] Calculate normalized innovation squared (NIS).
- [ ] Calculate normalized estimation error squared (NEES).
- [ ] Establish chi-square confidence bounds.
- [ ] Perform repeated stochastic simulations.
- [ ] Assess covariance consistency.
- [ ] Investigate sensitivity to noise assumptions.

### M2.6: Documentation

- [ ] Generate state estimation figures.
- [ ] Generate verification CSV files.
- [ ] Complete V09-V12 verification.
- [ ] Update verification report.
- [ ] Update master verification matrix.
- [ ] Update project tracker.

## 6. M3: Parameter Identification

Status: PENDING.

- [ ] Define parameter estimation objective.
- [ ] Establish positive parameter constraints.
- [ ] Generate synthetic identification data.
- [ ] Recover identifiable thermal parameters.
- [ ] Investigate parameter sensitivity.
- [ ] Investigate parameter correlations.
- [ ] Quantify parameter uncertainty.
- [ ] Assess practical identifiability.
- [ ] Perform held-out prediction.
- [ ] Compare thermal model complexity.
- [ ] Complete V13-V15 verification.

## 7. M4: Heat Pump Modelling

Status: PENDING.

- [ ] Review heat pump operating principles.
- [ ] Establish thermal capacity model.
- [ ] Establish COP model.
- [ ] Include outdoor temperature dependence.
- [ ] Include supply temperature dependence.
- [ ] Calculate electrical power consumption.
- [ ] Account for auxiliary electrical consumption.
- [ ] Implement operating constraints.
- [ ] Verify actuator mapping.
- [ ] Complete V16-V19 verification.

## 8. M5: Baseline Controllers and MPC

Status: PENDING.

- [ ] Implement hysteresis controller.
- [ ] Implement price-aware rule-based controller.
- [ ] Integrate benchmark PI controller where available.
- [ ] Derive MPC prediction formulation.
- [ ] Define electricity cost objective.
- [ ] Define comfort constraints.
- [ ] Define heat pump capacity constraints.
- [ ] Define actuator variation penalties.
- [ ] Implement soft comfort constraints.
- [ ] Address terminal thermal energy.
- [ ] Implement optimization using CVXPY.
- [ ] Verify optimization results.
- [ ] Implement receding horizon control.
- [ ] Integrate Kalman filter state estimates.
- [ ] Verify multirate operation.
- [ ] Assess computational performance.
- [ ] Complete V20-V23 verification.

## 9. M6: External Benchmark and Performance Assessment

Status: PENDING.

Primary benchmark candidate:

IBPSA BOPTEST bestest_hydronic_heat_pump.

- [ ] Confirm benchmark suitability and availability.
- [ ] Establish independent benchmark plant.
- [ ] Inspect available measurements and control inputs.
- [ ] Verify temperature measurement definitions.
- [ ] Verify actuator mapping.
- [ ] Establish consistent operating scenarios.
- [ ] Identify reduced-order model parameters.
- [ ] Compare held-out temperature predictions.
- [ ] Evaluate baseline controllers.
- [ ] Evaluate MPC controller.
- [ ] Compare thermal comfort.
- [ ] Compare electricity cost.
- [ ] Compare electrical energy consumption.
- [ ] Compare thermal energy delivery.
- [ ] Compare peak electrical demand.
- [ ] Compare heat pump runtime.
- [ ] Evaluate terminal thermal energy.
- [ ] Assess robustness to disturbances and uncertainty.
- [ ] Complete B01-B06 benchmark assessment.

## 10. Deferred Project Extensions

### Physical validation

- [ ] Investigate ThermBuild dataset suitability.
- [ ] Confirm dataset licensing.
- [ ] Assess measurement quality.
- [ ] Perform measured-data parameter identification.
- [ ] Perform independent physical validation.
- [ ] Complete P01 assessment.

### Interview preparation

- [ ] Review thermal network derivations.
- [ ] Reimplement numerical methods independently.
- [ ] Review state-space modelling.
- [ ] Review Kalman filter derivation.
- [ ] Review parameter identification.
- [ ] Review MPC optimization formulation.
- [ ] Practice technical explanations.
- [ ] Prepare project demonstration.

Interview exercises are deferred until the initial
portfolio implementation is complete.

## 11. Current Technical Configuration

| Parameter | Value |
|---|---|
| Thermal models | 1R1C, 2R2C, 4R3C |
| Final model selection | Pending |
| State discretization | Exact ZOH |
| State update interval | 300 s, provisional |
| Kalman filter update | 300 s, provisional |
| MPC control interval | 900 s, provisional |
| MPC prediction horizon | 24 h, provisional |
| MPC control intervals | 96 |
| External benchmark | BOPTEST candidate |
| Physical validation | Pending |

## 12. Current Limitations

- Thermal parameters remain illustrative.
- No final thermal model has been selected.
- Solar and internal heat gains are not yet represented.
- Heat pump performance model is not implemented.
- State estimation is not implemented.
- Parameter identification is not implemented.
- Closed-loop MPC is not implemented.
- Multirate operation is not yet verified.
- External benchmark validation is pending.
- Physical validation is pending.
- Automated regression tests remain incomplete.
- Git repository configuration requires confirmation.

## 13. Immediate Next Task

M2.1: Observability and controllability analysis.

Determine whether the internal thermal states can be
inferred from indoor temperature measurements and
whether the heating input can influence all thermal
states.

Use the existing verified thermal models.

Do not modify thermal model equations without
documented technical justification.



---

# M2 Completion Update

Status: CORE COMPLETE

## M2.1 System Analysis

- [x] Observability matrix
- [x] Controllability matrix
- [x] Rank verification
- [x] Singular value analysis
- [x] Conditioning analysis
- [x] Sampling interval comparison

## M2.2 Kalman Filter Theory

- [x] Stochastic state-space formulation
- [x] Process and measurement noise
- [x] Initial state covariance
- [x] State prediction
- [x] Covariance prediction
- [x] Innovation and innovation covariance
- [x] Kalman gain
- [x] State correction
- [x] Joseph-form covariance correction

## M2.3 Kalman Filter Implementation

- [x] Reusable linear Kalman filter
- [x] Matrix dimension validation
- [x] Covariance validation
- [x] Linear solve without explicit inverse
- [x] Analytical verification
- [x] Numerical covariance verification
- [x] Invalid input verification

## M2.4 Synthetic State Estimation

- [x] Synthetic ground-truth generation
- [x] Noise-free state recovery
- [x] Noisy state estimation
- [x] Open-loop comparison
- [x] Hidden-state estimation
- [x] RMSE evaluation
- [x] Estimation error plots
- [x] Investigation of envelope estimation failure

## M2.5 Statistical Verification

- [x] NIS calculation
- [x] NEES calculation
- [x] Chi-square confidence bounds
- [x] Monte Carlo simulations
- [x] Ensemble RMSE evaluation
- [x] Marginal uncertainty coverage
- [x] Predicted versus empirical uncertainty
- [x] Statistical consistency assessment

Deferred:

- [ ] Fixed-initial-error Monte Carlo analysis
- [ ] Q, R and P0 sensitivity analysis
- [ ] Innovation whiteness testing
- [ ] Improved hidden-state initialization
- [ ] Parameter mismatch robustness

## M2.6 Documentation

- [x] Verification results exported
- [x] Verification plots generated
- [x] Verification report updated
- [x] Verification matrix updated
- [x] Limitations documented
- [x] Project tracker updated

## M2 Verification Summary

| ID | Status |
|---|---|
| V09 | PASSED |
| V10 | FAILED (5/6 states passed) |
| V11 | PASSED |
| V12 | PROVISIONALLY SUPPORTED |

Total Monte Carlo simulations: 600.

Total Monte Carlo prediction-correction cycles:
1,209,600.

M2 core implementation is complete.

Deferred investigations will be revisited only
if required by subsequent integrated modelling
or MPC performance.

---

# M3: Parameter Identification

Status: NEXT MILESTONE

Estimated working time: 3-4 hours.

## M3.1 Mathematical Formulation

- [ ] Define unknown thermal parameters
- [ ] Formulate inverse modelling problem
- [ ] Define least-squares objective function
- [ ] Define physically meaningful parameter bounds
- [ ] Address parameter scaling
- [ ] Define training and validation datasets

## M3.2 Synthetic Dataset Generation

- [ ] Generate known ground-truth parameters
- [ ] Generate outdoor temperature histories
- [ ] Generate heating input histories
- [ ] Generate indoor temperature measurements
- [ ] Include sufficient input excitation
- [ ] Generate noise-free dataset
- [ ] Generate noisy dataset

## M3.3 Parameter Identification Implementation

- [ ] Implement reusable parameter estimator
- [ ] Use scipy.optimize.least_squares
- [ ] Apply physical parameter constraints
- [ ] Estimate 1R1C parameters
- [ ] Estimate 2R2C parameters
- [ ] Estimate 4R3C parameters
- [ ] Handle unknown initial thermal states

## M3.4 Verification and Identifiability

- [ ] V13: Noise-free parameter recovery
- [ ] V14: Parameter identifiability
- [ ] Evaluate sensitivity Jacobian
- [ ] Evaluate singular values and conditioning
- [ ] Estimate parameter uncertainty where justified
- [ ] Evaluate sensitivity to initial parameter guesses
- [ ] Evaluate noisy parameter identification

## M3.5 Model Selection

- [ ] V15: Held-out temperature prediction
- [ ] Compare training RMSE
- [ ] Compare validation RMSE
- [ ] Compare parameter identifiability
- [ ] Compare model complexity
- [ ] Compare computational requirements
- [ ] Select suitable model for MPC
- [ ] Document model selection justification

## M3.6 Documentation

- [ ] Export identified parameters
- [ ] Export verification results
- [ ] Generate temperature comparison plots
- [ ] Generate parameter comparison plots
- [ ] Update verification report
- [ ] Update verification matrix
- [ ] Document assumptions and limitations
- [ ] Update project tracker

## M3 Completion Criteria

- Reusable parameter identification implementation.
- Noise-free parameter recovery evaluated.
- Parameter identifiability assessed.
- Held-out prediction performance evaluated.
- Thermal model selection justified.
- Verification failures and limitations documented.

Original acceptance criteria remain unchanged.

Synthetic verification does not constitute
physical building validation.

Next milestone after M3: M4 Heat Pump Modelling.


---

# M3 Completion: Parameter Identification and Model Selection

## Milestone Status

M3: COMPLETE WITH DOCUMENTED LIMITATIONS

## Completed Tasks

| Task ID | Description | Status |
|---|---|---|
| M3.1 | Mathematical formulation of parameter identification | COMPLETE |
| M3.2 | Synthetic dataset generation and verification | COMPLETE |
| M3.3 | Constrained nonlinear least-squares parameter estimator | COMPLETE |
| M3.4 | Noise-free recovery and practical identifiability | COMPLETE |
| M3.5 | Common-plant thermal model selection | COMPLETE |
| M3.6 | Verification and engineering documentation | COMPLETE |

## Implemented Source Files

- src/identification/synthetic_data.py
- src/identification/parameter_estimator.py

## Verification Scripts

- examples/verify_identification_data.py
- examples/verify_parameter_recovery.py
- examples/verify_parameter_identifiability.py
- examples/verify_model_selection.py

## Verification Status

| Test ID | Description | Status |
|---|---|---|
| V13 | Noise-free parameter recovery | PASSED |
| V14 | Practical parameter identifiability | COMPLETED WITH LIMITATIONS |
| V15 | Common-plant model selection | COMPLETED - PROVISIONAL |

## Key Numerical Results

| Metric | 1R1C | 2R2C | 4R3C |
|---|---:|---:|---:|
| V14 maximum parameter error (%) | 0.121 | 0.479 | 53.739 |
| V14 maximum multistart spread (%) | 4.256e-7 | 1.426e-6 | 195.479 |
| V15 validation RMSE (K) | 0.128420 | 0.123472 | 0.010086 |
| V15 Jacobian condition number | 6.759 | 584965.5 | 983.477 |

## Selected Thermal Model Roles

| Model | Role |
|---|---|
| 4R3C | Primary MPC candidate |
| 1R1C | Reduced-order baseline |
| 2R2C | Secondary comparison model |

Model selection remains provisional until independent
BOPTEST benchmark evaluation.

## Outstanding Limitations

- Practical parameter uncertainty in 4R3C.
- Potential parameter compensation and non-unique solutions.
- Weakly observable state combinations in 4R3C.
- Structural mismatch in 2R2C for the floor-heated plant.
- Local rather than global identifiability assessment.
- Single measurement noise realization.
- Synthetic reference plant favors 4R3C.
- Independent benchmark validation pending.
- Physical residential building validation pending.

Previous M1 and M2 verification limitations remain open.

## Documentation

- docs/vv_report.md: M3 results documented.
- docs/vv_matrix.md: V13-V15 assessments documented.
- docs/decisions.md: M3 engineering decisions documented.
- docs/tracker.md: M3 completion documented.

## M3 Closure Decision

No further M3 numerical investigations are required
before proceeding to M4.

Deferred identifiability investigations remain available
for future development.

Parameter uncertainty must be considered during
subsequent controller robustness assessment.

---

# M4: Heat Pump Modelling

## Milestone Status

M4: READY TO START

## Objective

Develop a computationally efficient heat pump model
that connects electrical energy consumption, operating
conditions and delivered thermal power.

The model will provide the interface between the
building thermal model and the subsequent MPC controller.

## Implementation Plan

| Task ID | Description | Status |
|---|---|---|
| M4.1 | Heat pump physics and mathematical formulation | PENDING |
| M4.2 | Outdoor and supply temperature dependent COP model | PENDING |
| M4.3 | Heating capacity and operational constraints | PENDING |
| M4.4 | Electrical power, auxiliary consumption and energy accounting | PENDING |
| M4.5 | Actuator mapping and thermal model integration | PENDING |
| M4.6 | V16-V19 verification | PENDING |
| M4.7 | Documentation and milestone closure | PENDING |

## Physical Quantities

| Quantity | Symbol | Unit |
|---|---|---|
| Outdoor temperature | T_outdoor | deg C |
| Supply water temperature | T_supply | deg C |
| Delivered thermal power | Q_heating | W |
| Electrical input power | P_electrical | W |
| Auxiliary electrical power | P_aux | W |
| Maximum heating capacity | Q_max | W |
| Coefficient of performance | COP | Dimensionless |
| Electrical energy consumption | E_electrical | kWh |
| Delivered thermal energy | E_thermal | kWh |

## Planned Verification

| Test ID | Description | Acceptance basis | Status |
|---|---|---|---|
| V16 | Heat pump energy accounting | Normalized energy error <= 1e-6 | PENDING |
| V17 | COP model accuracy | Provisional deviation <= 10% against suitable reference data | PENDING |
| V18 | Operational constraints | No violations of implemented operating limits | PENDING |
| V19 | Actuator mapping | Consistency with the selected actuator interface and reference operating conditions | PENDING |

V17 and V19 require suitable reference evidence.

Synthetic consistency checks alone will not establish
real heat pump performance accuracy.

## Integration Requirements

- Primary thermal model: 4R3C.
- Reduced-order baseline: 1R1C.
- Thermal simulation interval: 300 seconds.
- Kalman filter interval: 300 seconds.
- Provisional MPC control interval: 900 seconds.
- Provisional MPC prediction horizon: 24 hours.
- Consistent thermal and electrical power definitions.
- Explicit auxiliary electricity accounting.
- Physically admissible operating conditions.
- Compatibility with subsequent BOPTEST integration.

## Estimated Remaining M4 Duration

Approximately 2.5-3.5 hours for the simplified core
implementation, verification and documentation.

Additional time may be required for reference data
assessment and independent actuator mapping.

The original verification requirements remain unchanged.

---

# Final Overall Project Status — 2027-01-02

| Milestone | Description | Status |
|---|---|---|
| M0 | Project environment and structure | CORE COMPLETE |
| M1 | Building thermal models | COMPLETE WITH LIMITATIONS |
| M2 | Kalman filter and state estimation | COMPLETE WITH LIMITATIONS |
| M3 | Parameter identification and model selection | COMPLETE WITH LIMITATIONS |
| M4 | Heat pump modelling | DEMONSTRATOR COMPLETE - PARTIAL VALIDATION |
| M5 | Model predictive control | DEMONSTRATOR COMPLETE |
| M6 | Independent BOPTEST benchmarking | FUTURE WORK |
| M7 | Extended development and physical validation | FUTURE WORK |

## Independent review corrections

- Fairer thermostat comparison completed.
- MPC comfort-margin investigation completed.
- Flat-price MPC comparison completed.
- Sixteen targeted independent checks passed.
- Illustrative public performance dataset implemented.
- Updated comparison figures generated.

## Completion decision

The simulation-based portfolio demonstrator is complete.

The original extended verification requirements have not all been
satisfied. Their remaining limitations are retained in the
verification matrix.

Further development is outside the present demonstrator scope.
