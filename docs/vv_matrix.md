
# Master Verification and Validation Matrix

## Building Thermal Digital Twin and Model Predictive Control

## 1. Purpose

This document defines the verification and validation
requirements for the thermal digital twin, state estimator,
parameter identification framework, heat pump model and
model predictive controller.

Verification establishes whether the mathematical models
and numerical algorithms are implemented correctly.

Validation establishes whether the models adequately
represent the intended physical system.

Passing numerical verification does not imply physical
validation.

## 2. Status Definitions

- PASS: Acceptance criterion satisfied.
- FAIL: Acceptance criterion not satisfied.
- PENDING: Verification not yet performed.
- PARTIAL: Criterion satisfied for only some configurations.
- PROVISIONAL: Acceptance criterion requires further justification.

## 3. Thermal Model Verification (M1)

| ID | Verification | Acceptance criterion | 1R1C | 2R2C | 4R3C |
|---|---|---|---|---|---|
| V01 | Exact ZOH accuracy | Maximum error <= 1e-8 K | PASS | PASS | PASS |
| V02 | Steady-state equilibrium | Error <= 1e-6 K | PASS | PASS | PASS |
| V03 | Energy conservation | Relative imbalance <= 1e-6 | PASS | PASS | PASS |
| V04 | Forward Euler convergence | Order 0.9-1.1 | PASS | PASS | PASS |
| V05 | Crank-Nicolson convergence | Order 1.8-2.2 | PASS | PASS | PASS |
| V06 | Thermal stability | Negative real continuous eigenvalues and discrete eigenvalues inside unit circle | PASS | PASS | PASS |
| V07a | Aligned sampling, 15 min | Indoor RMSE <= 0.1 K | PASS | PASS | PASS |
| V07b | Nonaligned sampling, 15 min | Indoor RMSE <= 0.1 K | PASS | FAIL | PASS |
| V07b | Nonaligned sampling, 5 min | Indoor RMSE <= 0.1 K | PASS | PASS | PASS |
| V08 | Physical limiting cases | All prescribed cases satisfied | PASS | PASS | PASS |

### Verification evidence

| ID | Verification script |
|---|---|
| V01 | examples/verify_1r1c.py |
| V01 | examples/verify_discretization.py |
| V02, V03, V06, V08 | examples/verify_1r1c_physics.py |
| V04, V05 | examples/verify_temporal_convergence.py |
| V01-V06, V08 | examples/verify_2r2c.py |
| V01-V06, V08 | examples/verify_4r3c.py |
| V07a | examples/verify_sampling_interval.py |
| V07b | examples/verify_sampling_nonaligned.py |

Detailed numerical results and investigations are
documented in docs/vv_report.md.

## 4. State Estimation Verification (M2)

| ID | Verification | Acceptance criterion | Status |
|---|---|---|---|
| V09 | Noise-free state recovery | Maximum state estimation error <= 1e-6 K after convergence | PENDING |
| V10 | Noisy state estimation | Lower RMSE than open-loop prediction | PENDING |
| V11 | Observability | Full observability rank for the selected state model | PENDING |
| V12 | Statistical consistency | NIS and NEES assessed against 95% chi-square confidence bounds | PENDING |

Additional diagnostic checks:

- Correct Kalman prediction equations.
- Correct measurement update equations.
- Symmetric covariance matrices.
- Positive semidefinite covariance matrices.
- Sensitivity to initial state uncertainty.
- Sensitivity to process noise covariance.
- Sensitivity to measurement noise covariance.
- Controllability rank and numerical conditioning.
- Observability matrix numerical conditioning.

The state estimation tests will initially use synthetic
measurements with known ground-truth states.

Statistical consistency tests require repeated stochastic
realizations and correctly specified noise assumptions.

## 5. Parameter Identification Verification

| ID | Verification | Acceptance criterion | Status |
|---|---|---|---|
| V13 | Synthetic parameter recovery | Relative error <= 5% for identifiable parameters in noise-free tests | PENDING |
| V14 | Identifiability and uncertainty | Sensitivity, parameter correlations and uncertainty quantified | PENDING |
| V15 | Held-out prediction | Prediction performance evaluated on independent data | PENDING |

Additional diagnostic checks:

- Positive thermal resistance and capacitance constraints.
- Sensitivity to initial parameter guesses.
- Optimization convergence.
- Parameter correlation.
- Practical identifiability.
- Residual analysis.
- Training and validation data separation.
- Model complexity versus predictive accuracy.

A successful optimizer termination does not necessarily
imply physically meaningful or identifiable parameters.

## 6. Heat Pump Model Verification

| ID | Verification | Acceptance criterion | Status |
|---|---|---|---|
| V16 | Heat pump energy balance | Relative energy imbalance <= 1e-6 | PARTIAL |
| V17 | COP prediction | Relative error <= 10% against suitable reference data; provisional | PARTIAL |
| V18 | Operating limits | All prescribed capacity and operating constraints satisfied | PARTIAL |
| V19 | Actuator mapping | Verified mapping between controller commands and plant inputs; quantitative tolerance TBD | PARTIAL |

Additional diagnostic checks:

- Outdoor temperature dependence.
- Supply temperature dependence.
- Thermal output capacity.
- Electrical power consumption.
- Coefficient of performance.
- Auxiliary electrical consumption.
- Minimum and maximum operating limits.
- Part-load operation where supported by reference data.

Thermal energy and electrical energy must be reported
separately.

## 7. Model Predictive Control Verification

| ID | Verification | Acceptance criterion | Status |
|---|---|---|---|
| V20 | Optimization objective | Relative objective error <= 0.1% against independent reference for a tractable test case | PASS - TESTED CASE |
| V21 | Hard constraints | No violations beyond documented numerical solver tolerances | PARTIAL |
| V22 | Electricity cost calculation | Relative error <= 1e-6 | PASS - LOG CONSISTENCY |
| V23 | Computational performance | 99th percentile solution time <= 9 s; provisional | NOT ASSESSED |

Additional diagnostic checks:

- Correct prediction model.
- Correct initial state propagation.
- Heating capacity constraints.
- Indoor temperature comfort constraints.
- Soft constraint penalties.
- Electricity price integration.
- Actuator variation penalties.
- Optimization feasibility.
- Solver failure handling.
- Terminal thermal energy treatment.
- Multirate state estimation and control.

## 8. External Benchmark Assessment

The primary external benchmark candidate is the
IBPSA BOPTEST bestest_hydronic_heat_pump test case.

The benchmark plant must remain independent of the
reduced-order thermal prediction model.

| ID | Assessment | Acceptance criterion | Status |
|---|---|---|---|
| B01 | Temperature prediction | 24-hour RMSE <= 0.5 K; provisional | PENDING |
| B02 | Thermal comfort | Comparable comfort performance across controllers | PENDING |
| B03 | Electricity cost | Quantify cost and compare under consistent conditions | PENDING |
| B04 | Energy consumption | Quantify thermal and electrical energy separately | PENDING |
| B05 | Robustness | Assess disturbances, uncertainty and forecast errors | PENDING |
| B06 | Terminal thermal energy | Comparable terminal stored energy or documented correction | PENDING |

Controller comparison will consider:

- Hysteresis-based control.
- Benchmark built-in PI control, subject to availability.
- Price-aware rule-based control.
- Model predictive control.

Performance indicators will include:

- Electricity cost.
- Electrical energy consumption.
- Thermal energy delivery.
- Comfort violations.
- Peak electrical demand.
- Heat pump runtime.
- Computational performance.

No arbitrary minimum energy or cost saving is prescribed.

All controller comparisons must use consistent boundary
conditions, evaluation periods and comfort requirements.

## 9. Physical Validation

| ID | Assessment | Acceptance criterion | Status |
|---|---|---|---|
| P01 | Measured building data validation | Criteria established following dataset quality and suitability assessment | PENDING |

Physical validation requires:

- Suitable measured building data.
- Verified measurement units.
- Timestamp synchronization.
- Data quality assessment.
- Missing data treatment.
- Sensor uncertainty assessment.
- Independent validation periods.
- Appropriate parameter identification.
- Documentation of dataset licensing.

ThermBuild is a candidate dataset for future assessment.

The current project does not claim physical validation
against measured residential building data.

## 10. Sampling Interval Decision

The initially proposed 15-minute sampling interval
satisfies the aligned heating verification for all
three thermal models.

However, the supplementary nonaligned heating study
identifies a failure for the 2R2C model.

| Model | RMSE at 5 min (K) | RMSE at 15 min (K) |
|---|---:|---:|
| 1R1C | 0.028193 | 0.098544 |
| 2R2C | 0.057046 | 0.218707 |
| 4R3C | 0.024205 | 0.090565 |

The results are relative to the refined ten-second
reference solution.

The prescribed RMSE tolerance remains 0.1 K.

Five minutes is the largest tested interval satisfying
the tolerance for all three models under both tested
heating scenarios.

The proposed configuration is:

| Parameter | Value |
|---|---|
| Thermal state update | 300 s |
| Kalman filter update | 300 s |
| MPC control interval | 900 s |
| Prediction horizon | 24 h |
| MPC control intervals | 96 |
| Discretization | Exact ZOH |

The multirate architecture remains provisional until
closed-loop verification is completed.

## 11. Verification Traceability

| Milestone | Verification IDs | Status |
|---|---|---|
| Thermal models | V01-V08 | Completed for tested cases, with documented sampling limitation |
| State estimation | V09-V12 | PENDING |
| Parameter identification | V13-V15 | PENDING |
| Heat pump model | V16-V19 | PARTIAL |
| Model predictive control | V20-V23 | ASSESSED WITH LIMITATIONS |
| External benchmark | B01-B06 | PENDING |
| Physical validation | P01 | PENDING |

## 12. Verification Policy

Failed verification results must be retained and
investigated.

Acceptance criteria must not be relaxed solely to
obtain passing results.

Any modification to the verification methodology,
acceptance criteria or model assumptions must be
documented and justified.

Verification results apply only to the investigated
model configurations and operating conditions.

Model selection must consider predictive accuracy,
identifiability, computational cost and intended use.

External benchmark performance and physical validation
must be reported separately from numerical verification.



---

# M2 Verification Status Update

## 1. Verification Matrix

| ID | Verification | Acceptance criterion | Result | Status |
|---|---|---|---|---|
| V09 | Noise-free state recovery | Maximum final error <= 1e-6 K after convergence | All three models recovered | PASSED |
| V10 | Noisy state estimation | Lower RMSE than open-loop prediction | 5 of 6 states improved | FAILED |
| V11 | System observability | Observability rank equals number of states | Full rank for all models at 5 and 15 min | PASSED |
| V12 | Statistical consistency | NIS and NEES evaluated against 95% chi-square bounds | Favorable statistical evidence; four predefined ANEES excursions | PROVISIONALLY SUPPORTED |

## 2. Supplementary Verification

| Test | Result | Status |
|---|---|---|
| Kalman filter analytical verification | 10/10 checks passed; maximum error 1.11e-16 | PASSED |
| Covariance symmetry | Maximum symmetry error = 0 | PASSED |
| Covariance positive semidefiniteness | Minimum eigenvalue = 0.04282005 | PASSED |
| Invalid input handling | 7/7 checks passed | PASSED |
| System controllability | Full rank for all models at 5 and 15 min | PASSED |
| Monte Carlo ensemble RMSE | All six thermal states improved | SUPPORTED |
| Marginal uncertainty coverage | 94.78% to 95.02% | SUPPORTED |

## 3. V10 Failure Record

Model: 4R3C.

State: Envelope temperature.

Open-loop RMSE: 0.247354 K.

Kalman filter RMSE: 0.317632 K.

RMSE improvement: -28.41%.

The failure is dominated by the initial estimation
transient. The exact cause has not been isolated.

The original V10 acceptance criterion and failure
status are retained.

The supplementary Monte Carlo investigation with
random initial errors demonstrated a 46.86%
ensemble RMSE improvement for the envelope state.

The Kalman filter improved envelope RMSE in
158 of 200 trials.

This supplementary result does not replace V10
because the initialization assumptions differ.

## 4. V12 Statistical Consistency Record

Monte Carlo configuration:

- 200 independent trials per model.
- 600 simulations in total.
- 1,209,600 prediction-correction cycles.
- Matched Gaussian initial, process and measurement
  uncertainty assumptions.

| Model | Mean ANIS | Mean ANEES | ANIS coverage (%) | ANEES coverage (%) |
|---|---:|---:|---:|---:|
| 1R1C | 0.998984 | 0.999554 | 94.44 | 94.54 |
| 2R2C | 0.999055 | 1.996740 | 94.49 | 93.75 |
| 4R3C | 0.995942 | 3.016077 | 94.69 | 93.65 |

Predefined pointwise evaluations:

- ANIS: 15/15 inside confidence bounds.
- ANEES: 11/15 inside confidence bounds.

The results provide strong evidence of statistical
consistency under the synthetic assumptions.

A formal aggregate rejection criterion was not
specified before execution.

Therefore, V12 is provisionally supported rather
than formally passed.

## 5. Deferred Verification Activities

| Activity | Status |
|---|---|
| Fixed-initial-error Monte Carlo investigation | DEFERRED |
| Q, R and P0 sensitivity analysis | DEFERRED |
| Innovation whiteness testing | DEFERRED |
| Improved hidden-state initialization | DEFERRED |
| Estimator robustness to parameter mismatch | DEFERRED |

Deferred activities may be revisited if required
by integrated model prediction or MPC performance.

## 6. Engineering Decisions

- Thermal model time step: 300 s.
- Kalman filter time step: 300 s.
- Provisional MPC interval: 900 s.
- Original verification criteria retained.
- No arbitrary Kalman filter parameter tuning.
- Final thermal model selection deferred to M3.

M2 core implementation and essential verification
are complete.

Physical validation remains pending.

Next milestone: M3 Parameter Identification.


---

## M3 Verification Results: Parameter Identification

| Test ID | Verification objective | Acceptance basis | Observed results | Final status |
|---|---|---|---|---|
| V13 | Noise-free parameter recovery | Parameter error <= 5%; simulation consistency <= 1e-8 K | All 13 parameters recovered to near numerical precision; all three models have full numerical Jacobian rank | PASSED |
| V14 | Practical parameter identifiability | Assess uncertainty, multistart consistency, conditioning and prediction accuracy | 1R1C and 2R2C demonstrate reliable recovery; 4R3C exhibits substantial parameter uncertainty and initialization sensitivity | COMPLETED WITH LIMITATIONS |
| V15 | Common-plant model selection | Compare held-out prediction accuracy, identifiability, complexity and computational cost | 4R3C achieves lowest validation RMSE, AIC and BIC; 1R1C provides a robust reduced-order baseline | COMPLETED - PROVISIONAL |

### V13: Noise-Free Parameter Recovery

| Model | Maximum parameter error (%) | Simulation error (K) | Jacobian rank | Status |
|---|---:|---:|---:|---|
| 1R1C | 1.360e-12 | 1.350e-13 | 2/2 | PASSED |
| 2R2C | 4.915e-13 | 6.750e-14 | 4/4 | PASSED |
| 4R3C | 6.426e-12 | 6.040e-14 | 7/7 | PASSED |

All models satisfy the original noise-free parameter
recovery acceptance criterion.

### V14: Practical Identifiability

| Model | Successful starts | Maximum parameter error (%) | Maximum multistart spread (%) | Jacobian condition number | Assessment |
|---|---|---:|---:|---:|---|
| 1R1C | 5/5 | 0.121 | 4.256e-7 | 9.219 | SUPPORTED |
| 2R2C | 5/5 | 0.479 | 1.426e-6 | 16.418 | SUPPORTED |
| 4R3C | 5/5 | 53.739 | 195.479 | 983.477 | IDENTIFIABILITY CONCERN |

The 4R3C model achieves excellent temperature prediction
despite substantial physical parameter uncertainty.

Full numerical Jacobian rank does not establish global
parameter uniqueness.

The noisy identification experiment is assessed without
introducing an arbitrary parameter recovery threshold.

### V15: Common-Plant Model Selection

| Model | Validation RMSE (K) | Jacobian condition number | AIC | BIC | Selected role |
|---|---:|---:|---:|---:|---|
| 1R1C | 0.128420 | 6.759 | -11261.882 | -11242.976 | Reduced-order baseline |
| 2R2C | 0.123472 | 584965.5 | -11536.658 | -11498.846 | Secondary comparison |
| 4R3C | 0.010086 | 983.477 | -12920.122 | -12857.102 | Primary MPC candidate |

The 4R3C model reduces validation RMSE by approximately
92.15% relative to the 1R1C model.

The 2R2C model exhibits poor conditioning and an initial
hidden temperature at its upper bound.

The 4R3C model is provisionally selected for MPC
development because of its predictive performance and
explicit representation of floor thermal storage.

### Verification Evidence

| Test ID | Verification script | Primary result file |
|---|---|---|
| V13 | examples/verify_parameter_recovery.py | results/V13_recovery_summary.csv |
| V14 | examples/verify_parameter_identifiability.py | results/V14_identifiability_summary.csv |
| V15 | examples/verify_model_selection.py | results/V15_model_selection.csv |

### Outstanding Limitations

- Practical parameter uncertainty in 4R3C.
- Potential parameter compensation and non-unique solutions.
- Structural mismatch in 2R2C for the floor-heated plant.
- Local rather than global identifiability assessment.
- Single measurement noise realization.
- Synthetic reference plant favors the matching 4R3C model.
- Independent BOPTEST validation remains pending.
- Physical building validation remains pending.

### M3 Verification Closure

V13 is passed.

V14 is completed with documented identifiability limitations.

V15 is completed with provisional model selection.

The M3 numerical verification scope is complete.

No additional numerical investigations are required
before proceeding to M4: Heat Pump Modelling.

Independent benchmark validation and controller robustness
assessment remain part of the subsequent project milestones.


---

## Final verification scope — 2027-01-02

- V16: Electrical power and delivered heating consistency checked;
  independent refrigerant-side energy accounting not completed.
- V17: Catalogue interpolation and cross-validation investigated;
  independent physical COP validation remains pending.
- V18: Numerical capacity limits checked; manufacturer operating
  envelope not independently confirmed.
- V19: Internal heating-request mapping checked; real compressor
  command mapping not validated.
- V20: Independent condensed MPC objective comparison passed
  for the tested initial optimisation problem.
- V21: Heating limits checked; comprehensive optimisation
  constraint and hardware safety verification remains pending.
- V22: Electrical energy and cost logging consistency passed
  in the original closed-loop verification.
- V23: Formal computational performance acceptance criterion
  has not been assessed.

The revised five-case comparison passed 16/16 targeted numerical
checks using both the private catalogue-based and illustrative datasets.

This does not imply completion of all original V&V requirements
or validation against physical hardware.
