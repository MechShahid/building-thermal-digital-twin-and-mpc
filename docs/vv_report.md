
# Verification and Validation Report

## Building Thermal Digital Twin and Model Predictive Control

**Milestone:** M1 - Thermal Model Development  
**Status:** Numerical verification completed for tested cases  
**Physical validation:** Pending

---

## 1. Objective

The objective of this milestone is to develop and verify
physics-based reduced-order building thermal models for
subsequent state estimation, parameter identification,
heat pump modelling and model predictive control.

Three thermal network configurations are considered:

- 1R1C: Single thermal capacitance model.
- 2R2C: Indoor and building envelope capacitances.
- 4R3C: Indoor, envelope and floor capacitances.

The verification methodology includes analytical solutions,
independent numerical references, temporal convergence,
energy conservation, stability analysis, physical limiting
cases and sampling interval sensitivity.

## 2. Thermal Model Configurations

| Model | States | Resistances | Capacitances |
|---|---:|---:|---:|
| 1R1C | 1 | 1 | 1 |
| 2R2C | 2 | 2 | 2 |
| 4R3C | 3 | 4 | 3 |

The 1R1C model represents the building using a single
effective thermal mass.

The 2R2C model distinguishes between indoor and building
envelope thermal storage.

The 4R3C model additionally represents floor thermal
storage and a direct indoor-to-outdoor heat loss path.
Heating is supplied to the floor thermal mass.

The parameters used in this milestone are illustrative
and have not been calibrated against measured building data.

## 3. Numerical Methods

The following temporal integration methods are implemented:

1. Forward Euler.
2. Crank-Nicolson.
3. Exact zero-order hold (ZOH).

The general continuous-time state-space formulation is:

    dx/dt = A x + B u + E d

    y = H x

The discrete-time formulation is:

    x[k+1] = Ad x[k] + Bd u[k] + Ed d[k]

Exact ZOH discretization is obtained using the matrix
exponential of an augmented state-space matrix.

This formulation avoids explicit inversion of the
continuous-time state matrix and supports singular
state matrices.

Exact ZOH is selected for subsequent state estimation
and model predictive control.

Its exactness applies to linear time-invariant systems
with inputs held constant over each integration interval.

## 4. Verification Acceptance Criteria

| ID | Verification | Acceptance criterion |
|---|---|---|
| V01 | Exact ZOH accuracy | Maximum error <= 1e-8 K |
| V02 | Steady-state equilibrium | Error <= 1e-6 K |
| V03 | Energy conservation | Relative imbalance <= 1e-6 |
| V04 | Forward Euler convergence | Order between 0.9 and 1.1 |
| V05 | Crank-Nicolson convergence | Order between 1.8 and 2.2 |
| V06 | Thermal stability | Negative real parts of continuous eigenvalues |
| V07 | Sampling sensitivity | Indoor temperature RMSE <= 0.1 K |
| V08 | Physical limiting cases | All prescribed cases satisfied |

These criteria are numerical verification targets.
They do not constitute physical validation criteria.

## 5. General Discretization Verification

The augmented matrix exponential implementation was
verified using five independent test configurations.

| Test | Description | Error | Status |
|---|---|---:|---|
| 1 | Analytical discrete matrices | 5.204170e-17 | PASS |
| 2 | Single-step prediction | 0.000000e+00 | PASS |
| 3 | 48-hour analytical comparison | 8.171241e-14 | PASS |
| 4 | Singular state matrix | 0.000000e+00 | PASS |
| 5 | Multiple coupled states | 1.002611e-10 | PASS |

All five discretization tests satisfied their
respective acceptance criteria.

## 6. Thermal Model Verification Results

### 6.1 Numerical verification summary

| Metric | 1R1C | 2R2C | 4R3C |
|---|---:|---:|---:|
| ZOH maximum reference error (K) | 6.395e-14 | 1.003e-10 | 1.954e-14 |
| Steady-state error (K) | 0.000e+00 | 0.000e+00 | 3.553e-15 |
| Relative energy imbalance | 1.702e-15 | 6.515e-15 | 2.756e-16 |
| Euler convergence order | 1.007871 | 1.001919 | 1.015832 |
| Crank-Nicolson convergence order | 2.000122 | 2.000603 | 2.000211 |
| Physical limiting cases passed | 4 | 4 | 5 |

All listed final numerical verification results
satisfy their prescribed acceptance criteria.

### 6.2 Temporal convergence

Forward Euler demonstrates first-order temporal
convergence.

Crank-Nicolson demonstrates second-order temporal
convergence.

For the coupled thermal models, convergence orders
are evaluated within the asymptotic refinement region.

The fastest thermal time constant is used to guide
the selection of sufficiently small time steps.

The adopted fine-step selection criterion is:

    dt <= 0.15 * tau_fast

This is an empirical refinement criterion adopted
for the present verification studies, not a universal
numerical stability condition.

### 6.3 Thermal stability

All continuous-time eigenvalues have negative real parts.

The corresponding discrete-time eigenvalues lie inside
the unit circle.

| Model | Thermal time constants (hours) |
|---|---|
| 1R1C | 13.889 |
| 2R2C | 0.863, 8.581 |
| 4R3C | 0.292, 2.192, 10.720 |

The time constants represent coupled thermal modes
rather than individual physical capacitances.

### 6.4 Steady-state verification

Constant heating power of 2000 W and outdoor temperature
of 5 degrees Celsius are considered.

| Model | State | Analytical equilibrium (deg C) |
|---|---|---:|
| 1R1C | Indoor | 15.000 |
| 2R2C | Indoor | 15.000 |
| 2R2C | Envelope | 11.000 |
| 4R3C | Indoor | 11.667 |
| 4R3C | Envelope | 9.000 |
| 4R3C | Floor | 13.667 |

The numerical solutions approach their respective
analytical equilibrium temperatures.

The models have different thermal network configurations
and parameter values. Their absolute temperature
responses should not be interpreted as a comparison
of predictive accuracy for the same physical building.

## 7. Energy Conservation

The general thermal energy balance is:

    E_heating - E_loss - Delta_E_stored = 0

Internal heat exchanges cancel when the energy balances
of all thermal capacitances are summed.

The 48-hour constant-input verification results are:

| Energy quantity (kWh) | 1R1C | 2R2C | 4R3C |
|---|---:|---:|---:|
| Supplied thermal energy | 96.000 | 96.000 | 96.000 |
| Total heat loss | 109.451 | 107.623 | 129.313 |
| Change in stored energy | -13.451 | -11.623 | -33.313 |

For the 4R3C model:

- Envelope heat loss: 87.962695 kWh.
- Direct heat loss: 41.350031 kWh.

Negative stored energy indicates that the building
releases previously stored thermal energy during
the simulation.

All energy conservation tests satisfy the prescribed
relative imbalance tolerance.

The energy tests use analytical or reference trajectory
integration. They establish consistency for the tested
constant-input cases, rather than independent validation
of real building energy consumption.

## 8. Sampling Interval Sensitivity

### 8.1 Methodology

A 48-hour synthetic simulation is conducted using:

- Time-varying outdoor temperature.
- Scheduled thermal heating power.
- Multiple sampling intervals.
- A one-minute reference solution.
- A refined ten-second reference solution.

Sampling intervals of 1, 5, 10, 15, 30 and 60 minutes
are investigated.

Indoor temperature errors are quantified using RMSE
and maximum absolute error.

The sampling study is conducted for both aligned and
nonaligned heating transitions.

### 8.2 Aligned heating transitions

The heating transitions coincide with the investigated
sampling grids.

The following RMSE values are relative to the
ten-second reference.

| Interval (min) | 1R1C (K) | 2R2C (K) | 4R3C (K) |
|---:|---:|---:|---:|
| 5 | 0.008042 | 0.011472 | 0.009494 |
| 10 | 0.016349 | 0.023325 | 0.019300 |
| 15 | 0.024641 | 0.035161 | 0.029091 |
| 30 | 0.049433 | 0.070564 | 0.058369 |
| 60 | 0.098592 | 0.140828 | 0.116473 |

All three models satisfy the 0.1 K RMSE criterion
at the initially proposed 15-minute sampling interval.

### 8.3 Nonaligned heating transitions

A supplementary verification study introduces heating
transitions that do not coincide with the sampling grid.

The daily transition times are:

- 06:07
- 09:13
- 17:08
- 22:04

This represents asynchronous changes in thermal
heating input.

The following RMSE values are relative to the
ten-second reference.

| Interval (min) | 1R1C (K) | 2R2C (K) | 4R3C (K) |
|---:|---:|---:|---:|
| 5 | 0.028193 | 0.057046 | 0.024205 |
| 10 | 0.059973 | 0.129727 | 0.049685 |
| 15 | 0.098544 | 0.218707 | 0.090565 |
| 30 | 0.216600 | 0.546595 | 0.200666 |
| 60 | 0.452012 | 1.153939 | 0.421507 |

The 2R2C model fails the 15-minute sampling criterion.

The 1R1C and 4R3C models pass at 15 minutes,
although with relatively small margins.

Five minutes is the largest tested sampling interval
that satisfies the RMSE criterion for all three models
under both heating scenarios.

### 8.4 Physical interpretation

The 2R2C model is particularly sensitive to delayed
heating transitions because heating is supplied directly
to its relatively small indoor thermal capacitance.

In the 4R3C model, the floor capacitance provides
thermal buffering between the heating input and
indoor temperature.

Input representation errors can dominate numerical
integration errors even when exact ZOH is employed.

### 8.5 Heating energy discrepancy

The actual supplied thermal energy over 48 hours
is 104.116667 kWh.

| Interval (min) | Signed error (kWh) | Accumulated absolute discrepancy (kWh) |
|---:|---:|---:|
| 1 | 0.000000 | 0.000000 |
| 5 | -0.200000 | 0.733333 |
| 10 | 0.716667 | 1.650000 |
| 15 | -0.116667 | 2.650000 |
| 30 | -0.116667 | 8.150000 |
| 60 | -0.116667 | 19.150000 |

The signed energy error may conceal substantial
time-dependent input discrepancies because positive
and negative errors can cancel.

For the 15-minute interval, independent analytical
calculations confirm:

    Signed energy error = -0.116667 kWh

    Accumulated absolute discrepancy = 2.650000 kWh

Both values agree with the numerical calculations.

No separate acceptance tolerance is currently assigned
to the heating energy discrepancy.

## 9. Failed Tests and Corrective Actions

### 9.1 Initial 2R2C temporal convergence failure

The initial Forward Euler fitted convergence order
was 1.126971, exceeding the upper acceptance limit
of 1.1.

Investigation showed that coarse time steps were
outside the asymptotic convergence region.

Additional refinement levels were introduced.

The final asymptotic convergence order was 1.001919.

The extended full-range convergence order was 1.076357.

No thermal model equations or acceptance tolerances
were modified.

Status: Resolved.

### 9.2 Initial 4R3C reference comparison failure

The initial ZOH comparison against the unrestricted
DOP853 reference produced a maximum error of:

    3.818521e-07 K

This exceeded the V01 acceptance tolerance.

A diagnostic investigation compared the ZOH solution,
an analytical eigenvalue solution and a refined
DOP853 reference.

| Comparison | Maximum error (K) |
|---|---:|
| ZOH vs original DOP853 | 3.819e-07 |
| ZOH vs analytical eigenvalue solution | 1.954e-14 |
| Original DOP853 vs analytical solution | 3.819e-07 |
| Refined DOP853 vs analytical solution | 1.776e-14 |
| ZOH vs refined DOP853 | 3.197e-14 |

The refined DOP853 maximum integration step was
restricted to approximately 105.097 seconds.

The diagnostic investigation identified insufficient
reference solution accuracy as the source of the
initial discrepancy.

The final verification uses the analytical solution
supported by the refined independent numerical reference.

No changes to the thermal model equations or
V01 acceptance tolerance were required.

Status: Resolved.

### 9.3 Nonaligned sampling failure

The initially proposed 15-minute sampling interval
failed the supplementary 2R2C sampling test.

The RMSE against the refined reference was 0.218707 K,
exceeding the prescribed 0.1 K tolerance.

The failure results from input sampling and holding
errors rather than incorrect ZOH discretization.

A five-minute state update interval is proposed
for subsequent development.

The original failed result is retained.

Status: Mitigation identified; closed-loop verification pending.

## 10. Final Verification Matrix

| Verification | 1R1C | 2R2C | 4R3C |
|---|---|---|---|
| V01: ZOH accuracy | PASS | PASS | PASS |
| V02: Steady state | PASS | PASS | PASS |
| V03: Energy conservation | PASS | PASS | PASS |
| V04: Euler convergence | PASS | PASS | PASS |
| V05: CN convergence | PASS | PASS | PASS |
| V06: Stability | PASS | PASS | PASS |
| V07a: Aligned, 15 min | PASS | PASS | PASS |
| V07b: Nonaligned, 15 min | PASS | FAIL | PASS |
| V07b: Nonaligned, 5 min | PASS | PASS | PASS |
| V08: Limiting cases | PASS | PASS | PASS |

## 11. Proposed Digital Twin Configuration

Based on the numerical verification results, the
following multirate configuration is proposed:

| Parameter | Proposed value |
|---|---|
| Thermal state update | 300 s |
| Kalman filter update | 300 s |
| MPC control interval | 900 s |
| MPC prediction horizon | 24 hours |
| MPC control intervals | 96 |
| Discretization | Exact ZOH |

The proposed architecture separates state estimation
frequency from control decision frequency.

The five-minute estimation interval is supported by
the present sampling verification studies.

The fifteen-minute MPC control interval remains
provisional and requires closed-loop verification.

Accurate knowledge of actuator input history is
required for state propagation between measurements.

## 12. Reproducibility

Run the verification scripts from the repository root:

    python -m examples.verify_1r1c
    python -m examples.verify_temporal_convergence
    python -m examples.verify_1r1c_physics
    python -m examples.verify_discretization
    python -m examples.verify_2r2c
    python -m examples.verify_4r3c
    python -m examples.verify_sampling_interval
    python -m examples.verify_sampling_nonaligned

Numerical results and verification figures are stored
in the results directory.

## 13. Limitations

The current milestone is subject to the following
limitations:

- Thermal parameters are illustrative and uncalibrated.
- Thermal properties are assumed constant.
- Thermal networks use lumped capacitances.
- Spatial temperature distributions are not resolved.
- Solar and internal heat gains are not yet represented.
- Floor-to-ground heat losses are not explicitly modelled.
- Heating power is prescribed directly.
- Heat pump COP and actuator dynamics are not yet included.
- Sampling verification uses synthetic input profiles.
- State and parameter uncertainty are not yet quantified.
- External benchmark validation has not been performed.
- Measured building data validation has not been performed.
- Closed-loop MPC performance has not been verified.

The present results establish numerical correctness
and physical consistency for the tested model
configurations and operating conditions.

They do not establish predictive accuracy for
real residential buildings.

## 14. Conclusion

Three reduced-order building thermal models have been
implemented and numerically verified.

The exact ZOH discretization, steady-state solutions,
energy balances, temporal convergence, thermal stability
and physical limiting cases satisfy the prescribed
verification criteria.

The supplementary sampling study identifies limitations
of the initially proposed fifteen-minute sampling interval
under asynchronous heating transitions.

A five-minute state estimation interval and a
fifteen-minute MPC control interval are proposed
for subsequent development.

The thermal model implementation is ready for the
next milestone involving state estimation and
Kalman filtering.

Final model selection remains dependent on parameter
identifiability, predictive accuracy, computational
requirements and external benchmark performance.


---

# M2: State Estimation Verification

## 1. Objective

Develop and verify a reusable linear Kalman filter for
1R1C, 2R2C and 4R3C building thermal models.

The estimator reconstructs measured and unmeasured
thermal states using indoor temperature measurements,
known heating inputs and outdoor temperature.

## 2. Implementation

The following modules were developed:

- src/estimation/system_analysis.py
- src/estimation/kalman_filter.py

The Kalman filter includes:

- State prediction.
- Covariance prediction.
- Innovation calculation.
- Innovation covariance calculation.
- Kalman gain calculation.
- State correction.
- Joseph-form covariance correction.
- Matrix dimension and covariance validation.

Linear systems are solved without explicitly
calculating matrix inverses.

## 3. Observability and Controllability (V11)

All thermal models were evaluated at sampling
intervals of 5 and 15 minutes.

| Model | dt (min) | Observability rank | Controllability rank | Observability condition number |
|---|---:|---:|---:|---:|
| 1R1C | 5 | 1 | 1 | 1.00 |
| 1R1C | 15 | 1 | 1 | 1.00 |
| 2R2C | 5 | 2 | 2 | 26.21 |
| 2R2C | 15 | 2 | 2 | 8.63 |
| 4R3C | 5 | 3 | 3 | 1914.93 |
| 4R3C | 15 | 3 | 3 | 208.13 |

All models are mathematically observable and
controllable under the specified configurations.

The 4R3C model exhibits substantially poorer
short-horizon observability conditioning.

Condition numbers depend on the sampling interval,
state scaling and observation horizon.

V11 status: PASSED.

## 4. Kalman Filter Implementation Verification

Analytical and numerical verification included:

- Scalar prediction and correction.
- Multistate prediction and correction.
- Innovation and Kalman gain calculations.
- Covariance symmetry.
- Positive semidefiniteness.
- Invalid input handling.

Results:

| Verification | Result |
|---|---:|
| Analytical checks | 10/10 passed |
| Maximum analytical error | 1.11e-16 |
| Analytical tolerance | 1e-12 |
| Covariance symmetry error | 0 |
| Minimum covariance eigenvalue | 0.04282005 |
| Invalid input checks | 7/7 passed |

Covariance properties were evaluated over
1000 prediction and correction cycles.

Implementation verification: PASSED.

## 5. Noise-Free State Recovery (V09)

Simulation configuration:

- Sampling interval: 300 s.
- Simulation duration: 168 h.
- Nonzero initial estimation errors.
- No simulated process or measurement noise.
- Assumed Q = 0.
- Assumed R = 1e-6 K^2.
- Initial covariance P0 = 25I K^2.
- Recovery tolerance: 1e-6 K.

| Model | Final maximum error (K) | KF recovery (h) | Open-loop recovery (h) |
|---|---:|---:|---:|
| 1R1C | 1.07e-14 | 0.0833 | Not reached |
| 2R2C | 0 | 0.5833 | 124.9167 |
| 4R3C | 2.49e-14 | 3.6667 | 143.5833 |

All models recovered their thermal states within
the specified tolerance.

V09 status: PASSED.

## 6. Noisy State Estimation (V10)

Simulation configuration:

- Sampling interval: 300 s.
- Duration: 168 h.
- Process noise standard deviation: 0.02 K.
- Measurement noise standard deviation: 0.20 K.
- Q = 0.0004I K^2.
- R = 0.04 K^2.
- P0 = 25I K^2.
- Random seed: 42.
- Fixed initial estimation errors.

| Model | State | Open-loop RMSE (K) | KF RMSE (K) | Improvement (%) | Status |
|---|---|---:|---:|---:|---|
| 1R1C | Indoor | 0.446103 | 0.059334 | 86.70 | PASSED |
| 2R2C | Indoor | 0.318153 | 0.059268 | 81.37 | PASSED |
| 2R2C | Envelope | 0.362742 | 0.113974 | 68.58 | PASSED |
| 4R3C | Indoor | 0.216761 | 0.054851 | 74.70 | PASSED |
| 4R3C | Envelope | 0.247354 | 0.317632 | -28.41 | FAILED |
| 4R3C | Floor | 0.390831 | 0.188099 | 51.87 | PASSED |

Five of six thermal states demonstrated improved
full-period RMSE.

The 4R3C envelope state exhibited an initial
estimation overshoot.

The initial estimation error was:

e0 = [-2, +3, -4] K.

The initial transient contributed substantially
to the full-period envelope estimation error.

Poor short-horizon observability conditioning
and the assumed initial covariance are plausible
contributing factors.

The exact cause has not been isolated.

The original acceptance criterion is retained.

V10 status: FAILED (5/6 states passed).

## 7. Monte Carlo Statistical Consistency (V12)

A Monte Carlo investigation was conducted using
independent Gaussian initial errors, process noise
and measurement noise.

Configuration:

- 200 independent trials per model.
- 600 simulations in total.
- 2016 time steps per simulation.
- 1,209,600 prediction-correction cycles.
- Sampling interval: 300 s.
- Duration: 168 h.
- Master random seed: 2027.
- Q = 0.0004I K^2.
- R = 0.04 K^2.
- P0 = 25I K^2.
- Pointwise confidence level: 95%.

Initial estimation errors were sampled from
a zero-mean Gaussian distribution with
covariance P0.

### 7.1 ANIS and ANEES Results

| Model | Mean ANIS | Expected ANIS | Mean ANEES | Expected ANEES |
|---|---:|---:|---:|---:|
| 1R1C | 0.998984 | 1 | 0.999554 | 1 |
| 2R2C | 0.999055 | 1 | 1.996740 | 2 |
| 4R3C | 0.995942 | 1 | 3.016077 | 3 |

Maximum relative deviation from theoretical
expectations: approximately 0.54%.

### 7.2 Pointwise Confidence Bounds

| Statistic | Lower bound | Upper bound |
|---|---:|---:|
| ANIS, all models | 0.813640 | 1.205289 |
| ANEES, 1R1C | 0.813640 | 1.205289 |
| ANEES, 2R2C | 1.732409 | 2.286527 |
| ANEES, 4R3C | 2.670093 | 3.348846 |

### 7.3 Timewise Coverage

| Model | ANIS coverage (%) | ANEES coverage (%) |
|---|---:|---:|
| 1R1C | 94.44 | 94.54 |
| 2R2C | 94.49 | 93.75 |
| 4R3C | 94.69 | 93.65 |

Confidence intervals are pointwise rather than
simultaneous confidence intervals.

Consecutive estimation errors may be correlated.

Timewise coverage is therefore interpreted
descriptively.

### 7.4 Predefined Evaluation Times

Evaluation times:

1, 6, 24, 72 and 168 hours.

- ANIS: 15/15 inside confidence bounds.
- ANEES: 11/15 inside confidence bounds.

Recorded ANEES excursions:

| Model | Time (h) | ANEES | Relevant bound |
|---|---:|---:|---:|
| 1R1C | 6 | 0.778466 | Lower: 0.813640 |
| 2R2C | 6 | 2.339989 | Upper: 2.286527 |
| 2R2C | 24 | 1.730407 | Lower: 1.732409 |
| 4R3C | 168 | 3.355956 | Upper: 3.348846 |

These excursions are retained in the
verification record.

### 7.5 Ensemble RMSE Comparison

| Model | State | Open-loop RMSE (K) | KF RMSE (K) | Improvement (%) | Trial win rate (%) |
|---|---|---:|---:|---:|---:|
| 1R1C | Indoor | 1.088907 | 0.060365 | 94.46 | 100 |
| 2R2C | Indoor | 0.741021 | 0.058216 | 92.14 | 100 |
| 2R2C | Envelope | 0.723353 | 0.165222 | 77.16 | 98 |
| 4R3C | Indoor | 0.582960 | 0.052865 | 90.93 | 100 |
| 4R3C | Envelope | 0.616601 | 0.327686 | 46.86 | 79 |
| 4R3C | Floor | 0.694416 | 0.185571 | 73.28 | 100 |

All six states exhibited improved ensemble RMSE.

The 4R3C envelope improved in 158 of 200 trials.

This supplementary result does not replace
the original V10 experiment because the
initialization assumptions differ.

### 7.6 Marginal Uncertainty Coverage

| Model | State | Coverage (%) |
|---|---|---:|
| 1R1C | Indoor | 95.011 |
| 2R2C | Indoor | 94.975 |
| 2R2C | Envelope | 95.018 |
| 4R3C | Indoor | 94.851 |
| 4R3C | Envelope | 94.994 |
| 4R3C | Floor | 94.784 |

All states exhibited marginal uncertainty
coverage close to the theoretical 95%.

Visual examination of the 4R3C uncertainty
plots showed close agreement between empirical
ensemble RMSE and predicted standard deviation.

### 7.7 Statistical Verification Conclusion

The Monte Carlo results provide strong evidence
of statistical consistency under the matched
synthetic model and noise assumptions.

However, no formal aggregate rejection criterion
was specified before execution.

Four predefined ANEES evaluations were outside
their pointwise confidence bounds.

V12 status: PROVISIONALLY SUPPORTED.

## 8. Reproducibility

Verification commands:

    python -m examples.verify_system_analysis
    python -m examples.verify_kalman_filter
    python -m examples.verify_state_estimation
    python -m examples.verify_statistical_consistency

Primary result files:

- results/system_analysis_verification.csv
- results/system_analysis_singular_values.csv
- results/V09_noise_free_recovery.csv
- results/V10_noisy_estimation.csv
- results/V12_statistical_consistency.csv
- results/monte_carlo_rmse_summary.csv

The V10 verification script intentionally raises
an assertion error after exporting its results
because one state fails the original criterion.

## 9. Engineering Decisions

- Retain the 5-minute thermal and estimator step.
- Retain the provisional 15-minute MPC interval.
- Retain the original Kalman filter implementation.
- Do not tune Q, R or P0 to pass one realization.
- Preserve the original V10 failure.
- Preserve the provisional V12 status.
- Defer final thermal model selection to M3.

## 10. Limitations and Deferred Investigations

The following limitations remain:

- Synthetic plant and estimator models are matched.
- Thermal parameters are assumed known.
- Process and measurement noise are Gaussian.
- Only indoor temperature is measured.
- Hidden-state initialization can produce overshoot.
- Innovation whiteness has not been explicitly tested.
- Physical building validation has not been performed.

Deferred investigations:

- Fixed-initial-error Monte Carlo analysis.
- Systematic Q, R and P0 sensitivity analysis.
- Improved initialization strategies.
- Estimator robustness to parameter mismatch.
- Missing measurements and sensor faults.

These investigations may be revisited if they
materially affect integrated prediction or
closed-loop MPC performance.

## 11. M2 Final Status

| Verification | Status |
|---|---|
| Kalman implementation | PASSED |
| V09: Noise-free recovery | PASSED |
| V10: Noisy estimation | FAILED (5/6 passed) |
| V11: Observability | PASSED |
| V12: Statistical consistency | PROVISIONALLY SUPPORTED |

M2 core implementation and essential verification
are complete.

The estimator is suitable for progression to
parameter identification under the documented
synthetic assumptions and limitations.

Next milestone: M3 Parameter Identification.



---

# M3: Thermal Parameter Identification and Model Selection

## 1. Objective

The objective of M3 is to develop and verify an offline
thermal parameter identification framework for the 1R1C,
2R2C and 4R3C building thermal models.

The investigation addresses:

- Noise-free parameter recovery.
- Parameter identification under measurement noise.
- Estimation of unknown initial hidden temperatures.
- Practical parameter identifiability.
- Sensitivity to optimization initialization.
- Local parameter uncertainty.
- Held-out temperature prediction.
- Model selection for model predictive control.

## 2. Identification Methodology

Thermal parameters are estimated using constrained nonlinear
least-squares optimization.

Positive thermal resistances and capacitances are represented
using logarithmically scaled optimization variables.

The objective minimizes the difference between measured
and predicted indoor temperatures.

The thermal models are discretized using exact zero-order
hold discretization.

The synthetic dataset configuration is:

| Setting | Value |
|---|---|
| Total duration | 21 days |
| Training duration | 14 days |
| Validation duration | 7 days |
| Sampling interval | 300 s |
| Training residual observations | 4032 |
| Validation error observations | 2016 |
| Heating excitation | Randomized two-hour power blocks |
| Heating power range | 0-5000 W |
| Measurement noise | 0 or 0.2 K |
| Process noise | None |

The final predicted training state is used to initialize
the validation simulation.

Validation measurements are not used to update model states
or estimate parameters.

The shared training-validation boundary sample is excluded
from validation error calculations.

## 3. V13: Noise-Free Parameter Recovery

### 3.1 Verification objective

Verify that the parameter estimator can recover known thermal
parameters from noise-free synthetic measurements.

Known initial thermal states are supplied to the estimator.

Initial parameter guesses differ from the reference values
by approximately 30-50 percent.

### 3.2 Acceptance criteria

- Simulation consistency error <= 1e-8 K.
- Maximum identifiable parameter recovery error <= 5%.
- Successful optimizer termination.
- Full numerical Jacobian rank for the tested configuration.

### 3.3 Results

| Metric | 1R1C | 2R2C | 4R3C |
|---|---:|---:|---:|
| Simulation error (K) | 1.350e-13 | 6.750e-14 | 6.040e-14 |
| Maximum parameter error (%) | 1.360e-12 | 4.915e-13 | 6.426e-12 |
| Training RMSE (K) | 1.546e-13 | 3.742e-14 | 1.838e-14 |
| Validation RMSE (K) | 1.433e-13 | 3.096e-14 | 1.413e-14 |
| Jacobian rank | 2/2 | 4/4 | 7/7 |
| Jacobian condition number | 9.224 | 13.385 | 219.766 |
| Function evaluations | 19 | 19 | 37 |
| Optimization runtime (s) | 0.752 | 1.524 | 5.846 |
| Active bounds | 0 | 0 | 0 |
| Status | PASSED | PASSED | PASSED |

### 3.4 Interpretation

All 13 thermal parameters were recovered to near numerical
precision.

The discrete simulation implementation is consistent with
the previously verified manual state propagation.

The 4R3C model exhibits poorer Jacobian conditioning than
the simpler models, indicating greater potential sensitivity
to measurement noise.

Full numerical Jacobian rank supports local identifiability
for the tested configuration but does not establish global
parameter uniqueness.

**V13 status: PASSED.**

### 3.5 Result files

- results/V13_parameter_recovery.csv
- results/V13_recovery_summary.csv
- results/V13_jacobian_singular_values.csv
- results/*_parameter_recovery.png
- results/*_recovery_prediction.png

## 4. V14: Practical Parameter Identifiability

### 4.1 Verification objective

Investigate the reliability of parameter estimation when
indoor temperature measurements contain Gaussian noise
and initial hidden thermal states are unknown.

Five optimization starts are performed for each model.

Initial thermal parameter guesses are sampled between
0.5 and 2.0 times their reference values.

The initial indoor temperature is fixed using the first
noisy measurement.

Initial hidden temperatures are estimated jointly with
the thermal parameters.

### 4.2 Uncertainty estimation

Local covariance is approximated using the least-squares
Jacobian and estimated residual variance:

    Cov(z) = sigma_squared * inverse(J.T @ J)

Singular value decomposition is used instead of explicitly
inverting the normal-equation matrix.

Approximate 95% confidence intervals are calculated in
logarithmic parameter space and transformed back to
physical parameter space.

### 4.3 Results

| Metric | 1R1C | 2R2C | 4R3C |
|---|---:|---:|---:|
| Successful starts | 5/5 | 5/5 | 5/5 |
| Training measured RMSE (K) | 0.201245 | 0.201183 | 0.200954 |
| Validation true RMSE (K) | 0.002376 | 0.005270 | 0.010086 |
| Validation measured RMSE (K) | 0.198391 | 0.198489 | 0.198609 |
| Maximum parameter error (%) | 0.1211 | 0.4790 | 53.7393 |
| Maximum multistart spread (%) | 4.256e-7 | 1.426e-6 | 195.4787 |
| Maximum relative standard deviation (%) | 0.2306 | 0.3899 | 33.4365 |
| Jacobian rank | 2/2 | 5/5 | 9/9 |
| Jacobian condition number | 9.219 | 16.418 | 983.477 |
| Active bounds | 0 | 0 | 0 |

### 4.4 Individual 4R3C parameter results

| Parameter | True value | Estimated value | Error (%) |
|---|---:|---:|---:|
| R_ae | 0.002 | 0.00192666 | 3.67 |
| R_eo | 0.003 | 0.00233018 | 22.33 |
| R_ao | 0.010 | 0.01537393 | 53.74 |
| R_fa | 0.001 | 0.00144322 | 44.32 |
| C_a | 2.000e6 | 1.342e6 | 32.89 |
| C_e | 8.000e6 | 1.029e7 | 28.57 |
| C_f | 5.000e6 | 4.816e6 | 3.68 |

### 4.5 Interpretation

The 1R1C and 2R2C models demonstrate strong practical
parameter identifiability under the tested synthetic
conditions.

The 4R3C model demonstrates substantial parameter
uncertainty despite excellent temperature prediction.

One optimization start produces a maximum parameter
error of approximately 110%, while the remaining starts
produce errors of approximately 54%.

These solutions have almost identical temperature RMSE.

This demonstrates that accurate temperature predictions
do not necessarily imply accurate physical parameters.

Potential parameter compensation and non-unique solutions
must be considered when calibrating higher-order thermal
models.

### 4.6 Limitations

- Only one measurement noise realization is investigated.
- Multistart spread measures initialization sensitivity,
  not statistical variability across independent datasets.
- Confidence intervals are local approximations.
- Initial indoor measurement uncertainty is not propagated.
- Process noise and structural mismatch are absent.
- Noise and unknown initial states are introduced together;
  their individual effects are not isolated.
- Global structural identifiability is not established.

### 4.7 Assessment

| Model | Assessment |
|---|---|
| 1R1C | Practical identifiability supported |
| 2R2C | Practical identifiability supported |
| 4R3C | Practical identifiability concern |

No arbitrary parameter recovery threshold is imposed on
the noisy identification experiment.

**V14 status: COMPLETED WITH IDENTIFIABILITY LIMITATIONS.**

### 4.8 Result files

- results/V14_multistart_runs.csv
- results/V14_parameter_uncertainty.csv
- results/V14_identifiability_summary.csv
- results/*_V14_best_parameters.csv
- results/*_V14_identifiability.png
- results/*_V14_validation.png

## 5. V15: Common-Plant Model Selection

### 5.1 Verification objective

Compare the predictive performance, complexity,
identifiability and computational cost of the three
candidate thermal models using a common reference plant.

The reference plant is a synthetic 4R3C thermal model.

All candidate models receive identical outdoor temperature,
heating power and noisy indoor temperature measurements.

Five optimization starts are performed for each model.

The best successful fit is selected using training
residuals only.

### 5.2 Model comparison results

| Metric | 1R1C | 2R2C | 4R3C |
|---|---:|---:|---:|
| Number of states | 1 | 2 | 3 |
| Thermal parameters | 2 | 4 | 7 |
| Fitted variables | 2 | 5 | 9 |
| Successful starts | 5/5 | 5/5 | 5/5 |
| Training measured RMSE (K) | 0.247262 | 0.238801 | 0.200954 |
| Validation true RMSE (K) | 0.128420 | 0.123472 | 0.010086 |
| Validation measured RMSE (K) | 0.235718 | 0.232629 | 0.198609 |
| Validation MAE (K) | 0.103819 | 0.097178 | 0.008009 |
| Validation bias (K) | 0.020455 | 0.012703 | 0.000423 |
| Maximum validation error (K) | 0.373108 | 0.358293 | 0.036002 |
| Worst daily RMSE (K) | 0.142773 | 0.133936 | 0.012403 |
| AIC | -11261.882 | -11536.658 | -12920.122 |
| BIC | -11242.976 | -11498.846 | -12857.102 |
| Jacobian rank | 2/2 | 5/5 | 9/9 |
| Jacobian condition number | 6.759 | 584965.5 | 983.477 |
| Maximum multistart spread (%) | 0.000012 | 0.002868 | 195.478714 |
| Active bounds | 0 | 1 | 0 |

### 5.3 Computational performance

| Metric | 1R1C | 2R2C | 4R3C |
|---|---:|---:|---:|
| Best calibration runtime (s) | 0.735 | 35.462 | 10.136 |
| Total calibration runtime (s) | 2.598 | 167.834 | 72.980 |
| Seven-day prediction runtime (s) | 0.01548 | 0.02115 | 0.02722 |

Runtime measurements are specific to the current
computational environment.

Forward simulation runtimes do not represent MPC
optimization runtimes.

### 5.4 Structural mismatch in 2R2C

The 2R2C model improves validation RMSE by approximately
3.85% relative to the 1R1C model.

However, its identified outdoor-envelope resistance
approaches the lower parameter bound.

The estimated initial envelope temperature reaches
the imposed upper bound of 50 degrees Celsius.

The Jacobian condition number increases to approximately
5.85e5.

These results indicate difficulties in representing the
reference plant using the selected 2R2C topology.

The reference plant receives heating through the floor,
whereas the reduced-order models receive heating directly
at the indoor node.

The observed calibration behavior is consistent with
structural mismatch and parameter compensation.

### 5.5 Provisional model selection

The 4R3C model achieves approximately 92.15% lower
validation RMSE than the 1R1C model.

It also achieves the lowest AIC and BIC values.

The following provisional model roles are selected:

| Model | Role |
|---|---|
| 4R3C | Primary MPC candidate |
| 1R1C | Reduced-order baseline |
| 2R2C | Secondary comparison model |

The 4R3C model is selected for its predictive accuracy
and explicit representation of floor thermal storage.

Its physical parameter uncertainty remains an important
limitation and must be considered in controller robustness
assessment.

### 5.6 Limitations

- The synthetic reference plant has the same structure
  as the 4R3C candidate model.
- The experiment therefore favors the matching model.
- V14 and the matching-model portion of V15 reuse the
  same synthetic dataset and are not independent tests.
- AIC and BIC are supplementary diagnostics because
  structural modelling errors may produce correlated
  residuals.
- Daily RMSE values represent consecutive segments of
  a continuous seven-day open-loop prediction, not
  independently initialized 24-hour forecasts.
- Model selection must be reassessed against an
  independent building simulation benchmark.
- No physical building validation is claimed.

**V15 status: COMPLETED WITH PROVISIONAL MODEL SELECTION.**

### 5.7 Result files

- results/V15_model_selection.csv
- results/V15_identified_parameters.csv
- results/V15_multistart_runs.csv
- results/V15_daily_validation.csv
- results/V15_training_predictions.csv
- results/V15_validation_predictions.csv
- results/V15_temperature_comparison.png
- results/V15_validation_errors.png
- results/V15_accuracy_complexity.png

## 6. M3 Verification Summary

| Test | Description | Final assessment |
|---|---|---|
| V13 | Noise-free parameter recovery | PASSED |
| V14 | Practical parameter identifiability | COMPLETED WITH LIMITATIONS |
| V15 | Common-plant model selection | COMPLETED - PROVISIONAL |

## 7. Deferred Improvements

The following investigations are recommended for future
development but are not required before proceeding to M4:

- Independent measurement noise realizations.
- Profile likelihood and global identifiability analysis.
- Parameter correlation analysis.
- Physical parameter priors and regularization.
- Additional floor temperature measurements.
- Improved excitation design.
- Identification using independent building data.
- Propagation of parameter uncertainty into MPC.
- Independent 24-hour prediction verification.

## 8. Conclusion

The offline parameter identification framework has been
implemented and verified using synthetic thermal data.

Noise-free parameter recovery is successful for all three
candidate thermal models.

Practical parameter identifiability decreases with model
complexity under the tested noisy conditions.

The common-plant comparison demonstrates that model
structure strongly influences both predictive accuracy
and calibration reliability.

The 4R3C model is provisionally selected as the primary
MPC candidate, while the 1R1C model is retained as a
computationally efficient reduced-order baseline.

The project can proceed to M4: Heat Pump Modelling
without further M3 numerical investigations.

Independent benchmark validation remains pending.


---

## Post-review verification and limitations — 2027-01-02

The original thermostat comparison was sensitive to the 15-minute
control interval and different temperature information available
to the controllers.

A revised comparison used one-minute thermostat operation,
shared simulation conditions, an additional filtered thermostat,
a 0.1 K MPC comfort margin and a flat-price MPC reference.

The revised numerical verification passed all 16 targeted checks
for both performance datasets.

The original 21 checks are classified as logging and scenario
consistency checks rather than independent controller or physics
verification.

### Remaining limitations

- The revised comparison uses a single random seed.
- The independent review reported potential non-unique 4R3C
  parameter solutions. The exact alternative solution has not
  been independently reproduced in this final investigation.
- The Kalman filter assumes nonzero process covariance while
  the simulated plant has no process noise.
- Ideal modulation permits heating requests below physical
  minimum heat pump output. Compressor cycling losses are absent.
- Parameter uncertainty estimates are conditional on the adopted
  initial-state and measurement-noise assumptions.

No additional physical validation or production deployment is claimed.
