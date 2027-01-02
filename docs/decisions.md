
---

# M3: Parameter Identification and Model Selection Decisions

## M3-D01: Offline Parameter Identification

### Decision

Use constrained nonlinear least-squares optimization
for offline thermal parameter identification.

### Rationale

The thermal models are linear in their states but
nonlinear with respect to thermal resistances and
capacitances.

Nonlinear least-squares optimization provides a suitable
framework for minimizing indoor temperature prediction
residuals.

Offline parameter estimation is separated from online
Kalman filter state estimation.

### Implementation

- scipy.optimize.least_squares
- Trust Region Reflective algorithm
- Finite-difference Jacobian
- Positive physical parameter bounds
- Exact zero-order hold discretization
- Optional estimation of hidden initial temperatures

### Limitation

Successful optimizer termination does not guarantee
global optimality or physically unique parameters.

## M3-D02: Logarithmic Parameter Scaling

### Decision

Represent thermal resistances and capacitances using
dimensionless logarithmic optimization variables.

    z_i = ln(theta_i / theta_ref_i)

    theta_i = theta_ref_i * exp(z_i)

### Rationale

Thermal resistances and capacitances differ substantially
in magnitude and physical units.

Logarithmic scaling:

- Preserves parameter positivity.
- Reduces numerical scaling differences.
- Supports multiplicative parameter perturbations.
- Improves interpretation of relative sensitivities.

### Limitation

Logarithmic scaling does not resolve structural or
practical parameter identifiability problems.

The reference parameters are scaling quantities,
not Bayesian priors or regularization targets.

## M3-D03: Training and Validation Separation

### Decision

Use a chronological training-validation split.

### Configuration

- Total dataset duration: 21 days.
- Training duration: 14 days.
- Validation duration: 7 days.
- Sampling interval: 300 seconds.
- Measurement noise standard deviation: 0.2 K.

### Rationale

Chronological separation evaluates future temperature
prediction without using validation measurements during
parameter calibration.

The final predicted training state initializes the
validation simulation.

The shared boundary sample is excluded from validation
error calculations.

### Limitation

Synthetic training and validation data do not establish
accuracy for physical residential buildings.

The validation period is used for model selection and
therefore is not an untouched final test dataset.

Independent benchmark evaluation remains necessary.

## M3-D04: Unknown Initial Thermal States

### Decision

Estimate unknown initial hidden temperatures jointly
with thermal parameters.

Fix the initial indoor temperature using the first
available indoor temperature measurement.

### Rationale

Envelope and floor temperatures are not assumed to be
directly measured in the baseline digital twin.

Joint estimation reduces dependence on arbitrary
initial hidden temperature assumptions.

### Limitation

Additional fitted variables can increase parameter
correlation and reduce practical identifiability.

Uncertainty in the initial indoor measurement is not
explicitly propagated through the parameter estimator.

## M3-D05: Practical Identifiability Assessment

### Decision

Evaluate parameter identifiability using multiple
complementary diagnostics rather than relying solely
on temperature RMSE or Jacobian rank.

### Diagnostics

- Multiple optimization initializations.
- Numerical Jacobian rank.
- Jacobian singular values.
- Jacobian condition number.
- Parameter recovery error for synthetic data.
- Multistart parameter spread.
- Approximate local confidence intervals.
- Active optimization bounds.
- Held-out temperature prediction.

### Evidence

V14 demonstrates that 4R3C can achieve accurate
temperature predictions despite substantial parameter
recovery errors.

The best 4R3C fit produces:

- Validation true RMSE: 0.010086 K.
- Maximum parameter error: 53.739%.
- Maximum multistart spread: 195.479%.
- Jacobian condition number: 983.477.
- Maximum relative parameter standard deviation: 33.437%.

### Engineering implication

Predictive accuracy and physical parameter reliability
must be treated as separate model quality indicators.

Full numerical Jacobian rank is not sufficient evidence
of global parameter uniqueness.

## M3-D06: Primary MPC Thermal Model

### Decision

Provisionally select 4R3C as the primary thermal model
for subsequent MPC development.

### Evidence

The V15 common-plant comparison produces:

| Model | Validation RMSE (K) |
|---|---:|
| 1R1C | 0.128420 |
| 2R2C | 0.123472 |
| 4R3C | 0.010086 |

The 4R3C model achieves approximately 92.15% lower
validation RMSE than the 1R1C model.

It also achieves the lowest AIC and BIC values.

### Physical rationale

The 4R3C topology explicitly represents:

- Effective indoor thermal storage.
- Building envelope thermal storage.
- Heated floor thermal storage.
- Direct indoor-outdoor heat losses.
- Delayed heat transfer from the floor to indoor air.

Explicit floor dynamics are relevant to hydronic
underfloor heating and heat pump control.

### Computational rationale

The seven-day forward prediction runtime is
approximately 0.027 seconds in the tested environment.

The three-state model remains computationally compact.

Actual MPC optimization runtime will be assessed
separately during M5.

### Risks and limitations

- Significant practical parameter uncertainty.
- Sensitivity to optimization initialization.
- Weakly observable state combinations.
- Potential parameter compensation.
- Matching synthetic reference plant favors 4R3C.

### Reassessment condition

The model selection must be reassessed against an
independent BOPTEST building simulation.

The identified parameters are not assumed to represent
unique or independently measured physical properties.

## M3-D07: Reduced-Order Baseline

### Decision

Retain 1R1C as the reduced-order thermal model baseline.

### Rationale

The 1R1C model demonstrates:

- Strong practical identifiability.
- Stable multistart optimization.
- Low Jacobian condition number.
- Minimal calibration cost.
- Reasonable held-out prediction accuracy.

### Intended use

- Reduced-order controller comparison.
- Simplified analytical investigations.
- Computational performance comparison.
- Alternative model if higher-order identification
  becomes unreliable.

### Limitation

The model does not explicitly represent floor or
envelope thermal storage as separate states.

## M3-D08: Secondary 2R2C Model

### Decision

Retain the 2R2C implementation as a secondary comparison
model, but do not prioritize it for the current
floor-heated reference plant.

### Evidence

The 2R2C model improves validation RMSE by approximately
3.85% relative to 1R1C.

However:

- Jacobian condition number is approximately 5.85e5.
- Initial envelope temperature reaches 50 degrees Celsius.
- Outdoor-envelope resistance approaches its lower bound.
- Calibration requires approximately 167.8 seconds
  across five optimization starts.

### Interpretation

The selected 2R2C topology does not explicitly represent
the heated floor.

The observed calibration behavior is consistent with
structural mismatch and parameter compensation.

This does not invalidate the verified 2R2C implementation
or establish that all two-state thermal models are
unsuitable for residential heating.

## M3-D09: Deferred Identifiability Improvements

### Decision

Proceed to M4 without additional M3 numerical
investigations.

### Deferred investigations

- Multiple independent measurement noise realizations.
- Global structural identifiability analysis.
- Profile likelihood analysis.
- Parameter correlation analysis.
- Physical parameter priors and regularization.
- Independent measurements of floor temperature.
- Improved heating excitation design.
- Propagation of parameter uncertainty into MPC.

### Rationale

The current investigation has established the main
strengths and limitations of the identification framework.

Additional analysis can improve parameter reliability
but is not required to begin heat pump modelling.

### Risk management

Parameter uncertainty must remain documented and
considered during subsequent controller robustness
assessment.

## M3-D10: Independent Benchmark Validation

### Decision

Retain IBPSA BOPTEST as the intended independent
simulation benchmark.

### Rationale

The synthetic 4R3C reference plant is useful for
controlled verification and model-reduction experiments.

However, it cannot provide independent evidence that
the selected model accurately represents a more
detailed building and heat pump system.

### Requirements

- Reassess thermal model prediction accuracy.
- Reassess model selection.
- Evaluate controller performance.
- Investigate robustness to model mismatch.
- Verify comfort and energy performance.
- Document benchmark assumptions and limitations.

### Validation status

Independent simulation benchmark validation: PENDING.

Physical residential building validation: PENDING.

## M3 Engineering Decision Summary

| Decision | Selected approach |
|---|---|
| Parameter estimation | Constrained nonlinear least squares |
| Parameter representation | Logarithmic scaling |
| State initialization | Measured indoor temperature and estimated hidden states |
| Calibration strategy | Offline multistart optimization |
| Primary MPC candidate | 4R3C |
| Reduced-order baseline | 1R1C |
| Secondary comparison model | 2R2C |
| Thermal simulation interval | 5 minutes |
| Kalman filter interval | 5 minutes |
| MPC control interval | Provisionally 15 minutes |
| MPC prediction horizon | Provisionally 24 hours |
| Independent benchmark | IBPSA BOPTEST |
| Physical validation | Pending |

M3 engineering decisions are documented.

The project can proceed to M4: Heat Pump Modelling
after updating the project tracker.


---

## Final Demonstrator Decisions — 2027-01-02

The final simulation-based demonstrator uses the 2R2C model.

The 4R3C model remains available for higher-order investigations,
but the 2R2C model was selected for its simpler state representation,
better practical identifiability and transparent control formulation.

The revised comparison uses:

- One-minute plant simulation and thermostat operation.
- Fifteen-minute MPC operation.
- Raw and Kalman-filtered thermostat baselines.
- A 0.1 K internal MPC comfort margin.
- A flat-price MPC reference.

The illustrative dataset supports public reproducibility.
The private catalogue-based dataset is excluded from Git.

These decisions supersede earlier model-selection and demonstrator
implementation decisions where they conflict with the final scope.

Real-world validation, online adaptation and embedded deployment
remain future work.
