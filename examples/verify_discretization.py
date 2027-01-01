"""Verification of general state-space ZOH discretisation."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from src.thermal.model_1r1c import (
    ThermalParameters,
    ThermalModel1R1C,
)

from src.thermal.discretization import discretize_zoh


# ============================================================
# Reference thermal model
# ============================================================

R = 0.005
C = 10.0e6

dt = 900.0

T_initial = 20.0
T_outdoor = 5.0
Q_heating = 2000.0

model = ThermalModel1R1C(
    ThermalParameters(R=R, C=C)
)

A, B, E, H = model.state_space()

Ad, Bd, Ed = discretize_zoh(A, B, E, dt)

results = []

print("=" * 65)
print("GENERAL STATE-SPACE DISCRETISATION VERIFICATION")
print("=" * 65)


# ============================================================
# Test 1: Analytical discrete matrices
# ============================================================

print("\nTEST 1: ANALYTICAL DISCRETE MATRICES")

decay = np.exp(-dt / (R * C))

Ad_reference = decay
Bd_reference = R * (1.0 - decay)
Ed_reference = 1.0 - decay

error_Ad = abs(Ad[0, 0] - Ad_reference)
error_Bd = abs(Bd[0, 0] - Bd_reference)
error_Ed = abs(Ed[0, 0] - Ed_reference)

print(f"Ad numerical:  {Ad[0, 0]:.12e}")
print(f"Ad analytical: {Ad_reference:.12e}")

print(f"Bd numerical:  {Bd[0, 0]:.12e}")
print(f"Bd analytical: {Bd_reference:.12e}")

print(f"Ed numerical:  {Ed[0, 0]:.12e}")
print(f"Ed analytical: {Ed_reference:.12e}")

print(f"Ad error: {error_Ad:.8e}")
print(f"Bd error: {error_Bd:.8e}")
print(f"Ed error: {error_Ed:.8e}")

assert error_Ad <= 1.0e-12
assert error_Bd <= 1.0e-12
assert error_Ed <= 1.0e-12

print("TEST 1: PASSED")

results.append({
    "test": "1",
    "description": "Analytical discrete matrices",
    "error": max(error_Ad, error_Bd, error_Ed),
    "tolerance": 1.0e-12,
    "status": "PASSED",
})


# ============================================================
# Test 2: Single-step temperature prediction
# ============================================================

print("\nTEST 2: SINGLE-STEP PREDICTION")

x = np.array([T_initial])
u = np.array([Q_heating])
d = np.array([T_outdoor])

x_next = Ad @ x + Bd @ u + Ed @ d

T_reference = model.step_exact(
    T_initial,
    T_outdoor,
    Q_heating,
    dt,
)

single_step_error = abs(
    x_next[0] - T_reference
)

print(f"Matrix prediction: {x_next[0]:.12f} deg C")
print(f"Scalar prediction: {T_reference:.12f} deg C")
print(f"Temperature error: {single_step_error:.8e} K")

assert single_step_error <= 1.0e-10

print("TEST 2: PASSED")

results.append({
    "test": "2",
    "description": "Single-step prediction",
    "error": single_step_error,
    "tolerance": 1.0e-10,
    "status": "PASSED",
})


# ============================================================
# Test 3: Complete 48-hour simulation
# ============================================================

print("\nTEST 3: COMPLETE 48-HOUR SIMULATION")

t_end = 48.0 * 3600.0
n_steps = int(t_end / dt)

time = np.arange(n_steps + 1) * dt

temperature = np.zeros(n_steps + 1)
temperature[0] = T_initial

x = np.array([T_initial])

for k in range(n_steps):

    x = Ad @ x + Bd @ u + Ed @ d

    temperature[k + 1] = x[0]


# Independent analytical benchmark
temperature_reference = (
    15.0 + 5.0 * np.exp(-time / 50000.0)
)

simulation_error = np.max(
    np.abs(temperature - temperature_reference)
)

print(f"Final matrix temperature:     {temperature[-1]:.12f} deg C")
print(f"Final analytical temperature: {temperature_reference[-1]:.12f} deg C")
print(f"Maximum temperature error:    {simulation_error:.8e} K")

assert simulation_error <= 1.0e-8

print("TEST 3: PASSED")

results.append({
    "test": "3",
    "description": "48-hour analytical comparison",
    "error": simulation_error,
    "tolerance": 1.0e-8,
    "status": "PASSED",
})


# ============================================================
# Test 4: Singular state matrix
# ============================================================

print("\nTEST 4: SINGULAR STATE MATRIX")

A_singular = np.array([[0.0]])
B_singular = np.array([[1.0 / C]])
E_singular = np.array([[0.0]])

Ads, Bds, Eds = discretize_zoh(
    A_singular,
    B_singular,
    E_singular,
    dt,
)

x_singular = (
    Ads @ np.array([T_initial])
    + Bds @ u
    + Eds @ d
)

# Analytical solution for perfectly insulated building
T_singular_reference = (
    T_initial + Q_heating * dt / C
)

singular_error = abs(
    x_singular[0] - T_singular_reference
)

print(f"Matrix prediction:     {x_singular[0]:.12f} deg C")
print(f"Analytical prediction: {T_singular_reference:.12f} deg C")
print(f"Temperature error:     {singular_error:.8e} K")

assert singular_error <= 1.0e-10

print("TEST 4: PASSED")

results.append({
    "test": "4",
    "description": "Singular state matrix",
    "error": singular_error,
    "tolerance": 1.0e-10,
    "status": "PASSED",
})


# ============================================================
# Test 5: Multiple coupled temperature states
# ============================================================

print("\nTEST 5: MULTIPLE COUPLED STATES")

# Illustrative two-state thermal system
R_ae = 0.002
R_eo = 0.003

C_a = 2.0e6
C_e = 8.0e6

# State order: indoor air, building envelope
A_multi = np.array([
    [
        -1.0 / (R_ae * C_a),
         1.0 / (R_ae * C_a),
    ],
    [
         1.0 / (R_ae * C_e),
        -(1.0 / R_ae + 1.0 / R_eo) / C_e,
    ],
])

B_multi = np.array([
    [1.0 / C_a],
    [0.0],
])

E_multi = np.array([
    [0.0],
    [1.0 / (R_eo * C_e)],
])

Adm, Bdm, Edm = discretize_zoh(
    A_multi,
    B_multi,
    E_multi,
    dt,
)

x_initial_multi = np.array([20.0, 15.0])

x_matrix = np.zeros((n_steps + 1, 2))
x_matrix[0] = x_initial_multi

for k in range(n_steps):

    x_matrix[k + 1] = (
        Adm @ x_matrix[k]
        + Bdm @ u
        + Edm @ d
    )


# Independent reference integration using physical heat balances
def reference_rhs(t, x):

    T_air, T_envelope = x

    Q_air_envelope = (
        T_air - T_envelope
    ) / R_ae

    Q_envelope_outdoor = (
        T_envelope - T_outdoor
    ) / R_eo

    dT_air = (
        Q_heating - Q_air_envelope
    ) / C_a

    dT_envelope = (
        Q_air_envelope - Q_envelope_outdoor
    ) / C_e

    return [dT_air, dT_envelope]


solution = solve_ivp(
    reference_rhs,
    (0.0, t_end),
    x_initial_multi,
    method="DOP853",
    t_eval=time,
    rtol=1.0e-12,
    atol=1.0e-12,
)

assert solution.success, solution.message

x_reference = solution.y.T

state_errors = np.max(
    np.abs(x_matrix - x_reference),
    axis=0,
)

multi_state_error = np.max(state_errors)

print(f"Final air temperature:      {x_matrix[-1, 0]:.10f} deg C")
print(f"Final envelope temperature: {x_matrix[-1, 1]:.10f} deg C")

print(f"Maximum air error:      {state_errors[0]:.8e} K")
print(f"Maximum envelope error: {state_errors[1]:.8e} K")

assert multi_state_error <= 1.0e-8

print("TEST 5: PASSED")

results.append({
    "test": "5",
    "description": "Multiple coupled states",
    "error": multi_state_error,
    "tolerance": 1.0e-8,
    "status": "PASSED",
})


# ============================================================
# Save verification results
# ============================================================

output_directory = Path("results")
output_directory.mkdir(exist_ok=True)

df = pd.DataFrame(results)

df.to_csv(
    output_directory / "discretization_verification.csv",
    index=False,
)

print("\n" + "=" * 65)
print("DISCRETISATION VERIFICATION SUMMARY")
print("=" * 65)

print(df.to_string(index=False))

print("\nAll five discretisation tests passed.")
print("Results saved in results/")
print("=" * 65)
