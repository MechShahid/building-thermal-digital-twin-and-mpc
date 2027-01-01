"""Physical and numerical verification of the 1R1C model."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.thermal.model_1r1c import (
    ThermalParameters,
    ThermalModel1R1C,
)


# 1. Physical parameters
R = 0.005
C = 10.0e6

parameters = ThermalParameters(R=R, C=C)
model = ThermalModel1R1C(parameters)

T_initial = 20.0
T_outdoor = 5.0
Q_heating = 2000.0

dt = 900.0
t_end = 48.0 * 3600.0
n_steps = int(t_end / dt)

results = []


print("=" * 65)
print("1R1C PHYSICAL AND NUMERICAL VERIFICATION")
print("=" * 65)


# ============================================================
# V02: Steady-state equilibrium
# ============================================================

print("\nV02: STEADY-STATE EQUILIBRIUM")

T_ss_reference = 15.0

T_ss = model.steady_state(
    T_outdoor, Q_heating
)

Q_loss_ss = model.heat_loss(
    T_ss, T_outdoor
)

T_next_ss = model.step_exact(
    T_ss, T_outdoor, Q_heating, dt
)

steady_state_error = abs(
    T_ss - T_ss_reference
)

equilibrium_drift = abs(
    T_next_ss - T_ss_reference
)

heat_balance_ss = Q_heating - Q_loss_ss

print(f"Reference temperature: {T_ss_reference:.6f} deg C")
print(f"Model temperature:     {T_ss:.6f} deg C")
print(f"Heat supplied:         {Q_heating:.6f} W")
print(f"Heat lost:             {Q_loss_ss:.6f} W")
print(f"Net heat balance:      {heat_balance_ss:.6e} W")
print(f"Temperature error:     {steady_state_error:.6e} K")
print(f"Equilibrium drift:     {equilibrium_drift:.6e} K")

assert steady_state_error <= 1.0e-6
assert equilibrium_drift <= 1.0e-6
assert abs(heat_balance_ss) <= 1.0e-6

print("V02: PASSED")

results.append({
    "test": "V02",
    "description": "Steady-state equilibrium",
    "value": max(steady_state_error, equilibrium_drift),
    "unit": "K",
    "status": "PASSED",
})


# ============================================================
# V03: Energy conservation
# ============================================================

print("\nV03: ENERGY CONSERVATION")

T = T_initial

E_heating = 0.0
E_loss = 0.0

tau = R * C

# Independently specified analytical equilibrium
T_ss_reference = 15.0

for k in range(n_steps):

    T_next = model.step_exact(
        T, T_outdoor, Q_heating, dt
    )

    # Analytical integral of temperature over the step
    integral_T = (
        T_ss_reference * dt
        + (T - T_ss_reference)
        * tau
        * (-np.expm1(-dt / tau))
    )

    # Heating energy supplied during the step
    E_heating += Q_heating * dt

    # Integrated heat loss during the step
    E_loss += (
        integral_T - T_outdoor * dt
    ) / R

    T = T_next


# Change in stored thermal energy
E_stored = C * (T - T_initial)

# Energy conservation residual
energy_residual = (
    E_heating - E_loss - E_stored
)

# Normalise using total energy throughput
energy_scale = max(
    abs(E_heating) + abs(E_loss),
    abs(E_stored),
    1.0,
)

relative_energy_error = (
    abs(energy_residual) / energy_scale
)

print(f"Heating energy:       {E_heating / 3.6e6:.8f} kWh")
print(f"Heat loss:            {E_loss / 3.6e6:.8f} kWh")
print(f"Stored energy change: {E_stored / 3.6e6:.8f} kWh")
print(f"Energy residual:      {energy_residual:.8e} J")
print(f"Relative error:       {relative_energy_error:.8e}")

assert relative_energy_error <= 1.0e-6

print("V03: PASSED")

results.append({
    "test": "V03",
    "description": "Energy conservation",
    "value": relative_energy_error,
    "unit": "dimensionless",
    "status": "PASSED",
})


# ============================================================
# V06: Thermal stability
# ============================================================

print("\nV06: THERMAL STABILITY")

A, B, E, H = model.state_space()

eigenvalues = np.linalg.eigvals(A)

lambda_continuous = float(
    np.real(eigenvalues[0])
)

# Exact discrete-time eigenvalue
lambda_discrete = np.exp(
    lambda_continuous * dt
)

print(f"Continuous eigenvalue: {lambda_continuous:.8e} 1/s")
print(f"Discrete eigenvalue:   {lambda_discrete:.8f}")

assert np.all(np.real(eigenvalues) < 0.0)
assert abs(lambda_discrete) < 1.0

print("Continuous model: STABLE")
print("Discrete model:   STABLE")
print("V06: PASSED")

results.append({
    "test": "V06",
    "description": "Thermal stability",
    "value": lambda_continuous,
    "unit": "1/s",
    "status": "PASSED",
})


# ============================================================
# V08: Physical limiting cases
# ============================================================

print("\nV08: PHYSICAL LIMITING CASES")


# Case 1: Zero heating
T_zero_heating = model.step_exact(
    T_initial, T_outdoor, 0.0, dt
)

T_zero_heating_ss = model.steady_state(
    T_outdoor, 0.0
)

assert T_outdoor < T_zero_heating < T_initial
assert abs(T_zero_heating_ss - T_outdoor) <= 1.0e-6

print("\nCase 1: Zero heating")
print(f"Temperature after one step: {T_zero_heating:.6f} deg C")
print(f"Steady-state temperature:   {T_zero_heating_ss:.6f} deg C")
print("PASSED")


# Case 2: Exact thermal equilibrium
Q_equilibrium = 3000.0

T_equilibrium = model.step_exact(
    T_initial,
    T_outdoor,
    Q_equilibrium,
    dt,
)

assert abs(T_equilibrium - T_initial) <= 1.0e-6

print("\nCase 2: Heating balances heat loss")
print(f"Heating power:              {Q_equilibrium:.2f} W")
print(f"Temperature after one step: {T_equilibrium:.6f} deg C")
print("PASSED")


# Case 3: Increased thermal resistance
model_high_R = ThermalModel1R1C(
    ThermalParameters(R=2.0 * R, C=C)
)

Q_loss_original = model.heat_loss(
    T_initial, T_outdoor
)

Q_loss_high_R = model_high_R.heat_loss(
    T_initial, T_outdoor
)

T_ss_high_R = model_high_R.steady_state(
    T_outdoor, Q_heating
)

assert Q_loss_high_R < Q_loss_original

assert abs(
    Q_loss_high_R - 0.5 * Q_loss_original
) <= 1.0e-6

assert T_ss_high_R > T_ss

print("\nCase 3: Double thermal resistance")
print(f"Original heat loss:  {Q_loss_original:.2f} W")
print(f"Modified heat loss:  {Q_loss_high_R:.2f} W")
print(f"Original equilibrium: {T_ss:.6f} deg C")
print(f"Modified equilibrium: {T_ss_high_R:.6f} deg C")
print("PASSED")


# Case 4: Increased thermal capacitance
model_high_C = ThermalModel1R1C(
    ThermalParameters(R=R, C=2.0 * C)
)

rate_original = model.derivative(
    T_initial, T_outdoor, Q_heating
)

rate_high_C = model_high_C.derivative(
    T_initial, T_outdoor, Q_heating
)

T_ss_high_C = model_high_C.steady_state(
    T_outdoor, Q_heating
)

assert abs(rate_high_C) < abs(rate_original)

assert np.isclose(
    rate_high_C,
    0.5 * rate_original,
    rtol=1.0e-10,
    atol=0.0,
)

assert abs(T_ss_high_C - T_ss) <= 1.0e-6

assert np.isclose(
    model_high_C.time_constant,
    2.0 * model.time_constant,
)

print("\nCase 4: Double thermal capacitance")
print(f"Original rate: {rate_original * 3600:.6f} K/h")
print(f"Modified rate: {rate_high_C * 3600:.6f} K/h")
print(f"Original time constant: {model.time_constant / 3600:.6f} h")
print(f"Modified time constant: {model_high_C.time_constant / 3600:.6f} h")
print(f"Modified equilibrium: {T_ss_high_C:.6f} deg C")
print("PASSED")

print("\nV08: ALL FOUR LIMITING CASES PASSED")

results.append({
    "test": "V08",
    "description": "Physical limiting cases",
    "value": 4,
    "unit": "cases passed",
    "status": "PASSED",
})


# ============================================================
# Save verification results
# ============================================================

output_directory = Path("results")
output_directory.mkdir(exist_ok=True)

df = pd.DataFrame(results)

df.to_csv(
    output_directory / "1r1c_physical_verification.csv",
    index=False,
)

print("\n" + "=" * 65)
print("VERIFICATION SUMMARY")
print("=" * 65)

print(df.to_string(index=False))

print("\nAll physical verification tests passed.")
print("Results saved in results/")
print("=" * 65)
