
"""Numerical and physical verification of the 2R2C model."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from src.thermal.model_2r2c import (
    ThermalParameters2R2C,
    ThermalModel2R2C,
)


# --------------------------------------------------
# 1. Physical parameters and simulation settings
# --------------------------------------------------

R_ae = 0.002
R_eo = 0.003

C_a = 2.0e6
C_e = 8.0e6

T_outdoor = 5.0
Q_heating = 2000.0

x_initial = np.array([20.0, 15.0])

dt = 900.0
duration = 48.0 * 3600.0

parameters = ThermalParameters2R2C(
    R_ae=R_ae,
    R_eo=R_eo,
    C_a=C_a,
    C_e=C_e,
)

model = ThermalModel2R2C(parameters)

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

records = []


def record(test, description, value, passed):

    records.append({
        "test": test,
        "description": description,
        "value": value,
        "status": "PASSED" if passed else "FAILED",
    })


# --------------------------------------------------
# 2. Independent reference solution
# --------------------------------------------------

def reference_rhs(t, x):

    T_a, T_e = x

    dT_a = (
        2000.0 - (T_a - T_e) / 0.002
    ) / 2.0e6

    dT_e = (
        (T_a - T_e) / 0.002
        - (T_e - 5.0) / 0.003
    ) / 8.0e6

    return [dT_a, dT_e]


reference = solve_ivp(
    reference_rhs,
    (0.0, duration),
    x_initial,
    method="DOP853",
    rtol=1e-12,
    atol=1e-12,
    dense_output=True,
)

assert reference.success


# --------------------------------------------------
# 3. General simulation function
# --------------------------------------------------

def simulate(step_function, dt):

    n_steps = int(round(duration / dt))

    time = np.linspace(
        0.0, duration, n_steps + 1
    )

    temperature = np.zeros((n_steps + 1, 2))

    temperature[0] = x_initial

    for k in range(n_steps):

        temperature[k + 1] = step_function(
            temperature[k],
            T_outdoor,
            Q_heating,
            dt,
        )

    return time, temperature


# --------------------------------------------------
# 4. V01: Exact ZOH verification
# --------------------------------------------------

time, exact = simulate(model.step_exact, dt)

reference_temperature = reference.sol(time).T

exact_error = np.max(
    np.abs(exact - reference_temperature)
)

record(
    "V01",
    "Exact ZOH reference comparison",
    exact_error,
    exact_error <= 1e-8,
)


# --------------------------------------------------
# 5. V02: Steady-state verification
# --------------------------------------------------

expected_steady = np.array([15.0, 11.0])

calculated_steady = model.steady_state(
    T_outdoor, Q_heating
)

steady_error = np.max(
    np.abs(calculated_steady - expected_steady)
)

steady_next = model.step_exact(
    expected_steady,
    T_outdoor,
    Q_heating,
    dt,
)

fixed_point_error = np.max(
    np.abs(steady_next - expected_steady)
)

steady_error = max(
    steady_error, fixed_point_error
)

record(
    "V02",
    "Steady-state equilibrium",
    steady_error,
    steady_error <= 1e-6,
)


# --------------------------------------------------
# 6. V03: Energy conservation
# --------------------------------------------------

# Integrate outdoor heat loss independently using
# Gaussian quadrature within every time interval.

nodes, weights = np.polynomial.legendre.leggauss(8)

E_loss = 0.0

for k in range(len(time) - 1):

    t_start = time[k]
    t_end = time[k + 1]

    midpoint = 0.5 * (t_start + t_end)
    half_width = 0.5 * (t_end - t_start)

    quadrature_times = midpoint + half_width * nodes

    T_envelope = reference.sol(quadrature_times)[1]

    Q_loss = (T_envelope - T_outdoor) / R_eo

    E_loss += half_width * np.dot(weights, Q_loss)


E_heating = Q_heating * duration

E_stored = (
    C_a * (exact[-1, 0] - x_initial[0])
    + C_e * (exact[-1, 1] - x_initial[1])
)

energy_residual = E_heating - E_loss - E_stored

relative_energy_error = abs(energy_residual) / max(
    abs(E_heating) + abs(E_loss),
    abs(E_stored),
    1.0,
)

record(
    "V03",
    "Energy conservation",
    relative_energy_error,
    relative_energy_error <= 1e-6,
)


# --------------------------------------------------
# 7. V04 and V05: Temporal convergence
# --------------------------------------------------

time_steps = np.array([
    3600.0,
    1800.0,
    900.0,
    450.0,
    225.0,
    112.5,
    56.25,
    28.125,
])


euler_errors = []
cn_errors = []

for step in time_steps:

    t_euler, euler = simulate(
        model.step_euler, step
    )

    t_cn, cn = simulate(
        model.step_crank_nicolson, step
    )

    euler_reference = reference.sol(t_euler).T
    cn_reference = reference.sol(t_cn).T

    euler_errors.append(
        np.max(np.abs(euler - euler_reference))
    )

    cn_errors.append(
        np.max(np.abs(cn - cn_reference))
    )


euler_errors = np.array(euler_errors)
cn_errors = np.array(cn_errors)


# Full-range convergence orders

euler_order_full = np.polyfit(
    np.log(time_steps),
    np.log(euler_errors),
    1,
)[0]

cn_order_full = np.polyfit(
    np.log(time_steps),
    np.log(cn_errors),
    1,
)[0]


# Select the asymptotic convergence region

A, _, _, _ = model.state_space()

tau_fast = 1.0 / np.max(
    np.abs(np.linalg.eigvals(A))
)

fine_mask = time_steps <= 0.15 * tau_fast


# Asymptotic convergence orders

euler_order = np.polyfit(
    np.log(time_steps[fine_mask]),
    np.log(euler_errors[fine_mask]),
    1,
)[0]

cn_order = np.polyfit(
    np.log(time_steps[fine_mask]),
    np.log(cn_errors[fine_mask]),
    1,
)[0]



record(
    "V04",
    "Forward Euler convergence order",
    euler_order,
    0.9 <= euler_order <= 1.1,
)

record(
    "V05",
    "Crank-Nicolson convergence order",
    cn_order,
    1.8 <= cn_order <= 2.2,
)


# --------------------------------------------------
# 8. V06: Thermal stability
# --------------------------------------------------

A, B, E, H = model.state_space()

eigenvalues = np.linalg.eigvals(A)

Ad, Bd, Ed = model.discrete_matrices(dt)

discrete_eigenvalues = np.linalg.eigvals(Ad)

stable = (
    np.all(np.real(eigenvalues) < 0.0)
    and np.all(np.abs(discrete_eigenvalues) < 1.0)
)

record(
    "V06",
    "Thermal stability",
    np.max(np.real(eigenvalues)),
    stable,
)


# --------------------------------------------------
# 9. V08: Physical limiting cases
# --------------------------------------------------

# Case 1: No heating, long-term outdoor equilibrium.

zero_heating = model.step_exact(
    x_initial,
    T_outdoor,
    0.0,
    1000.0 * 3600.0,
)

case_1 = np.allclose(
    zero_heating,
    [T_outdoor, T_outdoor],
    atol=1e-6,
    rtol=0.0,
)


# Case 2: Uniform temperature, no heating.

uniform_state = np.array([5.0, 5.0])

uniform_derivative = model.derivative(
    uniform_state, 5.0, 0.0
)

case_2 = np.allclose(
    uniform_derivative,
    [0.0, 0.0],
    atol=1e-12,
    rtol=0.0,
)


# Case 3: Increasing capacitance reduces the
# corresponding temperature change rate.

larger_capacity = ThermalModel2R2C(
    ThermalParameters2R2C(
        R_ae, R_eo, 2.0 * C_a, 2.0 * C_e
    )
)

original_rate = model.derivative(
    x_initial, T_outdoor, Q_heating
)

new_rate = larger_capacity.derivative(
    x_initial, T_outdoor, Q_heating
)

case_3 = np.allclose(
    new_rate,
    0.5 * original_rate,
    atol=1e-12,
    rtol=0.0,
)


# Case 4: Increasing resistance reduces heat flow
# for a fixed temperature difference.

larger_resistance = ThermalModel2R2C(
    ThermalParameters2R2C(
        2.0 * R_ae, 2.0 * R_eo, C_a, C_e
    )
)

original_flows = np.array(
    model.heat_flows(x_initial, T_outdoor)
)

new_flows = np.array(
    larger_resistance.heat_flows(
        x_initial, T_outdoor
    )
)

case_4 = np.allclose(
    new_flows,
    0.5 * original_flows,
    atol=1e-10,
    rtol=0.0,
)

cases = [case_1, case_2, case_3, case_4]

record(
    "V08",
    "Physical limiting cases",
    sum(cases),
    all(cases),
)


# --------------------------------------------------
# 10. Save numerical results
# --------------------------------------------------

verification = pd.DataFrame(records)

verification.to_csv(
    results_dir / "2r2c_verification.csv",
    index=False,
)

pd.DataFrame({
    "time_h": time / 3600.0,
    "T_air_ZOH": exact[:, 0],
    "T_envelope_ZOH": exact[:, 1],
    "T_air_reference": reference_temperature[:, 0],
    "T_envelope_reference": reference_temperature[:, 1],
}).to_csv(
    results_dir / "2r2c_temperature_history.csv",
    index=False,
)

pd.DataFrame({
    "dt_s": time_steps,
    "euler_error_K": euler_errors,
    "cn_error_K": cn_errors,
}).to_csv(
    results_dir / "2r2c_temporal_convergence.csv",
    index=False,
)


# --------------------------------------------------
# 11. Temperature evolution plot
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    time / 3600.0,
    exact[:, 0],
    label="Indoor temperature",
)

plt.plot(
    time / 3600.0,
    exact[:, 1],
    label="Envelope temperature",
)

plt.axhline(
    15.0, linestyle="--",
    label="Indoor steady state",
)

plt.axhline(
    11.0, linestyle=":",
    label="Envelope steady state",
)

plt.xlabel("Time (h)")
plt.ylabel("Temperature (deg C)")
plt.title("2R2C thermal response")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results_dir / "2r2c_temperature_response.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 12. Temporal convergence plot
# --------------------------------------------------

plt.figure(figsize=(7, 5))

plt.loglog(
    time_steps,
    euler_errors,
    "o-",
    label="Forward Euler",
)

plt.loglog(
    time_steps,
    cn_errors,
    "s-",
    label="Crank-Nicolson",
)

plt.xlabel("Time step (s)")
plt.ylabel("Maximum absolute error (K)")
plt.title("2R2C temporal convergence")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results_dir / "2r2c_temporal_convergence.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 13. Display verification results
# --------------------------------------------------

print("\n2R2C VERIFICATION RESULTS\n")

print(verification.to_string(index=False))

print("\nFinal temperatures after 48 hours:")

print(f"Indoor:   {exact[-1, 0]:.8f} deg C")
print(f"Envelope: {exact[-1, 1]:.8f} deg C")

print("\nTemporal convergence analysis:")

print(f"Fastest time constant: {tau_fast:.4f} s")

print("Selected fine time steps:")
print(time_steps[fine_mask])

print(f"Euler full-range order: {euler_order_full:.6f}")
print(f"Euler asymptotic order: {euler_order:.6f}")

print(f"CN full-range order: {cn_order_full:.6f}")
print(f"CN asymptotic order: {cn_order:.6f}")
print("\nContinuous eigenvalues:")
print(eigenvalues)

print("\nEnergy balance:")

print(f"Heating: {E_heating / 3.6e6:.6f} kWh")
print(f"Loss:    {E_loss / 3.6e6:.6f} kWh")
print(f"Stored:  {E_stored / 3.6e6:.6f} kWh")

assert all(
    verification["status"] == "PASSED"
), "One or more verification tests failed."

print("\nAll 2R2C verification tests passed.")
