
"""Numerical and physical verification of the 4R3C model."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from src.thermal.model_4r3c import (
    ThermalParameters4R3C,
    ThermalModel4R3C,
)


# --------------------------------------------------
# 1. Physical parameters
# --------------------------------------------------

R_ae = 0.002
R_eo = 0.003
R_ao = 0.010
R_fa = 0.001

C_a = 2.0e6
C_e = 8.0e6
C_f = 5.0e6

T_outdoor = 5.0
Q_heating = 2000.0

x_initial = np.array([20.0, 15.0, 25.0])

dt = 900.0
duration = 48.0 * 3600.0

parameters = ThermalParameters4R3C(
    R_ae, R_eo, R_ao, R_fa,
    C_a, C_e, C_f
)

model = ThermalModel4R3C(parameters)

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

    T_a, T_e, T_f = x

    dT_a = (
        (T_f - T_a) / 0.001
        - (T_a - T_e) / 0.002
        - (T_a - 5.0) / 0.010
    ) / 2.0e6

    dT_e = (
        (T_a - T_e) / 0.002
        - (T_e - 5.0) / 0.003
    ) / 8.0e6

    dT_f = (
        2000.0
        - (T_f - T_a) / 0.001
    ) / 5.0e6

    return [dT_a, dT_e, dT_f]


reference = solve_ivp(
    reference_rhs,
    (0.0, duration),
    x_initial,
    method="DOP853",
    rtol=1e-12,
    atol=1e-12,
    max_step=105.096533,
    dense_output=True,
)

assert reference.success


# --------------------------------------------------
# 3. General simulation function
# --------------------------------------------------

def simulate(step_function, dt):

    n_steps = int(round(duration / dt))

    assert np.isclose(n_steps * dt, duration)

    time = np.linspace(
        0.0, duration, n_steps + 1
    )

    temperature = np.zeros((n_steps + 1, 3))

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
# 5. V02: Independent steady-state solution
# --------------------------------------------------

R_envelope = R_ae + R_eo

R_equivalent = 1.0 / (
    1.0 / R_envelope + 1.0 / R_ao
)

T_a_ss = T_outdoor + Q_heating * R_equivalent

Q_envelope = (
    T_a_ss - T_outdoor
) / R_envelope

T_e_ss = T_outdoor + Q_envelope * R_eo

T_f_ss = T_a_ss + Q_heating * R_fa

expected_steady = np.array([
    T_a_ss, T_e_ss, T_f_ss
])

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

nodes, weights = np.polynomial.legendre.leggauss(8)

E_loss_envelope = 0.0
E_loss_direct = 0.0

for k in range(len(time) - 1):

    t_start = time[k]
    t_end = time[k + 1]

    midpoint = 0.5 * (t_start + t_end)
    half_width = 0.5 * (t_end - t_start)

    quadrature_times = midpoint + half_width * nodes

    temperatures = reference.sol(quadrature_times)

    T_air = temperatures[0]
    T_envelope = temperatures[1]

    Q_eo = (T_envelope - T_outdoor) / R_eo

    Q_ao = (T_air - T_outdoor) / R_ao

    E_loss_envelope += (
        half_width * np.dot(weights, Q_eo)
    )

    E_loss_direct += (
        half_width * np.dot(weights, Q_ao)
    )


E_loss = E_loss_envelope + E_loss_direct

E_heating = Q_heating * duration

E_stored = (
    C_a * (exact[-1, 0] - x_initial[0])
    + C_e * (exact[-1, 1] - x_initial[1])
    + C_f * (exact[-1, 2] - x_initial[2])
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

A, B, E, H = model.state_space()

eigenvalues = np.linalg.eigvals(A)

tau_fast = 1.0 / np.max(
    np.abs(eigenvalues)
)

# Keep the time steps inside the Euler stability
# limit, while including a coarse refinement region.

time_steps = 900.0 / (2.0 ** np.arange(8))

assert np.all(
    np.abs(
        1.0 + time_steps[0] * eigenvalues
    ) < 1.0
)

fine_mask = time_steps <= 0.15 * tau_fast

assert np.sum(fine_mask) >= 5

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

# Case 1: No heating, long-term equilibrium.

zero_heating = model.step_exact(
    x_initial,
    T_outdoor,
    0.0,
    1000.0 * 3600.0,
)

case_1 = np.allclose(
    zero_heating,
    [T_outdoor, T_outdoor, T_outdoor],
    atol=1e-6,
    rtol=0.0,
)


# Case 2: Uniform temperature, no heating.

uniform_state = np.array([5.0, 5.0, 5.0])

uniform_derivative = model.derivative(
    uniform_state, 5.0, 0.0
)

case_2 = np.allclose(
    uniform_derivative,
    [0.0, 0.0, 0.0],
    atol=1e-12,
    rtol=0.0,
)


# Case 3: Double all thermal capacitances.

larger_capacity = ThermalModel4R3C(
    ThermalParameters4R3C(
        R_ae, R_eo, R_ao, R_fa,
        2.0 * C_a,
        2.0 * C_e,
        2.0 * C_f,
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


# Case 4: Double all thermal resistances.

larger_resistance = ThermalModel4R3C(
    ThermalParameters4R3C(
        2.0 * R_ae,
        2.0 * R_eo,
        2.0 * R_ao,
        2.0 * R_fa,
        C_a, C_e, C_f,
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


# Case 5: Floor heating increases floor temperature
# immediately, but not indoor temperature directly.

rate_without_heat = model.derivative(
    x_initial, T_outdoor, 0.0
)

rate_with_heat = model.derivative(
    x_initial, T_outdoor, Q_heating
)

expected_difference = np.array([
    0.0,
    0.0,
    Q_heating / C_f,
])

case_5 = np.allclose(
    rate_with_heat - rate_without_heat,
    expected_difference,
    atol=1e-12,
    rtol=0.0,
)

cases = [
    case_1,
    case_2,
    case_3,
    case_4,
    case_5,
]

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
    results_dir / "4r3c_verification.csv",
    index=False,
)

pd.DataFrame({
    "time_h": time / 3600.0,
    "T_air_ZOH": exact[:, 0],
    "T_envelope_ZOH": exact[:, 1],
    "T_floor_ZOH": exact[:, 2],
    "T_air_reference": reference_temperature[:, 0],
    "T_envelope_reference": reference_temperature[:, 1],
    "T_floor_reference": reference_temperature[:, 2],
}).to_csv(
    results_dir / "4r3c_temperature_history.csv",
    index=False,
)

pd.DataFrame({
    "dt_s": time_steps,
    "euler_error_K": euler_errors,
    "cn_error_K": cn_errors,
    "asymptotic_region": fine_mask,
}).to_csv(
    results_dir / "4r3c_temporal_convergence.csv",
    index=False,
)


# --------------------------------------------------
# 11. Temperature evolution plot
# --------------------------------------------------

plt.figure(figsize=(8, 5))

labels = [
    "Indoor",
    "Envelope",
    "Floor",
]

colors = [
    "tab:blue",
    "tab:orange",
    "tab:green",
]

for i in range(3):

    plt.plot(
        time / 3600.0,
        exact[:, i],
        color=colors[i],
        label=labels[i] + " temperature",
    )

    plt.axhline(
        expected_steady[i],
        color=colors[i],
        linestyle="--",
        alpha=0.6,
        label=labels[i] + " steady state",
    )

plt.xlabel("Time (h)")
plt.ylabel("Temperature (deg C)")
plt.title("4R3C thermal response")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results_dir / "4r3c_temperature_response.png",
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

plt.axvspan(
    np.min(time_steps),
    np.max(time_steps[fine_mask]),
    alpha=0.12,
    color="gray",
    label="Asymptotic fitting region",
)

plt.xlabel("Time step (s)")
plt.ylabel("Maximum absolute error (K)")
plt.title("4R3C temporal convergence")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results_dir / "4r3c_temporal_convergence.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 13. Display verification results
# --------------------------------------------------

print("\n4R3C VERIFICATION RESULTS\n")

print(verification.to_string(index=False))

print("\nFinal temperatures after 48 hours:")

print(f"Indoor:   {exact[-1, 0]:.8f} deg C")
print(f"Envelope: {exact[-1, 1]:.8f} deg C")
print(f"Floor:    {exact[-1, 2]:.8f} deg C")

print("\nAnalytical equilibrium temperatures:")
print(expected_steady)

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

print("\nThermal time constants (hours):")
print(-1.0 / np.real(eigenvalues) / 3600.0)

print("\nEnergy balance:")

print(f"Heating:       {E_heating / 3.6e6:.6f} kWh")
print(f"Envelope loss: {E_loss_envelope / 3.6e6:.6f} kWh")
print(f"Direct loss:   {E_loss_direct / 3.6e6:.6f} kWh")
print(f"Total loss:    {E_loss / 3.6e6:.6f} kWh")
print(f"Stored:        {E_stored / 3.6e6:.6f} kWh")

assert all(
    verification["status"] == "PASSED"
), "One or more verification tests failed."

print("\nAll 4R3C verification tests passed.")
