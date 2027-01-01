"""Analytical verification of the 1R1C thermal model."""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.thermal.model_1r1c import (
    ThermalParameters,
    ThermalModel1R1C,
)


# 1. Physical parameters
parameters = ThermalParameters(
    R=0.005,
    C=10.0e6,
)

model = ThermalModel1R1C(parameters)


# 2. Initial and boundary conditions
T_initial = 20.0
T_outdoor = 5.0
Q_heating = 2000.0

dt = 900.0
t_end = 48.0 * 3600.0

n_steps = int(t_end / dt)

time = np.arange(n_steps + 1) * dt


# 3. Independent analytical reference
T_analytical = 15.0 + 5.0 * np.exp(
    -time / 50000.0
)


# 4. Initialise numerical solutions
T_euler = np.zeros(n_steps + 1)
T_cn = np.zeros(n_steps + 1)
T_exact = np.zeros(n_steps + 1)

T_euler[0] = T_initial
T_cn[0] = T_initial
T_exact[0] = T_initial


# 5. Time integration
for k in range(n_steps):

    T_euler[k + 1] = model.step_euler(
        T_euler[k], T_outdoor, Q_heating, dt
    )

    T_cn[k + 1] = model.step_crank_nicolson(
        T_cn[k], T_outdoor, Q_heating, dt
    )

    T_exact[k + 1] = model.step_exact(
        T_exact[k], T_outdoor, Q_heating, dt
    )


# 6. Calculate numerical errors
error_euler = np.max(
    np.abs(T_euler - T_analytical)
)

error_cn = np.max(
    np.abs(T_cn - T_analytical)
)

error_exact = np.max(
    np.abs(T_exact - T_analytical)
)


# 7. Print verification results
print("=" * 60)
print("1R1C THERMAL MODEL VERIFICATION")
print("=" * 60)

print(f"Thermal resistance: {model.R:.6f} K/W")
print(f"Thermal capacitance: {model.C:.2e} J/K")

print(f"Initial temperature: {T_initial:.2f} deg C")
print(f"Outdoor temperature: {T_outdoor:.2f} deg C")
print(f"Heating power: {Q_heating:.2f} W")

print(
    f"Initial heat loss: "
    f"{model.heat_loss(T_initial, T_outdoor):.2f} W"
)

print(
    f"Steady-state temperature: "
    f"{model.steady_state(T_outdoor, Q_heating):.4f} deg C"
)

print(
    f"Thermal time constant: "
    f"{model.time_constant / 3600:.4f} h"
)

print(f"Time step: {dt:.1f} s")
print(f"Number of steps: {n_steps}")

print("\nFinal temperatures:")

print(f"Analytical:     {T_analytical[-1]:.8f} deg C")
print(f"Forward Euler:  {T_euler[-1]:.8f} deg C")
print(f"Crank-Nicolson: {T_cn[-1]:.8f} deg C")
print(f"Exact ZOH:      {T_exact[-1]:.8f} deg C")

print("\nMaximum absolute temperature errors:")

print(f"Forward Euler:  {error_euler:.8e} K")
print(f"Crank-Nicolson: {error_cn:.8e} K")
print(f"Exact ZOH:      {error_exact:.8e} K")


# 8. Verification acceptance criterion
assert error_exact <= 1.0e-8, "V01 failed"

print("\nV01 analytical verification: PASSED")


# 9. Save results
results = Path("results")
results.mkdir(exist_ok=True)

data = np.column_stack(
    (
        time,
        T_analytical,
        T_euler,
        T_cn,
        T_exact,
    )
)

np.savetxt(
    results / "1r1c_verification.csv",
    data,
    delimiter=",",
    header="time_s,analytical_C,euler_C,cn_C,zoh_C",
    comments="",
)


# 10. Temperature comparison
fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    time / 3600,
    T_analytical,
    label="Analytical",
    linewidth=2,
)

ax.plot(
    time / 3600,
    T_euler,
    "--",
    label="Forward Euler",
)

ax.plot(
    time / 3600,
    T_cn,
    "-.",
    label="Crank-Nicolson",
)

ax.plot(
    time / 3600,
    T_exact,
    ":",
    label="Exact ZOH",
)

ax.set_xlabel("Time [h]")
ax.set_ylabel("Indoor temperature [deg C]")
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    results / "1r1c_temperature_verification.png",
    dpi=300,
)

plt.close(fig)


# 11. Numerical error comparison
fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    time / 3600,
    np.abs(T_euler - T_analytical),
    label="Forward Euler",
)

ax.plot(
    time / 3600,
    np.abs(T_cn - T_analytical),
    label="Crank-Nicolson",
)

ax.plot(
    time / 3600,
    np.abs(T_exact - T_analytical),
    label="Exact ZOH",
)

ax.set_xlabel("Time [h]")
ax.set_ylabel("Absolute temperature error [K]")
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    results / "1r1c_numerical_error.png",
    dpi=300,
)

plt.close(fig)

print("\nResults saved successfully in results/")
print("=" * 60)
