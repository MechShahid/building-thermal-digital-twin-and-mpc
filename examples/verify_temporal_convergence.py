"""Temporal convergence verification of the 1R1C model."""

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

t_end = 48.0 * 3600.0


# 3. Time-step refinement
time_steps = np.array([
    3600.0,
    1800.0,
    900.0,
    450.0,
    225.0,
    112.5,
])

errors_euler = []
errors_cn = []
errors_exact = []


# 4. Run simulations for each time step
for dt in time_steps:

    n_steps = int(t_end / dt)

    time = np.arange(n_steps + 1) * dt

    # Independent analytical reference
    T_analytical = 15.0 + 5.0 * np.exp(
        -time / 50000.0
    )

    T_euler = np.zeros(n_steps + 1)
    T_cn = np.zeros(n_steps + 1)
    T_exact = np.zeros(n_steps + 1)

    T_euler[0] = T_initial
    T_cn[0] = T_initial
    T_exact[0] = T_initial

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

    errors_euler.append(
        np.max(np.abs(T_euler - T_analytical))
    )

    errors_cn.append(
        np.max(np.abs(T_cn - T_analytical))
    )

    errors_exact.append(
        np.max(np.abs(T_exact - T_analytical))
    )


# 5. Convert errors to NumPy arrays
errors_euler = np.array(errors_euler)
errors_cn = np.array(errors_cn)
errors_exact = np.array(errors_exact)


# 6. Calculate observed convergence orders
orders_euler = np.log(
    errors_euler[:-1] / errors_euler[1:]
) / np.log(2.0)

orders_cn = np.log(
    errors_cn[:-1] / errors_cn[1:]
) / np.log(2.0)


# 7. Calculate fitted convergence orders
p_euler = np.polyfit(
    np.log(time_steps),
    np.log(errors_euler),
    1,
)[0]

p_cn = np.polyfit(
    np.log(time_steps),
    np.log(errors_cn),
    1,
)[0]


# 8. Print numerical results
print("=" * 85)
print("1R1C TEMPORAL CONVERGENCE VERIFICATION")
print("=" * 85)

print(
    f"{'dt [s]':>10}"
    f"{'Euler error':>18}"
    f"{'CN error':>18}"
    f"{'ZOH error':>18}"
    f"{'p Euler':>10}"
    f"{'p CN':>10}"
)

for i, dt in enumerate(time_steps):

    if i == 0:
        pe = "-"
        pc = "-"
    else:
        pe = f"{orders_euler[i-1]:.4f}"
        pc = f"{orders_cn[i-1]:.4f}"

    print(
        f"{dt:10.1f}"
        f"{errors_euler[i]:18.8e}"
        f"{errors_cn[i]:18.8e}"
        f"{errors_exact[i]:18.8e}"
        f"{pe:>10}"
        f"{pc:>10}"
    )

print("\nFitted convergence orders:")

print(f"Forward Euler:  {p_euler:.6f}")
print(f"Crank-Nicolson: {p_cn:.6f}")


# 9. Verification acceptance criteria
assert 0.9 <= p_euler <= 1.1, "V04 failed"

assert 1.8 <= p_cn <= 2.2, "V05 failed"

assert np.all(errors_exact <= 1.0e-8), (
    "V01 failed during time-step refinement"
)

print("\nV04 Forward Euler convergence: PASSED")
print("V05 Crank-Nicolson convergence: PASSED")
print("V01 Exact ZOH refinement check: PASSED")


# 10. Save numerical results
results = Path("results")
results.mkdir(exist_ok=True)

data = np.column_stack(
    (
        time_steps,
        errors_euler,
        errors_cn,
        errors_exact,
        np.insert(orders_euler, 0, np.nan),
        np.insert(orders_cn, 0, np.nan),
    )
)

np.savetxt(
    results / "1r1c_temporal_convergence.csv",
    data,
    delimiter=",",
    header=(
        "dt_s,euler_error_K,cn_error_K,"
        "zoh_error_K,euler_order,cn_order"
    ),
    comments="",
)


# 11. Theoretical convergence reference lines
reference_euler = errors_euler[0] * (
    time_steps / time_steps[0]
)

reference_cn = errors_cn[0] * (
    time_steps / time_steps[0]
)**2


# 12. Generate log-log convergence plot
fig, ax = plt.subplots(figsize=(7, 5))

ax.loglog(
    time_steps,
    errors_euler,
    "o-",
    label=f"Forward Euler (p={p_euler:.3f})",
)

ax.loglog(
    time_steps,
    errors_cn,
    "s-",
    label=f"Crank-Nicolson (p={p_cn:.3f})",
)

ax.loglog(
    time_steps,
    errors_exact,
    "^-",
    label="Exact ZOH",
)

ax.loglog(
    time_steps,
    reference_euler,
    "--",
    label="First-order reference",
)

ax.loglog(
    time_steps,
    reference_cn,
    "--",
    label="Second-order reference",
)

ax.set_xlabel("Time step [s]")
ax.set_ylabel("Maximum absolute error [K]")

ax.grid(True, which="both", alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    results / "1r1c_temporal_convergence.png",
    dpi=300,
)

plt.close(fig)

print("\nConvergence results saved successfully.")
print("=" * 85)
