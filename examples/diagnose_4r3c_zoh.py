
"""Investigate the 4R3C exact ZOH verification failure."""

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


# --------------------------------------------------
# 1. Load existing verification results
# --------------------------------------------------

data = pd.read_csv(
    "results/4r3c_temperature_history.csv"
)

time = data["time_h"].to_numpy() * 3600.0

zoh = data[
    ["T_air_ZOH",
     "T_envelope_ZOH",
     "T_floor_ZOH"]
].to_numpy()

reference = data[
    ["T_air_reference",
     "T_envelope_reference",
     "T_floor_reference"]
].to_numpy()

state_names = ["Indoor", "Envelope", "Floor"]

tolerance = 1e-8


# --------------------------------------------------
# 2. Independent physical parameters
# --------------------------------------------------

R_ae = 0.002
R_eo = 0.003
R_ao = 0.010
R_fa = 0.001

C_a = 2.0e6
C_e = 8.0e6
C_f = 5.0e6

x_initial = np.array([20.0, 15.0, 25.0])


# --------------------------------------------------
# 3. Independently construct system matrix
# --------------------------------------------------

A = np.array([
    [
        -(1/R_ae + 1/R_ao + 1/R_fa) / C_a,
        1 / (R_ae * C_a),
        1 / (R_fa * C_a),
    ],
    [
        1 / (R_ae * C_e),
        -(1/R_ae + 1/R_eo) / C_e,
        0.0,
    ],
    [
        1 / (R_fa * C_f),
        0.0,
        -1 / (R_fa * C_f),
    ],
])

# Independently derived equilibrium temperatures.

x_ss = np.array([
    35.0 / 3.0,
    9.0,
    41.0 / 3.0,
])


# --------------------------------------------------
# 4. Analytical eigenvalue solution
# --------------------------------------------------

eigenvalues, V = np.linalg.eig(A)

coefficients = np.linalg.solve(
    V, x_initial - x_ss
)

analytical = np.zeros_like(zoh)

for k, t in enumerate(time):

    analytical[k] = np.real(
        x_ss + V @ (
            np.exp(eigenvalues * t)
            * coefficients
        )
    )


# --------------------------------------------------
# 5. Error diagnostic function
# --------------------------------------------------

def compare(name, solution, target):

    error = np.abs(solution - target)

    row, col = np.unravel_index(
        np.argmax(error), error.shape
    )

    maximum_error = error[row, col]

    print(f"\n{name}")

    print(f"Maximum error: {maximum_error:.10e} K")

    print(f"Time: {time[row] / 3600.0:.4f} h")

    print(f"State: {state_names[col]}")

    print(f"Solution: {solution[row, col]:.12f}")

    print(f"Target:   {target[row, col]:.12f}")

    print("Maximum errors by state:")

    for i, state in enumerate(state_names):

        print(
            f"  {state}: "
            f"{np.max(error[:, i]):.10e} K"
        )

    print(
        "Status:",
        "PASSED" if maximum_error <= tolerance
        else "FAILED"
    )

    return maximum_error


# --------------------------------------------------
# 6. Compare existing solutions
# --------------------------------------------------

print("\n4R3C ZOH DIAGNOSTIC")

print("\nEigenvalues:")
print(eigenvalues)

print(
    "\nEigenvector matrix condition number:",
    np.linalg.cond(V)
)

error_zoh_reference = compare(
    "ZOH vs original DOP853",
    zoh,
    reference,
)

error_zoh_analytical = compare(
    "ZOH vs analytical eigenvalue solution",
    zoh,
    analytical,
)

error_reference_analytical = compare(
    "Original DOP853 vs analytical solution",
    reference,
    analytical,
)


# --------------------------------------------------
# 7. Repeat DOP853 with restricted step size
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


tau_fast = 1.0 / np.max(
    np.abs(eigenvalues)
)

max_step = 0.1 * tau_fast

refined_reference = solve_ivp(
    reference_rhs,
    (time[0], time[-1]),
    x_initial,
    method="DOP853",
    rtol=1e-12,
    atol=1e-12,
    max_step=max_step,
    t_eval=time,
)

assert refined_reference.success

refined = refined_reference.y.T

print(f"\nRestricted maximum step: {max_step:.6f} s")

error_refined_analytical = compare(
    "Refined DOP853 vs analytical solution",
    refined,
    analytical,
)

error_zoh_refined = compare(
    "ZOH vs refined DOP853",
    zoh,
    refined,
)


# --------------------------------------------------
# 8. Save diagnostic results
# --------------------------------------------------

output = pd.DataFrame({
    "time_h": time / 3600.0,
})

for i, state in enumerate(
    ["air", "envelope", "floor"]
):

    output[f"{state}_ZOH"] = zoh[:, i]

    output[f"{state}_analytical"] = analytical[:, i]

    output[f"{state}_DOP853_original"] = reference[:, i]

    output[f"{state}_DOP853_refined"] = refined[:, i]

    output[f"{state}_ZOH_error"] = np.abs(
        zoh[:, i] - analytical[:, i]
    )

    output[f"{state}_DOP853_original_error"] = np.abs(
        reference[:, i] - analytical[:, i]
    )

    output[f"{state}_DOP853_refined_error"] = np.abs(
        refined[:, i] - analytical[:, i]
    )

output.to_csv(
    "results/4r3c_zoh_diagnostic.csv",
    index=False,
)

print("\nDiagnostic results saved successfully.")
