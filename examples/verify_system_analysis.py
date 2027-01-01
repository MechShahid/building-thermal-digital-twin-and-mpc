from pathlib import Path

import numpy as np
import pandas as pd

from src.thermal.model_1r1c import (
    ThermalParameters,
    ThermalModel1R1C
)

from src.thermal.model_2r2c import (
    ThermalParameters2R2C,
    ThermalModel2R2C
)

from src.thermal.model_4r3c import (
    ThermalParameters4R3C,
    ThermalModel4R3C
)

from src.thermal.discretization import discretize_zoh
from src.estimation.system_analysis import analyze_system


# --------------------------------------------------
# 1. Create thermal models
# --------------------------------------------------

model_1r1c = ThermalModel1R1C(
    ThermalParameters(
        R=0.005,
        C=10e6
    )
)

model_2r2c = ThermalModel2R2C(
    ThermalParameters2R2C(
        R_ae=0.002,
        R_eo=0.003,
        C_a=2e6,
        C_e=8e6
    )
)

model_4r3c = ThermalModel4R3C(
    ThermalParameters4R3C(
        R_ae=0.002,
        R_eo=0.003,
        R_ao=0.010,
        R_fa=0.001,
        C_a=2e6,
        C_e=8e6,
        C_f=5e6
    )
)

models = {
    "1R1C": model_1r1c,
    "2R2C": model_2r2c,
    "4R3C": model_4r3c
}


# --------------------------------------------------
# 2. Define sampling intervals
# --------------------------------------------------

time_steps = [300.0, 900.0]

results = []
singular_value_results = []

np.set_printoptions(precision=8, suppress=False)


# --------------------------------------------------
# 3. Analyze each thermal model
# --------------------------------------------------

for model_name, model in models.items():

    A, B, E, H = model.state_space()

    for dt in time_steps:

        Ad, Bd, Ed = discretize_zoh(A, B, E, dt)

        analysis = analyze_system(Ad, Bd, H)

        n = analysis["number_of_states"]

        print("\n" + "=" * 65)
        print(f"Model: {model_name}")
        print(f"Sampling interval: {dt / 60:.0f} minutes")
        print(f"Number of states: {n}")

        print("\nObservability matrix:")
        print(analysis["observability_matrix"])

        print("\nControllability matrix:")
        print(analysis["controllability_matrix"])

        print("\nObservability singular values:")
        print(analysis["observability_singular_values"])

        print("\nControllability singular values:")
        print(analysis["controllability_singular_values"])

        print(
            "\nObservability rank:",
            analysis["observability_rank"]
        )

        print(
            "Controllability rank:",
            analysis["controllability_rank"]
        )

        print(
            "Observability condition number:",
            f"{analysis['observability_condition_number']:.6e}"
        )

        print(
            "Controllability condition number:",
            f"{analysis['controllability_condition_number']:.6e}"
        )

        print(
            "Fully observable:",
            analysis["is_observable"]
        )

        print(
            "Fully controllable:",
            analysis["is_controllable"]
        )

        results.append({
            "model": model_name,
            "dt_min": dt / 60,
            "number_of_states": n,
            "observability_rank": analysis["observability_rank"],
            "controllability_rank": analysis["controllability_rank"],
            "observability_condition_number":
                analysis["observability_condition_number"],
            "controllability_condition_number":
                analysis["controllability_condition_number"],
            "V11_status":
                "PASSED" if analysis["is_observable"] else "FAILED",
            "controllability_status":
                "PASSED" if analysis["is_controllable"] else "FAILED"
        })

        for i, value in enumerate(
            analysis["observability_singular_values"]
        ):
            singular_value_results.append({
                "model": model_name,
                "dt_min": dt / 60,
                "matrix": "observability",
                "singular_value_index": i + 1,
                "singular_value": value
            })

        for i, value in enumerate(
            analysis["controllability_singular_values"]
        ):
            singular_value_results.append({
                "model": model_name,
                "dt_min": dt / 60,
                "matrix": "controllability",
                "singular_value_index": i + 1,
                "singular_value": value
            })


# --------------------------------------------------
# 4. Independent limiting-case verification
# --------------------------------------------------

# Two independent states:
# Only the first state is measured and controlled.

A_test = np.array([
    [0.9, 0.0],
    [0.0, 0.8]
])

B_test = np.array([
    [1.0],
    [0.0]
])

H_test = np.array([
    [1.0, 0.0]
])

test = analyze_system(A_test, B_test, H_test)

expected_O = np.array([
    [1.0, 0.0],
    [0.9, 0.0]
])

expected_C = np.array([
    [1.0, 0.9],
    [0.0, 0.0]
])

assert np.allclose(
    test["observability_matrix"], expected_O
)

assert np.allclose(
    test["controllability_matrix"], expected_C
)

assert test["observability_rank"] == 1
assert test["controllability_rank"] == 1

assert not test["is_observable"]
assert not test["is_controllable"]

print("\nIndependent rank-deficient test: PASSED")


# --------------------------------------------------
# 5. Export verification results
# --------------------------------------------------

output_dir = Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(results)

df.to_csv(
    output_dir / "system_analysis_verification.csv",
    index=False
)

singular_df = pd.DataFrame(singular_value_results)

singular_df.to_csv(
    output_dir / "system_analysis_singular_values.csv",
    index=False
)


# --------------------------------------------------
# 6. Final verification summary
# --------------------------------------------------

print("\n" + "=" * 65)
print("SYSTEM ANALYSIS VERIFICATION SUMMARY")
print("=" * 65)

print(df.to_string(index=False))

observability_passed = (
    df["V11_status"] == "PASSED"
).all()

controllability_passed = (
    df["controllability_status"] == "PASSED"
).all()

print(
    "\nV11 Observability verification:",
    "PASSED" if observability_passed else "FAILED"
)

print(
    "Controllability verification:",
    "PASSED" if controllability_passed else "FAILED"
)

assert observability_passed, "V11 observability failed."
assert controllability_passed, "Controllability check failed."

print("\nAll system analysis verification tests passed.")
