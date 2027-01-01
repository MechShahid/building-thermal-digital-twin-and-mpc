
"""V07: Sampling interval sensitivity of thermal models."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.thermal.model_1r1c import (
    ThermalParameters,
    ThermalModel1R1C,
)

from src.thermal.model_2r2c import (
    ThermalParameters2R2C,
    ThermalModel2R2C,
)

from src.thermal.model_4r3c import (
    ThermalParameters4R3C,
    ThermalModel4R3C,
)

from src.thermal.discretization import discretize_zoh


# --------------------------------------------------
# 1. Simulation settings
# --------------------------------------------------

duration = 48 * 3600

reference_dt = 60

fine_reference_dt = 10

sampling_intervals = [
    60, 300, 600, 900, 1800, 3600
]

rmse_tolerance = 0.1

reference_tolerance = 0.01

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. Time-dependent input functions
# --------------------------------------------------

def outdoor_temperature(t):

    hour = t / 3600.0

    return 5.0 + 4.0 * np.sin(
        2.0 * np.pi * (hour - 9.0) / 24.0
    )


def heating_power(t):

    hour = (t / 3600.0) % 24.0

    if hour < 6.0:
        return 1000.0

    elif hour < 9.0:
        return 4000.0

    elif hour < 17.0:
        return 1500.0

    elif hour < 22.0:
        return 4000.0

    else:
        return 1000.0


# --------------------------------------------------
# 3. Define the three thermal models
# --------------------------------------------------

model_1r1c = ThermalModel1R1C(
    ThermalParameters(
        R=0.005,
        C=10.0e6,
    )
)

model_2r2c = ThermalModel2R2C(
    ThermalParameters2R2C(
        R_ae=0.002,
        R_eo=0.003,
        C_a=2.0e6,
        C_e=8.0e6,
    )
)

model_4r3c = ThermalModel4R3C(
    ThermalParameters4R3C(
        R_ae=0.002,
        R_eo=0.003,
        R_ao=0.010,
        R_fa=0.001,
        C_a=2.0e6,
        C_e=8.0e6,
        C_f=5.0e6,
    )
)

models = {
    "1R1C": (
        model_1r1c,
        np.array([20.0]),
    ),

    "2R2C": (
        model_2r2c,
        np.array([20.0, 15.0]),
    ),

    "4R3C": (
        model_4r3c,
        np.array([20.0, 15.0, 25.0]),
    ),
}


# --------------------------------------------------
# 4. General ZOH simulation function
# --------------------------------------------------

def simulate(model, x_initial, dt):

    start = perf_counter()

    A, B, E, H = model.state_space()

    Ad, Bd, Ed = discretize_zoh(
        A, B, E, dt
    )

    assert duration % dt == 0

    n_steps = duration // dt

    time = np.arange(n_steps + 1) * dt

    states = np.zeros(
        (n_steps + 1, len(x_initial))
    )

    states[0] = x_initial

    for k in range(n_steps):

        T_outdoor = outdoor_temperature(time[k])

        Q_heating = heating_power(time[k])

        states[k + 1] = (
            Ad @ states[k]
            + Bd[:, 0] * Q_heating
            + Ed[:, 0] * T_outdoor
        )

    elapsed = perf_counter() - start

    return time, states, elapsed


# --------------------------------------------------
# 5. Reconstruct states at common evaluation times
# --------------------------------------------------

def evaluate_held_solution(
    model, time, states, dt, evaluation_time
):

    A, B, E, H = model.state_space()

    output = np.zeros(len(evaluation_time))

    matrix_cache = {}

    for j, t in enumerate(evaluation_time):

        if t == time[-1]:

            output[j] = states[-1, 0]

            continue

        k = int(t // dt)

        offset = int(t - time[k])

        if offset == 0:

            output[j] = states[k, 0]

            continue

        if offset not in matrix_cache:

            matrix_cache[offset] = discretize_zoh(
                A, B, E, offset
            )

        Ad, Bd, Ed = matrix_cache[offset]

        T_outdoor = outdoor_temperature(time[k])

        Q_heating = heating_power(time[k])

        x = (
            Ad @ states[k]
            + Bd[:, 0] * Q_heating
            + Ed[:, 0] * T_outdoor
        )

        output[j] = x[0]

    return output


# --------------------------------------------------
# 6. Error metrics
# --------------------------------------------------

def calculate_errors(predicted, reference):

    error = predicted - reference

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    maximum_error = np.max(
        np.abs(error)
    )

    return rmse, maximum_error


# --------------------------------------------------
# 7. Sampling sensitivity study
# --------------------------------------------------

records = []

reference_records = []

histories = {}

for name, (model, x_initial) in models.items():

    print(f"\nRunning {name} sampling study...")

    # Fine reference: 10-second interval.

    t_fine, x_fine, _ = simulate(
        model,
        x_initial,
        fine_reference_dt,
    )

    # Main reference: 60-second interval.

    t_ref, x_ref, _ = simulate(
        model,
        x_initial,
        reference_dt,
    )

    evaluation_time = t_ref

    T_reference = x_ref[:, 0]

    T_fine = x_fine[
        ::reference_dt // fine_reference_dt, 0
    ]

    ref_rmse, ref_max = calculate_errors(
        T_reference,
        T_fine,
    )

    reference_passed = (
        ref_rmse <= reference_tolerance
    )

    reference_records.append({
        "model": name,
        "reference_rmse_K": ref_rmse,
        "reference_max_error_K": ref_max,
        "status": (
            "PASSED" if reference_passed
            else "FAILED"
        ),
    })

    histories[name] = {
        "time_h": evaluation_time / 3600.0,
        "reference": T_reference,
    }

    for dt in sampling_intervals:

        time, states, elapsed = simulate(
            model,
            x_initial,
            dt,
        )

        T_predicted = evaluate_held_solution(
            model,
            time,
            states,
            dt,
            evaluation_time,
        )

        rmse, maximum_error = calculate_errors(
            T_predicted,
            T_reference,
        )

        # Also compare against the finer reference.

        fine_rmse, fine_max = calculate_errors(
            T_predicted,
            T_fine,
        )

        passed = (
            reference_passed
            and rmse <= rmse_tolerance
            and fine_rmse <= rmse_tolerance
        )

        records.append({
            "model": name,
            "dt_s": dt,
            "dt_min": dt / 60.0,
            "steps": duration // dt,
            "rmse_K": rmse,
            "max_error_K": maximum_error,
            "fine_reference_rmse_K": fine_rmse,
            "fine_reference_max_error_K": fine_max,
            "runtime_s": elapsed,
            "status": (
                "PASSED" if passed else "FAILED"
            ),
        })

        histories[name][f"dt_{dt}"] = T_predicted


# --------------------------------------------------
# 8. Save numerical results
# --------------------------------------------------

results = pd.DataFrame(records)

reference_results = pd.DataFrame(
    reference_records
)

results.to_csv(
    results_dir / "sampling_sensitivity.csv",
    index=False,
)

reference_results.to_csv(
    results_dir / "sampling_reference_check.csv",
    index=False,
)

for name, history in histories.items():

    pd.DataFrame(history).to_csv(
        results_dir / f"{name.lower()}_sampling_history.csv",
        index=False,
    )


# --------------------------------------------------
# 9. Plot synthetic input conditions
# --------------------------------------------------

time_input = np.arange(
    0, duration + 60, 60
)

outdoor_history = outdoor_temperature(
    time_input
)

heating_history = np.array([
    heating_power(t)
    for t in time_input
])

plt.figure(figsize=(8, 4))

plt.plot(
    time_input / 3600.0,
    outdoor_history,
)

plt.xlabel("Time (h)")
plt.ylabel("Outdoor temperature (deg C)")
plt.title("Synthetic outdoor temperature")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    results_dir / "sampling_outdoor_input.png",
    dpi=300,
)

plt.close()


plt.figure(figsize=(8, 4))

plt.step(
    time_input / 3600.0,
    heating_history / 1000.0,
    where="post",
)

plt.xlabel("Time (h)")
plt.ylabel("Thermal heating power (kW)")
plt.title("Synthetic heating schedule")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    results_dir / "sampling_heating_input.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 10. Plot sampling interval versus RMSE
# --------------------------------------------------

plt.figure(figsize=(8, 5))

for name in models:

    subset = results[
        (results["model"] == name)
        & (results["dt_s"] > reference_dt)
    ]

    plt.plot(
        subset["dt_min"],
        subset["rmse_K"],
        "o-",
        label=name,
    )

plt.axhline(
    rmse_tolerance,
    color="red",
    linestyle="--",
    label="RMSE tolerance",
)

plt.axvline(
    15.0,
    color="gray",
    linestyle=":",
    label="Proposed sampling interval",
)

plt.xlabel("Sampling interval (min)")
plt.ylabel("Indoor temperature RMSE (K)")
plt.title("Sampling interval sensitivity")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results_dir / "sampling_rmse.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 11. Plot indoor temperature histories
# --------------------------------------------------

for name, history in histories.items():

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["time_h"],
        history["reference"],
        color="black",
        linewidth=2,
        label="1-minute reference",
    )

    for dt in [300, 900, 3600]:

        plt.plot(
            history["time_h"],
            history[f"dt_{dt}"],
            linestyle="--",
            label=f"{dt // 60}-minute sampling",
        )

    plt.xlabel("Time (h)")
    plt.ylabel("Indoor temperature (deg C)")
    plt.title(f"{name} sampling sensitivity")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / f"{name.lower()}_sampling_response.png",
        dpi=300,
    )

    plt.close()


# --------------------------------------------------
# 12. Display verification results
# --------------------------------------------------

print("\nREFERENCE ACCURACY CHECK\n")

print(
    reference_results.to_string(index=False)
)

print("\nSAMPLING INTERVAL SENSITIVITY\n")

print(
    results[
        [
            "model",
            "dt_min",
            "steps",
            "rmse_K",
            "max_error_K",
            "fine_reference_rmse_K",
            "runtime_s",
            "status",
        ]
    ].to_string(index=False)
)

selected = results[
    results["dt_s"] == 900
]

print("\n15-MINUTE SAMPLING VERIFICATION\n")

print(
    selected[
        [
            "model",
            "rmse_K",
            "max_error_K",
            "fine_reference_rmse_K",
            "status",
        ]
    ].to_string(index=False)
)

reference_passed = all(
    reference_results["status"] == "PASSED"
)

v07_passed = (
    reference_passed
    and all(selected["status"] == "PASSED")
)

print(
    "\nV07 sampling interval verification:",
    "PASSED" if v07_passed else "FAILED"
)

print("\nSampling sensitivity results saved.")
