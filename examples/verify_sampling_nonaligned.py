
"""Supplementary V07: Nonaligned heating transitions."""

from pathlib import Path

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
# 2. Outdoor temperature
# --------------------------------------------------

def outdoor_temperature(t):

    hour = t / 3600.0

    return 5.0 + 4.0 * np.sin(
        2.0 * np.pi * (hour - 9.0) / 24.0
    )


# --------------------------------------------------
# 3. Nonaligned heating schedule
# --------------------------------------------------

def heating_power(t):

    minute = (t % 86400) / 60.0

    if minute < 367:
        return 1000.0

    elif minute < 553:
        return 4000.0

    elif minute < 1028:
        return 1500.0

    elif minute < 1324:
        return 4000.0

    else:
        return 1000.0


# --------------------------------------------------
# 4. Thermal models
# --------------------------------------------------

models = {

    "1R1C": (
        ThermalModel1R1C(
            ThermalParameters(
                R=0.005,
                C=10.0e6,
            )
        ),
        np.array([20.0]),
    ),

    "2R2C": (
        ThermalModel2R2C(
            ThermalParameters2R2C(
                R_ae=0.002,
                R_eo=0.003,
                C_a=2.0e6,
                C_e=8.0e6,
            )
        ),
        np.array([20.0, 15.0]),
    ),

    "4R3C": (
        ThermalModel4R3C(
            ThermalParameters4R3C(
                R_ae=0.002,
                R_eo=0.003,
                R_ao=0.010,
                R_fa=0.001,
                C_a=2.0e6,
                C_e=8.0e6,
                C_f=5.0e6,
            )
        ),
        np.array([20.0, 15.0, 25.0]),
    ),
}


# --------------------------------------------------
# 5. General simulation function
# --------------------------------------------------

def simulate(model, x_initial, dt):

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

        Q = heating_power(time[k])

        To = outdoor_temperature(time[k])

        states[k + 1] = (
            Ad @ states[k]
            + Bd[:, 0] * Q
            + Ed[:, 0] * To
        )

    return time, states


# --------------------------------------------------
# 6. Common evaluation times
# --------------------------------------------------

def evaluate_held_solution(
    model, time, states, dt, evaluation_time
):

    A, B, E, H = model.state_space()

    output = np.zeros(len(evaluation_time))

    cache = {}

    for j, t in enumerate(evaluation_time):

        if t == time[-1]:

            output[j] = states[-1, 0]

            continue

        k = int(t // dt)

        offset = int(t - time[k])

        if offset == 0:

            output[j] = states[k, 0]

            continue

        if offset not in cache:

            cache[offset] = discretize_zoh(
                A, B, E, offset
            )

        Ad, Bd, Ed = cache[offset]

        Q = heating_power(time[k])

        To = outdoor_temperature(time[k])

        x = (
            Ad @ states[k]
            + Bd[:, 0] * Q
            + Ed[:, 0] * To
        )

        output[j] = x[0]

    return output


# --------------------------------------------------
# 7. Temperature error metrics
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
# 8. Heating energy error
# --------------------------------------------------

def heating_energy_metrics(dt):

    time = np.arange(
        0, duration, fine_reference_dt
    )

    actual_power = np.array([
        heating_power(t)
        for t in time
    ])

    sampled_time = (time // dt) * dt

    sampled_power = np.array([
        heating_power(t)
        for t in sampled_time
    ])

    actual_energy = (
        np.sum(actual_power)
        * fine_reference_dt
        / 3.6e6
    )

    sampled_energy = (
        np.sum(sampled_power)
        * fine_reference_dt
        / 3.6e6
    )

    signed_error = (
        sampled_energy - actual_energy
    )

    absolute_discrepancy = (
        np.sum(
            np.abs(
                sampled_power - actual_power
            )
        )
        * fine_reference_dt
        / 3.6e6
    )

    return (
        actual_energy,
        sampled_energy,
        signed_error,
        absolute_discrepancy,
    )


# --------------------------------------------------
# 9. Heating energy verification
# --------------------------------------------------

energy_records = []

for dt in sampling_intervals:

    E_actual, E_sampled, E_error, E_abs = (
        heating_energy_metrics(dt)
    )

    energy_records.append({
        "dt_min": dt / 60.0,
        "actual_energy_kWh": E_actual,
        "sampled_energy_kWh": E_sampled,
        "signed_error_kWh": E_error,
        "absolute_discrepancy_kWh": E_abs,
    })

energy_results = pd.DataFrame(
    energy_records
)

energy_results.to_csv(
    results_dir / "nonaligned_heating_energy.csv",
    index=False,
)


# --------------------------------------------------
# 10. Sampling sensitivity study
# --------------------------------------------------

records = []

reference_records = []

histories = {}

for name, (model, x_initial) in models.items():

    print(f"\nRunning {name} nonaligned study...")

    t_fine, x_fine = simulate(
        model,
        x_initial,
        fine_reference_dt,
    )

    t_ref, x_ref = simulate(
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

        time, states = simulate(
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

        rmse, max_error = calculate_errors(
            T_predicted,
            T_reference,
        )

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
            "dt_min": dt / 60.0,
            "rmse_K": rmse,
            "max_error_K": max_error,
            "fine_reference_rmse_K": fine_rmse,
            "fine_reference_max_error_K": fine_max,
            "status": (
                "PASSED" if passed
                else "FAILED"
            ),
        })

        histories[name][f"dt_{dt}"] = (
            T_predicted
        )


# --------------------------------------------------
# 11. Save numerical results
# --------------------------------------------------

results = pd.DataFrame(records)

reference_results = pd.DataFrame(
    reference_records
)

results.to_csv(
    results_dir / "nonaligned_sampling_sensitivity.csv",
    index=False,
)

reference_results.to_csv(
    results_dir / "nonaligned_reference_check.csv",
    index=False,
)

for name, history in histories.items():

    pd.DataFrame(history).to_csv(
        results_dir
        / f"{name.lower()}_nonaligned_history.csv",
        index=False,
    )


# --------------------------------------------------
# 12. Plot heating transition
# --------------------------------------------------

time = np.arange(
    6 * 3600,
    6 * 3600 + 30 * 60 + 10,
    10,
)

actual_power = np.array([
    heating_power(t)
    for t in time
])

sampled_power = np.array([
    heating_power((t // 900) * 900)
    for t in time
])

plt.figure(figsize=(8, 4))

plt.step(
    (time - 6 * 3600) / 60.0,
    actual_power / 1000.0,
    where="post",
    label="Actual heating input",
)

plt.step(
    (time - 6 * 3600) / 60.0,
    sampled_power / 1000.0,
    where="post",
    linestyle="--",
    label="15-minute sampled input",
)

plt.xlabel("Minutes after 06:00")
plt.ylabel("Heating power (kW)")
plt.title("Nonaligned morning heating transition")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results_dir / "nonaligned_heating_transition.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 13. Plot sampling sensitivity
# --------------------------------------------------

plt.figure(figsize=(8, 5))

for name in models:

    subset = results[
        (results["model"] == name)
        & (results["dt_min"] > 1)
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
plt.title("Nonaligned sampling sensitivity")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results_dir / "nonaligned_sampling_rmse.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 14. Plot temperature prediction errors
# --------------------------------------------------

for name, history in histories.items():

    plt.figure(figsize=(8, 5))

    for dt in [300, 900, 3600]:

        error = (
            history[f"dt_{dt}"]
            - history["reference"]
        )

        plt.plot(
            history["time_h"],
            error,
            label=f"{dt // 60}-minute sampling",
        )

    plt.axhline(
        0.0,
        color="black",
        linewidth=0.8,
    )

    plt.xlabel("Time (h)")
    plt.ylabel("Indoor temperature error (K)")
    plt.title(f"{name} nonaligned sampling error")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir
        / f"{name.lower()}_nonaligned_error.png",
        dpi=300,
    )

    plt.close()


# --------------------------------------------------
# 15. Plot heating energy discrepancies
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    energy_results["dt_min"],
    energy_results["absolute_discrepancy_kWh"],
    "o-",
    label="Accumulated absolute discrepancy",
)

plt.plot(
    energy_results["dt_min"],
    np.abs(energy_results["signed_error_kWh"]),
    "s--",
    label="Absolute net energy error",
)

plt.xlabel("Sampling interval (min)")
plt.ylabel("Heating energy discrepancy (kWh)")
plt.title("Effect of nonaligned heating transitions")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    results_dir / "nonaligned_energy_error.png",
    dpi=300,
)

plt.close()


# --------------------------------------------------
# 16. Display verification results
# --------------------------------------------------

print("\nREFERENCE ACCURACY CHECK\n")

print(
    reference_results.to_string(index=False)
)

print("\nHEATING ENERGY DISCREPANCY\n")

print(
    energy_results.to_string(index=False)
)

print("\nNONALIGNED SAMPLING SENSITIVITY\n")

print(
    results.to_string(index=False)
)

selected = results[
    results["dt_min"] == 15
]

print("\n15-MINUTE NONALIGNED VERIFICATION\n")

print(
    selected.to_string(index=False)
)

v07_passed = (
    all(reference_results["status"] == "PASSED")
    and all(selected["status"] == "PASSED")
)

print(
    "\nV07 supplementary verification:",
    "PASSED" if v07_passed else "FAILED"
)

print("\nNonaligned verification results saved.")
	
