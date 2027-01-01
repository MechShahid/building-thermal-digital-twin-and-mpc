from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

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

from src.estimation.kalman_filter import LinearKalmanFilter


# --------------------------------------------------
# 1. Simulation settings
# --------------------------------------------------

dt = 300.0

duration_hours = 168.0

n_steps = int(duration_hours * 3600 / dt)

time = np.arange(n_steps + 1) * dt

time_hours = time / 3600.0

recovery_tolerance = 1e-6

output_dir = Path("results")

output_dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Thermal models
# --------------------------------------------------

models = {

    "1R1C": {
        "model": ThermalModel1R1C(
            ThermalParameters(
                R=0.005,
                C=10e6
            )
        ),

        "state_names": ["Indoor"],

        "x_true_initial": np.array([20.0]),

        "x_est_initial": np.array([18.0])
    },

    "2R2C": {
        "model": ThermalModel2R2C(
            ThermalParameters2R2C(
                R_ae=0.002,
                R_eo=0.003,
                C_a=2e6,
                C_e=8e6
            )
        ),

        "state_names": ["Indoor", "Envelope"],

        "x_true_initial": np.array([
            20.0, 15.0
        ]),

        "x_est_initial": np.array([
            18.0, 18.0
        ])
    },

    "4R3C": {
        "model": ThermalModel4R3C(
            ThermalParameters4R3C(
                R_ae=0.002,
                R_eo=0.003,
                R_ao=0.010,
                R_fa=0.001,
                C_a=2e6,
                C_e=8e6,
                C_f=5e6
            )
        ),

        "state_names": [
            "Indoor", "Envelope", "Floor"
        ],

        "x_true_initial": np.array([
            20.0, 15.0, 25.0
        ]),

        "x_est_initial": np.array([
            18.0, 18.0, 21.0
        ])
    }
}


# --------------------------------------------------
# 3. Boundary conditions
# --------------------------------------------------

hour_of_day = time_hours % 24.0

T_outdoor = (
    5.0
    + 4.0 * np.sin(
        2.0 * np.pi * (hour_of_day - 9.0) / 24.0
    )
)

Q_heating = np.full(
    time.shape,
    1000.0
)

Q_heating[
    (hour_of_day >= 6.0)
    & (hour_of_day < 9.0)
] = 4000.0

Q_heating[
    (hour_of_day >= 9.0)
    & (hour_of_day < 17.0)
] = 1500.0

Q_heating[
    (hour_of_day >= 17.0)
    & (hour_of_day < 22.0)
] = 4000.0


# --------------------------------------------------
# 4. Error metrics
# --------------------------------------------------

def calculate_rmse(estimated, actual):

    return np.sqrt(
        np.mean(
            (estimated - actual)**2,
            axis=0
        )
    )


def calculate_recovery_time(errors, tolerance):

    maximum_error = np.max(
        np.abs(errors),
        axis=1
    )

    failed_indices = np.where(
        maximum_error > tolerance
    )[0]

    if failed_indices.size == 0:

        return 0.0

    last_failed = failed_indices[-1]

    if last_failed == len(maximum_error) - 1:

        return np.nan

    return time_hours[last_failed + 1]


# --------------------------------------------------
# 5. Synthetic estimation simulation
# --------------------------------------------------

def simulate_estimation(
    configuration,
    noisy,
    seed
):

    model = configuration["model"]

    x_true_initial = configuration[
        "x_true_initial"
    ]

    x_est_initial = configuration[
        "x_est_initial"
    ]

    n = len(x_true_initial)

    A, B, E, H = model.state_space()

    Ad, Bd, Ed = discretize_zoh(
        A, B, E, dt
    )

    rng = np.random.default_rng(seed)

    P0 = 25.0 * np.eye(n)

    if noisy:

        process_std = 0.02

        measurement_std = 0.20

        Q = process_std**2 * np.eye(n)

        R = np.array([
            [measurement_std**2]
        ])

    else:

        process_std = 0.0

        measurement_std = 0.0

        Q = np.zeros((n, n))

        # Positive assumed measurement covariance
        # prevents singular innovation covariance.
        # Actual measurements remain noise-free.

        R = np.array([[1e-6]])

    kf = LinearKalmanFilter(
        Ad, Bd, Ed, H,
        Q, R,
        x_est_initial,
        P0
    )

    x_true = np.zeros(
        (n_steps + 1, n)
    )

    x_open = np.zeros_like(x_true)

    x_kf = np.zeros_like(x_true)

    measurements = np.full(
        n_steps + 1,
        np.nan
    )

    covariance_history = np.zeros(
        (n_steps + 1, n, n)
    )

    x_true[0] = x_true_initial

    x_open[0] = x_est_initial

    x_kf[0] = x_est_initial

    covariance_history[0] = P0

    # Time integration

    for k in range(n_steps):

        u = np.array([
            Q_heating[k]
        ])

        d = np.array([
            T_outdoor[k]
        ])

        w = rng.normal(
            0.0,
            process_std,
            size=n
        )

        v = rng.normal(
            0.0,
            measurement_std
        )

        # Synthetic ground truth

        x_true[k + 1] = (
            Ad @ x_true[k]
            + Bd @ u
            + Ed @ d
            + w
        )

        # Open-loop model

        x_open[k + 1] = (
            Ad @ x_open[k]
            + Bd @ u
            + Ed @ d
        )

        # Indoor temperature measurement

        y = (
            H @ x_true[k + 1]
            + v
        )

        measurements[k + 1] = y[0]

        # Kalman prediction

        kf.predict(u, d)

        # Kalman correction

        x_est, P_est = kf.update(y)

        x_kf[k + 1] = x_est

        covariance_history[k + 1] = P_est

    return {
        "true": x_true,
        "open_loop": x_open,
        "kalman": x_kf,
        "measurements": measurements,
        "covariance": covariance_history
    }


# --------------------------------------------------
# 6. Export temperature and error histories
# --------------------------------------------------

def export_history(
    model_name,
    case_name,
    configuration,
    simulation
):

    data = {
        "time_h": time_hours,
        "T_outdoor": T_outdoor,
        "Q_heating_W": Q_heating,
        "measurement": simulation["measurements"]
    }

    for i, state in enumerate(
        configuration["state_names"]
    ):

        data[f"{state}_true"] = (
            simulation["true"][:, i]
        )

        data[f"{state}_open_loop"] = (
            simulation["open_loop"][:, i]
        )

        data[f"{state}_kalman"] = (
            simulation["kalman"][:, i]
        )

        data[f"{state}_open_loop_error"] = (
            simulation["open_loop"][:, i]
            - simulation["true"][:, i]
        )

        data[f"{state}_kalman_error"] = (
            simulation["kalman"][:, i]
            - simulation["true"][:, i]
        )

        data[f"{state}_estimated_std"] = (
            np.sqrt(
                np.maximum(
                    simulation["covariance"][:, i, i],
                    0.0
                )
            )
        )

    df = pd.DataFrame(data)

    df.to_csv(
        output_dir
        / f"{model_name.lower()}_{case_name}_estimation.csv",
        index=False
    )


# --------------------------------------------------
# 7. Temperature and error plots
# --------------------------------------------------

def plot_results(
    model_name,
    case_name,
    configuration,
    simulation
):

    state_names = configuration["state_names"]

    n = len(state_names)

    for i, state in enumerate(state_names):

        fig, ax = plt.subplots(
            figsize=(10, 4)
        )

        if i == 0 and case_name == "noisy":

            ax.scatter(
                time_hours,
                simulation["measurements"],
                s=3,
                color="gray",
                alpha=0.25,
                label="Measurement"
            )

        ax.plot(
            time_hours,
            simulation["true"][:, i],
            color="black",
            linewidth=1.5,
            label="Ground truth"
        )

        ax.plot(
            time_hours,
            simulation["open_loop"][:, i],
            color="red",
            linestyle="--",
            label="Open-loop"
        )

        ax.plot(
            time_hours,
            simulation["kalman"][:, i],
            color="blue",
            linewidth=1.2,
            label="Kalman filter"
        )

        ax.set_xlabel("Time (h)")

        ax.set_ylabel("Temperature (deg C)")

        ax.set_title(
            f"{model_name}: {state} ({case_name})"
        )

        ax.grid(alpha=0.3)

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            output_dir
            / f"{model_name.lower()}_{case_name}_{state.lower()}_temperature.png",
            dpi=200
        )

        plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    for i, state in enumerate(state_names):

        error = np.abs(
            simulation["kalman"][:, i]
            - simulation["true"][:, i]
        )

        ax.semilogy(
            time_hours,
            np.maximum(error, 1e-16),
            label=state
        )

    if case_name == "noise_free":

        ax.axhline(
            recovery_tolerance,
            color="black",
            linestyle="--",
            label="V09 tolerance"
        )

    ax.set_xlabel("Time (h)")

    ax.set_ylabel("Absolute estimation error (K)")

    ax.set_title(
        f"{model_name}: Kalman estimation error"
    )

    ax.grid(alpha=0.3)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / f"{model_name.lower()}_{case_name}_estimation_error.png",
        dpi=200
    )

    plt.close(fig)


# --------------------------------------------------
# 8. Execute V09 and V10
# --------------------------------------------------

v09_results = []

v10_results = []

for model_name, configuration in models.items():

    print("\n" + "=" * 70)

    print(f"Model: {model_name}")

    print("=" * 70)

    # V09: Noise-free recovery

    noise_free = simulate_estimation(
        configuration,
        noisy=False,
        seed=42
    )

    error_kf = (
        noise_free["kalman"]
        - noise_free["true"]
    )

    error_open = (
        noise_free["open_loop"]
        - noise_free["true"]
    )

    final_error = np.max(
        np.abs(error_kf[-1])
    )

    recovery_time = calculate_recovery_time(
        error_kf,
        recovery_tolerance
    )

    open_loop_recovery = calculate_recovery_time(
        error_open,
        recovery_tolerance
    )

    passed = (
        final_error <= recovery_tolerance
        and np.isfinite(recovery_time)
    )

    v09_results.append({
        "model": model_name,
        "final_max_error_K": final_error,
        "recovery_time_h": recovery_time,
        "open_loop_recovery_time_h": open_loop_recovery,
        "tolerance_K": recovery_tolerance,
        "status": "PASSED" if passed else "FAILED"
    })

    export_history(
        model_name,
        "noise_free",
        configuration,
        noise_free
    )

    plot_results(
        model_name,
        "noise_free",
        configuration,
        noise_free
    )

    # V10: Noisy state estimation

    noisy = simulate_estimation(
        configuration,
        noisy=True,
        seed=42
    )

    rmse_open = calculate_rmse(
        noisy["open_loop"][1:],
        noisy["true"][1:]
    )

    rmse_kf = calculate_rmse(
        noisy["kalman"][1:],
        noisy["true"][1:]
    )

    for i, state in enumerate(
        configuration["state_names"]
    ):

        improvement = (
            1.0 - rmse_kf[i] / rmse_open[i]
        ) * 100.0

        v10_results.append({
            "model": model_name,
            "state": state,
            "open_loop_rmse_K": rmse_open[i],
            "kalman_rmse_K": rmse_kf[i],
            "improvement_percent": improvement,
            "status": (
                "PASSED"
                if rmse_kf[i] < rmse_open[i]
                else "FAILED"
            )
        })

    export_history(
        model_name,
        "noisy",
        configuration,
        noisy
    )

    plot_results(
        model_name,
        "noisy",
        configuration,
        noisy
    )


# --------------------------------------------------
# 9. Verification summary
# --------------------------------------------------

df_v09 = pd.DataFrame(v09_results)

df_v10 = pd.DataFrame(v10_results)

df_v09.to_csv(
    output_dir / "V09_noise_free_recovery.csv",
    index=False
)

df_v10.to_csv(
    output_dir / "V10_noisy_estimation.csv",
    index=False
)

print("\nV09: NOISE-FREE STATE RECOVERY\n")

print(df_v09.to_string(index=False))

print("\nV10: NOISY STATE ESTIMATION\n")

print(df_v10.to_string(index=False))

v09_passed = (
    df_v09["status"] == "PASSED"
).all()

v10_passed = (
    df_v10["status"] == "PASSED"
).all()

print(
    "\nV09 verification:",
    "PASSED" if v09_passed else "FAILED"
)

print(
    "V10 verification:",
    "PASSED" if v10_passed else "FAILED"
)

print("\nSynthetic estimation results saved.")

assert v09_passed, "V09 verification failed."

assert v10_passed, "V10 verification failed."

print("\nAll synthetic estimation tests passed.")
