from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import chi2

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
# 1. Simulation configuration
# --------------------------------------------------

dt = 300.0

duration_hours = 168.0

n_steps = int(duration_hours * 3600 / dt)

n_trials = 200

alpha = 0.05

time_hours = np.arange(n_steps + 1) * dt / 3600

process_std = 0.02

measurement_std = 0.20

initial_std = 5.0

output_dir = Path("results")

output_dir.mkdir(parents=True, exist_ok=True)

master_seed = np.random.SeedSequence(2027)

model_seeds = master_seed.spawn(3)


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

        "x_initial": np.array([20.0])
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

        "state_names": [
            "Indoor",
            "Envelope"
        ],

        "x_initial": np.array([
            20.0, 15.0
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
            "Indoor",
            "Envelope",
            "Floor"
        ],

        "x_initial": np.array([
            20.0, 15.0, 25.0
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
    time_hours.shape,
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
# 4. Statistical consistency functions
# --------------------------------------------------

def calculate_nis(innovation, S):

    return float(
        innovation.T
        @ np.linalg.solve(S, innovation)
    )


def calculate_nees(error, P):

    return float(
        error.T
        @ np.linalg.solve(P, error)
    )


def confidence_bounds(
    dimension,
    number_of_trials
):

    degrees_of_freedom = (
        dimension * number_of_trials
    )

    lower = chi2.ppf(
        alpha / 2.0,
        degrees_of_freedom
    ) / number_of_trials

    upper = chi2.ppf(
        1.0 - alpha / 2.0,
        degrees_of_freedom
    ) / number_of_trials

    return lower, upper


# --------------------------------------------------
# 5. Monte Carlo simulation
# --------------------------------------------------

def run_monte_carlo(
    configuration,
    seed_sequence
):

    model = configuration["model"]

    x_initial = configuration["x_initial"]

    n = len(x_initial)

    A, B, E, H = model.state_space()

    Ad, Bd, Ed = discretize_zoh(
        A, B, E, dt
    )

    m = H.shape[0]

    Q = process_std**2 * np.eye(n)

    R = measurement_std**2 * np.eye(m)

    P0 = initial_std**2 * np.eye(n)

    nis_history = np.zeros(
        (n_trials, n_steps)
    )

    nees_history = np.zeros(
        (n_trials, n_steps)
    )

    squared_error_kf = np.zeros(
        (n_steps, n)
    )

    squared_error_open = np.zeros(
        (n_steps, n)
    )

    covariance_sum = np.zeros(
        (n_steps, n)
    )

    coverage_count = np.zeros(
        (n_steps, n)
    )

    trial_rmse_kf = np.zeros(
        (n_trials, n)
    )

    trial_rmse_open = np.zeros(
        (n_trials, n)
    )

    trial_seeds = seed_sequence.spawn(
        n_trials
    )

    for trial in range(n_trials):

        rng = np.random.default_rng(
            trial_seeds[trial]
        )

        # Random initial error consistent with P0

        initial_error = rng.multivariate_normal(
            np.zeros(n),
            P0
        )

        x_true = x_initial.copy()

        x_est = (
            x_initial + initial_error
        )

        x_open = x_est.copy()

        kf = LinearKalmanFilter(
            Ad, Bd, Ed, H,
            Q, R,
            x_est,
            P0
        )

        trial_sse_kf = np.zeros(n)

        trial_sse_open = np.zeros(n)

        for k in range(n_steps):

            u = np.array([
                Q_heating[k]
            ])

            d = np.array([
                T_outdoor[k]
            ])

            # Independent Gaussian noise

            w = rng.normal(
                0.0,
                process_std,
                size=n
            )

            v = rng.normal(
                0.0,
                measurement_std,
                size=m
            )

            # Synthetic ground truth

            x_true = (
                Ad @ x_true
                + Bd @ u
                + Ed @ d
                + w
            )

            # Open-loop prediction

            x_open = (
                Ad @ x_open
                + Bd @ u
                + Ed @ d
            )

            # Measurement at the new time level

            y = H @ x_true + v

            # Kalman prediction and correction

            kf.predict(u, d)

            x_est, P_est = kf.update(y)

            # Estimation errors

            error_kf = x_est - x_true

            error_open = x_open - x_true

            # NIS uses pre-correction innovation

            nis_history[trial, k] = (
                calculate_nis(
                    kf.innovation,
                    kf.S
                )
            )

            # NEES uses post-correction state

            nees_history[trial, k] = (
                calculate_nees(
                    error_kf,
                    P_est
                )
            )

            # Accumulate squared errors

            squared_error_kf[k] += error_kf**2

            squared_error_open[k] += error_open**2

            trial_sse_kf += error_kf**2

            trial_sse_open += error_open**2

            # Estimated state variances

            variance = np.diag(P_est)

            covariance_sum[k] += variance

            # Marginal 95% uncertainty coverage

            std = np.sqrt(variance)

            coverage_count[k] += (
                np.abs(error_kf) <= 1.96 * std
            )

        trial_rmse_kf[trial] = np.sqrt(
            trial_sse_kf / n_steps
        )

        trial_rmse_open[trial] = np.sqrt(
            trial_sse_open / n_steps
        )

        if (trial + 1) % 25 == 0:

            print(
                f"Completed {trial + 1}/{n_trials} trials",
                flush=True
            )

    # Ensemble statistics at each time step

    anis = np.mean(
        nis_history,
        axis=0
    )

    anees = np.mean(
        nees_history,
        axis=0
    )

    empirical_mse_kf = (
        squared_error_kf / n_trials
    )

    empirical_mse_open = (
        squared_error_open / n_trials
    )

    mean_variance = (
        covariance_sum / n_trials
    )

    coverage = (
        coverage_count / n_trials
    )

    return {
        "n": n,
        "m": m,
        "anis": anis,
        "anees": anees,
        "nis_history": nis_history,
        "nees_history": nees_history,
        "empirical_mse_kf": empirical_mse_kf,
        "empirical_mse_open": empirical_mse_open,
        "mean_variance": mean_variance,
        "coverage": coverage,
        "trial_rmse_kf": trial_rmse_kf,
        "trial_rmse_open": trial_rmse_open
    }


# --------------------------------------------------
# 6. Statistical consistency plots
# --------------------------------------------------

def plot_consistency(
    model_name,
    statistic_name,
    values,
    expected,
    lower,
    upper
):

    fig, ax = plt.subplots(
        figsize=(11, 4)
    )

    ax.plot(
        time_hours[1:],
        values,
        color="blue",
        linewidth=0.8,
        label=statistic_name
    )

    ax.axhline(
        expected,
        color="black",
        linestyle="--",
        label="Expected value"
    )

    ax.axhspan(
        lower,
        upper,
        color="green",
        alpha=0.15,
        label="Pointwise 95% bounds"
    )

    ax.axhline(
        lower,
        color="green",
        linewidth=0.8
    )

    ax.axhline(
        upper,
        color="green",
        linewidth=0.8
    )

    ax.set_xlabel("Time (h)")

    ax.set_ylabel(statistic_name)

    ax.set_title(
        f"{model_name}: {statistic_name} consistency"
    )

    ax.grid(alpha=0.3)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / f"{model_name.lower()}_{statistic_name.lower()}.png",
        dpi=200
    )

    plt.close(fig)


# --------------------------------------------------
# 7. Empirical error versus estimated uncertainty
# --------------------------------------------------

def plot_uncertainty(
    model_name,
    configuration,
    simulation
):

    for i, state in enumerate(
        configuration["state_names"]
    ):

        empirical_rmse = np.sqrt(
            simulation["empirical_mse_kf"][:, i]
        )

        predicted_std = np.sqrt(
            simulation["mean_variance"][:, i]
        )

        fig, ax = plt.subplots(
            figsize=(10, 4)
        )

        ax.semilogy(
            time_hours[1:],
            empirical_rmse,
            color="blue",
            label="Empirical ensemble RMSE"
        )

        ax.semilogy(
            time_hours[1:],
            predicted_std,
            color="black",
            linestyle="--",
            label="Predicted standard deviation"
        )

        ax.set_xlabel("Time (h)")

        ax.set_ylabel("Temperature uncertainty (K)")

        ax.set_title(
            f"{model_name}: {state} uncertainty"
        )

        ax.grid(alpha=0.3)

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            output_dir
            / f"{model_name.lower()}_{state.lower()}_uncertainty.png",
            dpi=200
        )

        plt.close(fig)


# --------------------------------------------------
# 8. Execute statistical verification
# --------------------------------------------------

consistency_results = []

rmse_results = []

# Predefined evaluation times in hours.
# These are pointwise tests, not independent
# tests across time.

evaluation_hours = [
    1.0,
    6.0,
    24.0,
    72.0,
    168.0
]

for model_index, (
    model_name,
    configuration
) in enumerate(models.items()):

    print("\n" + "=" * 70)

    print(f"MONTE CARLO: {model_name}")

    print("=" * 70)

    simulation = run_monte_carlo(
        configuration,
        model_seeds[model_index]
    )

    n = simulation["n"]

    m = simulation["m"]

    anis = simulation["anis"]

    anees = simulation["anees"]

    nis_lower, nis_upper = confidence_bounds(
        m,
        n_trials
    )

    nees_lower, nees_upper = confidence_bounds(
        n,
        n_trials
    )

    nis_inside = (
        (anis >= nis_lower)
        & (anis <= nis_upper)
    )

    nees_inside = (
        (anees >= nees_lower)
        & (anees <= nees_upper)
    )

    # Descriptive timewise coverage.
    # Consecutive NEES values are correlated.

    nis_coverage = 100.0 * np.mean(
        nis_inside
    )

    nees_coverage = 100.0 * np.mean(
        nees_inside
    )

    for hour in evaluation_hours:

        index = int(
            round(hour * 3600 / dt)
        ) - 1

        consistency_results.append({
            "model": model_name,
            "time_h": hour,
            "ANIS": anis[index],
            "ANIS_expected": m,
            "ANIS_lower": nis_lower,
            "ANIS_upper": nis_upper,
            "ANIS_status": (
                "INSIDE"
                if nis_inside[index]
                else "OUTSIDE"
            ),
            "ANEES": anees[index],
            "ANEES_expected": n,
            "ANEES_lower": nees_lower,
            "ANEES_upper": nees_upper,
            "ANEES_status": (
                "INSIDE"
                if nees_inside[index]
                else "OUTSIDE"
            )
        })

    print(
        f"Mean ANIS: {np.mean(anis):.6f}"
    )

    print(
        f"Expected ANIS: {m}"
    )

    print(
        f"ANIS bounds: "
        f"[{nis_lower:.6f}, {nis_upper:.6f}]"
    )

    print(
        f"ANIS timewise coverage: "
        f"{nis_coverage:.2f}%"
    )

    print(
        f"\nMean ANEES: {np.mean(anees):.6f}"
    )

    print(
        f"Expected ANEES: {n}"
    )

    print(
        f"ANEES bounds: "
        f"[{nees_lower:.6f}, {nees_upper:.6f}]"
    )

    print(
        f"ANEES timewise coverage: "
        f"{nees_coverage:.2f}%"
    )

    # Export statistical time histories

    history = pd.DataFrame({
        "time_h": time_hours[1:],
        "ANIS": anis,
        "ANIS_lower": nis_lower,
        "ANIS_upper": nis_upper,
        "ANEES": anees,
        "ANEES_lower": nees_lower,
        "ANEES_upper": nees_upper,
        "ANIS_inside": nis_inside,
        "ANEES_inside": nees_inside
    })

    for i, state in enumerate(
        configuration["state_names"]
    ):

        rmse_kf = np.sqrt(
            np.mean(
                simulation["empirical_mse_kf"][:, i]
            )
        )

        rmse_open = np.sqrt(
            np.mean(
                simulation["empirical_mse_open"][:, i]
            )
        )

        improvement = 100.0 * (
            1.0 - rmse_kf / rmse_open
        )

        win_rate = 100.0 * np.mean(
            simulation["trial_rmse_kf"][:, i]
            < simulation["trial_rmse_open"][:, i]
        )

        marginal_coverage = 100.0 * np.mean(
            simulation["coverage"][:, i]
        )

        rmse_results.append({
            "model": model_name,
            "state": state,
            "open_loop_rmse_K": rmse_open,
            "kalman_rmse_K": rmse_kf,
            "improvement_percent": improvement,
            "trial_win_rate_percent": win_rate,
            "marginal_coverage_percent": marginal_coverage
        })

        history[f"{state}_empirical_rmse"] = (
            np.sqrt(
                simulation["empirical_mse_kf"][:, i]
            )
        )

        history[f"{state}_predicted_std"] = (
            np.sqrt(
                simulation["mean_variance"][:, i]
            )
        )

        history[f"{state}_coverage"] = (
            simulation["coverage"][:, i]
        )

    history.to_csv(
        output_dir
        / f"{model_name.lower()}_statistical_history.csv",
        index=False
    )

    # Preserve individual trial RMSE values

    trial_data = {
        "trial": np.arange(1, n_trials + 1)
    }

    for i, state in enumerate(
        configuration["state_names"]
    ):

        trial_data[f"{state}_kalman_rmse"] = (
            simulation["trial_rmse_kf"][:, i]
        )

        trial_data[f"{state}_open_loop_rmse"] = (
            simulation["trial_rmse_open"][:, i]
        )

    pd.DataFrame(trial_data).to_csv(
        output_dir
        / f"{model_name.lower()}_monte_carlo_trials.csv",
        index=False
    )

    # Generate figures

    plot_consistency(
        model_name,
        "ANIS",
        anis,
        m,
        nis_lower,
        nis_upper
    )

    plot_consistency(
        model_name,
        "ANEES",
        anees,
        n,
        nees_lower,
        nees_upper
    )

    plot_uncertainty(
        model_name,
        configuration,
        simulation
    )


# --------------------------------------------------
# 9. Final summaries
# --------------------------------------------------

df_consistency = pd.DataFrame(
    consistency_results
)

df_rmse = pd.DataFrame(
    rmse_results
)

df_consistency.to_csv(
    output_dir / "V12_statistical_consistency.csv",
    index=False
)

df_rmse.to_csv(
    output_dir / "monte_carlo_rmse_summary.csv",
    index=False
)

print("\n" + "=" * 70)

print("V12: POINTWISE STATISTICAL CONSISTENCY")

print("=" * 70)

print(
    df_consistency.to_string(index=False)
)

print("\n" + "=" * 70)

print("MONTE CARLO RMSE COMPARISON")

print("=" * 70)

print(
    df_rmse.to_string(index=False)
)

print("\nStatistical verification results saved.")

print(
    "Review confidence bounds and coverage "
    "before assigning the final V12 status."
)
