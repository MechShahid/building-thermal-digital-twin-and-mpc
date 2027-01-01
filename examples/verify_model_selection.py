
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.identification.synthetic_data import (
    generate_dataset,
    split_dataset,
)

from src.identification.parameter_estimator import (
    ParameterEstimator,
)


def calculate_metrics(predicted, reference):

    error = predicted - reference

    return {
        "rmse": np.sqrt(np.mean(error**2)),
        "mae": np.mean(np.abs(error)),
        "bias": np.mean(error),
        "max_error": np.max(np.abs(error)),
    }


def calculate_information_criteria(residuals, k):

    n = len(residuals)

    rss = np.sum(residuals**2)

    variance = max(
        rss / n,
        np.finfo(float).tiny,
    )

    aic = (
        n * np.log(variance)
        + 2 * k
    )

    bic = (
        n * np.log(variance)
        + k * np.log(n)
    )

    return aic, bic


def main():

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    model_names = [
        "1R1C",
        "2R2C",
        "4R3C",
    ]

    dt = 300.0
    n_starts = 5

    rng = np.random.default_rng(2027)

    # ---------------------------------------------
    # 1. Generate one common reference dataset.
    # ---------------------------------------------

    data, _, _ = generate_dataset(
        model_name="4R3C",
        duration_days=21,
        dt=dt,
        measurement_std=0.2,
    )

    training, validation = split_dataset(
        data,
        training_days=14,
    )

    training_true = training[
        "T_indoor_true"
    ].to_numpy()

    validation_true = validation[
        "T_indoor_true"
    ].to_numpy()

    validation_measured = validation[
        "T_indoor_measured"
    ].to_numpy()

    training_predictions = {
        "time_h": training["time_h"],
        "T_true": training_true,
        "T_measured": training[
            "T_indoor_measured"
        ],
    }

    validation_predictions = {
        "time_h": validation["time_h"],
        "T_true": validation_true,
        "T_measured": validation_measured,
    }

    summary_records = []
    parameter_records = []
    run_records = []
    daily_records = []

    # ---------------------------------------------
    # 2. Calibrate each candidate model.
    # ---------------------------------------------

    for model_name in model_names:

        print("\n" + "=" * 65)
        print(f"V15: {model_name}")
        print("Reference plant: 4R3C")
        print("=" * 65)

        estimator = ParameterEstimator(
            model_name=model_name,
            dt=dt,
        )

        successful_fits = []

        total_runtime = 0.0

        for run in range(n_starts):

            factors = np.exp(
                rng.uniform(
                    np.log(0.5),
                    np.log(2.0),
                    size=estimator.n_parameters,
                )
            )

            theta_initial = (
                estimator.reference * factors
            )

            x_initial = np.full(
                estimator.n_states,
                training[
                    "T_indoor_measured"
                ].iloc[0],
            )

            if estimator.n_states > 1:

                x_initial[1:] += rng.uniform(
                    -3.0,
                    3.0,
                    size=estimator.n_states - 1,
                )

            print(
                f"\nOptimization start "
                f"{run + 1}/{n_starts}"
            )

            start = perf_counter()

            fit = estimator.fit(
                data=training,
                initial_parameters=theta_initial,
                initial_state=x_initial,
                estimate_hidden_states=True,
                max_nfev=300,
            )

            runtime = perf_counter() - start

            total_runtime += runtime

            run_records.append({
                "model": model_name,
                "run": run + 1,
                "success": fit["success"],
                "training_rmse_K": fit["rmse"],
                "jacobian_rank": (
                    fit["jacobian_rank"]
                ),
                "jacobian_condition_number": (
                    fit["jacobian_condition_number"]
                ),
                "active_bounds": np.count_nonzero(
                    fit["active_mask"]
                ),
                "runtime_s": runtime,
            })

            print(f"Success: {fit['success']}")

            print(
                f"Training RMSE: "
                f"{fit['rmse']:.6f} K"
            )

            print(f"Runtime: {runtime:.3f} s")

            if fit["success"]:

                successful_fits.append({
                    "run": run + 1,
                    "fit": fit,
                    "runtime": runtime,
                })

        if not successful_fits:

            summary_records.append({
                "model": model_name,
                "successful_starts": 0,
                "status": "FAILED_OPTIMIZATION",
            })

            continue

        # Select using training data only.
        best = min(
            successful_fits,
            key=lambda item: item["fit"]["rmse"],
        )

        fit = best["fit"]

        theta = fit["parameters"]

        # -----------------------------------------
        # 3. Held-out open-loop prediction.
        # -----------------------------------------

        start = perf_counter()

        T_validation, X_validation = (
            estimator.simulate(
                theta,
                fit["final_state"],
                validation[
                    "T_outdoor"
                ].to_numpy(),
                validation[
                    "Q_heating_W"
                ].to_numpy(),
            )
        )

        prediction_runtime = (
            perf_counter() - start
        )

        training_metrics = calculate_metrics(
            fit["predicted_temperature"][1:],
            training_true[1:],
        )

        validation_metrics = calculate_metrics(
            T_validation[1:],
            validation_true[1:],
        )

        measured_metrics = calculate_metrics(
            T_validation[1:],
            validation_measured[1:],
        )

        # -----------------------------------------
        # 4. Model complexity and identifiability.
        # -----------------------------------------

        n_variables = fit[
            "jacobian"
        ].shape[1]

        # Include the estimated residual variance
        # as an additional statistical parameter.
        k = n_variables + 1

        aic, bic = (
            calculate_information_criteria(
                fit["residuals"],
                k,
            )
        )

        estimates = np.vstack([
            item["fit"]["parameters"]
            for item in successful_fits
        ])

        parameter_spread = (
            (
                np.max(estimates, axis=0)
                - np.min(estimates, axis=0)
            )
            / theta
            * 100.0
        )

        for i, name in enumerate(
            estimator.names
        ):

            parameter_records.append({
                "model": model_name,
                "parameter": name,
                "estimated_value": theta[i],
                "multistart_spread_percent": (
                    parameter_spread[i]
                ),
            })

        # -----------------------------------------
        # 5. Daily validation error.
        # -----------------------------------------

        # Evaluate consecutive 24-hour blocks
        # of the continuous held-out prediction.
        # No state resets or measurement updates.

        steps_per_day = int(
            round(86400.0 / dt)
        )

        daily_rmse = []

        for day, left in enumerate(
            range(
                1,
                len(validation),
                steps_per_day,
            ),
            start=1,
        ):

            right = min(
                left + steps_per_day,
                len(validation),
            )

            metrics = calculate_metrics(
                T_validation[left:right],
                validation_true[left:right],
            )

            daily_rmse.append(
                metrics["rmse"]
            )

            daily_records.append({
                "model": model_name,
                "validation_day": day,
                "rmse_K": metrics["rmse"],
                "mae_K": metrics["mae"],
                "max_error_K": (
                    metrics["max_error"]
                ),
            })

        # -----------------------------------------
        # 6. Record results.
        # -----------------------------------------

        summary_records.append({
            "model": model_name,
            "number_of_states": (
                estimator.n_states
            ),
            "number_of_parameters": (
                estimator.n_parameters
            ),
            "number_of_variables": n_variables,
            "successful_starts": (
                len(successful_fits)
            ),
            "best_run": best["run"],
            "training_rmse_measured_K": (
                fit["rmse"]
            ),
            "training_rmse_true_K": (
                training_metrics["rmse"]
            ),
            "validation_rmse_true_K": (
                validation_metrics["rmse"]
            ),
            "validation_rmse_measured_K": (
                measured_metrics["rmse"]
            ),
            "validation_mae_K": (
                validation_metrics["mae"]
            ),
            "validation_bias_K": (
                validation_metrics["bias"]
            ),
            "validation_max_error_K": (
                validation_metrics["max_error"]
            ),
            "worst_daily_rmse_K": (
                np.max(daily_rmse)
            ),
            "AIC": aic,
            "BIC": bic,
            "jacobian_rank": (
                fit["jacobian_rank"]
            ),
            "jacobian_condition_number": (
                fit["jacobian_condition_number"]
            ),
            "max_multistart_spread_percent": (
                np.max(parameter_spread)
            ),
            "active_bounds": np.count_nonzero(
                fit["active_mask"]
            ),
            "best_fit_runtime_s": best["runtime"],
            "total_calibration_runtime_s": (
                total_runtime
            ),
            "validation_runtime_s": (
                prediction_runtime
            ),
            "status": "EVALUATED",
        })

        training_predictions[model_name] = (
            fit["predicted_temperature"]
        )

        validation_predictions[model_name] = (
            T_validation
        )

        print("\nBest training fit:")

        for name, value in zip(
            estimator.names,
            theta,
        ):

            print(f"{name}: {value:.8e}")

        print(
            "Estimated initial state:",
            fit["initial_state"],
        )

        print(
            f"Training measured RMSE: "
            f"{fit['rmse']:.6f} K"
        )

        print(
            f"Validation true RMSE: "
            f"{validation_metrics['rmse']:.6f} K"
        )

        print(
            f"Validation MAE: "
            f"{validation_metrics['mae']:.6f} K"
        )

        print(
            f"Validation maximum error: "
            f"{validation_metrics['max_error']:.6f} K"
        )

        print(f"AIC: {aic:.3f}")
        print(f"BIC: {bic:.3f}")

        print(
            f"Jacobian rank: "
            f"{fit['jacobian_rank']}/"
            f"{n_variables}"
        )

        print(
            f"Jacobian condition number: "
            f"{fit['jacobian_condition_number']:.6e}"
        )

        print(
            f"Maximum multistart spread: "
            f"{np.max(parameter_spread):.6f}%"
        )

        print("Active bounds:", fit["active_mask"])

    # ---------------------------------------------
    # 7. Export all numerical results.
    # ---------------------------------------------

    summary_df = pd.DataFrame(
        summary_records
    )

    parameters_df = pd.DataFrame(
        parameter_records
    )

    runs_df = pd.DataFrame(
        run_records
    )

    daily_df = pd.DataFrame(
        daily_records
    )

    training_df = pd.DataFrame(
        training_predictions
    )

    validation_df = pd.DataFrame(
        validation_predictions
    )

    summary_df.to_csv(
        results_dir / "V15_model_selection.csv",
        index=False,
    )

    parameters_df.to_csv(
        results_dir / "V15_identified_parameters.csv",
        index=False,
    )

    runs_df.to_csv(
        results_dir / "V15_multistart_runs.csv",
        index=False,
    )

    daily_df.to_csv(
        results_dir / "V15_daily_validation.csv",
        index=False,
    )

    training_df.to_csv(
        results_dir / "V15_training_predictions.csv",
        index=False,
    )

    validation_df.to_csv(
        results_dir / "V15_validation_predictions.csv",
        index=False,
    )

    evaluated_models = [
        name for name in model_names
        if name in validation_df.columns
    ]

    # ---------------------------------------------
    # 8. Plot training and validation predictions.
    # ---------------------------------------------

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(13, 9),
    )

    datasets = [
        training_df,
        validation_df,
    ]

    titles = [
        "Training period",
        "Held-out validation period",
    ]

    for ax, df, title in zip(
        axes,
        datasets,
        titles,
    ):

        ax.plot(
            df["time_h"] / 24.0,
            df["T_measured"],
            alpha=0.25,
            linewidth=0.6,
            label="Noisy measurements",
        )

        ax.plot(
            df["time_h"] / 24.0,
            df["T_true"],
            color="black",
            linewidth=1.5,
            label="Reference plant",
        )

        for model_name in evaluated_models:

            ax.plot(
                df["time_h"] / 24.0,
                df[model_name],
                linestyle="--",
                linewidth=1.0,
                label=model_name,
            )

        ax.set_title(title)
        ax.set_ylabel("Temperature (deg C)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[1].set_xlabel("Time (days)")

    fig.tight_layout()

    fig.savefig(
        results_dir / "V15_temperature_comparison.png",
        dpi=200,
    )

    plt.close(fig)

    # ---------------------------------------------
    # 9. Plot validation prediction errors.
    # ---------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    for model_name in evaluated_models:

        error = (
            validation_df[model_name]
            - validation_df["T_true"]
        )

        ax.plot(
            validation_df["time_h"].iloc[1:]
            / 24.0,
            error.iloc[1:],
            label=model_name,
        )

    ax.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=0.8,
    )

    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Prediction error (K)")
    ax.set_title("Held-out temperature prediction error")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        results_dir / "V15_validation_errors.png",
        dpi=200,
    )

    plt.close(fig)

    # ---------------------------------------------
    # 10. Plot accuracy versus complexity.
    # ---------------------------------------------

    evaluated = summary_df[
        summary_df["status"] == "EVALUATED"
    ]

    if not evaluated.empty:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.scatter(
            evaluated["number_of_variables"],
            evaluated["validation_rmse_true_K"],
            s=80,
        )

        for _, row in evaluated.iterrows():

            ax.annotate(
                row["model"],
                (
                    row["number_of_variables"],
                    row["validation_rmse_true_K"],
                ),
                xytext=(6, 6),
                textcoords="offset points",
            )

        ax.set_xlabel(
            "Number of fitted variables"
        )

        ax.set_ylabel(
            "Validation RMSE (K)"
        )

        ax.set_title(
            "Prediction accuracy versus model complexity"
        )

        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            results_dir / "V15_accuracy_complexity.png",
            dpi=200,
        )

        plt.close(fig)

    # ---------------------------------------------
    # 11. Final comparison.
    # ---------------------------------------------

    print("\n" + "=" * 65)
    print("V15 MODEL SELECTION SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}",
        )
    )

    if not evaluated.empty:

        best_rmse = evaluated.loc[
            evaluated[
                "validation_rmse_true_K"
            ].idxmin(),
            "model",
        ]

        best_aic = evaluated.loc[
            evaluated["AIC"].idxmin(),
            "model",
        ]

        best_bic = evaluated.loc[
            evaluated["BIC"].idxmin(),
            "model",
        ]

        print(
            f"\nLowest validation RMSE: "
            f"{best_rmse}"
        )

        print(f"Lowest AIC: {best_aic}")
        print(f"Lowest BIC: {best_bic}")

    print("\nV15 results saved.")

    print(
        "Final model selection requires "
        "engineering assessment of accuracy, "
        "identifiability and complexity."
    )


if __name__ == "__main__":
    main()
