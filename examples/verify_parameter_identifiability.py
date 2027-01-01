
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


def calculate_uncertainty(fit, n_parameters):
    """Estimate local parameter uncertainty using SVD."""

    J = fit["jacobian"]
    residuals = fit["residuals"]

    n_observations, n_variables = J.shape

    dof = n_observations - n_variables

    unavailable = np.full(
        n_parameters, np.nan
    )

    if (
        dof <= 0
        or not fit["success"]
        or fit["jacobian_rank"] < n_variables
        or np.any(fit["active_mask"] != 0)
    ):

        return (
            unavailable.copy(),
            unavailable.copy(),
            unavailable.copy(),
        )

    residual_variance = (
        np.sum(residuals**2) / dof
    )

    # SVD avoids explicitly forming or
    # inverting J.T @ J.
    _, singular_values, Vt = np.linalg.svd(
        J,
        full_matrices=False,
    )

    covariance = (
        residual_variance
        * (Vt.T / singular_values**2)
        @ Vt
    )

    log_std = np.sqrt(
        np.maximum(
            np.diag(covariance)[:n_parameters],
            0.0,
        )
    )

    theta = fit["parameters"]

    # Delta-method relative standard deviation.
    relative_std_percent = 100.0 * log_std

    # Approximate local 95% confidence intervals.
    lower = theta * np.exp(-1.96 * log_std)
    upper = theta * np.exp(1.96 * log_std)

    return relative_std_percent, lower, upper


def calculate_rmse(predicted, reference):

    return np.sqrt(
        np.mean(
            (predicted - reference)**2
        )
    )


def main():

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    model_names = [
        "1R1C",
        "2R2C",
        "4R3C",
    ]

    dt = 300.0
    measurement_std = 0.2
    n_starts = 5

    rng = np.random.default_rng(2027)

    run_records = []
    parameter_records = []
    summary_records = []

    for model_name in model_names:

        print("\n" + "=" * 65)
        print(f"V14: {model_name}")
        print("=" * 65)

        data, true_parameters, x_true = (
            generate_dataset(
                model_name=model_name,
                duration_days=21,
                dt=dt,
                measurement_std=measurement_std,
            )
        )

        training, validation = split_dataset(
            data,
            training_days=14,
        )

        estimator = ParameterEstimator(
            model_name=model_name,
            dt=dt,
        )

        theta_true = np.array([
            getattr(true_parameters, name)
            for name in estimator.names
        ])

        model_runs = []
        model_fits = []

        # -----------------------------------------
        # 1. Multiple initial parameter guesses.
        # -----------------------------------------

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

            # Initialize indoor temperature from
            # the first noisy measurement.
            x_initial = np.full(
                estimator.n_states,
                training[
                    "T_indoor_measured"
                ].iloc[0],
            )

            # Hidden temperatures are initially
            # unknown and will be optimized.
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

            theta_estimated = fit["parameters"]

            parameter_error = (
                np.abs(
                    theta_estimated - theta_true
                )
                / theta_true
                * 100.0
            )

            # -------------------------------------
            # 2. Held-out open-loop prediction.
            # -------------------------------------

            T_validation, _ = estimator.simulate(
                theta_estimated,
                fit["final_state"],
                validation[
                    "T_outdoor"
                ].to_numpy(),
                validation[
                    "Q_heating_W"
                ].to_numpy(),
            )

            validation_true_rmse = calculate_rmse(
                T_validation[1:],
                validation[
                    "T_indoor_true"
                ].to_numpy()[1:],
            )

            validation_measured_rmse = (
                calculate_rmse(
                    T_validation[1:],
                    validation[
                        "T_indoor_measured"
                    ].to_numpy()[1:],
                )
            )

            training_true_rmse = calculate_rmse(
                fit["predicted_temperature"][1:],
                training[
                    "T_indoor_true"
                ].to_numpy()[1:],
            )

            # -------------------------------------
            # 3. Local parameter uncertainty.
            # -------------------------------------

            relative_std, ci_lower, ci_upper = (
                calculate_uncertainty(
                    fit,
                    estimator.n_parameters,
                )
            )

            n_variables = fit[
                "jacobian"
            ].shape[1]

            initial_state_error = np.max(
                np.abs(
                    fit["initial_state"] - x_true
                )
            )

            record = {
                "model": model_name,
                "run": run + 1,
                "success": fit["success"],
                "training_rmse_measured_K": (
                    fit["rmse"]
                ),
                "training_rmse_true_K": (
                    training_true_rmse
                ),
                "validation_rmse_true_K": (
                    validation_true_rmse
                ),
                "validation_rmse_measured_K": (
                    validation_measured_rmse
                ),
                "max_parameter_error_percent": (
                    np.max(parameter_error)
                ),
                "initial_state_max_error_K": (
                    initial_state_error
                ),
                "jacobian_rank": (
                    fit["jacobian_rank"]
                ),
                "number_of_variables": n_variables,
                "jacobian_condition_number": (
                    fit["jacobian_condition_number"]
                ),
                "active_bounds": np.count_nonzero(
                    fit["active_mask"]
                ),
                "function_evaluations": fit["nfev"],
                "runtime_s": runtime,
            }

            run_records.append(record)
            model_runs.append(record)

            model_fits.append({
                "fit": fit,
                "validation_prediction": T_validation,
                "relative_std": relative_std,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
            })

            for i, name in enumerate(
                estimator.names
            ):

                ci_available = (
                    np.isfinite(ci_lower[i])
                    and np.isfinite(ci_upper[i])
                )

                contains_truth = (
                    bool(
                        ci_lower[i]
                        <= theta_true[i]
                        <= ci_upper[i]
                    )
                    if ci_available
                    else None
                )

                parameter_records.append({
                    "model": model_name,
                    "run": run + 1,
                    "parameter": name,
                    "true_value": theta_true[i],
                    "initial_guess": theta_initial[i],
                    "estimated_value": (
                        theta_estimated[i]
                    ),
                    "relative_error_percent": (
                        parameter_error[i]
                    ),
                    "relative_std_percent": (
                        relative_std[i]
                    ),
                    "ci95_lower": ci_lower[i],
                    "ci95_upper": ci_upper[i],
                    "ci95_contains_truth": (
                        contains_truth
                    ),
                })

            print(f"Success: {fit['success']}")

            print(
                f"Training RMSE: "
                f"{fit['rmse']:.6f} K"
            )

            print(
                f"Validation true RMSE: "
                f"{validation_true_rmse:.6f} K"
            )

            print(
                f"Maximum parameter error: "
                f"{np.max(parameter_error):.3f}%"
            )

            print(
                f"Jacobian rank: "
                f"{fit['jacobian_rank']}/"
                f"{n_variables}"
            )

            print(
                f"Jacobian condition number: "
                f"{fit['jacobian_condition_number']:.3e}"
            )

            print(f"Runtime: {runtime:.3f} s")

        # -----------------------------------------
        # 4. Select best successful training fit.
        # -----------------------------------------

        successful_indices = [
            i
            for i, r in enumerate(model_runs)
            if r["success"]
        ]

        if not successful_indices:

            print(
                f"No successful optimization "
                f"for {model_name}."
            )

            summary_records.append({
                "model": model_name,
                "successful_starts": 0,
                "total_starts": n_starts,
                "status": "FAILED_OPTIMIZATION",
            })

            continue

        best_index = min(
            successful_indices,
            key=lambda i: model_runs[i][
                "training_rmse_measured_K"
            ],
        )

        best = model_fits[best_index]
        best_fit = best["fit"]
        best_record = model_runs[best_index]

        estimates = np.vstack([
            model_fits[i]["fit"]["parameters"]
            for i in successful_indices
        ])

        # Spread across successful initial guesses.
        parameter_spread = (
            (
                np.max(estimates, axis=0)
                - np.min(estimates, axis=0)
            )
            / best_fit["parameters"]
            * 100.0
        )

        best_parameter_error = (
            np.abs(
                best_fit["parameters"] - theta_true
            )
            / theta_true
            * 100.0
        )

        best_parameter_table = pd.DataFrame({
            "parameter": estimator.names,
            "true_value": theta_true,
            "estimated_value": (
                best_fit["parameters"]
            ),
            "error_percent": best_parameter_error,
            "relative_std_percent": (
                best["relative_std"]
            ),
            "multistart_spread_percent": (
                parameter_spread
            ),
            "ci95_lower": best["ci_lower"],
            "ci95_upper": best["ci_upper"],
        })

        print("\nBest training fit:")

        print(
            best_parameter_table.to_string(
                index=False,
                float_format=lambda x: f"{x:.6e}",
            )
        )

        print(
            "\nTrue initial state:",
            x_true,
        )

        print(
            "Estimated initial state:",
            best_fit["initial_state"],
        )

        print(
            "Jacobian singular values:",
            best_fit["jacobian_singular_values"],
        )

        print(
            "Active bounds:",
            best_fit["active_mask"],
        )

        prefix = model_name.lower()

        best_parameter_table.to_csv(
            results_dir
            / f"{prefix}_V14_best_parameters.csv",
            index=False,
        )

        # -----------------------------------------
        # 5. Record model-level summary.
        # -----------------------------------------

        finite_std = best["relative_std"][
            np.isfinite(best["relative_std"])
        ]

        summary_records.append({
            "model": model_name,
            "successful_starts": (
                len(successful_indices)
            ),
            "total_starts": n_starts,
            "best_run": best_index + 1,
            "training_rmse_measured_K": (
                best_fit["rmse"]
            ),
            "training_rmse_true_K": best_record[
                "training_rmse_true_K"
            ],
            "validation_rmse_true_K": best_record[
                "validation_rmse_true_K"
            ],
            "validation_rmse_measured_K": best_record[
                "validation_rmse_measured_K"
            ],
            "max_parameter_error_percent": (
                np.max(best_parameter_error)
            ),
            "max_multistart_spread_percent": (
                np.max(parameter_spread)
            ),
            "max_relative_std_percent": (
                np.max(finite_std)
                if len(finite_std) > 0
                else np.nan
            ),
            "jacobian_rank": (
                best_fit["jacobian_rank"]
            ),
            "number_of_variables": best_record[
                "number_of_variables"
            ],
            "jacobian_condition_number": (
                best_fit["jacobian_condition_number"]
            ),
            "active_bounds": best_record[
                "active_bounds"
            ],
            "status": "REVIEW_REQUIRED",
        })

        # -----------------------------------------
        # 6. Parameter uncertainty plot.
        # -----------------------------------------

        positions = np.arange(
            estimator.n_parameters
        )

        normalized = (
            best_fit["parameters"] / theta_true
        )

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        for i in successful_indices:

            ax.scatter(
                positions,
                model_fits[i]["fit"]["parameters"]
                / theta_true,
                color="gray",
                alpha=0.5,
                s=30,
            )

        ax.scatter(
            positions,
            normalized,
            color="tab:blue",
            label="Best training fit",
            zorder=3,
        )

        if np.isfinite(best["ci_lower"]).all():

            lower_error = (
                best_fit["parameters"]
                - best["ci_lower"]
            ) / theta_true

            upper_error = (
                best["ci_upper"]
                - best_fit["parameters"]
            ) / theta_true

            ax.errorbar(
                positions,
                normalized,
                yerr=np.vstack((
                    lower_error,
                    upper_error,
                )),
                fmt="none",
                capsize=5,
                color="tab:blue",
                label="Approximate 95% CI",
            )

        ax.axhline(
            1.0,
            color="black",
            linestyle="--",
            label="Ground truth",
        )

        ax.set_xticks(
            positions,
            estimator.names,
        )

        ax.set_ylabel(
            "Estimated / true parameter"
        )

        ax.set_title(
            f"{model_name}: Practical Identifiability"
        )

        ax.grid(True, alpha=0.3)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            results_dir
            / f"{prefix}_V14_identifiability.png",
            dpi=200,
        )

        plt.close(fig)

        # -----------------------------------------
        # 7. Export and plot validation prediction.
        # -----------------------------------------

        validation_output = pd.DataFrame({
            "time_h": validation["time_h"],
            "T_true": validation["T_indoor_true"],
            "T_measured": (
                validation["T_indoor_measured"]
            ),
            "T_predicted": (
                best["validation_prediction"]
            ),
        })

        validation_output.to_csv(
            results_dir
            / f"{prefix}_V14_validation.csv",
            index=False,
        )

        fig, ax = plt.subplots(
            figsize=(12, 5)
        )

        ax.plot(
            validation["time_h"] / 24.0,
            validation["T_indoor_measured"],
            alpha=0.35,
            linewidth=0.7,
            label="Noisy measurements",
        )

        ax.plot(
            validation["time_h"] / 24.0,
            validation["T_indoor_true"],
            label="Ground truth",
        )

        ax.plot(
            validation["time_h"] / 24.0,
            best["validation_prediction"],
            linestyle="--",
            label="Held-out prediction",
        )

        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Temperature (deg C)")

        ax.set_title(
            f"{model_name}: Noisy Identification Validation"
        )

        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            results_dir
            / f"{prefix}_V14_validation.png",
            dpi=200,
        )

        plt.close(fig)

    # ---------------------------------------------
    # 8. Export combined verification results.
    # ---------------------------------------------

    runs_df = pd.DataFrame(run_records)

    parameters_df = pd.DataFrame(
        parameter_records
    )

    summary_df = pd.DataFrame(summary_records)

    runs_df.to_csv(
        results_dir / "V14_multistart_runs.csv",
        index=False,
    )

    parameters_df.to_csv(
        results_dir / "V14_parameter_uncertainty.csv",
        index=False,
    )

    summary_df.to_csv(
        results_dir / "V14_identifiability_summary.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("V14 PRACTICAL IDENTIFIABILITY SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}",
        )
    )

    print("\nV14 results saved.")

    print(
        "Review parameter uncertainty, "
        "multistart consistency and prediction "
        "accuracy before assigning V14 status."
    )


if __name__ == "__main__":
    main()
