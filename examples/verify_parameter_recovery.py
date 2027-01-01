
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


def main():

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    model_names = ["1R1C", "2R2C", "4R3C"]

    dt = 300.0
    parameter_tolerance = 5.0
    simulation_tolerance = 1e-8

    initial_factors = {

        "1R1C": np.array([
            1.5, 0.7
        ]),

        "2R2C": np.array([
            1.5, 0.7, 1.4, 0.6
        ]),

        "4R3C": np.array([
            1.5, 0.7, 1.4, 0.6,
            1.3, 0.7, 1.5
        ]),
    }

    parameter_records = []
    summary_records = []
    singular_value_records = []

    for model_name in model_names:

        print("\n" + "=" * 65)
        print(f"Parameter recovery: {model_name}")
        print("=" * 65)

        # Generate noise-free synthetic data.
        data, true_parameters, x0 = generate_dataset(
            model_name=model_name,
            duration_days=21,
            dt=dt,
            measurement_std=0.0,
        )

        training, validation = split_dataset(
            data,
            training_days=14,
        )

        estimator = ParameterEstimator(
            model_name=model_name,
            dt=dt,
        )

        # Extract ground-truth parameter vector.
        theta_true = np.array([
            getattr(true_parameters, name)
            for name in estimator.names
        ])

        # Deliberately incorrect initial guesses.
        theta_initial = (
            theta_true
            * initial_factors[model_name]
        )

        # -----------------------------------------
        # 1. Verify discrete simulation consistency.
        # -----------------------------------------

        T_reference = training[
            "T_indoor_true"
        ].to_numpy()

        T_simulated, X_simulated = estimator.simulate(
            theta_true,
            x0,
            training["T_outdoor"].to_numpy(),
            training["Q_heating_W"].to_numpy(),
        )

        state_columns = ["T_indoor_true"]

        if model_name in ("2R2C", "4R3C"):
            state_columns.append("T_envelope_true")

        if model_name == "4R3C":
            state_columns.append("T_floor_true")

        X_reference = training[
            state_columns
        ].to_numpy()

        simulation_error = max(
            np.max(np.abs(
                T_simulated - T_reference
            )),
            np.max(np.abs(
                X_simulated - X_reference
            )),
        )

        simulation_passed = (
            simulation_error <= simulation_tolerance
        )

        print(
            "Simulation consistency error: "
            f"{simulation_error:.6e} K"
        )

        assert simulation_passed, (
            f"{model_name}: simulation consistency failed."
        )

        # -----------------------------------------
        # 2. Initial prediction before optimization.
        # -----------------------------------------

        T_initial, _ = estimator.simulate(
            theta_initial,
            x0,
            training["T_outdoor"].to_numpy(),
            training["Q_heating_W"].to_numpy(),
        )

        initial_rmse = np.sqrt(
            np.mean(
                (T_initial[1:] - T_reference[1:])**2
            )
        )

        print(
            f"Initial prediction RMSE: "
            f"{initial_rmse:.6f} K"
        )

        # -----------------------------------------
        # 3. Estimate unknown thermal parameters.
        # -----------------------------------------

        print("Running least-squares optimization...")

        start = perf_counter()

        fit = estimator.fit(
            data=training,
            initial_parameters=theta_initial,
            initial_state=x0,
            estimate_hidden_states=False,
            max_nfev=300,
        )

        runtime = perf_counter() - start

        theta_estimated = fit["parameters"]

        relative_error = (
            np.abs(
                theta_estimated - theta_true
            )
            / theta_true
            * 100.0
        )

        max_parameter_error = np.max(
            relative_error
        )

        # -----------------------------------------
        # 4. Held-out temperature prediction.
        # -----------------------------------------

        # Initialize validation from the final
        # predicted training state.
        T_validation, _ = estimator.simulate(
            theta_estimated,
            fit["final_state"],
            validation["T_outdoor"].to_numpy(),
            validation["Q_heating_W"].to_numpy(),
        )

        T_validation_true = validation[
            "T_indoor_true"
        ].to_numpy()

        validation_rmse = np.sqrt(
            np.mean(
                (
                    T_validation[1:]
                    - T_validation_true[1:]
                )**2
            )
        )

        # -----------------------------------------
        # 5. Parameter recovery assessment.
        # -----------------------------------------

        full_rank = (
            fit["jacobian_rank"]
            == estimator.n_parameters
        )

        parameters_within_tolerance = (
            max_parameter_error
            <= parameter_tolerance
        )

        if not fit["success"]:

            status = "FAILED_OPTIMIZATION"

        elif not full_rank:

            status = "IDENTIFIABILITY_REVIEW"

        elif not parameters_within_tolerance:

            status = "FAILED_PARAMETER_RECOVERY"

        else:

            status = "PASSED"

        # -----------------------------------------
        # 6. Record individual parameter results.
        # -----------------------------------------

        model_parameter_records = []

        for i, name in enumerate(estimator.names):

            record = {
                "model": model_name,
                "parameter": name,
                "true_value": theta_true[i],
                "initial_guess": theta_initial[i],
                "estimated_value": theta_estimated[i],
                "relative_error_percent": relative_error[i],
                "within_5_percent": (
                    relative_error[i]
                    <= parameter_tolerance
                ),
            }

            parameter_records.append(record)
            model_parameter_records.append(record)

        parameter_table = pd.DataFrame(
            model_parameter_records
        )

        print("\nParameter recovery results:")

        print(
            parameter_table.to_string(
                index=False,
                float_format=lambda x: f"{x:.8e}",
            )
        )

        print(f"\nOptimizer success: {fit['success']}")
        print(f"Optimizer message: {fit['message']}")
        print(f"Function evaluations: {fit['nfev']}")
        print(f"Jacobian evaluations: {fit['njev']}")
        print(f"Optimization runtime: {runtime:.3f} s")
        print(f"Training RMSE: {fit['rmse']:.8e} K")
        print(f"Validation RMSE: {validation_rmse:.8e} K")

        print(
            f"Maximum parameter error: "
            f"{max_parameter_error:.6f}%"
        )

        print(
            f"Jacobian rank: "
            f"{fit['jacobian_rank']}/"
            f"{estimator.n_parameters}"
        )

        print(
            f"Jacobian condition number: "
            f"{fit['jacobian_condition_number']:.6e}"
        )

        print(
            "Jacobian singular values:",
            fit["jacobian_singular_values"],
        )

        print("Active bounds:", fit["active_mask"])
        print(f"V13 status: {status}")

        # -----------------------------------------
        # 7. Export summary and singular values.
        # -----------------------------------------

        summary_records.append({
            "model": model_name,
            "simulation_error_K": simulation_error,
            "initial_rmse_K": initial_rmse,
            "training_rmse_K": fit["rmse"],
            "validation_rmse_K": validation_rmse,
            "max_parameter_error_percent": (
                max_parameter_error
            ),
            "jacobian_rank": fit["jacobian_rank"],
            "number_of_parameters": (
                estimator.n_parameters
            ),
            "jacobian_condition_number": (
                fit["jacobian_condition_number"]
            ),
            "optimizer_success": fit["success"],
            "function_evaluations": fit["nfev"],
            "jacobian_evaluations": fit["njev"],
            "runtime_s": runtime,
            "active_bounds": np.count_nonzero(
                fit["active_mask"]
            ),
            "status": status,
        })

        for i, value in enumerate(
            fit["jacobian_singular_values"]
        ):

            singular_value_records.append({
                "model": model_name,
                "index": i + 1,
                "singular_value": value,
            })

        # -----------------------------------------
        # 8. Export temperature histories.
        # -----------------------------------------

        prefix = model_name.lower()

        training_output = pd.DataFrame({
            "time_h": training["time_h"],
            "T_true": T_reference,
            "T_initial_prediction": T_initial,
            "T_identified_prediction": (
                fit["predicted_temperature"]
            ),
        })

        training_output.to_csv(
            results_dir
            / f"{prefix}_recovery_training.csv",
            index=False,
        )

        validation_output = pd.DataFrame({
            "time_h": validation["time_h"],
            "T_true": T_validation_true,
            "T_identified_prediction": T_validation,
        })

        validation_output.to_csv(
            results_dir
            / f"{prefix}_recovery_validation.csv",
            index=False,
        )

        # -----------------------------------------
        # 9. Plot normalized parameter recovery.
        # -----------------------------------------

        positions = np.arange(
            estimator.n_parameters
        )

        width = 0.25

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.bar(
            positions - width,
            np.ones(estimator.n_parameters),
            width,
            label="Ground truth",
        )

        ax.bar(
            positions,
            theta_initial / theta_true,
            width,
            label="Initial guess",
        )

        ax.bar(
            positions + width,
            theta_estimated / theta_true,
            width,
            label="Identified",
        )

        ax.axhline(
            1.05,
            color="black",
            linestyle="--",
            linewidth=0.8,
            label="5% tolerance",
        )

        ax.axhline(
            0.95,
            color="black",
            linestyle="--",
            linewidth=0.8,
        )

        ax.set_xticks(
            positions,
            estimator.names,
        )

        ax.set_ylabel(
            "Parameter / true parameter"
        )

        ax.set_title(
            f"{model_name}: Noise-Free Parameter Recovery"
        )

        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            results_dir
            / f"{prefix}_parameter_recovery.png",
            dpi=200,
        )

        plt.close(fig)

        # -----------------------------------------
        # 10. Plot temperature prediction.
        # -----------------------------------------

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(12, 8),
        )

        axes[0].plot(
            training["time_h"] / 24.0,
            T_reference,
            label="Ground truth",
        )

        axes[0].plot(
            training["time_h"] / 24.0,
            T_initial,
            linestyle=":",
            label="Initial parameter guess",
        )

        axes[0].plot(
            training["time_h"] / 24.0,
            fit["predicted_temperature"],
            linestyle="--",
            label="Identified parameters",
        )

        axes[0].set_title("Training period")
        axes[0].set_ylabel("Temperature (deg C)")
        axes[0].legend()

        axes[1].plot(
            validation["time_h"] / 24.0,
            T_validation_true,
            label="Ground truth",
        )

        axes[1].plot(
            validation["time_h"] / 24.0,
            T_validation,
            linestyle="--",
            label="Held-out prediction",
        )

        axes[1].set_title("Validation period")
        axes[1].set_ylabel("Temperature (deg C)")
        axes[1].set_xlabel("Time (days)")
        axes[1].legend()

        for ax in axes:
            ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"{model_name}: Temperature Prediction"
        )

        fig.tight_layout()

        fig.savefig(
            results_dir
            / f"{prefix}_recovery_prediction.png",
            dpi=200,
        )

        plt.close(fig)

    # Export combined results.
    parameters_df = pd.DataFrame(
        parameter_records
    )

    summary_df = pd.DataFrame(
        summary_records
    )

    singular_values_df = pd.DataFrame(
        singular_value_records
    )

    parameters_df.to_csv(
        results_dir / "V13_parameter_recovery.csv",
        index=False,
    )

    summary_df.to_csv(
        results_dir / "V13_recovery_summary.csv",
        index=False,
    )

    singular_values_df.to_csv(
        results_dir / "V13_jacobian_singular_values.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("V13 VERIFICATION SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6e}",
        )
    )

    all_passed = (
        summary_df["status"] == "PASSED"
    ).all()

    print("\nParameter recovery results saved.")

    if all_passed:

        print("V13: ALL MODEL CHECKS PASSED")

    else:

        print(
            "V13: Further parameter recovery "
            "or identifiability review required."
        )

    assert all_passed, (
        "V13 verification requires further review."
    )


if __name__ == "__main__":
    main()
