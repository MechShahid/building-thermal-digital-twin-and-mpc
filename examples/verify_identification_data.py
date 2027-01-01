
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.identification.synthetic_data import (
    generate_dataset,
    split_dataset,
)


def main():

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    model_names = ["1R1C", "2R2C", "4R3C"]

    dt = 300.0
    duration_days = 21
    training_days = 14
    measurement_std = 0.2

    summary = []

    for model_name in model_names:

        print(f"\nVerifying {model_name}")

        # Generate noise-free data.
        clean, parameters, x0 = generate_dataset(
            model_name=model_name,
            duration_days=duration_days,
            dt=dt,
            measurement_std=0.0,
        )

        # Generate noisy data with identical inputs.
        noisy, _, _ = generate_dataset(
            model_name=model_name,
            duration_days=duration_days,
            dt=dt,
            measurement_std=measurement_std,
        )

        # Chronological data split.
        training, validation = split_dataset(
            noisy,
            training_days=training_days,
        )

        # Check sample counts.
        expected_samples = 6049

        assert len(clean) == expected_samples
        assert len(noisy) == expected_samples
        assert len(training) == 4033
        assert len(validation) == 2017

        # Check time discretization.
        assert np.allclose(
            np.diff(clean["time_s"]),
            dt,
        )

        assert np.isclose(
            clean["time_h"].iloc[-1],
            504.0,
        )

        # Check finite values.
        assert np.isfinite(
            clean.to_numpy()
        ).all()

        assert np.isfinite(
            noisy.to_numpy()
        ).all()

        # Verify identical inputs and ground truth.
        for column in [
            "T_outdoor",
            "Q_heating_W",
            "T_indoor_true",
        ]:

            assert np.array_equal(
                clean[column].to_numpy(),
                noisy[column].to_numpy(),
            )

        # Verify noise-free measurements.
        assert np.array_equal(
            clean["T_indoor_true"].to_numpy(),
            clean["T_indoor_measured"].to_numpy(),
        )

        # Check heating input.
        assert clean["Q_heating_W"].min() >= 0.0
        assert clean["Q_heating_W"].max() <= 5000.0

        heating_levels = np.unique(
            clean["Q_heating_W"]
        )

        assert len(heating_levels) == 6

        # Check measurement noise statistics.
        noise = (
            noisy["T_indoor_measured"]
            - noisy["T_indoor_true"]
        ).to_numpy()

        noise_mean = np.mean(noise)
        noise_std = np.std(noise, ddof=1)

        assert abs(noise_mean) <= 0.01

        assert abs(
            noise_std - measurement_std
        ) <= 0.01

        # Verify shared split boundary.
        assert np.isclose(
            training["time_h"].iloc[-1],
            validation["time_h"].iloc[0],
        )

        assert np.isclose(
            validation["time_h"].iloc[0],
            336.0,
        )

        # Export datasets.
        prefix = model_name.lower()

        clean.to_csv(
            results_dir / f"{prefix}_identification_clean.csv",
            index=False,
        )

        noisy.to_csv(
            results_dir / f"{prefix}_identification_noisy.csv",
            index=False,
        )

        training.to_csv(
            results_dir / f"{prefix}_identification_training.csv",
            index=False,
        )

        validation.to_csv(
            results_dir / f"{prefix}_identification_validation.csv",
            index=False,
        )

        # Generate verification plots.
        time_days = noisy["time_h"] / 24.0

        fig, axes = plt.subplots(
            3,
            1,
            figsize=(12, 9),
            sharex=True,
        )

        axes[0].plot(
            time_days,
            noisy["T_outdoor"],
            label="Outdoor temperature",
        )

        axes[0].set_ylabel("Temperature (deg C)")
        axes[0].legend()

        axes[1].step(
            time_days,
            noisy["Q_heating_W"] / 1000.0,
            where="post",
            label="Heating power",
        )

        axes[1].set_ylabel("Heating power (kW)")
        axes[1].legend()

        axes[2].plot(
            time_days,
            noisy["T_indoor_measured"],
            alpha=0.4,
            linewidth=0.7,
            label="Measured indoor",
        )

        axes[2].plot(
            time_days,
            noisy["T_indoor_true"],
            linewidth=1.5,
            label="True indoor",
        )

        if "T_envelope_true" in noisy.columns:

            axes[2].plot(
                time_days,
                noisy["T_envelope_true"],
                label="True envelope",
            )

        if "T_floor_true" in noisy.columns:

            axes[2].plot(
                time_days,
                noisy["T_floor_true"],
                label="True floor",
            )

        axes[2].set_ylabel("Temperature (deg C)")
        axes[2].set_xlabel("Time (days)")
        axes[2].legend()

        for ax in axes:

            ax.axvline(
                training_days,
                color="black",
                linestyle="--",
                linewidth=1.0,
            )

            ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"{model_name}: Synthetic Identification Dataset"
        )

        fig.tight_layout()

        fig.savefig(
            results_dir / f"{prefix}_identification_data.png",
            dpi=200,
        )

        plt.close(fig)

        # Store verification summary.
        summary.append({
            "model": model_name,
            "total_samples": len(noisy),
            "training_samples": len(training),
            "validation_samples": len(validation),
            "noise_mean_K": noise_mean,
            "noise_std_K": noise_std,
            "heating_levels": len(heating_levels),
            "indoor_min_C": noisy["T_indoor_true"].min(),
            "indoor_max_C": noisy["T_indoor_true"].max(),
            "status": "PASSED",
        })

        print("Dataset verification PASSED")

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        results_dir / "identification_data_verification.csv",
        index=False,
    )

    print("\nSynthetic dataset verification summary:")

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nAll dataset verification checks PASSED.")


if __name__ == "__main__":
    main()
