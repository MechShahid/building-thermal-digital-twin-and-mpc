
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.heatpump.performance_map import (
    HeatPumpPerformanceMap,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "carrier_30aw015_performance.csv"
)

RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)


QUANTITIES = [
    "Q_min_kW",
    "Q_nom_kW",
    "Q_max_kW",
    "COP_min",
    "COP_nom",
    "COP_max",
    "P_min_kW",
    "P_nom_kW",
    "P_max_kW",
]


# -------------------------------------------------
# Reference electrical power
# -------------------------------------------------

for load in ["min", "nom", "max"]:

    df[f"P_{load}_kW"] = (
        df[f"Q_{load}_kW"]
        / df[f"COP_{load}"]
    )


# -------------------------------------------------
# Performance metrics
# -------------------------------------------------

def calculate_metrics(reference, predicted):

    reference = np.asarray(reference, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    error = predicted - reference

    relative_error = error / reference

    rmse = np.sqrt(np.mean(error**2))

    mae = np.mean(np.abs(error))

    bias = np.mean(error)

    mape = 100.0 * np.mean(
        np.abs(relative_error)
    )

    max_relative_error = 100.0 * np.max(
        np.abs(relative_error)
    )

    ss_res = np.sum(error**2)

    ss_tot = np.sum(
        (reference - np.mean(reference))**2
    )

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    return {
        "N_predictions": len(reference),
        "RMSE": rmse,
        "MAE": mae,
        "Bias": bias,
        "MAPE_percent": mape,
        "Max_relative_error_percent": (
            max_relative_error
        ),
        "R2": r2,
    }


# -------------------------------------------------
# Extract predicted performance
# -------------------------------------------------

def extract_predictions(performance):

    return {
        "Q_min_kW": performance.Q_min_W / 1000.0,
        "Q_nom_kW": performance.Q_nom_W / 1000.0,
        "Q_max_kW": performance.Q_max_W / 1000.0,
        "COP_min": performance.COP_min,
        "COP_nom": performance.COP_nom,
        "COP_max": performance.COP_max,
        "P_min_kW": performance.P_min_W / 1000.0,
        "P_nom_kW": performance.P_nom_W / 1000.0,
        "P_max_kW": performance.P_max_W / 1000.0,
    }


# -------------------------------------------------
# Define held-out temperature levels
# -------------------------------------------------

outdoor_levels = np.sort(
    df["T_outdoor_C"].unique()
)

supply_levels = np.sort(
    df["T_supply_C"].unique()
)

folds = []

# Exclude boundary levels to avoid extrapolation

for temperature in outdoor_levels[1:-1]:

    folds.append((
        "Outdoor",
        "T_outdoor_C",
        temperature,
    ))

for temperature in supply_levels[1:-1]:

    folds.append((
        "Supply",
        "T_supply_C",
        temperature,
    ))


# -------------------------------------------------
# Cross-validation
# -------------------------------------------------

prediction_records = []

fold_records = []

print("\nHEAT PUMP PERFORMANCE CROSS-VALIDATION")
print("=" * 90)

with TemporaryDirectory() as temp_dir:

    for fold_id, fold in enumerate(folds, start=1):

        axis_name, column, temperature = fold

        training_data = df[
            df[column] != temperature
        ].copy()

        testing_data = df[
            df[column] == temperature
        ].copy()

        training_file = (
            Path(temp_dir)
            / f"training_fold_{fold_id}.csv"
        )

        training_data.to_csv(
            training_file,
            index=False,
        )

        performance_map = HeatPumpPerformanceMap(
            training_file
        )

        fold_predictions = []

        for _, row in testing_data.iterrows():

            To = float(row["T_outdoor_C"])

            Ts = float(row["T_supply_C"])

            performance = performance_map.evaluate(
                To,
                Ts,
            )

            predictions = extract_predictions(
                performance
            )

            for quantity in QUANTITIES:

                reference = float(row[quantity])

                predicted = predictions[quantity]

                error = predicted - reference

                relative_error = (
                    100.0 * error / reference
                )

                record = {
                    "Fold": fold_id,
                    "Held_out_axis": axis_name,
                    "Held_out_temperature_C": (
                        temperature
                    ),
                    "T_outdoor_C": To,
                    "T_supply_C": Ts,
                    "Quantity": quantity,
                    "Reference": reference,
                    "Predicted": predicted,
                    "Error": error,
                    "Relative_error_percent": (
                        relative_error
                    ),
                    "Absolute_relative_error_percent": (
                        abs(relative_error)
                    ),
                }

                prediction_records.append(record)

                fold_predictions.append(record)

        fold_df = pd.DataFrame(fold_predictions)

        for quantity in QUANTITIES:

            subset = fold_df[
                fold_df["Quantity"] == quantity
            ]

            metrics = calculate_metrics(
                subset["Reference"],
                subset["Predicted"],
            )

            fold_records.append({
                "Fold": fold_id,
                "Held_out_axis": axis_name,
                "Held_out_temperature_C": (
                    temperature
                ),
                "Quantity": quantity,
                **metrics,
            })

        print(
            f"Fold {fold_id:02d}: "
            f"{axis_name:7s} "
            f"{temperature:6.1f} C | "
            f"Training: {len(training_data):2d} | "
            f"Testing: {len(testing_data):2d}"
        )


predictions_df = pd.DataFrame(
    prediction_records
)

fold_metrics_df = pd.DataFrame(
    fold_records
)


# -------------------------------------------------
# Aggregate predictive accuracy
# -------------------------------------------------

summary_records = []

for quantity in QUANTITIES:

    subset = predictions_df[
        predictions_df["Quantity"] == quantity
    ]

    metrics = calculate_metrics(
        subset["Reference"],
        subset["Predicted"],
    )

    summary_records.append({
        "Quantity": quantity,
        **metrics,
    })

summary_df = pd.DataFrame(summary_records)


# -------------------------------------------------
# Separate outdoor and supply prediction errors
# -------------------------------------------------

axis_records = []

for quantity in QUANTITIES:

    for axis_name in ["Outdoor", "Supply"]:

        subset = predictions_df[
            (predictions_df["Quantity"] == quantity)
            &
            (
                predictions_df["Held_out_axis"]
                == axis_name
            )
        ]

        metrics = calculate_metrics(
            subset["Reference"],
            subset["Predicted"],
        )

        axis_records.append({
            "Quantity": quantity,
            "Held_out_axis": axis_name,
            **metrics,
        })

axis_summary_df = pd.DataFrame(axis_records)


# -------------------------------------------------
# Identify worst predicted operating points
# -------------------------------------------------

worst_records = []

for quantity in QUANTITIES:

    subset = predictions_df[
        predictions_df["Quantity"] == quantity
    ]

    worst_index = subset[
        "Absolute_relative_error_percent"
    ].idxmax()

    worst_records.append(
        predictions_df.loc[worst_index].to_dict()
    )

worst_df = pd.DataFrame(worst_records)


# -------------------------------------------------
# Check nominal COP consistency with previous study
# -------------------------------------------------

previous_file = (
    RESULTS_DIR
    / "COP_cross_validation_summary.csv"
)

print("\nNOMINAL COP CROSS-VALIDATION CONSISTENCY")
print("=" * 90)

if previous_file.exists():

    previous_df = pd.read_csv(previous_file)

    previous_bilinear = previous_df[
        previous_df["Model"] == "Bilinear"
    ].iloc[0]

    current_nominal = summary_df[
        summary_df["Quantity"] == "COP_nom"
    ].iloc[0]

    comparison_metrics = [
        "RMSE",
        "MAE",
        "Bias",
        "MAPE_percent",
        "Max_relative_error_percent",
        "R2",
    ]

    consistency_records = []

    for metric in comparison_metrics:

        old_value = float(previous_bilinear[metric])

        new_value = float(current_nominal[metric])

        difference = abs(new_value - old_value)

        consistency_records.append({
            "Metric": metric,
            "Previous": old_value,
            "Current": new_value,
            "Absolute_difference": difference,
        })

    consistency_df = pd.DataFrame(
        consistency_records
    )

    print(
        consistency_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.10e}",
        )
    )

    consistency_df.to_csv(
        RESULTS_DIR
        / "performance_prediction_COP_consistency.csv",
        index=False,
    )

else:

    print("Previous COP summary not found.")


# -------------------------------------------------
# Export numerical results
# -------------------------------------------------

predictions_df.to_csv(
    RESULTS_DIR
    / "performance_prediction_details.csv",
    index=False,
)

fold_metrics_df.to_csv(
    RESULTS_DIR
    / "performance_prediction_folds.csv",
    index=False,
)

summary_df.to_csv(
    RESULTS_DIR
    / "performance_prediction_summary.csv",
    index=False,
)

axis_summary_df.to_csv(
    RESULTS_DIR
    / "performance_prediction_axis_summary.csv",
    index=False,
)

worst_df.to_csv(
    RESULTS_DIR
    / "performance_prediction_worst_points.csv",
    index=False,
)


# -------------------------------------------------
# Figure 1: Aggregate relative errors
# -------------------------------------------------

x = np.arange(len(QUANTITIES))

width = 0.36

fig, ax = plt.subplots(figsize=(11, 5))

ax.bar(
    x - width / 2,
    summary_df["MAPE_percent"],
    width,
    label="Mean absolute relative error",
)

ax.bar(
    x + width / 2,
    summary_df["Max_relative_error_percent"],
    width,
    label="Maximum absolute relative error",
)

ax.set_xticks(x)

ax.set_xticklabels(
    QUANTITIES,
    rotation=35,
    ha="right",
)

ax.set_ylabel("Relative error (%)")

ax.set_title(
    "Held-out heat pump performance prediction"
)

ax.grid(axis="y", alpha=0.25)

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR
    / "performance_prediction_relative_errors.png",
    dpi=300,
)

plt.close(fig)


# -------------------------------------------------
# Figure 2: Predicted versus reference values
# -------------------------------------------------

fig, axes = plt.subplots(
    3, 3,
    figsize=(12, 11),
)

for ax, quantity in zip(
    axes.ravel(),
    QUANTITIES,
):

    subset = predictions_df[
        predictions_df["Quantity"] == quantity
    ]

    for axis_name, marker in [
        ("Outdoor", "o"),
        ("Supply", "s"),
    ]:

        points = subset[
            subset["Held_out_axis"] == axis_name
        ]

        ax.scatter(
            points["Reference"],
            points["Predicted"],
            marker=marker,
            s=24,
            alpha=0.8,
            label=axis_name,
        )

    lower = min(
        subset["Reference"].min(),
        subset["Predicted"].min(),
    )

    upper = max(
        subset["Reference"].max(),
        subset["Predicted"].max(),
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        "k--",
        linewidth=1,
    )

    unit = (
        "dimensionless"
        if quantity.startswith("COP")
        else "kW"
    )

    ax.set_xlabel(f"Reference ({unit})")

    ax.set_ylabel(f"Predicted ({unit})")

    ax.set_title(quantity)

    ax.grid(alpha=0.25)

    ax.legend(fontsize=8)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR
    / "performance_prediction_parity.png",
    dpi=300,
)

plt.close(fig)


# -------------------------------------------------
# Figure 3: Outdoor versus supply errors
# -------------------------------------------------

outdoor_summary = (
    axis_summary_df[
        axis_summary_df["Held_out_axis"] == "Outdoor"
    ]
    .set_index("Quantity")
    .loc[QUANTITIES]
)

supply_summary = (
    axis_summary_df[
        axis_summary_df["Held_out_axis"] == "Supply"
    ]
    .set_index("Quantity")
    .loc[QUANTITIES]
)

fig, ax = plt.subplots(figsize=(11, 5))

ax.bar(
    x - width / 2,
    outdoor_summary["MAPE_percent"],
    width,
    label="Outdoor temperature held out",
)

ax.bar(
    x + width / 2,
    supply_summary["MAPE_percent"],
    width,
    label="Supply temperature held out",
)

ax.set_xticks(x)

ax.set_xticklabels(
    QUANTITIES,
    rotation=35,
    ha="right",
)

ax.set_ylabel("MAPE (%)")

ax.set_title(
    "Prediction accuracy by temperature axis"
)

ax.grid(axis="y", alpha=0.25)

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR
    / "performance_prediction_axis_comparison.png",
    dpi=300,
)

plt.close(fig)


# -------------------------------------------------
# Final report
# -------------------------------------------------

print("\nAGGREGATE PREDICTIVE ACCURACY")
print("=" * 90)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nPREDICTIVE ACCURACY BY TEMPERATURE AXIS")
print("=" * 90)

print(
    axis_summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nWORST PREDICTED OPERATING POINTS")
print("=" * 90)

worst_columns = [
    "Quantity",
    "Held_out_axis",
    "T_outdoor_C",
    "T_supply_C",
    "Reference",
    "Predicted",
    "Relative_error_percent",
]

print(
    worst_df[worst_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nFINAL ASSESSMENT")
print("=" * 90)

print(f"Cross-validation folds: {len(folds)}")

print(f"Performance quantities: {len(QUANTITIES)}")

print(
    "Total scalar predictions: "
    f"{len(predictions_df)}"
)

print(
    "Capacity predictive assessment: "
    "COMPLETED - REVIEW REQUIRED"
)

print(
    "Tabulated load-level COP assessment: "
    "COMPLETED - REVIEW REQUIRED"
)

print(
    "Derived electrical power assessment: "
    "COMPLETED - REVIEW REQUIRED"
)

print("Continuous part-load validation: PENDING")
print("Manufacturer operating envelope: UNVERIFIED")
print("Manufacturer electrical boundary: UNVERIFIED")
print("Independent BOPTEST validation: PENDING")
print("V17 status: NOT YET ASSESSED")

print(f"\nAll results saved in: {RESULTS_DIR}")
