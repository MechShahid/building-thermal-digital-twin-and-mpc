
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.interpolate import RegularGridInterpolator


DATA_FILE = Path("data/carrier_30aw015_performance.csv")
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

df = df.sort_values(
    ["T_outdoor_C", "T_supply_C"]
).reset_index(drop=True)

X = df[["T_outdoor_C", "T_supply_C"]].to_numpy()
y = df["COP_nom"].to_numpy()

outdoor_levels = np.sort(df["T_outdoor_C"].unique())
supply_levels = np.sort(df["T_supply_C"].unique())

MODEL_NAMES = [
    "Linear",
    "Quadratic",
    "Bilinear",
]


# -------------------------------------------------
# 1. Polynomial regression
# -------------------------------------------------

def design_matrix(X, degree):

    X = np.asarray(X, dtype=float)

    # Temperature scaling for numerical conditioning
    To = X[:, 0] / 20.0
    Ts = (X[:, 1] - 45.0) / 20.0

    if degree == 1:
        return np.column_stack([
            np.ones(len(X)),
            To,
            Ts,
        ])

    if degree == 2:
        return np.column_stack([
            np.ones(len(X)),
            To,
            Ts,
            To**2,
            Ts**2,
            To * Ts,
        ])

    raise ValueError("Unsupported polynomial degree.")


def fit_polynomial(X_train, y_train, degree):

    A = design_matrix(X_train, degree)

    coefficients, _, rank, singular_values = (
        np.linalg.lstsq(A, y_train, rcond=None)
    )

    if rank != A.shape[1]:
        raise ValueError("Rank-deficient regression matrix.")

    return coefficients


def predict_polynomial(X_test, coefficients, degree):

    A = design_matrix(X_test, degree)

    return A @ coefficients


# -------------------------------------------------
# 2. Bilinear interpolation
# -------------------------------------------------

def fit_interpolation(data):

    table = data.pivot(
        index="T_outdoor_C",
        columns="T_supply_C",
        values="COP_nom",
    ).sort_index().sort_index(axis=1)

    if table.isna().any().any():
        raise ValueError("Incomplete interpolation grid.")

    return RegularGridInterpolator(
        (
            table.index.to_numpy(dtype=float),
            table.columns.to_numpy(dtype=float),
        ),
        table.to_numpy(dtype=float),
        method="linear",
        bounds_error=True,
    )


# -------------------------------------------------
# 3. Error metrics
# -------------------------------------------------

def calculate_metrics(reference, prediction):

    reference = np.asarray(reference)
    prediction = np.asarray(prediction)

    error = prediction - reference

    relative_error = 100.0 * error / reference

    rss = np.sum(error**2)
    tss = np.sum(
        (reference - np.mean(reference))**2
    )

    return {
        "RMSE": np.sqrt(np.mean(error**2)),
        "MAE": np.mean(np.abs(error)),
        "Bias": np.mean(error),
        "MAPE_percent": np.mean(np.abs(relative_error)),
        "Max_relative_error_percent": (
            np.max(np.abs(relative_error))
        ),
        "R2": 1.0 - rss / tss if tss > 0 else np.nan,
    }


# -------------------------------------------------
# 4. Fit all three models using the full dataset
# -------------------------------------------------

start = time.perf_counter()

linear_coefficients = fit_polynomial(X, y, degree=1)

linear_fit_time = time.perf_counter() - start

start = time.perf_counter()

quadratic_coefficients = fit_polynomial(X, y, degree=2)

quadratic_fit_time = time.perf_counter() - start

start = time.perf_counter()

interpolator = fit_interpolation(df)

bilinear_fit_time = time.perf_counter() - start


def predict_model(name, X_test):

    if name == "Linear":
        return predict_polynomial(
            X_test, linear_coefficients, degree=1
        )

    if name == "Quadratic":
        return predict_polynomial(
            X_test, quadratic_coefficients, degree=2
        )

    if name == "Bilinear":
        return interpolator(X_test)

    raise ValueError("Unknown model.")


fit_times = {
    "Linear": linear_fit_time,
    "Quadratic": quadratic_fit_time,
    "Bilinear": bilinear_fit_time,
}

training_results = []

predictions_df = df[[
    "T_outdoor_C",
    "T_supply_C",
    "COP_nom",
]].copy()

for name in MODEL_NAMES:

    prediction = predict_model(name, X)

    metrics = calculate_metrics(y, prediction)

    training_results.append({
        "Model": name,
        **metrics,
        "Fit_time_s": fit_times[name],
    })

    predictions_df[f"COP_{name}"] = prediction

    predictions_df[f"Error_{name}_percent"] = (
        100.0 * (prediction - y) / y
    )

training_df = pd.DataFrame(training_results)


# -------------------------------------------------
# 5. Held-out temperature-level cross-validation
# -------------------------------------------------

cv_results = []

cv_predictions = []


def evaluate_fold(train, test, axis, held_value):

    X_train = train[[
        "T_outdoor_C",
        "T_supply_C",
    ]].to_numpy()

    y_train = train["COP_nom"].to_numpy()

    X_test = test[[
        "T_outdoor_C",
        "T_supply_C",
    ]].to_numpy()

    y_test = test["COP_nom"].to_numpy()

    linear = fit_polynomial(
        X_train, y_train, degree=1
    )

    quadratic = fit_polynomial(
        X_train, y_train, degree=2
    )

    interp = fit_interpolation(train)

    fold_predictions = {
        "Linear": predict_polynomial(
            X_test, linear, degree=1
        ),
        "Quadratic": predict_polynomial(
            X_test, quadratic, degree=2
        ),
        "Bilinear": interp(X_test),
    }

    for name, prediction in fold_predictions.items():

        metrics = calculate_metrics(
            y_test, prediction
        )

        cv_results.append({
            "Model": name,
            "Held_out_axis": axis,
            "Held_out_temperature_C": held_value,
            "N_train": len(train),
            "N_test": len(test),
            **metrics,
        })

        for i in range(len(test)):

            cv_predictions.append({
                "Model": name,
                "Held_out_axis": axis,
                "Held_out_temperature_C": held_value,
                "T_outdoor_C": X_test[i, 0],
                "T_supply_C": X_test[i, 1],
                "COP_reference": y_test[i],
                "COP_predicted": prediction[i],
                "Relative_error_percent": (
                    100.0
                    * (prediction[i] - y_test[i])
                    / y_test[i]
                ),
            })


# Hold out one interior outdoor temperature
for temperature in outdoor_levels[1:-1]:

    train = df[df["T_outdoor_C"] != temperature]
    test = df[df["T_outdoor_C"] == temperature]

    evaluate_fold(
        train, test, "Outdoor", temperature
    )


# Hold out one interior supply temperature
for temperature in supply_levels[1:-1]:

    train = df[df["T_supply_C"] != temperature]
    test = df[df["T_supply_C"] == temperature]

    evaluate_fold(
        train, test, "Supply", temperature
    )


cv_df = pd.DataFrame(cv_results)

cv_predictions_df = pd.DataFrame(cv_predictions)

cv_summary = []

for name in MODEL_NAMES:

    subset = cv_predictions_df[
        cv_predictions_df["Model"] == name
    ]

    metrics = calculate_metrics(
        subset["COP_reference"].to_numpy(),
        subset["COP_predicted"].to_numpy(),
    )

    cv_summary.append({
        "Model": name,
        "N_predictions": len(subset),
        **metrics,
    })

cv_summary_df = pd.DataFrame(cv_summary)


# -------------------------------------------------
# 6. Dense-grid physical consistency
# -------------------------------------------------

To_dense = np.linspace(
    outdoor_levels.min(),
    outdoor_levels.max(),
    161,
)

Ts_dense = np.linspace(
    supply_levels.min(),
    supply_levels.max(),
    101,
)

To_grid, Ts_grid = np.meshgrid(
    To_dense, Ts_dense, indexing="ij"
)

X_dense = np.column_stack([
    To_grid.ravel(),
    Ts_grid.ravel(),
])

physical_results = []

for name in MODEL_NAMES:

    COP_grid = predict_model(
        name, X_dense
    ).reshape(To_grid.shape)

    outdoor_violations = np.sum(
        np.diff(COP_grid, axis=0) < -1e-10
    )

    supply_violations = np.sum(
        np.diff(COP_grid, axis=1) > 1e-10
    )

    positive = bool(np.all(COP_grid > 0))

    physical_results.append({
        "Model": name,
        "Minimum_COP": COP_grid.min(),
        "Maximum_COP": COP_grid.max(),
        "Positive_COP": positive,
        "Outdoor_monotonicity_violations": (
            outdoor_violations
        ),
        "Supply_monotonicity_violations": (
            supply_violations
        ),
        "Physical_screening": (
            "PASS"
            if positive
            and outdoor_violations == 0
            and supply_violations == 0
            else "REVIEW"
        ),
    })

physical_df = pd.DataFrame(physical_results)


# -------------------------------------------------
# 7. Save regression coefficients
# -------------------------------------------------

coefficient_rows = []

for name, coefficients, terms in [
    (
        "Linear",
        linear_coefficients,
        ["1", "To_scaled", "Ts_scaled"],
    ),
    (
        "Quadratic",
        quadratic_coefficients,
        [
            "1",
            "To_scaled",
            "Ts_scaled",
            "To_scaled_squared",
            "Ts_scaled_squared",
            "To_scaled_times_Ts_scaled",
        ],
    ),
]:

    for term, value in zip(terms, coefficients):

        coefficient_rows.append({
            "Model": name,
            "Term": term,
            "Coefficient": value,
        })

coefficients_df = pd.DataFrame(coefficient_rows)


# -------------------------------------------------
# 8. Export results
# -------------------------------------------------

outputs = {
    "COP_training_metrics.csv": training_df,
    "COP_training_predictions.csv": predictions_df,
    "COP_cross_validation_folds.csv": cv_df,
    "COP_cross_validation_predictions.csv": (
        cv_predictions_df
    ),
    "COP_cross_validation_summary.csv": cv_summary_df,
    "COP_physical_consistency.csv": physical_df,
    "COP_regression_coefficients.csv": coefficients_df,
}

for filename, data in outputs.items():

    data.to_csv(
        RESULTS_DIR / filename,
        index=False,
    )


# -------------------------------------------------
# 9. Plot manufacturer data and model predictions
# -------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 8),
    sharex=True,
    sharey=True,
)

for ax, supply in zip(axes.ravel(), supply_levels):

    subset = df[df["T_supply_C"] == supply]

    X_plot = np.column_stack([
        To_dense,
        np.full_like(To_dense, supply),
    ])

    ax.scatter(
        subset["T_outdoor_C"],
        subset["COP_nom"],
        color="black",
        marker="o",
        label="Manufacturer",
        zorder=5,
    )

    for name, linestyle in [
        ("Linear", "--"),
        ("Quadratic", "-."),
        ("Bilinear", "-"),
    ]:

        ax.plot(
            To_dense,
            predict_model(name, X_plot),
            linestyle=linestyle,
            label=name,
        )

    ax.set_title(f"Supply temperature = {supply} C")
    ax.set_xlabel("Outdoor temperature (C)")
    ax.set_ylabel("Nominal COP")
    ax.grid(alpha=0.25)

axes[0, 0].legend(fontsize=8)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "COP_model_comparison.png",
    dpi=200,
)

plt.close(fig)


# -------------------------------------------------
# 10. Plot cross-validation predictions
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(6, 5))

for name, marker in [
    ("Linear", "o"),
    ("Quadratic", "s"),
    ("Bilinear", "^"),
]:

    subset = cv_predictions_df[
        cv_predictions_df["Model"] == name
    ]

    ax.scatter(
        subset["COP_reference"],
        subset["COP_predicted"],
        marker=marker,
        alpha=0.65,
        label=name,
    )

limits = [
    min(
        cv_predictions_df["COP_reference"].min(),
        cv_predictions_df["COP_predicted"].min(),
    ),
    max(
        cv_predictions_df["COP_reference"].max(),
        cv_predictions_df["COP_predicted"].max(),
    ),
]

ax.plot(
    limits,
    limits,
    "k--",
    label="Perfect prediction",
)

ax.set_xlabel("Manufacturer nominal COP")
ax.set_ylabel("Held-out predicted COP")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "COP_cross_validation.png",
    dpi=200,
)

plt.close(fig)


# -------------------------------------------------
# 11. Plot cross-validation error comparison
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(
    cv_summary_df["Model"],
    cv_summary_df["RMSE"],
)

ax.set_ylabel("Cross-validation RMSE")
ax.set_title("Nominal COP prediction accuracy")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "COP_cross_validation_RMSE.png",
    dpi=200,
)

plt.close(fig)


# -------------------------------------------------
# 12. Terminal summary
# -------------------------------------------------

print("\nHEAT PUMP COP MODEL CALIBRATION")
print("=" * 75)

print(f"Manufacturer temperature combinations: {len(df)}")

print("\nFULL-DATA FIT METRICS")
print("=" * 75)

print(
    training_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nHELD-OUT TEMPERATURE CROSS-VALIDATION")
print("=" * 75)

print(
    cv_summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nINDIVIDUAL CROSS-VALIDATION FOLDS")
print("=" * 75)

print(
    cv_df[[
        "Model",
        "Held_out_axis",
        "Held_out_temperature_C",
        "RMSE",
        "Max_relative_error_percent",
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nPHYSICAL CONSISTENCY SCREENING")
print("=" * 75)

print(
    physical_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nREGRESSION COEFFICIENTS")
print("=" * 75)

print(
    coefficients_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.10f}",
    )
)

print("\nTemperature scaling:")
print("To_scaled = T_outdoor_C / 20")
print("Ts_scaled = (T_supply_C - 45) / 20")

print("\nMODEL SELECTION STATUS")
print("=" * 75)

print("Model selection: REVIEW REQUIRED")
print("Independent BOPTEST validation: PENDING")
print("Manufacturer operating envelope: UNVERIFIED")
print("Manufacturer electrical boundary: UNVERIFIED")
print("Extrapolation performance: NOT ASSESSED")
print("V17 status: NOT YET ASSESSED")

print("\nAll results saved in:", RESULTS_DIR)
