
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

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

performance_map = HeatPumpPerformanceMap(DATA_FILE)

TOL = 1e-12

results = []


def report_test(test_id, description, passed, value):

    status = "PASS" if passed else "FAIL"

    results.append({
        "Test": test_id,
        "Description": description,
        "Value": value,
        "Status": status,
    })

    print(
        f"{test_id} | {description:42s} | "
        f"{str(value):18s} | {status}"
    )


def performance_vector(performance):

    return np.array([
        performance.Q_min_W,
        performance.Q_nom_W,
        performance.Q_max_W,
        performance.COP_min,
        performance.COP_nom,
        performance.COP_max,
    ])


def reference_vector(row):

    return np.array([
        1000.0 * row["Q_min_kW"],
        1000.0 * row["Q_nom_kW"],
        1000.0 * row["Q_max_kW"],
        row["COP_min"],
        row["COP_nom"],
        row["COP_max"],
    ])


print("\nHEAT PUMP PERFORMANCE MAP VERIFICATION")
print("=" * 90)


# -------------------------------------------------
# T01: Manufacturer grid reproduction
# -------------------------------------------------

grid_errors = []

for _, row in df.iterrows():

    performance = performance_map.evaluate(
        row["T_outdoor_C"],
        row["T_supply_C"],
    )

    predicted = performance_vector(performance)

    reference = reference_vector(row)

    relative_error = np.abs(
        predicted - reference
    ) / np.abs(reference)

    grid_errors.extend(relative_error)

max_grid_error = np.max(grid_errors)

report_test(
    "T01",
    "Manufacturer grid reproduction",
    max_grid_error <= TOL,
    f"{max_grid_error:.6e}",
)


# -------------------------------------------------
# T02: Independent bilinear interpolation
# -------------------------------------------------

indexed_data = df.set_index([
    "T_outdoor_C",
    "T_supply_C",
])

outdoor_levels = np.sort(
    df["T_outdoor_C"].unique()
)

supply_levels = np.sort(
    df["T_supply_C"].unique()
)


def manual_bilinear(To, Ts):

    i = np.searchsorted(
        outdoor_levels, To, side="right"
    ) - 1

    j = np.searchsorted(
        supply_levels, Ts, side="right"
    ) - 1

    i = np.clip(i, 0, len(outdoor_levels) - 2)

    j = np.clip(j, 0, len(supply_levels) - 2)

    To1 = outdoor_levels[i]
    To2 = outdoor_levels[i + 1]

    Ts1 = supply_levels[j]
    Ts2 = supply_levels[j + 1]

    u = (To - To1) / (To2 - To1)

    v = (Ts - Ts1) / (Ts2 - Ts1)

    f11 = reference_vector(
        indexed_data.loc[(To1, Ts1)]
    )

    f21 = reference_vector(
        indexed_data.loc[(To2, Ts1)]
    )

    f12 = reference_vector(
        indexed_data.loc[(To1, Ts2)]
    )

    f22 = reference_vector(
        indexed_data.loc[(To2, Ts2)]
    )

    return (
        (1.0 - u) * (1.0 - v) * f11
        + u * (1.0 - v) * f21
        + (1.0 - u) * v * f12
        + u * v * f22
    )


rng = np.random.default_rng(2027)

n_random = 1000

random_outdoor = rng.uniform(
    outdoor_levels.min(),
    outdoor_levels.max(),
    n_random,
)

random_supply = rng.uniform(
    supply_levels.min(),
    supply_levels.max(),
    n_random,
)

interpolation_errors = []

for To, Ts in zip(random_outdoor, random_supply):

    predicted = performance_vector(
        performance_map.evaluate(To, Ts)
    )

    reference = manual_bilinear(To, Ts)

    relative_error = np.abs(
        predicted - reference
    ) / np.abs(reference)

    interpolation_errors.extend(relative_error)

max_interpolation_error = np.max(
    interpolation_errors
)

report_test(
    "T02",
    "Independent bilinear interpolation",
    max_interpolation_error <= TOL,
    f"{max_interpolation_error:.6e}",
)


# -------------------------------------------------
# T03: Electrical power consistency
# -------------------------------------------------

power_errors = []

for To, Ts in zip(random_outdoor, random_supply):

    performance = performance_map.evaluate(To, Ts)

    Q = np.array([
        performance.Q_min_W,
        performance.Q_nom_W,
        performance.Q_max_W,
    ])

    COP = np.array([
        performance.COP_min,
        performance.COP_nom,
        performance.COP_max,
    ])

    P = np.array([
        performance.P_min_W,
        performance.P_nom_W,
        performance.P_max_W,
    ])

    reconstructed_Q = P * COP

    relative_error = np.abs(
        reconstructed_Q - Q
    ) / np.abs(Q)

    power_errors.extend(relative_error)

max_power_error = np.max(power_errors)

report_test(
    "T03",
    "Electrical power consistency",
    max_power_error <= TOL,
    f"{max_power_error:.6e}",
)


# -------------------------------------------------
# Dense-grid evaluation for T04, T05 and T06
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

grid = np.empty((
    len(To_dense),
    len(Ts_dense),
    6,
))

start = time.perf_counter()

for i, To in enumerate(To_dense):

    for j, Ts in enumerate(Ts_dense):

        performance = performance_map.evaluate(
            To, Ts
        )

        grid[i, j, :] = performance_vector(
            performance
        )

evaluation_time = time.perf_counter() - start

n_grid_points = len(To_dense) * len(Ts_dense)


# -------------------------------------------------
# T04: Heating capacity ordering
# -------------------------------------------------

Q_min = grid[:, :, 0]
Q_nom = grid[:, :, 1]
Q_max = grid[:, :, 2]

# Small tolerance for floating-point roundoff
capacity_tolerance_W = 1e-8

ordering_violations = (
    np.count_nonzero(
        Q_min > Q_nom + capacity_tolerance_W
    )
    + np.count_nonzero(
        Q_nom > Q_max + capacity_tolerance_W
    )
)

report_test(
    "T04",
    "Heating capacity ordering",
    ordering_violations == 0,
    ordering_violations,
)


# -------------------------------------------------
# T05: Positive and finite performance values
# -------------------------------------------------

invalid_values = np.count_nonzero(
    (~np.isfinite(grid)) | (grid <= 0)
)

report_test(
    "T05",
    "Positive and finite capacity and COP",
    invalid_values == 0,
    invalid_values,
)


# -------------------------------------------------
# T06: Nominal COP monotonicity
# -------------------------------------------------

COP_nom = grid[:, :, 4]

outdoor_violations = np.count_nonzero(
    np.diff(COP_nom, axis=0) < -1e-10
)

supply_violations = np.count_nonzero(
    np.diff(COP_nom, axis=1) > 1e-10
)

monotonicity_violations = (
    outdoor_violations + supply_violations
)

report_test(
    "T06",
    "Nominal COP monotonicity",
    monotonicity_violations == 0,
    monotonicity_violations,
)


# -------------------------------------------------
# T07: Temperature boundary handling
# -------------------------------------------------

boundary_points = set()

for To in To_dense:

    boundary_points.add((
        float(To),
        float(supply_levels.min()),
    ))

    boundary_points.add((
        float(To),
        float(supply_levels.max()),
    ))

for Ts in Ts_dense:

    boundary_points.add((
        float(outdoor_levels.min()),
        float(Ts),
    ))

    boundary_points.add((
        float(outdoor_levels.max()),
        float(Ts),
    ))

boundary_passed = 0

for To, Ts in sorted(boundary_points):

    try:

        performance = performance_map.evaluate(
            To, Ts
        )

        values = performance_vector(performance)

        if (
            performance_map.within_data_domain(To, Ts)
            and np.isfinite(values).all()
            and np.all(values > 0)
        ):
            boundary_passed += 1

    except ValueError:
        pass

report_test(
    "T07",
    "Temperature boundary handling",
    boundary_passed == len(boundary_points),
    f"{boundary_passed}/{len(boundary_points)}",
)


# -------------------------------------------------
# T08: Invalid temperature rejection
# -------------------------------------------------

invalid_points = [
    (-20.001, 45.0),
    (20.001, 45.0),
    (5.0, 34.999),
    (5.0, 60.001),
    (-25.0, 65.0),
    (np.nan, 45.0),
    (5.0, np.nan),
    (np.inf, 45.0),
    (5.0, np.inf),
    (-np.inf, 45.0),
    (5.0, -np.inf),
]

invalid_rejected = 0

for To, Ts in invalid_points:

    domain_rejected = (
        not performance_map.within_data_domain(
            To, Ts
        )
    )

    try:

        performance_map.evaluate(To, Ts)

    except ValueError:

        if domain_rejected:
            invalid_rejected += 1

report_test(
    "T08",
    "Invalid temperature rejection",
    invalid_rejected == len(invalid_points),
    f"{invalid_rejected}/{len(invalid_points)}",
)


# -------------------------------------------------
# T09: Invalid dataset rejection
# -------------------------------------------------

invalid_datasets = {}

# Missing required column
invalid_datasets["missing_column"] = df.drop(
    columns=["COP_nom"]
)

# Empty dataset
invalid_datasets["empty_dataset"] = df.iloc[0:0].copy()

# Duplicate temperature combination
invalid_datasets["duplicate_row"] = pd.concat(
    [df, df.iloc[[0]]],
    ignore_index=True,
)

# Missing temperature combination
invalid_datasets["incomplete_grid"] = df.iloc[1:].copy()

# Nonfinite value
bad = df.copy()
bad.loc[0, "COP_nom"] = np.inf
invalid_datasets["nonfinite_value"] = bad

# Zero COP
bad = df.copy()
bad.loc[0, "COP_nom"] = 0.0
invalid_datasets["zero_COP"] = bad

# Negative capacity
bad = df.copy()
bad.loc[0, "Q_min_kW"] = -1.0
invalid_datasets["negative_capacity"] = bad

# Minimum capacity exceeds nominal
bad = df.copy()
bad.loc[0, "Q_min_kW"] = (
    bad.loc[0, "Q_nom_kW"] + 1.0
)
invalid_datasets["invalid_min_capacity"] = bad

# Nominal capacity exceeds maximum
bad = df.copy()
bad.loc[0, "Q_nom_kW"] = (
    bad.loc[0, "Q_max_kW"] + 1.0
)
invalid_datasets["invalid_max_capacity"] = bad

# Insufficient temperature levels
invalid_datasets["single_temperature_level"] = (
    df[df["T_supply_C"] == 35].copy()
)

invalid_dataset_results = []

with TemporaryDirectory() as temp_dir:

    for name, dataset in invalid_datasets.items():

        file_path = Path(temp_dir) / f"{name}.csv"

        dataset.to_csv(file_path, index=False)

        rejected = False

        message = ""

        try:

            HeatPumpPerformanceMap(file_path)

        except ValueError as error:

            rejected = True

            message = str(error)

        invalid_dataset_results.append({
            "Dataset": name,
            "Rejected": rejected,
            "Message": message,
        })

invalid_dataset_df = pd.DataFrame(
    invalid_dataset_results
)

n_rejected = int(
    invalid_dataset_df["Rejected"].sum()
)

report_test(
    "T09",
    "Invalid dataset rejection",
    n_rejected == len(invalid_datasets),
    f"{n_rejected}/{len(invalid_datasets)}",
)


# -------------------------------------------------
# Representative operating points
# -------------------------------------------------

operating_points = [
    (-20.0, 60.0),
    (-7.0, 35.0),
    (0.0, 45.0),
    (5.0, 40.0),
    (7.0, 35.0),
    (10.0, 45.0),
    (20.0, 35.0),
]

operating_results = []

for To, Ts in operating_points:

    performance = performance_map.evaluate(To, Ts)

    operating_results.append({
        "T_outdoor_C": To,
        "T_supply_C": Ts,
        "Q_min_kW": performance.Q_min_W / 1000.0,
        "Q_nom_kW": performance.Q_nom_W / 1000.0,
        "Q_max_kW": performance.Q_max_W / 1000.0,
        "COP_min": performance.COP_min,
        "COP_nom": performance.COP_nom,
        "COP_max": performance.COP_max,
        "P_min_kW": performance.P_min_W / 1000.0,
        "P_nom_kW": performance.P_nom_W / 1000.0,
        "P_max_kW": performance.P_max_W / 1000.0,
    })

operating_df = pd.DataFrame(operating_results)


# -------------------------------------------------
# Export verification results
# -------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "performance_map_verification.csv",
    index=False,
)

invalid_dataset_df.to_csv(
    RESULTS_DIR / "performance_map_invalid_datasets.csv",
    index=False,
)

operating_df.to_csv(
    RESULTS_DIR / "performance_map_operating_points.csv",
    index=False,
)


# -------------------------------------------------
# Final summary
# -------------------------------------------------

print("\nREPRESENTATIVE CATALOGUE OPERATING POINTS")
print("=" * 90)

print(
    operating_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nCOMPUTATIONAL PERFORMANCE")
print("=" * 90)

print(f"Manufacturer values checked: {len(grid_errors)}")

print(f"Random interpolation points: {n_random}")

print(
    "Interpolated quantities checked: "
    f"{len(interpolation_errors)}"
)

print(f"Dense-grid points: {n_grid_points}")

print(f"Dense-grid evaluation time: {evaluation_time:.6f} s")

print(
    "Mean evaluation time per point: "
    f"{1000.0 * evaluation_time / n_grid_points:.6f} ms"
)

print("\nFINAL VERIFICATION SUMMARY")
print("=" * 90)

n_passed = int(
    (results_df["Status"] == "PASS").sum()
)

n_failed = int(
    (results_df["Status"] == "FAIL").sum()
)

print(f"Tests passed: {n_passed}/{len(results_df)}")

print(f"Tests failed: {n_failed}")

print(
    "Performance map implementation: "
    + ("PASS" if n_failed == 0 else "FAIL")
)

print("Capacity predictive accuracy: NOT YET ASSESSED")
print("Part-load predictive accuracy: NOT YET ASSESSED")
print("Manufacturer operating envelope: UNVERIFIED")
print("Manufacturer electrical boundary: UNVERIFIED")
print("Independent BOPTEST validation: PENDING")

if n_failed != 0:
    raise SystemExit(1)
