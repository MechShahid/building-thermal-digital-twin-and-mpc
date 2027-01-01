
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.heatpump.performance_map import (
    HeatPumpPerformanceMap,
)

from src.heatpump.heat_pump_model import (
    HeatPumpModel,
)


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

performance_map = HeatPumpPerformanceMap()

model = HeatPumpModel(performance_map)

df = performance_map.data

TOL = 1e-12

SLOPE_TOL = 1e-10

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
        f"{test_id} | {description:40s} | "
        f"{str(value):18s} | {status}"
    )


def relative_error(predicted, reference):

    return abs(predicted - reference) / max(
        abs(reference), 1.0e-15
    )


print("\nOPERATIONAL HEAT PUMP VERIFICATION")
print("=" * 90)


# -------------------------------------------------
# T10: Off-state behaviour
# -------------------------------------------------

off_passed = 0

for _, row in df.iterrows():

    result = model.evaluate(
        row["T_outdoor_C"],
        row["T_supply_C"],
        0.0,
    )

    passed = (
        result.Q_delivered_W == 0.0
        and result.Q_unmet_W == 0.0
        and result.P_catalogue_W == 0.0
        and np.isnan(result.COP)
        and result.duty_cycle == 0.0
        and result.operating_mode == "OFF"
        and not result.capacity_limited
    )

    off_passed += int(passed)

report_test(
    "T10",
    "Off-state behaviour",
    off_passed == len(df),
    f"{off_passed}/{len(df)}",
)


# -------------------------------------------------
# T11: Manufacturer load-point reproduction
# -------------------------------------------------

load_errors = []

for _, row in df.iterrows():

    To = row["T_outdoor_C"]

    Ts = row["T_supply_C"]

    for load in ["min", "nom", "max"]:

        Q_ref = 1000.0 * row[f"Q_{load}_kW"]

        COP_ref = row[f"COP_{load}"]

        P_ref = Q_ref / COP_ref

        result = model.evaluate(
            To, Ts, Q_ref
        )

        load_errors.extend([
            relative_error(
                result.Q_delivered_W, Q_ref
            ),
            relative_error(
                result.P_catalogue_W, P_ref
            ),
            relative_error(
                result.COP, COP_ref
            ),
        ])

max_load_error = max(load_errors)

report_test(
    "T11",
    "Manufacturer load-point reproduction",
    max_load_error <= TOL,
    f"{max_load_error:.6e}",
)


# -------------------------------------------------
# T12: Cycling below minimum capacity
# -------------------------------------------------

cycling_errors = []

cycling_failures = 0

cycling_fractions = [0.1, 0.25, 0.5, 0.75, 0.99]

for _, row in df.iterrows():

    To = row["T_outdoor_C"]

    Ts = row["T_supply_C"]

    Q_min = 1000.0 * row["Q_min_kW"]

    COP_min = row["COP_min"]

    P_min = Q_min / COP_min

    for fraction in cycling_fractions:

        Q_requested = fraction * Q_min

        result = model.evaluate(
            To, Ts, Q_requested
        )

        cycling_errors.extend([
            relative_error(
                result.Q_delivered_W,
                Q_requested,
            ),
            relative_error(
                result.P_catalogue_W,
                fraction * P_min,
            ),
            relative_error(
                result.duty_cycle,
                fraction,
            ),
            relative_error(
                result.COP,
                COP_min,
            ),
        ])

        if result.operating_mode != "CYCLING":

            cycling_failures += 1

max_cycling_error = max(cycling_errors)

report_test(
    "T12",
    "Below-minimum cycling approximation",
    (
        max_cycling_error <= TOL
        and cycling_failures == 0
    ),
    f"{max_cycling_error:.6e}",
)


# -------------------------------------------------
# T13: Independent part-load interpolation
# -------------------------------------------------

part_load_errors = []

part_load_failures = 0

n_part_load = 0

fractions = [0.25, 0.5, 0.75]

for _, row in df.iterrows():

    To = row["T_outdoor_C"]

    Ts = row["T_supply_C"]

    Q = np.array([
        row["Q_min_kW"],
        row["Q_nom_kW"],
        row["Q_max_kW"],
    ]) * 1000.0

    COP = np.array([
        row["COP_min"],
        row["COP_nom"],
        row["COP_max"],
    ])

    P = Q / COP

    for i in range(2):

        delta_Q = Q[i + 1] - Q[i]

        if delta_Q <= 1e-8:

            continue

        slope = (
            P[i + 1] - P[i]
        ) / delta_Q

        for fraction in fractions:

            Q_requested = (
                Q[i] + fraction * delta_Q
            )

            P_reference = (
                P[i]
                + slope * (Q_requested - Q[i])
            )

            COP_reference = (
                Q_requested / P_reference
            )

            result = model.evaluate(
                To, Ts, Q_requested
            )

            part_load_errors.extend([
                relative_error(
                    result.Q_delivered_W,
                    Q_requested,
                ),
                relative_error(
                    result.P_catalogue_W,
                    P_reference,
                ),
                relative_error(
                    result.COP,
                    COP_reference,
                ),
            ])

            if (
                result.operating_mode != "MODULATING"
                or result.duty_cycle != 1.0
            ):

                part_load_failures += 1

            n_part_load += 1

max_part_load_error = max(part_load_errors)

report_test(
    "T13",
    "Independent part-load interpolation",
    (
        max_part_load_error <= TOL
        and part_load_failures == 0
    ),
    f"{max_part_load_error:.6e}",
)


# -------------------------------------------------
# T14 and T15: Capacity and demand accounting
# -------------------------------------------------

rng = np.random.default_rng(2027)

n_random = 1000

capacity_violations = 0

demand_errors = []

invalid_outputs = 0

for _ in range(n_random):

    To = rng.uniform(
        performance_map.outdoor_min,
        performance_map.outdoor_max,
    )

    Ts = rng.uniform(
        performance_map.supply_min,
        performance_map.supply_max,
    )

    performance = performance_map.evaluate(
        To, Ts
    )

    Q_requested = rng.uniform(
        0.0,
        1.5 * performance.Q_max_W,
    )

    result = model.evaluate(
        To, Ts, Q_requested
    )

    expected_Q = min(
        Q_requested,
        performance.Q_max_W,
    )

    expected_limited = (
        Q_requested > performance.Q_max_W
    )

    if (
        result.Q_delivered_W < 0.0
        or result.Q_delivered_W
        > performance.Q_max_W + 1e-8
        or abs(
            result.Q_delivered_W - expected_Q
        ) > 1e-8
        or result.capacity_limited
        != expected_limited
    ):

        capacity_violations += 1

    demand_error = abs(
        Q_requested
        - result.Q_delivered_W
        - result.Q_unmet_W
    ) / max(Q_requested, 1.0)

    demand_errors.append(demand_error)

    if (
        result.Q_unmet_W < 0.0
        or result.P_catalogue_W < 0.0
        or not np.isfinite(result.P_catalogue_W)
        or not 0.0 <= result.duty_cycle <= 1.0
        or (
            result.Q_delivered_W > 0.0
            and (
                not np.isfinite(result.COP)
                or result.COP <= 0.0
            )
        )
    ):

        invalid_outputs += 1

report_test(
    "T14",
    "Maximum capacity saturation",
    (
        capacity_violations == 0
        and invalid_outputs == 0
    ),
    capacity_violations + invalid_outputs,
)

max_demand_error = max(demand_errors)

report_test(
    "T15",
    "Unmet heating demand accounting",
    max_demand_error <= TOL,
    f"{max_demand_error:.6e}",
)


# -------------------------------------------------
# T16: Duplicate load-point handling
# -------------------------------------------------

duplicate_records = []

for _, row in df.iterrows():

    Q = np.array([
        row["Q_min_kW"],
        row["Q_nom_kW"],
        row["Q_max_kW"],
    ]) * 1000.0

    if not np.any(np.diff(Q) <= 1e-8):

        continue

    To = row["T_outdoor_C"]

    Ts = row["T_supply_C"]

    Q_points, P_points = model.load_curve(
        To, Ts
    )

    expected_unique = len(
        np.unique(
            np.concatenate(([0.0], Q))
        )
    )

    result = model.evaluate(
        To, Ts, Q[-1]
    )

    expected_mode = (
        "FIXED_CAPACITY"
        if Q[-1] - Q[0] <= 1e-8
        else "MODULATING"
    )

    passed = (
        len(Q_points) == expected_unique
        and np.all(np.diff(Q_points) > 0.0)
        and np.isfinite(P_points).all()
        and np.isfinite(result.COP)
        and result.operating_mode == expected_mode
    )

    duplicate_records.append({
        "T_outdoor_C": To,
        "T_supply_C": Ts,
        "Unique_points": len(Q_points),
        "Expected_unique_points": expected_unique,
        "Operating_mode": result.operating_mode,
        "Passed": passed,
    })

duplicate_df = pd.DataFrame(duplicate_records)

duplicate_passed = int(
    duplicate_df["Passed"].sum()
)

report_test(
    "T16",
    "Duplicate load-point handling",
    duplicate_passed == len(duplicate_df),
    f"{duplicate_passed}/{len(duplicate_df)}",
)


# -------------------------------------------------
# T17: Continuity at load transitions
# -------------------------------------------------

continuity_errors = []

for _, row in df.iterrows():

    To = row["T_outdoor_C"]

    Ts = row["T_supply_C"]

    Q_points, P_points = model.load_curve(
        To, Ts
    )

    slopes = (
        np.diff(P_points)
        / np.diff(Q_points)
    )

    for i in range(1, len(Q_points)):

        Q_transition = Q_points[i]

        P_transition = P_points[i]

        # Evaluate very close to the transition.

        epsilon = min(
            1e-5,
            0.1 * (
                Q_points[i] - Q_points[i - 1]
            ),
        )

        if i < len(Q_points) - 1:

            epsilon = min(
                epsilon,
                0.1 * (
                    Q_points[i + 1] - Q_points[i]
                ),
            )

        left = model.evaluate(
            To,
            Ts,
            Q_transition - epsilon,
        )

        center = model.evaluate(
            To,
            Ts,
            Q_transition,
        )

        right = model.evaluate(
            To,
            Ts,
            Q_transition + epsilon,
        )

        left_limit = (
            left.P_catalogue_W
            + slopes[i - 1] * epsilon
        )

        right_slope = (
            slopes[i]
            if i < len(slopes)
            else 0.0
        )

        right_limit = (
            right.P_catalogue_W
            - right_slope * epsilon
        )

        continuity_errors.extend([
            relative_error(
                left_limit, P_transition
            ),
            relative_error(
                center.P_catalogue_W,
                P_transition,
            ),
            relative_error(
                right_limit, P_transition
            ),
        ])

max_continuity_error = max(
    continuity_errors
)

report_test(
    "T17",
    "Continuity at load transitions",
    max_continuity_error <= TOL,
    f"{max_continuity_error:.6e}",
)


# -------------------------------------------------
# T18: Invalid input rejection
# -------------------------------------------------

invalid_inputs = [
    (7.0, 35.0, -1.0),
    (7.0, 35.0, np.nan),
    (7.0, 35.0, np.inf),
    (7.0, 35.0, -np.inf),
    (-25.0, 35.0, 1000.0),
    (25.0, 35.0, 1000.0),
    (7.0, 30.0, 1000.0),
    (7.0, 65.0, 1000.0),
    (np.nan, 35.0, 1000.0),
    (7.0, np.nan, 1000.0),
]

invalid_rejected = 0

for To, Ts, Q in invalid_inputs:

    try:

        model.evaluate(To, Ts, Q)

    except ValueError:

        invalid_rejected += 1

report_test(
    "T18",
    "Invalid input rejection",
    invalid_rejected == len(invalid_inputs),
    f"{invalid_rejected}/{len(invalid_inputs)}",
)


# -------------------------------------------------
# T19 and T20: Dense-grid slope screening
# -------------------------------------------------

To_dense = np.linspace(
    performance_map.outdoor_min,
    performance_map.outdoor_max,
    161,
)

Ts_dense = np.linspace(
    performance_map.supply_min,
    performance_map.supply_max,
    101,
)

screening_records = []

start = time.perf_counter()

for To in To_dense:

    for Ts in Ts_dense:

        Q_points, P_points = model.load_curve(
            To, Ts
        )

        slopes = (
            np.diff(P_points)
            / np.diff(Q_points)
        )

        slope_changes = np.diff(slopes)

        monotonic = bool(
            np.all(slopes >= -SLOPE_TOL)
        )

        convex = bool(
            np.all(slope_changes >= -SLOPE_TOL)
        )

        screening_records.append({
            "T_outdoor_C": To,
            "T_supply_C": Ts,
            "Number_of_segments": len(slopes),
            "Minimum_slope": np.min(slopes),
            "Maximum_slope": np.max(slopes),
            "Minimum_slope_change": (
                np.min(slope_changes)
                if len(slope_changes) > 0
                else np.nan
            ),
            "Monotonic": monotonic,
            "Convex": convex,
        })

screening_time = time.perf_counter() - start

screening_df = pd.DataFrame(
    screening_records
)

n_points = len(screening_df)

n_monotonic = int(
    screening_df["Monotonic"].sum()
)

n_convex = int(
    screening_df["Convex"].sum()
)

n_nonmonotonic = n_points - n_monotonic

n_nonconvex = n_points - n_convex


# Diagnostics are not implementation failures.

for test_id, description, count in [
    (
        "T19",
        "Electrical power monotonicity",
        n_monotonic,
    ),
    (
        "T20",
        "Electrical power convexity",
        n_convex,
    ),
]:

    status = (
        "PASS"
        if count == n_points
        else "REVIEW"
    )

    value = f"{count}/{n_points}"

    results.append({
        "Test": test_id,
        "Description": description,
        "Value": value,
        "Status": status,
    })

    print(
        f"{test_id} | {description:40s} | "
        f"{value:18s} | {status}"
    )


# -------------------------------------------------
# Representative operating conditions
# -------------------------------------------------

operating_conditions = [
    (-20.0, 60.0),
    (-15.0, 60.0),
    (-7.0, 35.0),
    (2.0, 35.0),
    (5.0, 40.0),
    (7.0, 35.0),
    (20.0, 45.0),
]

operating_records = []

for To, Ts in operating_conditions:

    performance = performance_map.evaluate(
        To, Ts
    )

    requests = [
        ("Off", 0.0),
        (
            "Cycling",
            0.5 * performance.Q_min_W,
        ),
        (
            "Minimum",
            performance.Q_min_W,
        ),
        (
            "Nominal",
            performance.Q_nom_W,
        ),
        (
            "Maximum",
            performance.Q_max_W,
        ),
        (
            "Overload",
            1.2 * performance.Q_max_W,
        ),
    ]

    for name, request in requests:

        result = model.evaluate(
            To, Ts, request
        )

        operating_records.append({
            "T_outdoor_C": To,
            "T_supply_C": Ts,
            "Case": name,
            "Q_requested_kW": (
                result.Q_requested_W / 1000.0
            ),
            "Q_delivered_kW": (
                result.Q_delivered_W / 1000.0
            ),
            "Q_unmet_kW": (
                result.Q_unmet_W / 1000.0
            ),
            "P_catalogue_kW": (
                result.P_catalogue_W / 1000.0
            ),
            "COP": result.COP,
            "Duty_cycle": result.duty_cycle,
            "Operating_mode": result.operating_mode,
        })

operating_df = pd.DataFrame(
    operating_records
)


# -------------------------------------------------
# Export numerical results
# -------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR
    / "heat_pump_model_verification.csv",
    index=False,
)

duplicate_df.to_csv(
    RESULTS_DIR
    / "heat_pump_duplicate_load_points.csv",
    index=False,
)

screening_df.to_csv(
    RESULTS_DIR
    / "heat_pump_slope_screening.csv",
    index=False,
)

operating_df.to_csv(
    RESULTS_DIR
    / "heat_pump_operating_regimes.csv",
    index=False,
)


# -------------------------------------------------
# Figure 1: Electrical power curves
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

for To, Ts in operating_conditions:

    Q_points, P_points = model.load_curve(
        To, Ts
    )

    ax.plot(
        Q_points / 1000.0,
        P_points / 1000.0,
        marker="o",
        label=f"A{To:g}/W{Ts:g}",
    )

ax.set_xlabel("Delivered heating power (kW)")

ax.set_ylabel("Catalogue electrical power (kW)")

ax.set_title(
    "Heat pump piecewise-linear load curves"
)

ax.grid(alpha=0.25)

ax.legend(fontsize=8)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR
    / "heat_pump_load_curves.png",
    dpi=300,
)

plt.close(fig)


# -------------------------------------------------
# Figure 2: Monotonicity and convexity maps
# -------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 4.5),
)

for ax, property_name in zip(
    axes,
    ["Monotonic", "Convex"],
):

    values = screening_df.pivot(
        index="T_supply_C",
        columns="T_outdoor_C",
        values=property_name,
    ).to_numpy(dtype=float)

    image = ax.pcolormesh(
        To_dense,
        Ts_dense,
        values,
        shading="nearest",
        vmin=0.0,
        vmax=1.0,
    )

    ax.set_xlabel(
        "Outdoor temperature (C)"
    )

    ax.set_ylabel(
        "Supply temperature (C)"
    )

    ax.set_title(property_name)

    colorbar = fig.colorbar(
        image,
        ax=ax,
        ticks=[0, 1],
    )

    colorbar.ax.set_yticklabels([
        "Review",
        "Pass",
    ])

fig.tight_layout()

fig.savefig(
    RESULTS_DIR
    / "heat_pump_slope_screening.png",
    dpi=300,
)

plt.close(fig)


# -------------------------------------------------
# Final report
# -------------------------------------------------

print("\nDUPLICATE LOAD-POINT CONDITIONS")
print("=" * 90)

print(
    duplicate_df.to_string(index=False)
)

print("\nREPRESENTATIVE OPERATING REGIMES")
print("=" * 90)

print(
    operating_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nELECTRICAL POWER SLOPE SCREENING")
print("=" * 90)

print(f"Temperature combinations: {n_points}")

print(
    f"Monotonic curves: {n_monotonic}/{n_points} "
    f"({100.0 * n_monotonic / n_points:.4f}%)"
)

print(
    f"Nonmonotonic curves: {n_nonmonotonic}"
)

print(
    f"Convex curves: {n_convex}/{n_points} "
    f"({100.0 * n_convex / n_points:.4f}%)"
)

print(f"Nonconvex curves: {n_nonconvex}")

print(
    "Minimum electrical power slope: "
    f"{screening_df['Minimum_slope'].min():.8e}"
)

print(
    "Maximum electrical power slope: "
    f"{screening_df['Maximum_slope'].max():.8e}"
)

print(
    "Minimum slope change: "
    f"{screening_df['Minimum_slope_change'].min():.8e}"
)

print(
    f"Screening runtime: {screening_time:.6f} s"
)

print("\nWORST MONOTONICITY CONDITION")
print("=" * 90)

print(
    screening_df.loc[
        screening_df["Minimum_slope"].idxmin()
    ].to_string()
)

print("\nWORST CONVEXITY CONDITION")
print("=" * 90)

print(
    screening_df.loc[
        screening_df[
            "Minimum_slope_change"
        ].idxmin()
    ].to_string()
)

implementation_tests = results_df[
    results_df["Test"].isin([
        f"T{i}" for i in range(10, 19)
    ])
]

n_passed = int(
    (
        implementation_tests["Status"] == "PASS"
    ).sum()
)

n_failed = int(
    (
        implementation_tests["Status"] == "FAIL"
    ).sum()
)

print("\nFINAL VERIFICATION SUMMARY")
print("=" * 90)

print(
    f"Manufacturer load-point comparisons: "
    f"{len(load_errors)}"
)

print(
    f"Independent part-load cases: {n_part_load}"
)

print(
    f"Random capacity cases: {n_random}"
)

print(
    f"Implementation tests passed: "
    f"{n_passed}/{len(implementation_tests)}"
)

print(f"Implementation tests failed: {n_failed}")

print(
    "Operational heat pump implementation: "
    + ("PASS" if n_failed == 0 else "FAIL")
)

print(
    "Global electrical power monotonicity: "
    + (
        "PASS"
        if n_nonmonotonic == 0
        else "REVIEW REQUIRED"
    )
)

print(
    "Global electrical power convexity: "
    + (
        "PASS"
        if n_nonconvex == 0
        else "REVIEW REQUIRED"
    )
)

print("Continuous part-load validation: PENDING")
print("Manufacturer operating envelope: UNVERIFIED")
print("Manufacturer electrical boundary: UNVERIFIED")
print("Independent BOPTEST validation: PENDING")

print(f"\nAll results saved in: {RESULTS_DIR}")

if n_failed != 0:

    raise SystemExit(1)
