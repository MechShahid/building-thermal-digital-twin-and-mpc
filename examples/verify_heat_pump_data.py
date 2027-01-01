
from pathlib import Path

import numpy as np
import pandas as pd


DATA_FILE = Path("data/carrier_30aw015_performance.csv")
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

# Expected dataset structure
expected_columns = [
    "T_outdoor_C",
    "T_supply_C",
    "Q_min_kW",
    "Q_nom_kW",
    "Q_max_kW",
    "COP_min",
    "COP_nom",
    "COP_max",
    "flow_nom_L_s",
]

expected_outdoor = [-20, -15, -7, -3, 0, 2, 7, 10, 20]
expected_supply = [35, 45, 55, 60]

checks = []


def report_check(name, passed):
    status = "PASS" if passed else "FAIL"

    checks.append({
        "check": name,
        "status": status,
    })

    print(f"{name:45s}: {status}")


print("\nHEAT PUMP DATASET VERIFICATION")
print("=" * 65)

# 1. Dataset structure
report_check(
    "Column structure",
    list(df.columns) == expected_columns,
)

report_check(
    "Number of temperature combinations",
    len(df) == 36,
)

report_check(
    "Outdoor temperature levels",
    sorted(df["T_outdoor_C"].unique()) == expected_outdoor,
)

report_check(
    "Supply temperature levels",
    sorted(df["T_supply_C"].unique()) == expected_supply,
)

report_check(
    "No duplicate temperature combinations",
    not df.duplicated(
        subset=["T_outdoor_C", "T_supply_C"]
    ).any(),
)

report_check(
    "All values finite",
    np.isfinite(df.to_numpy(dtype=float)).all(),
)

# 2. Physical consistency
performance_columns = [
    "Q_min_kW",
    "Q_nom_kW",
    "Q_max_kW",
    "COP_min",
    "COP_nom",
    "COP_max",
    "flow_nom_L_s",
]

report_check(
    "Positive performance values",
    (df[performance_columns] > 0).all().all(),
)

report_check(
    "Minimum <= nominal capacity",
    (df["Q_min_kW"] <= df["Q_nom_kW"]).all(),
)

report_check(
    "Nominal <= maximum capacity",
    (df["Q_nom_kW"] <= df["Q_max_kW"]).all(),
)

# 3. Electrical power derived from catalogue COP
for load in ["min", "nom", "max"]:
    df[f"P_{load}_kW"] = (
        df[f"Q_{load}_kW"] / df[f"COP_{load}"]
    )

report_check(
    "Positive derived electrical power",
    (df[["P_min_kW", "P_nom_kW", "P_max_kW"]] > 0)
    .all().all(),
)

# 4. COP trends
print("\nCOP TREND CHECKS")
print("=" * 65)

outdoor_violations = 0
supply_violations = 0

for supply, group in df.groupby("T_supply_C"):
    group = group.sort_values("T_outdoor_C")

    differences = group["COP_nom"].diff().dropna()

    violations = int((differences < -1e-10).sum())
    outdoor_violations += violations

    print(
        f"Supply {supply:2.0f} C: "
        f"{violations} outdoor-temperature violations"
    )

for outdoor, group in df.groupby("T_outdoor_C"):
    group = group.sort_values("T_supply_C")

    differences = group["COP_nom"].diff().dropna()

    violations = int((differences > 1e-10).sum())
    supply_violations += violations

    print(
        f"Outdoor {outdoor:3.0f} C: "
        f"{violations} supply-temperature violations"
    )

report_check(
    "Nominal COP nondecreasing with outdoor T",
    outdoor_violations == 0,
)

report_check(
    "Nominal COP nonincreasing with supply T",
    supply_violations == 0,
)

# 5. Water-side energy consistency
rho_water = 1000.0       # kg/m3
cp_water = 4180.0        # J/(kg K)
delta_T_water = 5.0      # K

df["mass_flow_nom_kg_s"] = (
    rho_water * df["flow_nom_L_s"] / 1000.0
)

df["Q_water_nom_kW"] = (
    df["mass_flow_nom_kg_s"]
    * cp_water
    * delta_T_water
    / 1000.0
)

df["water_balance_error_percent"] = (
    100.0
    * (df["Q_water_nom_kW"] - df["Q_nom_kW"])
    / df["Q_nom_kW"]
)

# Screening threshold, not a formal acceptance criterion
screening_threshold = 5.0

df["water_balance_flag"] = (
    df["water_balance_error_percent"].abs()
    > screening_threshold
)

flagged = df[df["water_balance_flag"]]

print("\nWATER-SIDE ENERGY CONSISTENCY")
print("=" * 65)

print(f"Assumed water density: {rho_water:.1f} kg/m3")
print(f"Assumed specific heat: {cp_water:.1f} J/(kg K)")
print(f"Water temperature difference: {delta_T_water:.1f} K")

print(
    "Maximum absolute discrepancy: "
    f"{df['water_balance_error_percent'].abs().max():.4f}%"
)

print(
    "Mean absolute discrepancy: "
    f"{df['water_balance_error_percent'].abs().mean():.4f}%"
)

print(
    f"Points exceeding {screening_threshold:.1f}%: "
    f"{len(flagged)} / {len(df)}"
)

if not flagged.empty:
    print("\nFlagged manufacturer operating points:")

    print(
        flagged[[
            "T_outdoor_C",
            "T_supply_C",
            "Q_nom_kW",
            "Q_water_nom_kW",
            "water_balance_error_percent",
        ]].to_string(index=False)
    )

# 6. Dataset summary
print("\nDATASET SUMMARY")
print("=" * 65)

print(f"Temperature combinations: {len(df)}")
print(f"Tabulated load-level entries: {3 * len(df)}")

for column in [
    "Q_min_kW",
    "Q_nom_kW",
    "Q_max_kW",
    "COP_min",
    "COP_nom",
    "COP_max",
    "P_min_kW",
    "P_nom_kW",
    "P_max_kW",
]:
    print(
        f"{column:20s}: "
        f"{df[column].min():8.4f} to "
        f"{df[column].max():8.4f}"
    )

# 7. Export verification results
checks_df = pd.DataFrame(checks)

checks_df.to_csv(
    RESULTS_DIR / "heat_pump_data_verification.csv",
    index=False,
)

df.to_csv(
    RESULTS_DIR / "heat_pump_data_diagnostics.csv",
    index=False,
)

flagged.to_csv(
    RESULTS_DIR / "heat_pump_data_flagged_points.csv",
    index=False,
)

n_passed = int((checks_df["status"] == "PASS").sum())
n_failed = int((checks_df["status"] == "FAIL").sum())

print("\nFINAL VERIFICATION SUMMARY")
print("=" * 65)

print(f"Checks passed: {n_passed}")
print(f"Checks failed: {n_failed}")
print(f"Water balance warnings: {len(flagged)}")

if n_failed == 0:
    print("Dataset structural and trend checks: PASS")
else:
    print("Dataset structural and trend checks: REVIEW REQUIRED")

print("Manufacturer operating envelope: NOT YET VERIFIED")
print("Manufacturer electrical boundary: NOT YET VERIFIED")
print("Original manufacturer data unchanged.")
