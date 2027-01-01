from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path("results")

DT = 300.0
N_STEPS = 576
Q_MAX = 5000.0
TOL = 1.0e-8


def main():

    thermostat = pd.read_csv(
        RESULTS / "closed_loop_thermostat.csv"
    )

    mpc = pd.read_csv(
        RESULTS / "closed_loop_mpc.csv"
    )

    records = []

    def check(controller, test, passed):

        status = "PASS" if passed else "FAIL"

        records.append({
            "Controller": controller,
            "Test": test,
            "Status": status,
        })

        print(f"{controller:12s} | {test:35s} | {status}")

    print("\nCLOSED-LOOP VERIFICATION\n")

    for name, df in [
        ("Thermostat", thermostat),
        ("MPC", mpc),
    ]:

        # 1. Simulation completeness
        check(
            name,
            "Simulation completeness",
            len(df) == N_STEPS,
        )

        # 2. Numerical validity
        check(
            name,
            "All values finite",
            np.isfinite(df.to_numpy()).all(),
        )

        # 3. Heating power constraints
        Q = df["Q_delivered_W"].to_numpy()

        check(
            name,
            "Heating power constraints",
            np.all(Q >= -TOL)
            and np.all(Q <= Q_MAX + TOL),
        )

        # 4. Nonnegative electrical power
        check(
            name,
            "Nonnegative electrical power",
            np.all(df["P_electric_W"] >= -TOL),
        )

        # 5. Electrical energy consistency
        E_calculated = (
            df["P_electric_W"] * DT / 3.6e6
        )

        check(
            name,
            "Electrical energy consistency",
            np.allclose(
                E_calculated,
                df["E_electric_kWh"],
                rtol=0.0,
                atol=TOL,
            ),
        )

        # 6. Electricity cost consistency
        cost_calculated = (
            df["E_electric_kWh"]
            * df["price_EUR_kWh"]
        )

        check(
            name,
            "Electricity cost consistency",
            np.allclose(
                cost_calculated,
                df["cost_EUR"],
                rtol=0.0,
                atol=TOL,
            ),
        )

        # 7. Indoor state continuity
        check(
            name,
            "Indoor state continuity",
            np.allclose(
                df["T_indoor_next_C"].to_numpy()[:-1],
                df["T_indoor_C"].to_numpy()[1:],
                rtol=0.0,
                atol=TOL,
            ),
        )

        # 8. Envelope state continuity
        check(
            name,
            "Envelope state continuity",
            np.allclose(
                df["T_envelope_next_C"].to_numpy()[:-1],
                df["T_envelope_C"].to_numpy()[1:],
                rtol=0.0,
                atol=TOL,
            ),
        )

    # 9. Identical simulation time
    check(
        "Both",
        "Identical simulation time",
        np.allclose(
            thermostat["time_h"],
            mpc["time_h"],
            rtol=0.0,
            atol=TOL,
        ),
    )

    # 10. Identical outdoor temperature
    check(
        "Both",
        "Identical outdoor temperature",
        np.allclose(
            thermostat["T_outdoor_C"],
            mpc["T_outdoor_C"],
            rtol=0.0,
            atol=TOL,
        ),
    )

    # 11. Identical electricity tariff
    check(
        "Both",
        "Identical electricity tariff",
        np.allclose(
            thermostat["price_EUR_kWh"],
            mpc["price_EUR_kWh"],
            rtol=0.0,
            atol=TOL,
        ),
    )

    # 12. Identical measurement noise
    noise_thermostat = (
        thermostat["T_measured_C"]
        - thermostat["T_indoor_C"]
    )

    noise_mpc = (
        mpc["T_measured_C"]
        - mpc["T_indoor_C"]
    )

    check(
        "Both",
        "Identical measurement noise",
        np.allclose(
            noise_thermostat,
            noise_mpc,
            rtol=0.0,
            atol=TOL,
        ),
    )

    # 13. Identical initial building states
    state_columns = [
        "T_indoor_C",
        "T_envelope_C",
    ]

    check(
        "Both",
        "Identical initial states",
        np.allclose(
            thermostat[state_columns].iloc[0],
            mpc[state_columns].iloc[0],
            rtol=0.0,
            atol=TOL,
        ),
    )

    # Save verification results
    report = pd.DataFrame(records)

    report.to_csv(
        RESULTS / "closed_loop_verification.csv",
        index=False,
    )

    passed = (report["Status"] == "PASS").sum()
    total = len(report)

    print("\nVERIFICATION SUMMARY")
    print(f"Passed: {passed}/{total}")
    print(f"Failed: {total - passed}/{total}")

    if passed == total:
        print("\nAll closed-loop checks passed.")
    else:
        raise RuntimeError(
            "Closed-loop verification failed."
        )

    print(
        "\nReport saved: "
        "results/closed_loop_verification.csv"
    )


if __name__ == "__main__":

    main()
