from pathlib import Path

import numpy as np
import pandas as pd

from src.control.simulation import (
    BuildingSimulation,
    resolve_heat_pump_data_file,
    ILLUSTRATIVE_DATA_FILE,
)
from src.control.thermostat import ThermostatController
from src.control.mpc import MPCController
from src.control.scenario import (
    outdoor_temperature,
    electricity_price,
)
from src.estimation.kalman_filter import LinearKalmanFilter


# Simulation settings
DT = 60.0
MPC_DT = 900.0
DURATION = 48.0 * 3600.0

N_STEPS = int(DURATION / DT)
MPC_STEPS = int(MPC_DT / DT)

MEASUREMENT_STD = 0.2

T_MIN = 20.5
T_MAX = 21.5

DATA_FILE = resolve_heat_pump_data_file()

RESULTS_DIR = Path(
    "results/review_illustrative"
    if DATA_FILE.resolve() == ILLUSTRATIVE_DATA_FILE.resolve()
    else "results/review"
)

FLAT_PRICE = float(np.mean([
    electricity_price(t)
    for t in np.arange(0.0, 24.0 * 3600.0, DT)
]))


def run_simulation(controller_name, noise):

    simulation = BuildingSimulation(dt=DT)

    x = np.array([20.0, 15.0])

    if controller_name in (
        "thermostat_raw",
        "thermostat_filtered",
    ):

        controller = ThermostatController(
            T_set=21.0,
            deadband=1.0,
            Q_max=5000.0,
        )

    elif controller_name in ("mpc", "mpc_margin", "mpc_margin_flat"):

        controller = MPCController(
            simulation,
            dt=MPC_DT,
            T_min=20.5 if controller_name == "mpc" else 20.6,
            price_forecast=(
                (lambda t: FLAT_PRICE)
                if controller_name == "mpc_margin_flat"
                else None
            ),
        )

    else:

        raise ValueError("Unknown controller.")

    # Approximate scaling of process covariance
    # from the original 300-second interval.
    Q_process = (
        0.0004 * DT / 300.0
    ) * np.eye(2)

    kf = LinearKalmanFilter(
        Ad=simulation.Ad,
        Bd=simulation.Bd,
        Ed=simulation.Ed,
        H=np.array([[1.0, 0.0]]),
        Q=Q_process,
        R=np.array([[MEASUREMENT_STD**2]]),
        x0=np.array([20.0, 17.0]),
        P0=4.0 * np.eye(2),
    )

    records = []
    Q_requested = 0.0

    for k in range(N_STEPS):

        time_s = k * DT

        T_out = outdoor_temperature(time_s)
        price = electricity_price(time_s)

        y = x[0] + noise[k]

        x_est, _ = kf.update(
            np.array([y])
        )

        # Thermostat updated every minute.
        if controller_name == "thermostat_raw":

            Q_requested = controller.control(y)

        elif controller_name == "thermostat_filtered":

            Q_requested = controller.control(
                x_est[0]
            )

        # MPC updated every 15 minutes.
        elif k % MPC_STEPS == 0:

            Q_requested = controller.control(
                x_est,
                time_s,
            )

        (
            x_next,
            Q_delivered,
            P_electric,
            E_electric,
            cost,
        ) = simulation.step(
            x,
            T_out,
            Q_requested,
            price,
        )

        records.append({
            "time_h": time_s / 3600.0,
            "T_outdoor_C": T_out,
            "T_indoor_C": x[0],
            "T_envelope_C": x[1],
            "T_measured_C": y,
            "T_indoor_est_C": x_est[0],
            "T_envelope_est_C": x_est[1],
            "Q_requested_W": Q_requested,
            "Q_delivered_W": Q_delivered,
            "P_electric_W": P_electric,
            "E_electric_kWh": E_electric,
            "price_EUR_kWh": price,
            "cost_EUR": cost,
            "T_indoor_next_C": x_next[0],
            "T_envelope_next_C": x_next[1],
        })

        kf.predict(
            np.array([Q_delivered]),
            np.array([T_out]),
        )

        x = x_next

    return pd.DataFrame(records)


def calculate_metrics(name, results):

    T = results["T_indoor_C"].to_numpy()

    violation = (
        np.maximum(T_MIN - T, 0.0)
        + np.maximum(T - T_MAX, 0.0)
    )

    within_band = (
        (T >= T_MIN)
        & (T <= T_MAX)
    )

    return {
        "Controller": name,
        "Electrical_energy_kWh":
            results["E_electric_kWh"].sum(),
        "Cost_EUR":
            results["cost_EUR"].sum(),
        "Mean_temperature_C":
            np.mean(T),
        "Minimum_temperature_C":
            np.min(T),
        "Maximum_temperature_C":
            np.max(T),
        "Time_in_comfort_percent":
            100.0 * np.mean(within_band),
        "Comfort_violation_K_h":
            np.sum(violation) * DT / 3600.0,
    }


def main():

    print(f"Performance dataset: {DATA_FILE.name}")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng(2027)

    noise = rng.normal(
        0.0,
        MEASUREMENT_STD,
        N_STEPS,
    )

    cases = [
        "thermostat_raw",
        "thermostat_filtered",
        "mpc",
        "mpc_margin",
        "mpc_margin_flat",
    ]

    metrics = []

    for name in cases:

        print(f"\nRunning {name}...")

        results = run_simulation(name, noise)

        results.to_csv(
            RESULTS_DIR / f"{name}.csv",
            index=False,
        )

        metrics.append(
            calculate_metrics(name, results)
        )

        print(f"Completed: {len(results)} steps")

    summary = pd.DataFrame(metrics)

    summary.to_csv(
        RESULTS_DIR / "comparison_summary.csv",
        index=False,
    )

    print("\nCONTROLLER COMPARISON")
    print("=" * 90)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(f"\nResults saved in {RESULTS_DIR}/")


if __name__ == "__main__":

    main()
