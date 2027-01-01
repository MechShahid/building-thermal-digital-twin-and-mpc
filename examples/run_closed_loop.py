from pathlib import Path

import numpy as np
import pandas as pd

from src.control.simulation import BuildingSimulation
from src.control.thermostat import ThermostatController
from src.control.mpc import MPCController

from src.control.scenario import (
    outdoor_temperature,
    electricity_price,
)

from src.estimation.kalman_filter import (
    LinearKalmanFilter,
)


# Simulation settings
DT = 300.0
CONTROL_DT = 900.0
DURATION = 48.0 * 3600.0

N_STEPS = int(DURATION / DT)
CONTROL_STEPS = int(CONTROL_DT / DT)

MEASUREMENT_STD = 0.2

RESULTS_DIR = Path("results")


def run_simulation(controller_name, noise):

    simulation = BuildingSimulation(dt=DT)

    # True initial building states
    x = np.array([20.0, 15.0])

    # Create controller
    if controller_name == "thermostat":

        controller = ThermostatController(
            T_set=21.0,
            deadband=1.0,
            Q_max=5000.0,
        )

    elif controller_name == "mpc":

        controller = MPCController(
            simulation,
            dt=CONTROL_DT,
        )

    else:

        raise ValueError("Unknown controller.")

    # Initialize Kalman filter
    kf = LinearKalmanFilter(
        Ad=simulation.Ad,
        Bd=simulation.Bd,
        Ed=simulation.Ed,
        H=np.array([[1.0, 0.0]]),
        Q=0.0004 * np.eye(2),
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

        # Synthetic indoor temperature measurement
        y = x[0] + noise[k]

        # Kalman measurement correction
        x_est, _ = kf.update(
            np.array([y])
        )

        # Update controller every 15 minutes
        if k % CONTROL_STEPS == 0:

            if controller_name == "thermostat":

                Q_requested = controller.control(y)

            else:

                Q_requested = controller.control(
                    x_est,
                    time_s,
                )

        # Advance the building simulation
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

        # Save current states and interval results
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

        # Kalman prediction for the next time step
        kf.predict(
            np.array([Q_delivered]),
            np.array([T_out]),
        )

        # Update true building states
        x = x_next

    return pd.DataFrame(records)


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Identical sensor noise for both controllers
    rng = np.random.default_rng(2027)

    noise = rng.normal(
        0.0,
        MEASUREMENT_STD,
        N_STEPS,
    )

    for name in ["thermostat", "mpc"]:

        print(f"\nRunning {name} simulation...")

        results = run_simulation(name, noise)

        output_file = (
            RESULTS_DIR / f"closed_loop_{name}.csv"
        )

        results.to_csv(output_file, index=False)

        print(f"Completed: {len(results)} steps")

        print(
            "Electricity consumption (kWh):",
            results["E_electric_kWh"].sum(),
        )

        print(
            "Electricity cost (EUR):",
            results["cost_EUR"].sum(),
        )

        print(
            "Final indoor temperature (C):",
            results["T_indoor_next_C"].iloc[-1],
        )

        print(
            "Final envelope temperature (C):",
            results["T_envelope_next_C"].iloc[-1],
        )

        print(f"Results saved: {output_file}")


if __name__ == "__main__":

    main()
