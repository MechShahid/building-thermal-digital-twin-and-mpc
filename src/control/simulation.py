import os
from pathlib import Path

import numpy as np

from src.thermal.model_2r2c import (
    ThermalParameters2R2C,
    ThermalModel2R2C,
)

from src.heatpump.performance_map import (
    HeatPumpPerformanceMap,
    DEFAULT_DATA_FILE,
)


ILLUSTRATIVE_DATA_FILE = DEFAULT_DATA_FILE.with_name(
    "illustrative_heat_pump.csv"
)


def resolve_heat_pump_data_file():
    override = os.environ.get("HEATPUMP_DATA_FILE")

    if override:
        return Path(override).expanduser().resolve()

    if DEFAULT_DATA_FILE.is_file():
        return DEFAULT_DATA_FILE

    return ILLUSTRATIVE_DATA_FILE


class BuildingSimulation:

    def __init__(self, dt=300.0, T_supply=35.0):

        self.dt = dt
        self.T_supply = T_supply

        parameters = ThermalParameters2R2C(
            R_ae=0.002,
            R_eo=0.003,
            C_a=2.0e6,
            C_e=8.0e6,
        )

        self.model = ThermalModel2R2C(parameters)

        self.performance_map = HeatPumpPerformanceMap(
            resolve_heat_pump_data_file()
        )

        self.Ad, self.Bd, self.Ed = (
            self.model.discrete_matrices(dt)
        )

    def heat_pump(self, T_outdoor, Q_requested):

        performance = self.performance_map.evaluate(
            T_outdoor,
            self.T_supply,
        )

        Q_delivered = np.clip(
            Q_requested,
            0.0,
            performance.Q_max_W,
        )

        COP = performance.COP_nom

        P_electric = Q_delivered / COP

        return Q_delivered, P_electric, COP

    def step(self, x, T_outdoor, Q_requested, price):

        Q_delivered, P_electric, COP = self.heat_pump(
            T_outdoor,
            Q_requested,
        )

        x_next = (
            self.Ad @ x
            + self.Bd[:, 0] * Q_delivered
            + self.Ed[:, 0] * T_outdoor
        )

        E_electric = P_electric * self.dt / 3.6e6

        cost = E_electric * price

        return x_next, Q_delivered, P_electric, E_electric, cost
