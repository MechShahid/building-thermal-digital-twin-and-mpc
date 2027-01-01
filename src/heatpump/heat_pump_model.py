
from dataclasses import dataclass

import numpy as np

from src.heatpump.performance_map import (
    HeatPumpPerformanceMap,
)


@dataclass(frozen=True)
class HeatPumpResult:

    T_outdoor_C: float
    T_supply_C: float

    Q_requested_W: float
    Q_delivered_W: float
    Q_unmet_W: float

    Q_min_W: float
    Q_nom_W: float
    Q_max_W: float

    P_catalogue_W: float

    COP: float

    duty_cycle: float

    operating_mode: str

    capacity_limited: bool


class HeatPumpModel:

    def __init__(self, performance_map=None):

        if performance_map is None:

            performance_map = HeatPumpPerformanceMap()

        self.performance_map = performance_map

        self.capacity_tolerance_W = 1e-8

        self.power_tolerance_W = 1e-8

    # ---------------------------------------------
    # Validate requested heating power
    # ---------------------------------------------

    @staticmethod
    def _validate_request(Q_requested_W):

        Q_requested_W = float(Q_requested_W)

        if not np.isfinite(Q_requested_W):

            raise ValueError(
                "Requested heating power must be finite."
            )

        if Q_requested_W < 0.0:

            raise ValueError(
                "Requested heating power cannot be negative."
            )

        return Q_requested_W

    # ---------------------------------------------
    # Construct load-dependent performance curve
    # ---------------------------------------------

    def _build_load_curve(self, performance):

        Q_points = np.array([
            0.0,
            performance.Q_min_W,
            performance.Q_nom_W,
            performance.Q_max_W,
        ])

        P_points = np.array([
            0.0,
            performance.P_min_W,
            performance.P_nom_W,
            performance.P_max_W,
        ])

        Q_unique = [Q_points[0]]

        P_unique = [P_points[0]]

        for Q, P in zip(
            Q_points[1:],
            P_points[1:],
        ):

            delta_Q = Q - Q_unique[-1]

            if delta_Q < -self.capacity_tolerance_W:

                raise ValueError(
                    "Heating capacity points are not ordered."
                )

            if abs(delta_Q) <= self.capacity_tolerance_W:

                delta_P = abs(P - P_unique[-1])

                if delta_P > self.power_tolerance_W:

                    raise ValueError(
                        "Identical heating capacities have "
                        "inconsistent electrical powers."
                    )

                continue

            Q_unique.append(Q)

            P_unique.append(P)

        return (
            np.asarray(Q_unique, dtype=float),
            np.asarray(P_unique, dtype=float),
        )

    # ---------------------------------------------
    # Public load curve interface
    # ---------------------------------------------

    def load_curve(
        self,
        T_outdoor_C,
        T_supply_C,
    ):

        performance = self.performance_map.evaluate(
            T_outdoor_C,
            T_supply_C,
        )

        return self._build_load_curve(performance)

    # ---------------------------------------------
    # Evaluate requested heating power
    # ---------------------------------------------

    def evaluate(
        self,
        T_outdoor_C,
        T_supply_C,
        Q_requested_W,
    ):

        Q_requested_W = self._validate_request(
            Q_requested_W
        )

        To = float(T_outdoor_C)

        Ts = float(T_supply_C)

        performance = self.performance_map.evaluate(
            To,
            Ts,
        )

        Q_min = performance.Q_min_W

        Q_nom = performance.Q_nom_W

        Q_max = performance.Q_max_W

        Q_points, P_points = self._build_load_curve(
            performance
        )

        # -----------------------------------------
        # Apply maximum capacity constraint
        # -----------------------------------------

        Q_delivered = min(
            Q_requested_W,
            Q_max,
        )

        Q_unmet = max(
            Q_requested_W - Q_delivered,
            0.0,
        )

        capacity_limited = (
            Q_requested_W > Q_max
        )

        # -----------------------------------------
        # Regime 1: Heat pump off
        # -----------------------------------------

        if Q_delivered == 0.0:

            P_catalogue = 0.0

            COP = np.nan

            duty_cycle = 0.0

            operating_mode = "OFF"

        # -----------------------------------------
        # Regime 2: Below minimum capacity
        # -----------------------------------------

        elif Q_delivered < Q_min:

            duty_cycle = Q_delivered / Q_min

            P_catalogue = (
                duty_cycle * performance.P_min_W
            )

            COP = Q_delivered / P_catalogue

            operating_mode = "CYCLING"

        # -----------------------------------------
        # Regime 3: Continuous modulation
        # -----------------------------------------

        else:

            duty_cycle = 1.0

            P_catalogue = float(
                np.interp(
                    Q_delivered,
                    Q_points,
                    P_points,
                )
            )

            COP = Q_delivered / P_catalogue

            operating_mode = "MODULATING"

            # -------------------------------------
            # Regime 4: Capacity limited
            # -------------------------------------

            if capacity_limited:

                operating_mode = "CAPACITY_LIMITED"

            elif (
                Q_max - Q_min
                <= self.capacity_tolerance_W
            ):

                operating_mode = "FIXED_CAPACITY"

        return HeatPumpResult(
            T_outdoor_C=To,
            T_supply_C=Ts,
            Q_requested_W=Q_requested_W,
            Q_delivered_W=Q_delivered,
            Q_unmet_W=Q_unmet,
            Q_min_W=Q_min,
            Q_nom_W=Q_nom,
            Q_max_W=Q_max,
            P_catalogue_W=P_catalogue,
            COP=COP,
            duty_cycle=duty_cycle,
            operating_mode=operating_mode,
            capacity_limited=capacity_limited,
        )
