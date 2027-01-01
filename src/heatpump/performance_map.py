
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.interpolate import RegularGridInterpolator


DEFAULT_DATA_FILE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "carrier_30aw015_performance.csv"
)


@dataclass(frozen=True)
class HeatPumpPerformance:

    Q_min_W: float
    Q_nom_W: float
    Q_max_W: float

    COP_min: float
    COP_nom: float
    COP_max: float

    @property
    def P_min_W(self):
        return self.Q_min_W / self.COP_min

    @property
    def P_nom_W(self):
        return self.Q_nom_W / self.COP_nom

    @property
    def P_max_W(self):
        return self.Q_max_W / self.COP_max


class HeatPumpPerformanceMap:

    PERFORMANCE_COLUMNS = [
        "Q_min_kW",
        "Q_nom_kW",
        "Q_max_kW",
        "COP_min",
        "COP_nom",
        "COP_max",
    ]

    def __init__(self, data_file=DEFAULT_DATA_FILE):

        self.data_file = Path(data_file)

        self.data = pd.read_csv(self.data_file)

        self._validate_data()

        self.outdoor_temperatures = np.sort(
            self.data["T_outdoor_C"].unique()
        )

        self.supply_temperatures = np.sort(
            self.data["T_supply_C"].unique()
        )

        self.outdoor_min = float(
            self.outdoor_temperatures.min()
        )

        self.outdoor_max = float(
            self.outdoor_temperatures.max()
        )

        self.supply_min = float(
            self.supply_temperatures.min()
        )

        self.supply_max = float(
            self.supply_temperatures.max()
        )

        self._interpolators = {}

        self._build_interpolators()

    def _validate_data(self):

        required_columns = [
            "T_outdoor_C",
            "T_supply_C",
            *self.PERFORMANCE_COLUMNS,
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in self.data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        if self.data.empty:
            raise ValueError("Performance dataset is empty.")

        values = self.data[
            required_columns
        ].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                "Performance dataset contains nonfinite values."
            )

        if self.data.duplicated(
            subset=["T_outdoor_C", "T_supply_C"]
        ).any():
            raise ValueError(
                "Duplicate temperature combinations."
            )

        if not (
            self.data[self.PERFORMANCE_COLUMNS] > 0
        ).all().all():
            raise ValueError(
                "Capacity and COP values must be positive."
            )

        if not (
            self.data["Q_min_kW"]
            <= self.data["Q_nom_kW"]
        ).all():
            raise ValueError(
                "Minimum capacity exceeds nominal capacity."
            )

        if not (
            self.data["Q_nom_kW"]
            <= self.data["Q_max_kW"]
        ).all():
            raise ValueError(
                "Nominal capacity exceeds maximum capacity."
            )

        n_outdoor = self.data["T_outdoor_C"].nunique()

        n_supply = self.data["T_supply_C"].nunique()

        if n_outdoor < 2 or n_supply < 2:
            raise ValueError(
                "At least two levels per temperature "
                "axis are required."
            )

        if len(self.data) != n_outdoor * n_supply:
            raise ValueError(
                "Incomplete rectangular performance grid."
            )

    def _build_interpolators(self):

        for column in self.PERFORMANCE_COLUMNS:

            table = self.data.pivot(
                index="T_outdoor_C",
                columns="T_supply_C",
                values=column,
            )

            table = table.reindex(
                index=self.outdoor_temperatures,
                columns=self.supply_temperatures,
            )

            values = table.to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Incomplete interpolation grid: {column}"
                )

            self._interpolators[column] = (
                RegularGridInterpolator(
                    (
                        self.outdoor_temperatures,
                        self.supply_temperatures,
                    ),
                    values,
                    method="linear",
                    bounds_error=True,
                )
            )

    def within_data_domain(
        self,
        T_outdoor_C,
        T_supply_C,
    ):

        To = float(T_outdoor_C)
        Ts = float(T_supply_C)

        if not np.isfinite([To, Ts]).all():
            return False

        return (
            self.outdoor_min <= To <= self.outdoor_max
            and
            self.supply_min <= Ts <= self.supply_max
        )

    def evaluate(
        self,
        T_outdoor_C,
        T_supply_C,
    ):

        To = float(T_outdoor_C)
        Ts = float(T_supply_C)

        if not self.within_data_domain(To, Ts):

            raise ValueError(
                f"Temperatures outside catalogue data domain: "
                f"To={To}, Ts={Ts}. "
                f"Outdoor range: "
                f"[{self.outdoor_min}, {self.outdoor_max}] C. "
                f"Supply range: "
                f"[{self.supply_min}, {self.supply_max}] C."
            )

        point = np.array([[To, Ts]], dtype=float)

        values = {
            column: float(interpolator(point)[0])
            for column, interpolator
            in self._interpolators.items()
        }

        return HeatPumpPerformance(
            Q_min_W=1000.0 * values["Q_min_kW"],
            Q_nom_W=1000.0 * values["Q_nom_kW"],
            Q_max_W=1000.0 * values["Q_max_kW"],
            COP_min=values["COP_min"],
            COP_nom=values["COP_nom"],
            COP_max=values["COP_max"],
        )
