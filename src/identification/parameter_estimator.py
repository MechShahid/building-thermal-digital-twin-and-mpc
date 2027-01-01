
import numpy as np

from scipy.optimize import least_squares
from scipy.signal import dlsim

from src.thermal.discretization import discretize_zoh

from src.thermal.model_1r1c import (
    ThermalParameters,
    ThermalModel1R1C,
)

from src.thermal.model_2r2c import (
    ThermalParameters2R2C,
    ThermalModel2R2C,
)

from src.thermal.model_4r3c import (
    ThermalParameters4R3C,
    ThermalModel4R3C,
)


MODEL_CONFIG = {

    "1R1C": {
        "names": ["R", "C"],
        "reference": [0.005, 10e6],
        "lower": [1e-4, 1e5],
        "upper": [0.1, 1e8],
        "n_states": 1,
        "parameter_class": ThermalParameters,
        "model_class": ThermalModel1R1C,
    },

    "2R2C": {
        "names": [
            "R_ae", "R_eo", "C_a", "C_e"
        ],
        "reference": [
            0.002, 0.003, 2e6, 8e6
        ],
        "lower": [
            1e-4, 1e-4, 1e5, 1e5
        ],
        "upper": [
            0.1, 0.1, 1e8, 1e8
        ],
        "n_states": 2,
        "parameter_class": ThermalParameters2R2C,
        "model_class": ThermalModel2R2C,
    },

    "4R3C": {
        "names": [
            "R_ae", "R_eo", "R_ao", "R_fa",
            "C_a", "C_e", "C_f"
        ],
        "reference": [
            0.002, 0.003, 0.010, 0.001,
            2e6, 8e6, 5e6
        ],
        "lower": [
            1e-4, 1e-4, 1e-4, 1e-4,
            1e5, 1e5, 1e5
        ],
        "upper": [
            0.1, 0.1, 0.1, 0.1,
            1e8, 1e8, 1e8
        ],
        "n_states": 3,
        "parameter_class": ThermalParameters4R3C,
        "model_class": ThermalModel4R3C,
    },
}


class ParameterEstimator:
    """Offline thermal parameter identification."""

    def __init__(self, model_name, dt=300.0):

        if model_name not in MODEL_CONFIG:
            raise ValueError(
                f"Unknown model: {model_name}"
            )

        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(
                "Time step must be positive and finite."
            )

        self.model_name = model_name
        self.dt = dt

        self.config = MODEL_CONFIG[model_name]

        self.names = self.config["names"]

        self.reference = np.array(
            self.config["reference"],
            dtype=float,
        )

        self.lower = np.array(
            self.config["lower"],
            dtype=float,
        )

        self.upper = np.array(
            self.config["upper"],
            dtype=float,
        )

        self.n_parameters = len(self.names)
        self.n_states = self.config["n_states"]

    def encode_parameters(self, parameters):
        """Convert physical parameters to log variables."""

        parameters = np.asarray(
            parameters, dtype=float
        )

        if parameters.shape != self.reference.shape:
            raise ValueError(
                "Incorrect parameter dimensions."
            )

        if (
            not np.isfinite(parameters).all()
            or np.any(parameters <= 0)
        ):
            raise ValueError(
                "Parameters must be positive and finite."
            )

        return np.log(
            parameters / self.reference
        )

    def decode_parameters(self, z):
        """Convert log variables to physical parameters."""

        return self.reference * np.exp(z)

    def create_model(self, parameters):
        """Construct a thermal model."""

        parameter_dict = dict(
            zip(self.names, parameters)
        )

        parameter_object = self.config[
            "parameter_class"
        ](**parameter_dict)

        return self.config[
            "model_class"
        ](parameter_object)

    def simulate(
        self,
        parameters,
        x0,
        T_outdoor,
        Q_heating,
    ):
        """Simulate temperature using exact ZOH."""

        x0 = np.asarray(x0, dtype=float)

        T_outdoor = np.asarray(
            T_outdoor, dtype=float
        )

        Q_heating = np.asarray(
            Q_heating, dtype=float
        )

        if x0.shape != (self.n_states,):
            raise ValueError(
                "Incorrect initial state dimensions."
            )

        if (
            T_outdoor.ndim != 1
            or Q_heating.ndim != 1
            or T_outdoor.shape != Q_heating.shape
            or len(T_outdoor) < 2
        ):
            raise ValueError(
                "Invalid input histories."
            )

        if not all(
            np.isfinite(v).all()
            for v in [x0, T_outdoor, Q_heating]
        ):
            raise ValueError(
                "Simulation inputs must be finite."
            )

        model = self.create_model(parameters)

        A, B, E, H = model.state_space()

        Ad, Bd, Ed = discretize_zoh(
            A, B, E, self.dt
        )

        # Combine heating and outdoor inputs.
        B_combined = np.hstack((Bd, Ed))

        inputs = np.column_stack((
            Q_heating,
            T_outdoor,
        ))

        # No direct input-to-output contribution.
        D = np.zeros((
            H.shape[0],
            B_combined.shape[1],
        ))

        system = (
            Ad,
            B_combined,
            H,
            D,
            self.dt,
        )

        _, Y, X = dlsim(
            system,
            inputs,
            x0=x0,
        )

        return Y.ravel(), X

    def fit(
        self,
        data,
        initial_parameters,
        initial_state,
        estimate_hidden_states=False,
        max_nfev=300,
    ):
        """Estimate parameters from indoor measurements."""

        T_outdoor = data[
            "T_outdoor"
        ].to_numpy(dtype=float)

        Q_heating = data[
            "Q_heating_W"
        ].to_numpy(dtype=float)

        T_measured = data[
            "T_indoor_measured"
        ].to_numpy(dtype=float)

        time_s = data[
            "time_s"
        ].to_numpy(dtype=float)

        if len(time_s) < 2:
            raise ValueError(
                "At least two samples are required."
            )

        if not all(
            np.isfinite(v).all()
            for v in [
                time_s, T_outdoor,
                Q_heating, T_measured
            ]
        ):
            raise ValueError(
                "Dataset must contain finite values."
            )

        if not np.allclose(
            np.diff(time_s),
            self.dt,
            rtol=0.0,
            atol=1e-8,
        ):
            raise ValueError(
                "Dataset sampling interval mismatch."
            )

        initial_state = np.asarray(
            initial_state,
            dtype=float,
        ).copy()

        if initial_state.shape != (self.n_states,):
            raise ValueError(
                "Incorrect initial state dimensions."
            )

        if not np.isfinite(initial_state).all():
            raise ValueError(
                "Initial states must be finite."
            )

        # Initial parameter guess in log space.
        z0 = self.encode_parameters(
            initial_parameters
        )

        lower_bounds = self.encode_parameters(
            self.lower
        )

        upper_bounds = self.encode_parameters(
            self.upper
        )

        # Hidden temperatures are scaled separately.
        n_hidden = (
            self.n_states - 1
            if estimate_hidden_states
            else 0
        )

        temperature_reference = 20.0
        temperature_scale = 10.0

        if n_hidden > 0:

            hidden_z0 = (
                initial_state[1:]
                - temperature_reference
            ) / temperature_scale

            z0 = np.concatenate((
                z0,
                hidden_z0,
            ))

            lower_bounds = np.concatenate((
                lower_bounds,
                np.full(n_hidden, -3.0),
            ))

            upper_bounds = np.concatenate((
                upper_bounds,
                np.full(n_hidden, 3.0),
            ))

        if (
            np.any(z0 < lower_bounds)
            or np.any(z0 > upper_bounds)
        ):
            raise ValueError(
                "Initial guess is outside bounds."
            )

        def unpack(z):

            parameters = self.decode_parameters(
                z[:self.n_parameters]
            )

            x0 = initial_state.copy()

            if n_hidden > 0:

                x0[1:] = (
                    temperature_reference
                    + temperature_scale
                    * z[self.n_parameters:]
                )

            return parameters, x0

        def residual_function(z):

            parameters, x0 = unpack(z)

            T_predicted, _ = self.simulate(
                parameters,
                x0,
                T_outdoor,
                Q_heating,
            )

            # Exclude the initialization sample.
            return (
                T_predicted[1:]
                - T_measured[1:]
            )

        # Bounded nonlinear least squares.
        result = least_squares(
            residual_function,
            z0,
            bounds=(
                lower_bounds,
                upper_bounds,
            ),
            method="trf",
            jac="2-point",
            x_scale="jac",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=max_nfev,
        )

        parameters, x0 = unpack(result.x)

        T_predicted, X = self.simulate(
            parameters,
            x0,
            T_outdoor,
            Q_heating,
        )

        residuals = (
            T_predicted[1:]
            - T_measured[1:]
        )

        rmse = np.sqrt(
            np.mean(residuals**2)
        )

        # Sensitivity Jacobian in scaled coordinates.
        J = result.jac

        singular_values = np.linalg.svd(
            J,
            compute_uv=False,
        )

        rank = np.linalg.matrix_rank(J)

        condition_number = (
            singular_values[0]
            / singular_values[-1]
            if singular_values[-1] > 0
            else np.inf
        )

        return {
            "model": self.model_name,
            "parameter_names": self.names.copy(),
            "parameters": parameters,
            "parameter_dict": dict(
                zip(self.names, parameters)
            ),
            "initial_state": x0,
            "final_state": X[-1].copy(),
            "predicted_temperature": T_predicted,
            "state_history": X,
            "residuals": residuals,
            "rmse": rmse,
            "jacobian": J,
            "jacobian_rank": rank,
            "jacobian_singular_values": singular_values,
            "jacobian_condition_number": condition_number,
            "success": result.success,
            "message": result.message,
            "status": result.status,
            "nfev": result.nfev,
            "njev": result.njev,
            "cost": result.cost,
            "optimality": result.optimality,
            "active_mask": result.active_mask,
            "optimization_result": result,
        }
