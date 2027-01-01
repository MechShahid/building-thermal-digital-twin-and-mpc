
"""Physics-based 2R2C building thermal model."""

from dataclasses import dataclass
import numpy as np

from src.thermal.discretization import discretize_zoh


@dataclass(frozen=True)
class ThermalParameters2R2C:

    R_ae: float
    R_eo: float
    C_a: float
    C_e: float

    def __post_init__(self):

        for name in ("R_ae", "R_eo", "C_a", "C_e"):

            value = getattr(self, name)

            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{name} must be positive and finite."
                )


class ThermalModel2R2C:

    def __init__(self, parameters):

        self.R_ae = parameters.R_ae
        self.R_eo = parameters.R_eo
        self.C_a = parameters.C_a
        self.C_e = parameters.C_e

    def heat_flows(self, x, T_outdoor):

        T_a, T_e = x

        Q_ae = (T_a - T_e) / self.R_ae
        Q_eo = (T_e - T_outdoor) / self.R_eo

        return Q_ae, Q_eo

    def derivative(self, x, T_outdoor, Q_heating):

        Q_ae, Q_eo = self.heat_flows(x, T_outdoor)

        dT_a = (Q_heating - Q_ae) / self.C_a
        dT_e = (Q_ae - Q_eo) / self.C_e

        return np.array([dT_a, dT_e])

    def steady_state(self, T_outdoor, Q_heating):

        T_e = T_outdoor + Q_heating * self.R_eo

        T_a = T_outdoor + Q_heating * (
            self.R_ae + self.R_eo
        )

        return np.array([T_a, T_e])

    def state_space(self):

        A = np.array([
            [
                -1.0 / (self.R_ae * self.C_a),
                 1.0 / (self.R_ae * self.C_a)
            ],
            [
                 1.0 / (self.R_ae * self.C_e),
                -(1.0 / self.R_ae + 1.0 / self.R_eo)
                / self.C_e
            ]
        ])

        B = np.array([
            [1.0 / self.C_a],
            [0.0]
        ])

        E = np.array([
            [0.0],
            [1.0 / (self.R_eo * self.C_e)]
        ])

        H = np.array([[1.0, 0.0]])

        return A, B, E, H

    def discrete_matrices(self, dt):

        A, B, E, H = self.state_space()

        return discretize_zoh(A, B, E, dt)

    def step_euler(self, x, T_outdoor, Q_heating, dt):

        x = np.asarray(x, dtype=float)

        return x + dt * self.derivative(
            x, T_outdoor, Q_heating
        )

    def step_crank_nicolson(
        self, x, T_outdoor, Q_heating, dt
    ):

        x = np.asarray(x, dtype=float)

        A, B, E, H = self.state_space()

        I = np.eye(2)

        source = (
            B[:, 0] * Q_heating
            + E[:, 0] * T_outdoor
        )

        lhs = I - 0.5 * dt * A

        rhs = (
            (I + 0.5 * dt * A) @ x
            + dt * source
        )

        return np.linalg.solve(lhs, rhs)

    def step_exact(self, x, T_outdoor, Q_heating, dt):

        x = np.asarray(x, dtype=float)

        Ad, Bd, Ed = self.discrete_matrices(dt)

        return (
            Ad @ x
            + Bd[:, 0] * Q_heating
            + Ed[:, 0] * T_outdoor
        )
