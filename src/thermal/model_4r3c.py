
"""Physics-based 4R3C building thermal model."""

from dataclasses import dataclass
import numpy as np

from src.thermal.discretization import discretize_zoh


@dataclass(frozen=True)
class ThermalParameters4R3C:

    R_ae: float
    R_eo: float
    R_ao: float
    R_fa: float

    C_a: float
    C_e: float
    C_f: float

    def __post_init__(self):

        for name in (
            "R_ae", "R_eo", "R_ao", "R_fa",
            "C_a", "C_e", "C_f"
        ):

            value = getattr(self, name)

            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{name} must be positive and finite."
                )


class ThermalModel4R3C:

    def __init__(self, parameters):

        self.R_ae = parameters.R_ae
        self.R_eo = parameters.R_eo
        self.R_ao = parameters.R_ao
        self.R_fa = parameters.R_fa

        self.C_a = parameters.C_a
        self.C_e = parameters.C_e
        self.C_f = parameters.C_f

    def heat_flows(self, x, T_outdoor):

        T_a, T_e, T_f = x

        Q_ae = (T_a - T_e) / self.R_ae

        Q_eo = (T_e - T_outdoor) / self.R_eo

        Q_ao = (T_a - T_outdoor) / self.R_ao

        Q_fa = (T_f - T_a) / self.R_fa

        return Q_ae, Q_eo, Q_ao, Q_fa

    def derivative(self, x, T_outdoor, Q_heating):

        Q_ae, Q_eo, Q_ao, Q_fa = self.heat_flows(
            x, T_outdoor
        )

        dT_a = (
            Q_fa - Q_ae - Q_ao
        ) / self.C_a

        dT_e = (
            Q_ae - Q_eo
        ) / self.C_e

        dT_f = (
            Q_heating - Q_fa
        ) / self.C_f

        return np.array([dT_a, dT_e, dT_f])

    def steady_state(self, T_outdoor, Q_heating):

        A, B, E, H = self.state_space()

        source = (
            B[:, 0] * Q_heating
            + E[:, 0] * T_outdoor
        )

        return np.linalg.solve(A, -source)

    def state_space(self):

        G_ae = 1.0 / self.R_ae
        G_eo = 1.0 / self.R_eo
        G_ao = 1.0 / self.R_ao
        G_fa = 1.0 / self.R_fa

        A = np.array([
            [
                -(G_ae + G_ao + G_fa) / self.C_a,
                G_ae / self.C_a,
                G_fa / self.C_a
            ],
            [
                G_ae / self.C_e,
                -(G_ae + G_eo) / self.C_e,
                0.0
            ],
            [
                G_fa / self.C_f,
                0.0,
                -G_fa / self.C_f
            ]
        ])

        B = np.array([
            [0.0],
            [0.0],
            [1.0 / self.C_f]
        ])

        E = np.array([
            [G_ao / self.C_a],
            [G_eo / self.C_e],
            [0.0]
        ])

        H = np.array([
            [1.0, 0.0, 0.0]
        ])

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

        I = np.eye(3)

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
