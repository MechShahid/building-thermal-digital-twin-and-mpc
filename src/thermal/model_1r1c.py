"""Physics-based 1R1C building thermal model."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ThermalParameters:
    R: float  # Thermal resistance [K/W]
    C: float  # Thermal capacitance [J/K]

    def __post_init__(self):
        if not np.isfinite(self.R) or self.R <= 0:
            raise ValueError("R must be positive and finite.")

        if not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("C must be positive and finite.")


class ThermalModel1R1C:

    def __init__(self, parameters):
        self.R = parameters.R
        self.C = parameters.C

    @property
    def time_constant(self):
        return self.R * self.C

    def heat_loss(self, T_indoor, T_outdoor):
        return (T_indoor - T_outdoor) / self.R

    def steady_state(self, T_outdoor, Q_heating):
        return T_outdoor + self.R * Q_heating

    def derivative(self, T_indoor, T_outdoor, Q_heating):
        Q_loss = self.heat_loss(T_indoor, T_outdoor)

        return (Q_heating - Q_loss) / self.C

    def analytical_solution(
        self, t, T_initial, T_outdoor, Q_heating
    ):
        T_ss = self.steady_state(T_outdoor, Q_heating)

        return T_ss + (T_initial - T_ss) * np.exp(
            -np.asarray(t) / self.time_constant
        )

    def state_space(self):
        A = np.array([[-1.0 / (self.R * self.C)]])
        B = np.array([[1.0 / self.C]])
        E = np.array([[1.0 / (self.R * self.C)]])
        H = np.array([[1.0]])

        return A, B, E, H

    def step_euler(
        self, T_indoor, T_outdoor, Q_heating, dt
    ):
        return T_indoor + dt * self.derivative(
            T_indoor, T_outdoor, Q_heating
        )

    def step_crank_nicolson(
        self, T_indoor, T_outdoor, Q_heating, dt
    ):
        alpha = dt / (2.0 * self.time_constant)

        source = (dt / self.C) * (
            Q_heating + T_outdoor / self.R
        )

        return (
            (1.0 - alpha) * T_indoor + source
        ) / (1.0 + alpha)

    def step_exact(
        self, T_indoor, T_outdoor, Q_heating, dt
    ):
        decay = np.exp(-dt / self.time_constant)

        T_ss = self.steady_state(
            T_outdoor, Q_heating
        )

        return decay * T_indoor + (1.0 - decay) * T_ss
