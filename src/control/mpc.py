import numpy as np
import cvxpy as cp

from src.control.scenario import (
    outdoor_temperature,
    electricity_price,
)


class MPCController:

    def __init__(
        self,
        simulation,
        dt=900.0,
        horizon=96,
        T_min=20.5,
        T_max=21.5,
        comfort_weight=10.0,
        Q_limit_W=5000.0,
        price_forecast=None,
    ):

        self.simulation = simulation
        self.dt = dt
        self.N = horizon
        self.Q_limit_W = Q_limit_W
        self.price_forecast = (
            electricity_price if price_forecast is None
            else price_forecast
        )

        Ad, Bd, Ed = (
            simulation.model.discrete_matrices(dt)
        )

        # Decision variables
        self.X = cp.Variable((2, self.N + 1))
        self.Q = cp.Variable(self.N, nonneg=True)
        self.slack = cp.Variable(self.N, nonneg=True)

        # Parameters updated at each control interval
        self.x0 = cp.Parameter(2)
        self.T_out = cp.Parameter(self.N)
        self.Q_max = cp.Parameter(self.N, nonneg=True)
        self.cost_coeff = cp.Parameter(
            self.N, nonneg=True
        )

        # Initial condition and heating capacity
        constraints = [
            self.X[:, 0] == self.x0,
            self.Q <= self.Q_max,
        ]

        # Building dynamics and comfort constraints
        for k in range(self.N):

            constraints += [
                self.X[:, k + 1]
                == Ad @ self.X[:, k]
                + Bd[:, 0] * 1000.0 * self.Q[k]
                + Ed[:, 0] * self.T_out[k],

                self.X[0, k + 1]
                >= T_min - self.slack[k],

                self.X[0, k + 1]
                <= T_max + self.slack[k],
            ]

        # Objective function
        energy_cost = self.cost_coeff @ self.Q

        comfort_penalty = (
            comfort_weight
            * cp.sum_squares(self.slack)
        )

        objective = cp.Minimize(
            energy_cost + comfort_penalty
        )

        self.problem = cp.Problem(
            objective,
            constraints,
        )

    def control(self, x_est, time_s):

        times = (
            time_s
            + np.arange(self.N) * self.dt
        )

        T_out = np.array([
            outdoor_temperature(t)
            for t in times
        ])

        prices = np.array([
            self.price_forecast(t)
            for t in times
        ])

        performance = [
            self.simulation.performance_map.evaluate(
                T,
                self.simulation.T_supply,
            )
            for T in T_out
        ]

        COP = np.array([
            p.COP_nom for p in performance
        ])

        Q_max = np.array([
            min(p.Q_max_W, self.Q_limit_W) / 1000.0
            for p in performance
        ])

        # Update optimization parameters
        self.x0.value = np.asarray(x_est)
        self.T_out.value = T_out
        self.Q_max.value = Q_max

        self.cost_coeff.value = (
            prices * self.dt / (3600.0 * COP)
        )

        # Solve optimization problem
        self.problem.solve(
            solver=cp.OSQP,
            warm_start=True,
        )

        if self.problem.status not in (
            cp.OPTIMAL,
            cp.OPTIMAL_INACCURATE,
        ):
            raise RuntimeError(
                f"MPC failed: {self.problem.status}"
            )

        # Apply only the first control action
        Q_first = np.clip(
            self.Q.value[0],
            0.0,
            Q_max[0],
        )

        return float(Q_first * 1000.0)
