from pathlib import Path

import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.linalg import expm

from src.control.simulation import BuildingSimulation
from src.control.mpc import MPCController
from src.control.scenario import (
    outdoor_temperature,
    electricity_price,
)


from examples.run_review_comparison import DATA_FILE, RESULTS_DIR

RESULTS = RESULTS_DIR
DATA = DATA_FILE

DT = 60.0

CASES = [
    "thermostat_raw",
    "thermostat_filtered",
    "mpc",
    "mpc_margin",
    "mpc_margin_flat",
]

# Independent thermal parameters
R_ae = 0.002
R_eo = 0.003
C_a = 2.0e6
C_e = 8.0e6

A = np.array([
    [-1.0 / (R_ae * C_a),
      1.0 / (R_ae * C_a)],

    [1.0 / (R_ae * C_e),
     -(1.0 / R_ae + 1.0 / R_eo) / C_e],
])

B = np.array([1.0 / C_a, 0.0])
E = np.array([0.0, 1.0 / (R_eo * C_e)])


def independent_discretization(dt):

    M = np.zeros((4, 4))

    M[:2, :2] = A
    M[:2, 2] = B
    M[:2, 3] = E

    Md = expm(M * dt)

    return Md[:2, :2], Md[:2, 2], Md[:2, 3]


def thermal_energy_check(df):

    Ad, Bd, Ed = independent_discretization(DT)

    x = df[
        ["T_indoor_C", "T_envelope_C"]
    ].to_numpy()

    x_next = df[
        ["T_indoor_next_C", "T_envelope_next_C"]
    ].to_numpy()

    heat = df["Q_delivered_W"].to_numpy()
    outdoor = df["T_outdoor_C"].to_numpy()

    forcing = (
        heat[:, None] * B
        + outdoor[:, None] * E
    )

    predicted = (
        x @ Ad.T
        + heat[:, None] * Bd
        + outdoor[:, None] * Ed
    )

    state_error = np.max(
        np.abs(predicted - x_next)
    )

    # Exact integral of temperature over each interval.
    integral = np.linalg.solve(
        A,
        (predicted - x - DT * forcing).T,
    ).T

    heat_in = np.sum(heat) * DT

    heat_loss = np.sum(
        integral[:, 1] - outdoor * DT
    ) / R_eo

    stored = np.dot(
        np.array([C_a, C_e]),
        x_next[-1] - x[0],
    )

    residual = heat_in - heat_loss - stored

    relative_error = abs(residual) / max(
        abs(heat_in), 1.0
    )

    print(f"State prediction error: {state_error:.3e} K")
    print(f"Energy balance residual: {residual:.3e} J")
    print(f"Relative energy error: {relative_error:.3e}")

    return (
        state_error < 1e-8
        and relative_error < 1e-9
    )


def heat_pump_check(df, catalogue):

    data = catalogue[
        catalogue["T_supply_C"] == 35.0
    ].sort_values("T_outdoor_C")

    outdoor = df["T_outdoor_C"].to_numpy()

    COP = np.interp(
        outdoor,
        data["T_outdoor_C"],
        data["COP_nom"],
    )

    capacity = 1000.0 * np.interp(
        outdoor,
        data["T_outdoor_C"],
        data["Q_max_kW"],
    )

    requested = df["Q_requested_W"].to_numpy()

    delivered = np.clip(
        requested, 0.0, capacity
    )

    electrical_power = delivered / COP

    capacity_error = np.max(np.abs(
        delivered - df["Q_delivered_W"].to_numpy()
    ))

    power_error = np.max(np.abs(
        electrical_power
        - df["P_electric_W"].to_numpy()
    ))

    print(f"Delivered heat error: {capacity_error:.3e} W")
    print(f"Electrical power error: {power_error:.3e} W")

    return (
        capacity_error < 1e-7
        and power_error < 1e-7
    )


def kalman_check(df):

    Ad, Bd, Ed = independent_discretization(DT)

    # Same initial estimate as the Kalman filter.
    x = np.array([20.0, 17.0])

    open_loop = []

    for row in df.itertuples():

        open_loop.append(x.copy())

        x = (
            Ad @ x
            + Bd * row.Q_delivered_W
            + Ed * row.T_outdoor_C
        )

    open_loop = np.asarray(open_loop)

    truth = df[
        ["T_indoor_C", "T_envelope_C"]
    ].to_numpy()

    estimate = df[
        ["T_indoor_est_C", "T_envelope_est_C"]
    ].to_numpy()

    open_rmse = np.sqrt(
        np.mean((truth - open_loop)**2, axis=0)
    )

    kalman_rmse = np.sqrt(
        np.mean((truth - estimate)**2, axis=0)
    )

    print("Open-loop RMSE:", open_rmse)
    print("Kalman RMSE:   ", kalman_rmse)

    return bool(np.all(kalman_rmse < open_rmse))


def independent_mpc_check(df, catalogue):

    dt = 900.0
    N = 96

    simulation = BuildingSimulation(dt=DT)

    controller = MPCController(
        simulation,
        dt=dt,
        horizon=N,
        T_min=20.6,
    )

    x0 = df[
        ["T_indoor_est_C", "T_envelope_est_C"]
    ].iloc[0].to_numpy()

    time_s = 0.0

    controller.control(x0, time_s)

    original_objective = controller.problem.value

    # Independent condensed state-space formulation.
    Ad, Bd, Ed = independent_discretization(dt)

    times = time_s + np.arange(N) * dt

    outdoor = np.array([
        outdoor_temperature(t) for t in times
    ])

    prices = np.array([
        electricity_price(t) for t in times
    ])

    data = catalogue[
        catalogue["T_supply_C"] == 35.0
    ].sort_values("T_outdoor_C")

    COP = np.interp(
        outdoor,
        data["T_outdoor_C"],
        data["COP_nom"],
    )

    Q_max = np.minimum(
        5.0,
        np.interp(
            outdoor,
            data["T_outdoor_C"],
            data["Q_max_kW"],
        ),
    )

    base = x0.copy()
    influence = np.zeros((2, N))

    baseline = np.zeros(N)
    G = np.zeros((N, N))

    for k in range(N):

        base = Ad @ base + Ed * outdoor[k]

        influence = Ad @ influence
        influence[:, k] += 1000.0 * Bd

        baseline[k] = base[0]
        G[k] = influence[0]

    q = cp.Variable(N, nonneg=True)
    slack = cp.Variable(N, nonneg=True)

    temperature = baseline + G @ q

    cost_coeff = prices * dt / (3600.0 * COP)

    constraints = [
        q <= Q_max,
        temperature >= 20.6 - slack,
        temperature <= 21.5 + slack,
    ]

    objective = cp.Minimize(
        cost_coeff @ q
        + 10.0 * cp.sum_squares(slack)
    )

    problem = cp.Problem(
        objective,
        constraints,
    )

    problem.solve(
        solver=cp.OSQP,
        eps_abs=1e-8,
        eps_rel=1e-8,
        max_iter=100000,
    )

    if problem.status != cp.OPTIMAL:
        return False

    error = abs(
        original_objective - problem.value
    )

    relative_error = error / max(
        abs(problem.value), 1.0
    )

    print(f"Original objective:    {original_objective:.8f}")
    print(f"Independent objective: {problem.value:.8f}")
    print(f"Objective difference:  {error:.3e}")
    print(f"Relative difference:   {relative_error:.3e}")

    return relative_error < 5e-4


def main():

    catalogue = pd.read_csv(DATA)

    checks = []

    reference_time = None
    reference_noise = None

    for name in CASES:

        print(f"\n{'=' * 60}")
        print(name)
        print("=" * 60)

        df = pd.read_csv(
            RESULTS / f"{name}.csv"
        )

        assert len(df) == 2880
        assert np.isfinite(df.to_numpy()).all()

        time = df["time_h"].to_numpy()

        noise = (
            df["T_measured_C"].to_numpy()
            - df["T_indoor_C"].to_numpy()
        )

        if reference_time is None:

            reference_time = time
            reference_noise = noise

        else:

            assert np.allclose(time, reference_time)
            assert np.allclose(noise, reference_noise)

        tests = [
            ("Thermal energy balance",
             thermal_energy_check(df)),

            ("Heat pump performance",
             heat_pump_check(df, catalogue)),

            ("Kalman estimation",
             kalman_check(df)),
        ]

        for test, passed in tests:

            checks.append({
                "Controller": name,
                "Test": test,
                "Status": "PASS" if passed else "FAIL",
            })

    print("\nINDEPENDENT MPC OPTIMISATION")

    df = pd.read_csv(RESULTS / "mpc_margin.csv")

    passed = independent_mpc_check(df, catalogue)

    checks.append({
        "Controller": "mpc_margin",
        "Test": "Independent MPC formulation",
        "Status": "PASS" if passed else "FAIL",
    })

    summary = pd.DataFrame(checks)

    summary.to_csv(
        RESULTS / "independent_verification.csv",
        index=False,
    )

    print("\nVERIFICATION SUMMARY")
    print(summary.to_string(index=False))

    assert (summary["Status"] == "PASS").all(), (
        "One or more independent checks failed."
    )

    print("\nAll independent checks passed.")


if __name__ == "__main__":

    main()
