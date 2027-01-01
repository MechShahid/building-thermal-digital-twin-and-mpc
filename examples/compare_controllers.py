from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RESULTS = Path("results")

DT = 300.0

T_MIN = 20.5
T_MAX = 21.5

C_A = 2.0e6
C_E = 8.0e6


def calculate_metrics(df):

    T = df["T_indoor_next_C"].to_numpy()

    lower_violation = np.maximum(T_MIN - T, 0.0)
    upper_violation = np.maximum(T - T_MAX, 0.0)

    violation = lower_violation + upper_violation

    indoor_error = (
        df["T_indoor_est_C"] - df["T_indoor_C"]
    )

    envelope_error = (
        df["T_envelope_est_C"] - df["T_envelope_C"]
    )

    measurement_error = (
        df["T_measured_C"] - df["T_indoor_C"]
    )

    return {
        "Electrical energy (kWh)":
            df["E_electric_kWh"].sum(),

        "Electricity cost (EUR)":
            df["cost_EUR"].sum(),

        "Delivered heat (kWh)":
            df["Q_delivered_W"].sum() * DT / 3.6e6,

        "Mean indoor temperature (C)":
            T.mean(),

        "Minimum indoor temperature (C)":
            T.min(),

        "Maximum indoor temperature (C)":
            T.max(),

        "Time within comfort range (%)":
            100.0 * np.mean(violation == 0.0),

        "Comfort violation (K h)":
            violation.sum() * DT / 3600.0,

        "Maximum comfort violation (K)":
            violation.max(),

        "Measurement RMSE (K)":
            np.sqrt(np.mean(measurement_error**2)),

        "Indoor estimation RMSE (K)":
            np.sqrt(np.mean(indoor_error**2)),

        "Envelope estimation RMSE (K)":
            np.sqrt(np.mean(envelope_error**2)),

        "Peak electrical power (kW)":
            df["P_electric_W"].max() / 1000.0,

        "Final indoor temperature (C)":
            df["T_indoor_next_C"].iloc[-1],

        "Final envelope temperature (C)":
            df["T_envelope_next_C"].iloc[-1],
    }


def save_figure(name):

    plt.tight_layout()

    plt.savefig(
        RESULTS / name,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def main():

    thermostat = pd.read_csv(
        RESULTS / "closed_loop_thermostat.csv"
    )

    mpc = pd.read_csv(
        RESULTS / "closed_loop_mpc.csv"
    )

    # Performance summary
    summary = pd.DataFrame({
        "Thermostat": calculate_metrics(thermostat),
        "MPC": calculate_metrics(mpc),
    })

    summary.to_csv(
        RESULTS / "controller_comparison.csv"
    )

    print("\nCONTROLLER PERFORMANCE")
    print(summary.round(4).to_string())

    # Electricity and cost savings
    energy_base = thermostat["E_electric_kWh"].sum()
    energy_mpc = mpc["E_electric_kWh"].sum()

    cost_base = thermostat["cost_EUR"].sum()
    cost_mpc = mpc["cost_EUR"].sum()

    energy_saving = (
        100.0 * (energy_base - energy_mpc) / energy_base
    )

    cost_saving = (
        100.0 * (cost_base - cost_mpc) / cost_base
    )

    # Difference in final stored thermal energy
    delta_Ta = (
        thermostat["T_indoor_next_C"].iloc[-1]
        - mpc["T_indoor_next_C"].iloc[-1]
    )

    delta_Te = (
        thermostat["T_envelope_next_C"].iloc[-1]
        - mpc["T_envelope_next_C"].iloc[-1]
    )

    delta_E = (
        C_A * delta_Ta + C_E * delta_Te
    ) / 3.6e6

    print(f"\nElectrical energy saving: {energy_saving:.2f}%")
    print(f"Electricity cost saving: {cost_saving:.2f}%")

    print(
        "Final stored thermal energy difference "
        f"(Thermostat - MPC): {delta_E:.4f} kWh_th"
    )

    t = mpc["time_h"]
    t_end = t + DT / 3600.0

    # Figure 1: Thermal comfort
    plt.figure(figsize=(9, 4))

    plt.axhspan(
        T_MIN, T_MAX,
        color="green",
        alpha=0.10,
        label="Comfort range",
    )

    plt.plot(
        t_end,
        thermostat["T_indoor_next_C"],
        label="Thermostat",
        linewidth=1.2,
    )

    plt.plot(
        t_end,
        mpc["T_indoor_next_C"],
        label="MPC",
        linewidth=1.5,
    )

    plt.xlabel("Time (h)")
    plt.ylabel("Indoor temperature (°C)")
    plt.title("Indoor Temperature and Thermal Comfort")
    plt.legend()
    plt.grid(alpha=0.25)

    save_figure("demo_thermal_comfort.png")

    # Figure 2: Heating power and electricity price
    fig, ax1 = plt.subplots(figsize=(9, 4))

    ax1.step(
        t,
        thermostat["Q_delivered_W"] / 1000.0,
        where="post",
        label="Thermostat",
        alpha=0.7,
    )

    ax1.step(
        t,
        mpc["Q_delivered_W"] / 1000.0,
        where="post",
        label="MPC",
        linewidth=1.5,
    )

    ax1.set_xlabel("Time (h)")
    ax1.set_ylabel("Heating power (kW)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()

    ax2.step(
        t,
        mpc["price_EUR_kWh"],
        where="post",
        color="black",
        linestyle="--",
        alpha=0.6,
        label="Electricity price",
    )

    ax2.set_ylabel("Electricity price (EUR/kWh)")
    ax2.legend(loc="upper right")

    plt.title("Heating Schedule and Electricity Tariff")

    save_figure("demo_heating_schedule.png")

    # Figure 3: Kalman filter estimation
    fig, axes = plt.subplots(
        2, 1,
        figsize=(9, 6),
        sharex=True,
    )

    axes[0].plot(
        t,
        mpc["T_measured_C"],
        color="gray",
        alpha=0.4,
        label="Measurement",
    )

    axes[0].plot(
        t,
        mpc["T_indoor_C"],
        label="True indoor temperature",
    )

    axes[0].plot(
        t,
        mpc["T_indoor_est_C"],
        linestyle="--",
        label="Kalman estimate",
    )

    axes[0].set_ylabel("Indoor temperature (°C)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        t,
        mpc["T_envelope_C"],
        label="True envelope temperature",
    )

    axes[1].plot(
        t,
        mpc["T_envelope_est_C"],
        linestyle="--",
        label="Kalman estimate",
    )

    axes[1].set_xlabel("Time (h)")
    axes[1].set_ylabel("Envelope temperature (°C)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle("Kalman Filter State Estimation")

    save_figure("demo_kalman_estimation.png")

    # Figure 4: Cumulative energy and cost
    fig, axes = plt.subplots(
        2, 1,
        figsize=(9, 6),
        sharex=True,
    )

    for name, df in [
        ("Thermostat", thermostat),
        ("MPC", mpc),
    ]:

        axes[0].plot(
            t_end,
            df["E_electric_kWh"].cumsum(),
            label=name,
        )

        axes[1].plot(
            t_end,
            df["cost_EUR"].cumsum(),
            label=name,
        )

    axes[0].set_ylabel("Electrical energy (kWh)")
    axes[1].set_ylabel("Electricity cost (EUR)")
    axes[1].set_xlabel("Time (h)")

    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)

    fig.suptitle("Cumulative Electricity Energy and Cost")

    save_figure("demo_energy_cost.png")

    # Figure 5: Final performance comparison
    fig, axes = plt.subplots(
        1, 3,
        figsize=(10, 4),
    )

    names = ["Thermostat", "MPC"]

    metrics = [
        ("Electrical energy (kWh)", "Energy (kWh)"),
        ("Electricity cost (EUR)", "Cost (EUR)"),
        ("Comfort violation (K h)", "Violation (K h)"),
    ]

    for ax, (metric, ylabel) in zip(axes, metrics):

        values = summary.loc[metric, names]

        bars = ax.bar(
            names,
            values,
            color=["steelblue", "seagreen"],
        )

        ax.bar_label(bars, fmt="%.2f", padding=3)

        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values.max() * 1.2, 0.01))
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Thermostat vs Model Predictive Control")

    save_figure("demo_performance_comparison.png")

    print("\nAll comparison results and figures saved.")
    print(f"Results directory: {RESULTS.resolve()}")


if __name__ == "__main__":

    main()
