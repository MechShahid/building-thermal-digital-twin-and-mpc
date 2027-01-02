import pandas as pd
import matplotlib.pyplot as plt

from examples.run_review_comparison import (
    DATA_FILE,
    RESULTS_DIR,
)


CASES = {
    "thermostat_raw": "Raw thermostat",
    "thermostat_filtered": "Filtered thermostat",
    "mpc": "Original MPC",
    "mpc_margin": "MPC + margin",
    "mpc_margin_flat": "Flat-price MPC + margin",
}

COLORS = {
    "thermostat_raw": "#808080",
    "thermostat_filtered": "#4477AA",
    "mpc": "#EE7733",
    "mpc_margin": "#228833",
    "mpc_margin_flat": "#AA3377",
}

DATASET_LABEL = (
    "Illustrative heat pump dataset"
    if DATA_FILE.name == "illustrative_heat_pump.csv"
    else f"Performance dataset: {DATA_FILE.name}"
)


def plot_temperature_and_heating():

    selected = [
        "thermostat_filtered",
        "mpc_margin",
        "mpc_margin_flat",
    ]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(11, 8),
        sharex=True,
    )

    axes[0].axhspan(
        20.5, 21.5,
        color="green",
        alpha=0.08,
        label="Comfort range",
    )

    for name in selected:

        df = pd.read_csv(
            RESULTS_DIR / f"{name}.csv"
        )

        axes[0].plot(
            df["time_h"],
            df["T_indoor_C"],
            color=COLORS[name],
            label=CASES[name],
            linewidth=1.2,
        )

        axes[1].step(
            df["time_h"],
            df["Q_delivered_W"] / 1000.0,
            where="post",
            color=COLORS[name],
            label=CASES[name],
            linewidth=1.0,
            alpha=0.8,
        )

    axes[2].step(
        df["time_h"],
        df["price_EUR_kWh"],
        where="post",
        color="#444444",
        linewidth=1.5,
    )

    axes[0].set_ylabel("Indoor temperature (°C)")
    axes[1].set_ylabel("Heating power (kW)")
    axes[2].set_ylabel("Tariff (€/kWh)")
    axes[2].set_xlabel("Time (h)")

    axes[0].legend(
        loc="upper right",
        fontsize=8,
        ncol=2,
    )

    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_xlim(0, 48)

    fig.suptitle(
        "Residential Heating Control\n"
        + DATASET_LABEL
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "review_temperature_heating.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_performance():

    df = pd.read_csv(
        RESULTS_DIR / "comparison_summary.csv"
    )

    labels = [
        CASES[name] for name in df["Controller"]
    ]

    colors = [
        COLORS[name] for name in df["Controller"]
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 4.5),
        sharey=True,
    )

    metrics = [
        ("Cost_EUR", "Electricity cost (€)", "%.3f"),
        (
            "Time_in_comfort_percent",
            "Time within comfort band (%)",
            "%.1f"
        ),
        (
            "Comfort_violation_K_h",
            "Comfort violation (K·h)",
            "%.3f"
        ),
    ]

    for ax, (column, title, fmt) in zip(axes, metrics):

        values = df[column]

        bars = ax.barh(
            labels,
            values,
            color=colors,
        )

        ax.bar_label(
            bars,
            fmt=fmt,
            padding=4,
            fontsize=9,
        )

        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, max(values) * 1.17)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

    axes[0].invert_yaxis()

    fig.suptitle(
        "48-Hour Controller Comparison\n"
        + DATASET_LABEL
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "review_performance.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


if __name__ == "__main__":

    plot_temperature_and_heating()
    plot_performance()

    print(f"Figures saved in {RESULTS_DIR}/")
