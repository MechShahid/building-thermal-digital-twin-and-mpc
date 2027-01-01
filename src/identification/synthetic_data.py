
import numpy as np
import pandas as pd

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


def create_reference_model(model_name):
    """Return a thermal model with known parameters."""

    if model_name == "1R1C":

        parameters = ThermalParameters(
            R=0.005,
            C=10e6,
        )

        model = ThermalModel1R1C(parameters)
        x0 = np.array([20.0])

    elif model_name == "2R2C":

        parameters = ThermalParameters2R2C(
            R_ae=0.002,
            R_eo=0.003,
            C_a=2e6,
            C_e=8e6,
        )

        model = ThermalModel2R2C(parameters)
        x0 = np.array([20.0, 15.0])

    elif model_name == "4R3C":

        parameters = ThermalParameters4R3C(
            R_ae=0.002,
            R_eo=0.003,
            R_ao=0.010,
            R_fa=0.001,
            C_a=2e6,
            C_e=8e6,
            C_f=5e6,
        )

        model = ThermalModel4R3C(parameters)
        x0 = np.array([20.0, 15.0, 25.0])

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model, parameters, x0


def generate_inputs(time_h, seed=42):
    """Generate outdoor temperature and heating inputs."""

    rng = np.random.default_rng(seed)

    # Daily and multiday outdoor temperature variation.
    T_outdoor = (
        5.0
        + 4.0 * np.sin(
            2.0 * np.pi * (time_h - 9.0) / 24.0
        )
        + 2.0 * np.sin(
            2.0 * np.pi * time_h / 120.0
        )
    )

    # Change heating power every two hours.
    block_index = np.floor(time_h / 2.0).astype(int)

    heating_levels = np.array([
        0.0,
        1000.0,
        2000.0,
        3000.0,
        4000.0,
        5000.0,
    ])

    block_power = rng.choice(
        heating_levels,
        size=block_index.max() + 1,
    )

    Q_heating = block_power[block_index]

    return T_outdoor, Q_heating


def generate_dataset(
    model_name,
    duration_days=21,
    dt=300.0,
    measurement_std=0.0,
    input_seed=42,
    noise_seed=2027,
):
    """Generate synthetic thermal identification data."""

    if duration_days <= 0 or dt <= 0:
        raise ValueError(
            "Duration and time step must be positive."
        )

    if measurement_std < 0:
        raise ValueError(
            "Measurement standard deviation must be nonnegative."
        )

    model, parameters, x0 = create_reference_model(
        model_name
    )

    A, B, E, H = model.state_space()

    Ad, Bd, Ed = discretize_zoh(A, B, E, dt)

    n_steps = int(
        round(duration_days * 86400.0 / dt)
    )

    time_s = np.arange(n_steps + 1) * dt
    time_h = time_s / 3600.0

    T_outdoor, Q_heating = generate_inputs(
        time_h,
        seed=input_seed,
    )

    # Allocate state history.
    X = np.zeros((n_steps + 1, len(x0)))
    X[0] = x0

    # Simulate the thermal model.
    for k in range(n_steps):

        X[k + 1] = (
            Ad @ X[k]
            + Bd[:, 0] * Q_heating[k]
            + Ed[:, 0] * T_outdoor[k]
        )

    # Calculate noise-free indoor temperature.
    T_indoor_true = (X @ H.T).ravel()

    # Add independent measurement noise.
    rng = np.random.default_rng(noise_seed)

    measurement_noise = rng.normal(
        loc=0.0,
        scale=measurement_std,
        size=n_steps + 1,
    )

    T_indoor_measured = (
        T_indoor_true + measurement_noise
    )

    data = pd.DataFrame({
        "time_s": time_s,
        "time_h": time_h,
        "T_outdoor": T_outdoor,
        "Q_heating_W": Q_heating,
        "T_indoor_true": T_indoor_true,
        "T_indoor_measured": T_indoor_measured,
    })

    if model_name in ("2R2C", "4R3C"):
        data["T_envelope_true"] = X[:, 1]

    if model_name == "4R3C":
        data["T_floor_true"] = X[:, 2]

    return data, parameters, x0


def split_dataset(data, training_days=14):
    """Chronologically split training and validation data."""

    split_time = training_days * 24.0

    training = data.loc[
        data["time_h"] <= split_time
    ].copy()

    validation = data.loc[
        data["time_h"] >= split_time
    ].copy()

    if len(training) < 2 or len(validation) < 2:
        raise ValueError(
            "Insufficient training or validation data."
        )

    return (
        training.reset_index(drop=True),
        validation.reset_index(drop=True),
    )
