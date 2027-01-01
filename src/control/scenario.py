import numpy as np


def outdoor_temperature(time_s):

    hour = (time_s / 3600.0) % 24.0

    return 4.0 + 4.0 * np.cos(
        2.0 * np.pi * (hour - 15.0) / 24.0
    )


def electricity_price(time_s):

    hour = (time_s / 3600.0) % 24.0

    if hour < 6.0:
        return 0.15

    elif hour < 10.0:
        return 0.35

    elif hour < 16.0:
        return 0.20

    elif hour < 21.0:
        return 0.40

    else:
        return 0.15
