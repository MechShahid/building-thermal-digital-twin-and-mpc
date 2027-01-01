from pathlib import Path

import numpy as np
import pandas as pd

from src.estimation.kalman_filter import LinearKalmanFilter


# --------------------------------------------------
# 1. Independent scalar analytical test
# --------------------------------------------------

Ad = np.array([[0.9]])
Bd = np.array([[0.1]])
Ed = np.array([[0.05]])
H = np.array([[1.0]])

Q = np.array([[0.04]])
R = np.array([[0.15]])

x0 = np.array([20.0])
P0 = np.array([[1.0]])

kf = LinearKalmanFilter(
    Ad, Bd, Ed, H,
    Q, R, x0, P0
)

# Prediction

x_pred, P_pred = kf.predict(
    u=10.0,
    d=5.0
)

# Measurement correction

x_updated, P_updated = kf.update(
    y=20.25
)


# --------------------------------------------------
# 2. Independently calculated reference values
# --------------------------------------------------

reference = {
    "Predicted state": 19.25,
    "Predicted covariance": 0.85,
    "Innovation": 1.0,
    "Innovation covariance": 1.0,
    "Kalman gain": 0.85,
    "Updated state": 20.10,
    "Updated covariance": 0.1275
}

numerical = {
    "Predicted state": x_pred[0],
    "Predicted covariance": P_pred[0, 0],
    "Innovation": kf.innovation[0],
    "Innovation covariance": kf.S[0, 0],
    "Kalman gain": kf.K[0, 0],
    "Updated state": x_updated[0],
    "Updated covariance": P_updated[0, 0]
}

tolerance = 1e-12

results = []

for name, expected in reference.items():

    calculated = numerical[name]

    error = abs(calculated - expected)

    passed = error <= tolerance

    results.append({
        "quantity": name,
        "analytical": expected,
        "numerical": calculated,
        "absolute_error": error,
        "tolerance": tolerance,
        "status": "PASSED" if passed else "FAILED"
    })


# --------------------------------------------------
# 3. Multistate analytical correction test
# --------------------------------------------------

Ad_multi = np.eye(2)

Bd_multi = np.zeros((2, 1))
Ed_multi = np.zeros((2, 1))

H_multi = np.array([[1.0, 0.0]])

Q_multi = np.zeros((2, 2))
R_multi = np.array([[1.0]])

x0_multi = np.array([20.0, 15.0])

P0_multi = np.array([
    [4.0, 2.0],
    [2.0, 3.0]
])

kf_multi = LinearKalmanFilter(
    Ad_multi,
    Bd_multi,
    Ed_multi,
    H_multi,
    Q_multi,
    R_multi,
    x0_multi,
    P0_multi
)

kf_multi.predict(u=0.0, d=0.0)

x_multi, P_multi = kf_multi.update(y=22.0)

expected_K = np.array([
    [0.8],
    [0.4]
])

expected_x = np.array([
    21.6,
    15.8
])

expected_P = np.array([
    [0.8, 0.4],
    [0.4, 2.2]
])

multi_checks = {
    "Multistate Kalman gain":
        np.max(np.abs(kf_multi.K - expected_K)),

    "Multistate corrected state":
        np.max(np.abs(x_multi - expected_x)),

    "Multistate corrected covariance":
        np.max(np.abs(P_multi - expected_P))
}

for name, error in multi_checks.items():

    results.append({
        "quantity": name,
        "analytical": 0.0,
        "numerical": error,
        "absolute_error": error,
        "tolerance": tolerance,
        "status": "PASSED" if error <= tolerance else "FAILED"
    })


# --------------------------------------------------
# 4. Repeated covariance verification
# --------------------------------------------------

Ad_test = np.array([
    [0.90, 0.08],
    [0.03, 0.95]
])

Q_test = np.diag([0.01, 0.02])

kf_cov = LinearKalmanFilter(
    Ad_test,
    Bd_multi,
    Ed_multi,
    H_multi,
    Q_test,
    R_multi,
    x0_multi,
    P0_multi
)

max_symmetry_error = 0.0

minimum_eigenvalue = np.inf

number_of_steps = 1000

for k in range(number_of_steps):

    _, P_prediction = kf_cov.predict(
        u=0.0,
        d=0.0
    )

    _, P_correction = kf_cov.update(
        y=20.0
    )

    for P in (P_prediction, P_correction):

        assert np.all(np.isfinite(P))

        symmetry_error = np.max(
            np.abs(P - P.T)
        )

        eigenvalues = np.linalg.eigvalsh(P)

        max_symmetry_error = max(
            max_symmetry_error,
            symmetry_error
        )

        minimum_eigenvalue = min(
            minimum_eigenvalue,
            np.min(eigenvalues)
        )

symmetry_passed = (
    max_symmetry_error <= tolerance
)

psd_passed = (
    minimum_eigenvalue >= -tolerance
)


# --------------------------------------------------
# 5. Invalid-input verification
# --------------------------------------------------

def expect_value_error(name, function):

    try:

        function()

    except ValueError:

        print(f"{name}: PASSED")

        return True

    print(f"{name}: FAILED")

    return False


invalid_tests = []

invalid_tests.append(
    expect_value_error(
        "Invalid state matrix dimensions",
        lambda: LinearKalmanFilter(
            np.eye(2),
            Bd, Ed, H,
            Q, R, x0, P0
        )
    )
)

invalid_tests.append(
    expect_value_error(
        "Negative process noise variance",
        lambda: LinearKalmanFilter(
            Ad, Bd, Ed, H,
            np.array([[-0.1]]),
            R, x0, P0
        )
    )
)

invalid_tests.append(
    expect_value_error(
        "Nonsymmetric covariance",
        lambda: LinearKalmanFilter(
            Ad_multi,
            Bd_multi,
            Ed_multi,
            H_multi,
            Q_multi,
            R_multi,
            x0_multi,
            np.array([
                [1.0, 0.5],
                [0.0, 1.0]
            ])
        )
    )
)

invalid_tests.append(
    expect_value_error(
        "Invalid control input dimensions",
        lambda: kf.predict(
            u=[1.0, 2.0],
            d=5.0
        )
    )
)

invalid_tests.append(
    expect_value_error(
        "Invalid measurement dimensions",
        lambda: kf.update(
            y=[20.0, 21.0]
        )
    )
)

invalid_tests.append(
    expect_value_error(
        "Nonfinite measurement",
        lambda: kf.update(
            y=np.nan
        )
    )
)

kf_singular = LinearKalmanFilter(
    Ad, Bd, Ed, H,
    np.zeros((1, 1)),
    np.zeros((1, 1)),
    x0,
    np.zeros((1, 1))
)

invalid_tests.append(
    expect_value_error(
        "Singular innovation covariance",
        lambda: kf_singular.update(y=20.0)
    )
)

invalid_inputs_passed = all(invalid_tests)


# --------------------------------------------------
# 6. Export verification results
# --------------------------------------------------

output_dir = Path("results")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

df = pd.DataFrame(results)

df.to_csv(
    output_dir / "kalman_filter_analytical_verification.csv",
    index=False
)

analytical_passed = (
    df["status"] == "PASSED"
).all()

summary = pd.DataFrame([
    {
        "test": "Analytical verification",
        "value": df["absolute_error"].max(),
        "status":
            "PASSED" if analytical_passed else "FAILED"
    },
    {
        "test": "Covariance symmetry",
        "value": max_symmetry_error,
        "status":
            "PASSED" if symmetry_passed else "FAILED"
    },
    {
        "test": "Covariance positive semidefiniteness",
        "value": minimum_eigenvalue,
        "status":
            "PASSED" if psd_passed else "FAILED"
    },
    {
        "test": "Invalid-input verification",
        "value": sum(invalid_tests),
        "status":
            "PASSED" if invalid_inputs_passed else "FAILED"
    }
])

summary.to_csv(
    output_dir / "kalman_filter_verification_summary.csv",
    index=False
)


# --------------------------------------------------
# 7. Final verification summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("KALMAN FILTER ANALYTICAL VERIFICATION")
print("=" * 70)

print(df.to_string(index=False))

print("\nMultistate corrected temperatures:")
print(x_multi)

print("\nMultistate corrected covariance:")
print(P_multi)

print("\nRepeated covariance verification:")

print(f"Number of steps: {number_of_steps}")

print(
    f"Maximum symmetry error: "
    f"{max_symmetry_error:.6e}"
)

print(
    f"Minimum covariance eigenvalue: "
    f"{minimum_eigenvalue:.6e}"
)

print("\nVERIFICATION SUMMARY")

print(summary.to_string(index=False))

assert analytical_passed
assert symmetry_passed
assert psd_passed
assert invalid_inputs_passed

print("\nAll Kalman filter implementation tests passed.")
