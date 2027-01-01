import numpy as np


class LinearKalmanFilter:
    """
    Linear discrete-time Kalman filter for thermal
    state-space models.

    State equation:
        x[k+1] = Ad @ x[k] + Bd @ u[k] + Ed @ d[k] + w[k]

    Measurement equation:
        y[k] = H @ x[k] + v[k]
    """

    def __init__(self, Ad, Bd, Ed, H, Q, R, x0, P0):

        self.Ad = np.array(Ad, dtype=float)
        self.Bd = np.array(Bd, dtype=float)
        self.Ed = np.array(Ed, dtype=float)
        self.H = np.array(H, dtype=float)

        self.Q = np.array(Q, dtype=float)
        self.R = np.array(R, dtype=float)

        self.x = np.array(x0, dtype=float).reshape(-1)
        self.P = np.array(P0, dtype=float)

        self.n = self.x.size

        self._validate_dimensions()

        self.I = np.eye(self.n)

        self.innovation = None
        self.S = None
        self.K = None

    def _validate_dimensions(self):
        """
        Validate system dimensions and covariance matrices.
        """

        n = self.n

        if n == 0:
            raise ValueError("At least one state is required.")

        if self.Ad.shape != (n, n):
            raise ValueError("Invalid Ad dimensions.")

        if (
            self.Bd.ndim != 2
            or self.Bd.shape[0] != n
            or self.Bd.shape[1] == 0
        ):
            raise ValueError("Invalid Bd dimensions.")

        if (
            self.Ed.ndim != 2
            or self.Ed.shape[0] != n
            or self.Ed.shape[1] == 0
        ):
            raise ValueError("Invalid Ed dimensions.")

        if (
            self.H.ndim != 2
            or self.H.shape[1] != n
            or self.H.shape[0] == 0
        ):
            raise ValueError("Invalid H dimensions.")

        m = self.H.shape[0]

        if self.Q.shape != (n, n):
            raise ValueError("Invalid Q dimensions.")

        if self.R.shape != (m, m):
            raise ValueError("Invalid R dimensions.")

        if self.P.shape != (n, n):
            raise ValueError("Invalid P0 dimensions.")

        arrays = (
            self.Ad, self.Bd, self.Ed, self.H,
            self.Q, self.R, self.x, self.P
        )

        if not all(np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("All inputs must be finite.")

        for name, matrix in (
            ("Q", self.Q),
            ("R", self.R),
            ("P0", self.P)
        ):

            if not np.allclose(
                matrix, matrix.T,
                atol=1e-12, rtol=0.0
            ):
                raise ValueError(
                    f"{name} must be symmetric."
                )

            eigenvalues = np.linalg.eigvalsh(matrix)

            if np.min(eigenvalues) < -1e-12:
                raise ValueError(
                    f"{name} must be positive semidefinite."
                )

    def predict(self, u, d):
        """
        Predict the state and covariance.
        """

        u = np.asarray(u, dtype=float).reshape(-1)
        d = np.asarray(d, dtype=float).reshape(-1)

        if u.size != self.Bd.shape[1]:
            raise ValueError("Invalid control input dimensions.")

        if d.size != self.Ed.shape[1]:
            raise ValueError("Invalid disturbance dimensions.")

        if not np.all(np.isfinite(u)):
            raise ValueError("Control input must be finite.")

        if not np.all(np.isfinite(d)):
            raise ValueError("Disturbance must be finite.")

        # Equation 1: State prediction

        self.x = (
            self.Ad @ self.x
            + self.Bd @ u
            + self.Ed @ d
        )

        # Equation 2: Covariance prediction

        self.P = (
            self.Ad @ self.P @ self.Ad.T
            + self.Q
        )

        # Remove numerical asymmetry

        self.P = 0.5 * (self.P + self.P.T)

        return self.x.copy(), self.P.copy()

    def update(self, y):
        """
        Correct the predicted state using measurements.
        """

        y = np.asarray(y, dtype=float).reshape(-1)

        if y.size != self.H.shape[0]:
            raise ValueError("Invalid measurement dimensions.")

        if not np.all(np.isfinite(y)):
            raise ValueError("Measurements must be finite.")

        # Equation 3: Measurement innovation

        self.innovation = y - self.H @ self.x

        # Equation 4: Innovation covariance

        self.S = (
            self.H @ self.P @ self.H.T
            + self.R
        )

        self.S = 0.5 * (self.S + self.S.T)

        # Innovation covariance must be positive definite

        try:
            np.linalg.cholesky(self.S)

        except np.linalg.LinAlgError as error:
            raise ValueError(
                "Innovation covariance must be positive definite."
            ) from error

        # Equation 5: Kalman gain

        PHt = self.P @ self.H.T

        self.K = np.linalg.solve(
            self.S,
            PHt.T
        ).T

        # Equation 6: State correction

        self.x = (
            self.x
            + self.K @ self.innovation
        )

        # Equation 7: Joseph covariance correction

        IKH = self.I - self.K @ self.H

        self.P = (
            IKH @ self.P @ IKH.T
            + self.K @ self.R @ self.K.T
        )

        # Remove numerical asymmetry

        self.P = 0.5 * (self.P + self.P.T)

        return self.x.copy(), self.P.copy()
