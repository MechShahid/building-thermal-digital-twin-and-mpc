"""General state-space discretisation methods."""

import numpy as np
from scipy.linalg import expm


def discretize_zoh(A, B, E, dt):
    """
    Exact zero-order hold discretisation.

    Continuous system:
        dx/dt = A @ x + B @ u + E @ d

    Discrete system:
        x_next = Ad @ x + Bd @ u + Ed @ d

    Parameters
    ----------
    A : ndarray (n, n)
        Continuous state matrix.

    B : ndarray (n, m)
        Control input matrix.

    E : ndarray (n, p)
        Disturbance input matrix.

    dt : float
        Sampling interval in seconds.

    Returns
    -------
    Ad, Bd, Ed : ndarray
        Discrete state, control and disturbance matrices.
    """

    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    E = np.asarray(E, dtype=float)

    # Input validation
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")

    n = A.shape[0]

    if n == 0:
        raise ValueError("A must contain at least one state.")

    if B.ndim != 2 or B.shape[0] != n:
        raise ValueError("B must have n rows.")

    if E.ndim != 2 or E.shape[0] != n:
        raise ValueError("E must have n rows.")

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite.")

    if not all(
        np.all(np.isfinite(M)) for M in (A, B, E)
    ):
        raise ValueError("Matrices must contain finite values.")

    # Number of control inputs and disturbances
    m = B.shape[1]
    p = E.shape[1]

    # Construct augmented continuous matrix
    M = np.zeros((n + m + p, n + m + p))

    M[:n, :n] = A
    M[:n, n:n + m] = B
    M[:n, n + m:] = E

    # Exact matrix exponential
    Md = expm(M * dt)

    # Extract discrete matrices
    Ad = Md[:n, :n]
    Bd = Md[:n, n:n + m]
    Ed = Md[:n, n + m:]

    return Ad, Bd, Ed
