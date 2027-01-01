import numpy as np


def observability_matrix(A, H):
    """
    Construct the observability matrix of a linear system.
    """
    A = np.asarray(A, dtype=float)
    H = np.asarray(H, dtype=float)

    n = A.shape[0]

    blocks = []

    for i in range(n):
        blocks.append(H @ np.linalg.matrix_power(A, i))

    return np.vstack(blocks)


def controllability_matrix(A, B):
    """
    Construct the controllability matrix of a linear system.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    n = A.shape[0]

    blocks = []

    for i in range(n):
        blocks.append(np.linalg.matrix_power(A, i) @ B)

    return np.hstack(blocks)


def analyze_matrix(M):
    """
    Calculate matrix rank, singular values and condition number.
    """
    M = np.asarray(M, dtype=float)

    rank = np.linalg.matrix_rank(M)

    singular_values = np.linalg.svd(
        M, compute_uv=False
    )

    condition_number = np.linalg.cond(M)

    return {
        "rank": rank,
        "singular_values": singular_values,
        "condition_number": condition_number
    }


def analyze_system(A, B, H):
    """
    Analyze observability and controllability.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    H = np.asarray(H, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")

    n = A.shape[0]

    if n == 0:
        raise ValueError("System must contain at least one state.")

    if B.ndim != 2 or B.shape[0] != n or B.shape[1] == 0:
        raise ValueError("B must have n rows and at least one column.")

    if H.ndim != 2 or H.shape[1] != n or H.shape[0] == 0:
        raise ValueError("H must have n columns and at least one row.")

    if not all(np.all(np.isfinite(M)) for M in (A, B, H)):
        raise ValueError("Matrices must contain finite values.")

    O = observability_matrix(A, H)
    C = controllability_matrix(A, B)

    obs = analyze_matrix(O)
    ctrl = analyze_matrix(C)

    return {
        "number_of_states": n,
        "observability_matrix": O,
        "controllability_matrix": C,
        "observability_rank": obs["rank"],
        "controllability_rank": ctrl["rank"],
        "observability_singular_values": obs["singular_values"],
        "controllability_singular_values": ctrl["singular_values"],
        "observability_condition_number": obs["condition_number"],
        "controllability_condition_number": ctrl["condition_number"],
        "is_observable": obs["rank"] == n,
        "is_controllable": ctrl["rank"] == n
    }
