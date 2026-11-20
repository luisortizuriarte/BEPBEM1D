import numpy as np
import pytest
from bep_bem_offline.solvers import thomas_solver, solve_linear_system, gauss_jordan_solver


def test_thomas_solver():
    """Verify that the Thomas tridiagonal solver yields identical results to np.linalg.solve."""
    np.random.seed(42)
    N = 10

    # Generate a diagonally dominant tridiagonal matrix
    a_main = np.random.uniform(5.0, 10.0, N)
    a_lower = np.random.uniform(1.0, 2.0, N)
    a_lower[0] = 0.0  # unused
    a_upper = np.random.uniform(1.0, 2.0, N)
    a_upper[-1] = 0.0  # unused

    b = np.random.uniform(10.0, 20.0, N)

    x_custom = thomas_solver(a_lower, a_main, a_upper, b)

    A_dense = np.zeros((N, N))
    for i in range(N):
        A_dense[i, i] = a_main[i]
        if i > 0:
            A_dense[i, i - 1] = a_lower[i]
        if i < N - 1:
            A_dense[i, i + 1] = a_upper[i]

    x_numpy = np.linalg.solve(A_dense, b)
    assert np.allclose(x_custom, x_numpy)


def test_thomas_solver_single_layer():
    """Verify Thomas solver handles N=1 cleanly."""
    x = thomas_solver(np.array([0.0]), np.array([4.0]), np.array([0.0]), np.array([12.0]))
    assert np.allclose(x, np.array([3.0]))


def test_thomas_solver_singular_raises():
    """Verify Thomas solver raises ValueError on a zero-pivot singular tridiagonal matrix."""
    with pytest.raises(ValueError, match="Singular"):
        thomas_solver(
            np.array([0.0, 1.0, 1.0]),
            np.array([1.0, 1.0, 0.0]),
            np.array([1.0, 1.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )


def test_gauss_jordan_solver():
    """Verify that the Gauss-Jordan dense system solver matches LAPACK solve."""
    np.random.seed(42)
    N = 6
    A = np.random.uniform(1.0, 5.0, (N, N))
    for i in range(N):
        A[i, i] += sum(abs(A[i]))

    B = np.random.uniform(10.0, 50.0, N)

    X_gj = gauss_jordan_solver(A, B)
    X_numpy = solve_linear_system(A, B)

    assert np.allclose(X_gj, X_numpy)
