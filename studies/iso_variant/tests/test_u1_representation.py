"""U1 Representation (PLAN.md 2.1, 2.2, section 4).

C from the factors is symmetric positive definite; sampling has covariance
exactly C; C^(-1/2) v, v^T C^(-1) v and the extreme eigenvalues agree
with numpy.linalg.eigh. Criterion: relative error <= 1e-12.
"""

import numpy as np
import pytest

import dlr_variant_iso as iso
from seamaze.benchmarks import Rosenbrock
from iso_helpers import dense_c, make_iso, random_state, rel_err

TOL = 1e-12

# (n, r, lam_range, psi): includes lam < psi (short directions) and r = n
CASES = [
    (8, 1, (0.5, 4.0), 1.0),
    (8, 8, (0.5, 4.0), 1.0),
    (20, 5, (0.05, 30.0), 2.0),
    (20, 19, (0.05, 30.0), 0.3),
    (50, 10, (1e-1, 1e2), 5.0),
    (50, 50, (1e-1, 1e2), 5.0),
    ]


class FixedNormals:
    """Stand-in for the solver RNG that returns given standard normals."""

    def __init__(self, *arrays):
        self._arrays = list(arrays)

    def standard_normal(self, shape):
        out = self._arrays.pop(0)
        assert out.shape == tuple(shape), (out.shape, shape)
        return out


@pytest.mark.parametrize('n, r, lam_range, psi', CASES)
def test_sampling_covariance_is_c(n, r, lam_range, psi):
    """With z = unit vectors the steps Y satisfy Y^T Y = C exactly."""
    rng = np.random.default_rng(100 + n + r)
    solver = make_iso(n, r, number_of_individuals=r + n)
    basis, lam, psi = random_state(n, r, rng, lam_range, psi)
    solver._basis, solver._lam, solver._psi_iso = basis, lam, psi

    # rows 0..r-1 drive the basis part, rows r..r+n-1 the remainder
    z1 = np.zeros((r + n, r))
    z1[:r] = np.eye(r)
    z2 = np.zeros((r + n, n))
    z2[r:] = np.eye(n)
    solver._rng = FixedNormals(z1, z2)
    solver.ask()

    steps = solver._steps
    assert rel_err(steps.T @ steps, dense_c(basis, lam, psi)) <= TOL


@pytest.mark.parametrize('n, r, lam_range, psi', CASES)
def test_inverse_sqrt_and_quadratic_form(n, r, lam_range, psi):
    """C^(-1/2) v and v^T C^(-1) v against eigh / solve."""
    rng = np.random.default_rng(200 + n + r)
    basis, lam, psi = random_state(n, r, rng, lam_range, psi)
    c = dense_c(basis, lam, psi)

    evals, evecs = np.linalg.eigh(c)
    inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T

    for _ in range(5):
        v = rng.standard_normal(n)
        got = iso._iso_inverse_sqrt_product(v, basis, lam, psi)
        assert rel_err(got, inv_sqrt @ v) <= TOL
        assert rel_err(got @ got, v @ np.linalg.solve(c, v)) <= TOL


@pytest.mark.parametrize('n, r, lam_range, psi', CASES)
def test_spectrum_extremes(n, r, lam_range, psi):
    """Exact extreme eigenvalues and condition number against eigvalsh."""
    rng = np.random.default_rng(300 + n + r)
    basis, lam, psi = random_state(n, r, rng, lam_range, psi)
    evals = np.linalg.eigvalsh(dense_c(basis, lam, psi))

    max_eval, min_eval = iso._iso_spectrum_extremes(lam, psi, n)
    assert rel_err(max_eval, evals[-1]) <= TOL
    assert rel_err(min_eval, evals[0]) <= TOL
    assert rel_err(max_eval / min_eval, evals[-1] / evals[0]) <= TOL


@pytest.mark.parametrize('n, r', [(10, 1), (10, 4), (20, 6), (20, 20)])
def test_state_after_run_is_valid(n, r):
    """After 200 iterations on Rosenbrock: U^T U = I, lam > 0, psi > 0,
    C positive definite, no non-positive eigenvalue, no psi clamping."""
    problem = Rosenbrock(n)
    solver = make_iso(n, r, objective=problem.__call__,
                      maximum_iterations=200, tolerance=0.0,
                      sigma_threshold=0.0)
    solver.optimize(np.zeros(n))

    basis, lam, psi = solver._basis, solver._lam, solver._psi_iso
    assert basis.shape == (n, r)
    assert np.abs(basis.T @ basis - np.eye(r)).max() <= TOL
    assert (lam > 0.0).all() and psi > 0.0

    assert np.linalg.eigvalsh(dense_c(basis, lam, psi))[0] > 0.0
    assert solver._count_nonpos_eig == 0
    assert solver._count_psi_clamped == 0
