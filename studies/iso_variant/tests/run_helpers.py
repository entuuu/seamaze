"""Run helpers for the step-3 tests (bitwise identity, U7)."""

import numpy as np
from numba import njit


@njit
def _seed_numba(seed):
    np.random.seed(seed)


def seed_all(seed):
    """Seed the global numpy and the numba generator (before EACH run)."""
    np.random.seed(seed)
    _seed_numba(seed)


class CoupledNormals:
    """Solver RNG whose basis coordinates do not depend on the signs of U.

    ask() draws z1 (m x r) and then z2 (m x n). qr and eigh fix the signs
    of the columns of U by conventions that are not rotation invariant, so
    the rotated run holds R^T U S with a sign matrix S. With independent
    z1 the steps U (sqrt(lam) * z1) then differ although C is the rotated
    one. Here z1 = U^T z for an extra n-dimensional Gaussian z (rotated
    like z2): still N(0, I_r) and independent of z2, but U diag(.) U^T z
    depends on C only.
    """

    def __init__(self, solver, seed, rotation=None):
        self._solver = solver
        self._rng = np.random.default_rng(seed)
        self._rotation = rotation
        self._basis_turn = True

    def standard_normal(self, shape):
        n = self._solver._number_of_variables
        out = self._rng.standard_normal((shape[0], n))
        if self._basis_turn:
            if self._rotation is not None:
                out = out @ self._rotation
            out = out @ self._solver._basis
        self._basis_turn = not self._basis_turn
        assert out.shape == tuple(shape)
        return out


def run_history(solver_cls, objective, x0, seed=1, coupled=False,
                prepare=None, **kwargs):
    """One unbounded run; returns (solver, history) with one row per
    iteration: best f of the generation, sigma, rank. prepare(solver) may
    set the start state."""
    kwargs.setdefault('maximum_iterations', 300)
    seed_all(seed)
    rows = []
    solver = solver_cls(
        x0.size, objective, tolerance=0.0, sigma_threshold=0.0,
        min_log_level='critical', random_state=seed,
        callback=lambda s: rows.append(
            (np.min(s._fitness), s._sigma, s.rank)),
        **kwargs)
    if prepare is not None:
        prepare(solver)
    if coupled:
        solver._rng = CoupledNormals(solver, seed, kwargs.get('rotation'))
    solver.optimize(x0)
    return solver, np.array(rows)
