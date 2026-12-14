"""U12 Sampling with one random vector, option sampling (PLAN.md 2.6 d,
section 4).

With sampling='one', ask() draws one z per sample (dimension n) and sets
y = C^(1/2) z. Checked with given z (no gradient, no bounds):
- the steps equal the dense symmetric root C^(1/2) times z;
- C^(-1/2) y = z per sample and for a weighted mean (kernel
  _iso_inverse_sqrt_product, as in _tell);
- with the rotation hook R, z is replaced by R^T z once (the hook acts on
  z only, not again on the basis coordinates);
- one draw per ask() with 'one', two with 'two'.
"""

import numpy as np
import pytest

import dlr_variant_iso as iso
from iso_helpers import dense_c, make_iso, random_state, rel_err
from rotated import haar_rotation


class GivenNormals:
    """RNG stand-in: returns the given arrays in turn, counts the draws."""

    def __init__(self, arrays):
        self._arrays = list(arrays)
        self.count = 0

    def standard_normal(self, shape):
        out = self._arrays[self.count]
        self.count += 1
        assert out.shape == tuple(shape)
        return out


def dense_root(c):
    evals, evecs = np.linalg.eigh(c)
    return (evecs * np.sqrt(evals)) @ evecs.T


@pytest.mark.parametrize('rotated', [False, True])
@pytest.mark.parametrize('n, r', [(12, 1), (12, 5), (12, 12)])
def test_one_vector_sampling(n, r, rotated):
    rng = np.random.default_rng(13_000 + 10 * r + rotated)
    rotation = haar_rotation(n, 3) if rotated else None
    solver = make_iso(n, r, sampling='one', rotation=rotation)
    basis, lam, psi = random_state(n, r, rng, (0.05, 20.0), 1.7)
    solver._basis, solver._lam, solver._psi_iso = basis, lam, psi

    raw = rng.standard_normal((solver._pop_size, n))
    solver._rng = GivenNormals([raw])
    solver.ask()
    assert solver._rng.count == 1

    # The hook acts once on z: rows z^T R, i.e. z -> R^T z
    z = raw @ rotation if rotated else raw
    steps = solver._steps
    assert rel_err(steps, z @ dense_root(dense_c(basis, lam, psi))) <= 1e-12

    for y_i, z_i in zip(steps, z):
        assert rel_err(iso._iso_inverse_sqrt_product(y_i, basis, lam, psi),
                       z_i) <= 1e-12
    weights = rng.standard_normal(solver._pop_size)
    assert rel_err(iso._iso_inverse_sqrt_product(weights @ steps, basis, lam,
                                                 psi), weights @ z) <= 1e-12


def test_two_vector_sampling_draws_twice():
    n, r = 12, 5
    rng = np.random.default_rng(13_100)
    solver = make_iso(n, r)
    pop = solver._pop_size
    solver._rng = GivenNormals([rng.standard_normal((pop, r)),
                                rng.standard_normal((pop, n))])
    solver.ask()
    assert solver._rng.count == 2
