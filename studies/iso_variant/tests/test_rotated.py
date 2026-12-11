"""Benchmark wrapper Rotated and Haar rotations (PLAN.md 3, item 3)."""

import numpy as np
import pytest

from rotated import Rotated, haar_rotation
from seamaze.benchmarks import Ellipsoid, Rosenbrock


def test_haar_rotation_is_orthogonal_and_reproducible():
    q = haar_rotation(30, 5)
    assert np.abs(q.T @ q - np.eye(30)).max() <= 1e-14
    assert np.array_equal(q, haar_rotation(30, 5))
    assert not np.allclose(q, haar_rotation(30, 6))


def test_haar_sign_correction():
    """E[R_ij] = 0 and E[R_ij^2] = 1/n. Without the sign correction the
    diagonal of Q has a clearly negative mean."""
    n, m = 4, 4000
    samples = np.array([haar_rotation(n, s) for s in range(m)])
    tol = 5.0 / np.sqrt(m)
    assert np.abs(samples.mean(axis=0)).max() <= tol * np.sqrt(1 / n)
    assert np.abs((samples ** 2).mean(axis=0) - 1 / n).max() <= tol / n * 2


@pytest.mark.parametrize('benchmark, x_opt', [(Ellipsoid, 0.0),
                                              (Rosenbrock, 1.0)])
def test_values_optimum_gradient(benchmark, x_opt):
    n = 10
    base, rot = benchmark(n), haar_rotation(n, 3)
    f = Rotated(base, rot)
    x = np.random.default_rng(0).standard_normal(n)
    assert f(rot.T @ x) == pytest.approx(base(x), rel=1e-12)
    assert f(rot.T @ np.full(n, x_opt)) == pytest.approx(0.0, abs=1e-20)
    assert f.bounds is base.bounds

    h = 1e-6
    numeric = np.array([(f(x + h * e) - f(x - h * e)) / (2 * h)
                        for e in np.eye(n)])
    assert np.allclose(f.gradient(x), numeric, rtol=1e-5,
                       atol=1e-5 * np.abs(numeric).max())


def test_rejects_invalid_rotation():
    with pytest.raises(ValueError):
        Rotated(Ellipsoid(5), np.eye(4))
    with pytest.raises(ValueError):
        Rotated(Ellipsoid(5), 2.0 * np.eye(5))
