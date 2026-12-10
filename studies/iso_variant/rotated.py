"""Rotated benchmarks f~(x) = f(R x) with a fixed orthogonal matrix R
(PLAN.md, section 3, item 3).

Note: seamaze.benchmarks.RotatedEllipsoid is no rotation but a general
linear transformation; invariance is tested with Rotated only.
"""

import numpy as np

from seamaze.benchmarks._benchmark_function import BenchmarkFunction


def haar_rotation(n, seed):
    """Haar-distributed orthogonal n x n matrix (det +1 or -1), fixed by seed.

    QR of a Gaussian matrix; the columns of Q are multiplied by the signs
    of the diagonal of the triangular factor, otherwise Q is not Haar
    (Householder QR fixes the signs).
    """
    gauss = np.random.default_rng(seed).standard_normal((n, n))
    q, upper = np.linalg.qr(gauss)
    return q * np.sign(np.diag(upper))


class Rotated(BenchmarkFunction):
    """f~(x) = f(R x). The bounds are those of f and are not rotated."""

    def __init__(self, function, rotation):
        rotation = np.array(rotation, dtype=float)
        n = function.ndim
        if rotation.shape != (n, n):
            raise ValueError(f'rotation must have shape ({n}, {n}), '
                             f'got {rotation.shape}')
        if np.abs(rotation.T @ rotation - np.eye(n)).max() > 1e-10:
            raise ValueError('rotation must be orthogonal')
        super().__init__(name=f'Rotated {function.name}', ndim=n,
                         bounds=function.bounds)
        self.function = function
        self.rotation = rotation

    def __call__(self, x):
        return self.function(self.rotation @ np.asarray(x))

    def gradient(self, x):
        return self.rotation.T @ self.function.gradient(
            self.rotation @ np.asarray(x))
