"""Quadratic form y^T C^-1 y, C = U diag(s) U^T + diag(psi): exact vs the
Woodbury variants of 9c36985 (old) and 0b77d7d (new). Formulas copied from
_adaptive_bug_step."""
import numpy as np


def quad(U, s, psi, y, new):
    ip = 1 / np.maximum(psi, 1e-15)
    W = np.diag(1 / np.maximum(s, 1e-15)) + U.T @ (ip[:, None] * U)
    rhs = U.T @ (ip * y)
    if new:
        W = 0.5 * (W + W.T)
        sc = max(np.abs(W).max(), 1e-15)
        W = W / sc + 1e-12 * np.eye(len(s))
        c = np.linalg.solve(W, rhs / sc)
    else:
        c = np.linalg.solve(W, rhs)
    return ip @ y**2 - rhs @ c


rng = np.random.default_rng(0)
n = 100
for r, nz in [(5, 5), (5, 4), (50, 18), (100, 18), (100, 100)]:
    U, _ = np.linalg.qr(rng.standard_normal((n, r)))
    s = np.zeros(r)
    s[:nz] = rng.uniform(1, 100, nz)
    psi = rng.uniform(0.5, 1.0, n)
    C = (U * s) @ U.T + np.diag(psi)
    y = np.linalg.cholesky(C) @ rng.standard_normal((n, 200))
    ex = np.einsum('ij,ij->j', y, np.linalg.solve(C, y))
    for name, new in (('old', False), ('new', True)):
        q = np.array([quad(U, s, psi, y[:, j], new) for j in range(200)])
        wex, w = np.minimum(1, n / ex), np.minimum(1, n / q)
        print(f'r={r:3d} nonzero core={nz:3d} {name}: median q/exact '
              f'{np.median(q / ex):9.3f}, mean weight factor exact '
              f'{wex.mean():.3f} -> {w.mean():.3f}')
