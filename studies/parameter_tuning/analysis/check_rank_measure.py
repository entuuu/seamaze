"""What does the rank selection of DLRCMAES measure? (PLAN_RANGWAHL.md)

Isolated reconstruction in numpy, no solver run, seconds. For a given state
C = U diag(s) U^T + diag(psi) and vanishing learning rates (no new update,
noise threshold 0) the candidate spectrum of _adaptive_bug_step
(_dlrcmaes.py, l. 1530-1560) is
    offdiag( B^(-1/2) S_hat B^(-1/2) ),  S_hat = Uh^T (U diag(s) U^T) Uh,
    B = Uh^T diag(delta) Uh,  delta = diag(C),
with the diagonal removed in the basis Uh = [U, augmentation]. It is
compared with the correlations in the coordinates,
    offdiag( D^(-1/2) C D^(-1/2) ),  D = diag(delta).
Writes results/T9/T9_rank_measure.txt.
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def code_spectrum(u, s, psi, rng):
    n, r = u.shape
    delta = (u ** 2 * s).sum(1) + psi
    aug = rng.standard_normal((n, r)) * np.sqrt(delta)[:, None]
    aug -= u @ (u.T @ aug)
    aug -= u @ (u.T @ aug)
    uh = np.hstack([u, np.linalg.qr(aug)[0]])
    p = uh.T @ u
    shat = (p * s) @ p.T
    w, v = np.linalg.eigh((uh.T * delta) @ uh)
    b = (v / np.sqrt(w)) @ v.T
    white = b @ shat @ b
    return np.sort(np.abs(np.linalg.eigvalsh(
        white - np.diag(np.diag(white)))))[::-1]


def coord_spectrum(u, s, psi):
    c = (u * s) @ u.T + np.diag(psi)
    d = np.sqrt(np.diag(c))
    corr = c / np.outer(d, d)
    return np.sort(np.abs(np.linalg.eigvalsh(corr - np.eye(len(d)))))[::-1]


def energy_rank(x, tol=0.01):
    e = np.cumsum(x ** 2)
    return 1 if e[-1] <= 1e-15 else int(np.argmax(e >= (1 - tol) * e[-1])) + 1


def main():
    n, rng, out = 100, np.random.default_rng(0), [__doc__, '']
    var = 10.0 ** (6 * np.arange(n) / (n - 1))
    cases = []
    # equal variances exactly: cosine / sine pairs have constant row norms
    x = 2 * np.pi * np.arange(n) / n
    q = np.stack([f(k * x) for k in (3, 7) for f in (np.cos, np.sin)], 1)
    q *= np.sqrt(2 / n)
    cases.append(('echte Struktur Rang 4, exakt gleiche Varianzen', q,
                  np.array([100.0, 100.0, 50.0, 50.0]), np.ones(n)))
    u1 = np.ones((n, 1)) / np.sqrt(n)
    cases.append(('echte Struktur Rang 1, exakt gleiche Varianzen', u1,
                  np.array([100.0]), np.ones(n)))
    # spread variances (Ellipsoid), weak random directions
    for r in (3, 10):
        z = rng.standard_normal((n, r)) * np.sqrt(var)[:, None]
        u, _ = np.linalg.qr(z)
        s = 0.05 * np.array([(u[:, j] ** 2 * var).sum() for j in range(r)])
        lr = (u ** 2 * s).sum(1)
        a = min(1.0, (var / lr).min())
        cases.append((f'Varianzen 1 bis 1e6, schwache Zufallsrichtungen r={r}',
                      u, a * s, var - a * lr))
    for name, u, s, psi in cases:
        a, b = code_spectrum(u, s, psi, rng), coord_spectrum(u, s, psi)
        out += [name, '  Code        (groesste 5): '
                + ' '.join(f'{x:9.2e}' for x in a[:5])
                + f'   Rang bei 99 %: {energy_rank(a)}',
                '  Koordinaten (groesste 5): '
                + ' '.join(f'{x:9.2e}' for x in b[:5])
                + f'   Rang bei 99 %: {energy_rank(b)}', '']
    text = '\n'.join(out)
    (HERE / 'results' / 'T9' / 'T9_rank_measure.txt').write_text(
        text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
