"""Numerical checks of the theory section of ISO_UEBERBLICK.tex.

Usage (from studies/iso_variant): python betreuer/check_theory.py
Output: console and betreuer/check_theory.txt. No optimization runs; small
dense matrices only.

1 tangent space of the set {U L U^T + psi P_perp}: dimension, closed-form
  projection (Bonnabel, Lambert, Bach 2024, Prop. 2), and that the Frobenius
  and the Fisher metric at C give the same projection
2 KL distance of the best approximation = (n-r)/2 ln(AM/GM) of the
  discarded eigenvalues; the discarded block is contiguous
3 first-order consistency of one discrete update with the projected flow,
  for K-step A and B
4 with the old basis in the augmented space, both K-steps span the same space
5 ideal spectra of the benchmark functions: best split, KL, spread of the rest
"""
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LINES = []


def say(text=''):
    print(text)
    LINES.append(text)


def orth(a):
    return np.linalg.qr(a)[0]


def build(u, lam, psi):
    n = len(u)
    return u @ np.diag(lam) @ u.T + psi * (np.eye(n) - u @ u.T)


def project(u, h):
    """Closed-form projection of a symmetric h onto the tangent space."""
    n, r = u.shape
    pu = u @ u.T
    pp = np.eye(n) - pu
    return h - pp @ h @ pp + np.trace(pp @ h) / (n - r) * pp


def check_projection(rng):
    say('1 tangent space')
    n, r = 9, 3
    u = orth(rng.standard_normal((n, r)))
    lam, psi = np.array([20.0, 3.0, 0.05]), 1.0
    c = build(u, lam, psi)
    uu = orth(np.hstack([u, rng.standard_normal((n, n - r))]))[:, r:]
    uu = orth(uu - u @ (u.T @ uu))
    vecs = []
    for i in range(r):
        for j in range(i, r):
            e = np.zeros((r, r))
            e[i, j] = e[j, i] = 1
            vecs.append(u @ e @ u.T)
        for k in range(n - r):
            x = np.outer(uu[:, k], u[:, i]) * (lam[i] - psi)
            vecs.append(x + x.T)
    vecs.append(np.eye(n) - u @ u.T)
    basis = np.array([v.ravel() for v in vecs]).T
    say(f'  dimension {np.linalg.matrix_rank(basis)}, formula '
        f'{r * (n - r) + r * (r + 1) // 2 + 1}')
    h = rng.standard_normal((n, n))
    h = h + h.T
    ci = np.linalg.inv(c)
    for name, g in (('Frobenius', np.eye(n * n)), ('Fisher', np.kron(ci, ci))):
        x = np.linalg.solve(basis.T @ g @ basis, basis.T @ g @ h.ravel())
        p = (basis @ x).reshape(n, n)
        say(f'  {name}: deviation from the closed form '
            f'{np.abs(p - project(u, h)).max():.1e}')
    # counterexample: set U diag(s) U^T + diag(psi) of the library
    v = [w.ravel() for w in vecs[:-1]]
    psi_d = np.linspace(0.2, 3, n)
    s = np.array([20.0, 3.0, 0.5])
    v = []
    for i in range(r):
        for j in range(i, r):
            e = np.zeros((r, r))
            e[i, j] = e[j, i] = 1
            v.append((u @ e @ u.T).ravel())
        for k in range(n - r):
            x = np.outer(uu[:, k], u[:, i])
            v.append((x + x.T).ravel())
    v += [np.diag(np.eye(n)[i]).ravel() for i in range(n)]
    b = np.array(v).T
    ci = np.linalg.inv(u @ np.diag(s) @ u.T + np.diag(psi_d))
    ps = []
    for g in (np.eye(n * n), np.kron(ci, ci)):
        x = np.linalg.lstsq(b.T @ g @ b, b.T @ g @ h.ravel(), rcond=None)[0]
        ps.append(b @ x)
    say('  library set: Frobenius and Fisher projection differ by '
        f'{np.abs(ps[0] - ps[1]).max():.1e}')


def kl(target, c):
    n = len(c)
    return 0.5 * (np.trace(np.linalg.solve(c, target)) - n
                  + np.linalg.slogdet(c)[1] - np.linalg.slogdet(target)[1])


def gap(discarded):
    """(n-r)/2 ln(AM/GM) of the discarded eigenvalues."""
    d = np.asarray(discarded)
    return 0.5 * len(d) * (np.log(d.mean()) - np.log(d).mean())


def check_kl(rng):
    say('2 KL distance')
    n, r, worst, contiguous = 10, 3, 0.0, 0
    for _ in range(300):
        q = orth(rng.standard_normal((n, n)))
        th = np.sort(np.exp(rng.normal(0, 2, n)))[::-1]
        t = q @ np.diag(th) @ q.T
        res = []
        for keep in combinations(range(n), r):
            rest = [i for i in range(n) if i not in keep]
            res.append((gap(th[rest]), rest))
        best, rest = min(res)
        keep = [i for i in range(n) if i not in rest]
        worst = max(worst, abs(
            best - kl(t, build(q[:, keep], th[keep], th[rest].mean()))))
        contiguous += rest == list(range(rest[0], rest[0] + n - r))
    say(f'  formula against dense KL: max deviation {worst:.1e}')
    say(f'  best discarded block contiguous: {contiguous}/300')


def discrete_step(u, lam, psi, p, y, w, h, form, candidates=None):
    """One update C + h F, F = p p^T + Y^T W Y - C, of fixed rank r, with
    the augmentation of the library (path and steps, without the old U)."""
    n, r = u.shape
    c = build(u, lam, psi)
    cp = c + h * (np.outer(p, p) + y.T @ (w[:, None] * y) - c)
    psi0 = (1 - h) * psi
    k = cp @ u - (psi0 * u if form == 'B' else 0)
    cand = np.vstack([p, y])[:r + 1 if candidates is None else candidates].T
    uh = orth(np.hstack([orth(k), cand]))
    th, v = np.linalg.eigh(uh.T @ cp @ uh)
    sel = np.argsort(-np.abs(np.log(th / psi0)))[:r]
    un = uh @ v[:, sel]
    pp = np.eye(n) - un @ un.T
    return build(un, th[sel], np.trace(pp @ cp) / (n - r)), cp


def consistency(rng, hs, n=50, pop=17):
    lam, psi = np.array([100.0, 30.0, 0.1, 0.01]), 1.0
    r = len(lam)
    u = orth(rng.standard_normal((n, r)))
    c = build(u, lam, psi)
    half = np.linalg.cholesky(c)
    p = half @ rng.standard_normal(n)
    y = (half @ rng.standard_normal((n, pop))).T
    w = np.linspace(0.3, -0.15, pop)
    f = np.outer(p, p) + y.T @ (w[:, None] * y) - c
    pf = project(u, f)
    out = {}
    for form in 'AB':
        out[form] = [np.linalg.norm(
            (discrete_step(u, lam, psi, p, y, w, h, form)[0] - c) / h - pf)
            / np.linalg.norm(pf) for h in hs]
    return out


def median_consistency(hs, reps=50, seed=1):
    rng = np.random.default_rng(seed)
    res = [consistency(rng, hs) for _ in range(reps)]
    return {f: np.median([x[f] for x in res], axis=0) for f in 'AB'}


def check_consistency():
    say('3 one update against the projected flow, relative error of '
        '(C_new - C)/h (n=50, r=4, median of 50)')
    hs = np.array([1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    res = median_consistency(hs)
    say('  h      ' + ''.join(f'{h:>10.0e}' for h in hs))
    for form in 'AB':
        say(f'  form {form} ' + ''.join(f'{e:>10.1e}' for e in res[form]))


def check_rotation(rng):
    say('  rotation of the short direction in one K-step, relative to the '
        'first-order rotation of the eigenvector of C+ (n=50, h=1e-5)')
    ratio = {'A': [], 'B': []}
    n, h = 50, 1e-5
    lam, psi = np.array([100.0, 0.01]), 1.0
    for _ in range(200):
        u = orth(rng.standard_normal((n, 2)))
        c = build(u, lam, psi)
        y = (np.linalg.cholesky(c) @ rng.standard_normal((n, 17))).T
        w = np.linspace(0.3, -0.15, 17)
        cp = (1 - h) * c + h * y.T @ (w[:, None] * y)
        e, v = np.linalg.eigh(cp)
        true = v[:, 0] * np.sign(v[:, 0] @ u[:, 1])
        pp = np.eye(n) - u @ u.T
        t = pp @ true / (true @ u[:, 1])
        for form in 'AB':
            k = cp @ u[:, 1] - ((1 - h) * psi * u[:, 1] if form == 'B' else 0)
            d = pp @ k / (k @ u[:, 1])
            ratio[form].append(d @ t / (t @ t))
    for form in 'AB':
        say(f'  form {form}: median {np.median(ratio[form]):.3f}')
    say(f'  predicted for A: (lam - psi)/lam = {(0.01 - 1) / 0.01:.0f}')


def check_span(rng):
    say('4 span of (K, U): largest principal angle between form A and B')
    n, r = 30, 4
    u = orth(rng.standard_normal((n, r)))
    lam = np.array([100.0, 3.0, 0.1, 0.01])
    y = rng.standard_normal((n, 17))
    cp = 0.9 * build(u, lam, 1.0) + 0.1 * y @ y.T / 17
    qa = orth(np.hstack([cp @ u, u]))
    qb = orth(np.hstack([cp @ u - 0.9 * u, u]))
    say(f'  {np.linalg.norm(qa - qb @ (qb.T @ qa), 2):.1e}')


def spectra(n=100):
    """Ideal covariance (inverse Hessian, largest value 1), descending."""
    tri = np.tril(np.ones((n, n)))
    rot = np.sort(1 / np.linalg.eigvalsh(tri.T @ tri))[::-1]
    return {
        'Bent-Cigar': np.r_[1.0, np.full(n - 1, 1e-6)],
        'Discus': np.r_[np.ones(n - 1), 1e-6],
        'Ellipsoid': 10.0 ** (-6 * np.arange(n) / (n - 1)),
        'Rotated Ellipsoid': rot / rot[0]}


def best_split(th, r, only_long=False):
    """KL-best window: keep k longest and r-k shortest."""
    n = len(th)
    ks = [r] if only_long else range(r + 1)
    return min((gap(th[k:n - (r - k)]), k) for k in ks)


def check_spectra():
    say('5 ideal spectra, n = 100: KL of the best approximation, kept '
        'long/short, spread max/min of the rest')
    for name, th in spectra().items():
        for r in (1, 10, 37, 50):
            d, k = best_split(th, r)
            rest = th[k:100 - (r - k)]
            say(f'  {name:<18} r={r:<3} KL={d:9.3f}  long {k:>2} short '
                f'{r - k:>2}  spread {rest[0] / rest[-1]:10.1f}   '
                f'only longest: KL={best_split(th, r, True)[0]:9.3f}')


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    check_projection(rng)
    check_kl(rng)
    check_consistency()
    check_rotation(rng)
    check_span(rng)
    check_spectra()
    (HERE / 'check_theory.txt').write_text('\n'.join(LINES) + '\n',
                                           encoding='utf-8')
