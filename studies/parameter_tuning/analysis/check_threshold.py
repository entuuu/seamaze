"""Isolated check before stage T10 (PLAN_RANGREGEL.md, section 3): the noise
threshold for the accumulated covariance as a formula, against (1) a
simulation of random selection and (2) the shadow matrices of stage T9.
No solver runs.

Model: whitened steps z ~ N(0, I_n), weights independent of the steps.
    N = sum_k e^(-c k) (c_1 p_k p_k^T + c_mu sum_i w_i z_ik z_ik^T)
      = sum_j a_j g_j g_j^T,   g_j ~ N(0, I_n) independent.
Upper edge of the spectrum (large n) minus the mean of the diagonal:
    tau = min_{0 < x < 1 / a_max} [n / x + sum_j a_j / (1 - a_j x)]
          - sum_j a_j.
Rank-mu part: a = c_mu w_i e^(-c s), the sum over s becomes an integral:
    -sum_i log(1 - x c_mu w_i) / (c x).
Path part: p is stationary with correlation e^(-g |s - s'|), g = -log(1 -
c_c). The a_j are the eigenvalues of c_1 e^(-c (s + s') / 2 - g |s - s'|)
on s, s' > 0: a_j = k / b_j^2 with k = 8 g c_1 / c^2, nu = 2 g / c and b_j
the zeros of J_(nu - 1), so
    sum_j a_j / (1 - a_j x) = k J_nu(y) / (2 y J_(nu - 1)(y)), y^2 = k x.
Writes results/T10/T10_threshold.txt.
"""

import os
import sys

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '4')

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from run_tune import _fresh  # noqa: E402

OUT = HERE / 'results' / 'T10' / 'T10_threshold.txt'


def ratio(nu, y, terms=400):
    """J_nu(y) / J_(nu - 1)(y) by its continued fraction (backward);
    positive for 0 < y < first zero of J_(nu - 1)."""
    r = 0.0
    for k in range(terms + int(y), -1, -1):
        r = y / ((2.0 * (nu + k) - y * r) or 1e-300)
    return r


def first_zero(nu):
    """First zero of J_(nu - 1): largest y with a positive ratio below."""
    lo, hi = 1e-9, nu + 10.0 + 5.0 * nu ** (1 / 3)
    for y in np.linspace(lo, hi, 4000)[1:]:
        if ratio(nu, y) < 0:
            hi = y
            break
        lo = y
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ratio(nu, mid) > 0 else (lo, mid)
    return lo


def threshold(n, cc, c1, cmu, w):
    c, g = c1 + cmu, -np.log1p(-cc)
    nu, k = 2.0 * g / c, 8.0 * g * c1 / c ** 2
    x_max = min(first_zero(nu) ** 2 / k, 1.0 / (cmu * w.max()))

    def edge(x):
        y = np.sqrt(k * x)
        return (n / x + k * ratio(nu, y) / (2.0 * y)
                - np.log1p(-x * cmu * w).sum() / (c * x))

    res = minimize_scalar(edge, bounds=(1e-6 * x_max, x_max * (1 - 1e-9)),
                          method='bounded',
                          options={'xatol': 1e-10 * x_max})
    return res.fun - (c1 + cmu * w.sum()) / c


def simulate(n, cc, c1, cmu, w, mu_eff, seed, horizons=8.0, points=25):
    """Largest |eigenvalue| of the off-diagonal part, after 4 horizons."""
    rng = np.random.default_rng(seed)
    c, lam = c1 + cmu, len(w)
    total, block = int(horizons / c), max(int(4.0 / c / points), 1)
    mat, p, out, gen = np.zeros((n, n)), np.zeros(n), [], 0
    p = rng.standard_normal(n)
    wp = np.maximum(w, 0.0)
    while gen < total:
        rows, coef = [], []
        for j in range(block):
            z = rng.standard_normal((lam, n))
            p = (1 - cc) * p + np.sqrt(cc * (2 - cc) * mu_eff) * (wp @ z)
            age = (1 - c) ** (block - 1 - j)
            rows += [z, p[None]]
            coef += [cmu * w * age, [c1 * age]]
        y, a = np.vstack(rows), np.concatenate(coef)
        mat = (1 - c) ** block * mat + (y.T * a) @ y
        gen += block
        if gen * c > 4.0:
            m = mat - np.diag(np.diag(mat))
            out.append(np.abs(np.linalg.eigvalsh(m)[[0, -1]]).max())
    return np.array(out)


def rates(n, rule, r, f=1.0):
    s = _fresh(rule, n, r)
    w = s._weights.ravel().copy()
    if rule is None:
        s = type(s)(number_of_variables=n, objective=lambda x: 0.0,
                    initial_sigma=1.0, low_rank_init_dimension=r,
                    number_of_individuals=len(w), interval_kappa=0.0,
                    lr_one_u=f, lr_mu_u=f, min_log_level='critical')
        w = s._weights.ravel().copy()
    return (s._lr_cov, s._lr_rank_one, s._lr_rank_mu), w, s._mu_eff


def main():
    out = ['Schwelle fuer das angesammelte Rauschen: Formel gegen '
           'Simulation und T9', '',
           '(1) Zufaellige Selektion, gewichtete Schritte N(0, I), groesster '
           '|Eigenwert| ohne Diagonale',
           f'{"Fall":26s}{"c":>9s}{"c_c/c":>8s}{"c n":>7s}{"Formel":>9s}'
           f'{"Sim. Med.":>10s}{"q95":>8s}{"Formel/Med.":>12s}']
    for n, rule, r, f in ((100, None, 1, 16), (100, None, 1, 64),
                          (300, None, 1, 16), (300, None, 1, 64),
                          (300, 'A', 1, 1), (300, 'A', 5, 1),
                          (1000, 'A', 1, 1), (1000, 'A', 5, 1)):
        (cc, c1, cmu), w, mu_eff = rates(n, rule, r, f)
        tau, c = threshold(n, cc, c1, cmu, w), c1 + cmu
        sim = np.concatenate([simulate(n, cc, c1, cmu, w, mu_eff, s)
                              for s in range(2 if n == 1000 else 4)])
        name = f'n={n} ' + (f'Regel A r={r}' if rule else f'Faktor {f}')
        out.append(f'{name:26s}{c:9.5f}{cc / c:8.2f}{c * n:7.2f}{tau:9.2f}'
                   f'{np.median(sim):10.2f}{np.quantile(sim, .95):8.2f}'
                   f'{tau / np.median(sim):12.2f}')
        print(out[-1], flush=True)

    out += ['', '(2) T9: Schattenmatrizen (Median von 8, ganzer Raum) aus '
            'echten Laeufen, ab 3 Zeitraeumen; Verhaeltnis T9 / Formel',
            f'{"Fall":44s}{"Median":>8s}{"q10":>7s}{"q90":>7s}']
    pts = pd.concat([pd.read_csv(HERE / 'csv_data' / 'results' / 'T9'
                                 / f'{s}_points.csv')
                     for s in ('T9a', 'T9b')])
    pts, cache = pts[pts.horizons >= 3].copy(), {}
    for i, (n, conf, r) in enumerate(zip(pts.n, pts.conf, pts['rank'])):
        key = (n, conf, r if conf == 'Regel A' else 1)
        if key not in cache:
            rule = 'A' if conf == 'Regel A' else None
            f = 1.0 if rule else float(conf[2:])
            (cc, c1, cmu), w, _ = rates(n, rule, int(key[2]), f)
            cache[key] = threshold(n, cc, c1, cmu, w), c1 + cmu
    pts['tau'], pts['c_f'] = zip(*[
        cache[n, c, r if c == 'Regel A' else 1]
        for n, c, r in zip(pts.n, pts.conf, pts['rank'])])
    assert np.allclose(pts.c, pts.c_f), 'rates differ from the runs'
    pts['q'] = pts.accf_med / pts.tau
    late = pts.iteration >= 0.75 * pts.groupby(
        ['n', 'conf', 'function', 'seed']).iteration.transform('max')
    for lab, d in (('ganzer Lauf', pts), ('letztes Viertel', pts[late])):
        for key, g in d.groupby(['function', 'n', 'conf']):
            name = f'{key[0]}, n={key[1]}, {key[2]}, {lab}'
            out.append(f'{name:44s}{g.q.median():8.2f}{g.q.quantile(.1):7.2f}'
                       f'{g.q.quantile(.9):7.2f}')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
