"""Stage T9 (PLAN_RANGWAHL.md): what does the rank selection measure?

Usage (from studies/parameter_tuning):
    python diagnostics/rank_measure.py check          checks before any run
    python diagnostics/rank_measure.py pilot          2000 iterations per n
    python diagnostics/rank_measure.py T9a|T9b [workers]

A read-only callback keeps the state before each update and repeats the
update and the rank selection of _adaptive_bug_step in numpy, with its own
generator (the solver and its random streams are not touched). About 60 to
120 evenly spaced generations per run are evaluated. Output:
csv_data/results/T9/<stage>_runs.csv and <stage>_points.csv.

Shadow matrices N_b: what random selection would accumulate from the same
steps. Per generation the weights are assigned to the steps by a random
permutation, each shadow has its own evolution path p_b:
    N_b <- (1 - c) N_b + c_1 p_b p_b^T + c_mu sum_i w_pi(i) y_i y_i^T.
The noise is N_b minus the mean over b. c = c_1 + c_mu is the effective
forgetting rate: the kernel decays with d < c, but the negative weights
remove the rest on average (E[y y^T] = C); in a shadow that part does not
act on N_b, so it has to be put into the decay.
"""

import os
import sys

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from run_tune import KEYS, _fresh, keep_awake  # noqa: E402
from study_tune import (  # noqa: E402
    NDIM, T3_N, run_single, t8_fixed, t8_rule)

CSV = HERE / 'csv_data' / 'results' / 'T9'
N_SHADOW = 8
N_FLIP = 32            # as the library
MAX_POINTS = 120       # thinned to every second point when reached
BLOCK = 20             # generations per shadow update (one matrix product)


def eig_abs(m):
    return np.sort(np.abs(np.linalg.eigvalsh(0.5 * (m + m.T))))[::-1]


def off(m):
    return m - np.diag(np.diag(m))


def energy_rank(spectrum, tau, tol):
    x = np.maximum(spectrum - tau, 0.0) ** 2
    total = x.sum()
    if total <= 1e-15:
        return 1
    return int(np.argmax(np.cumsum(x) >= (1.0 - tol) * total)) + 1


class Shadows:
    """N_SHADOW random-selection matrices, updated in blocks."""

    def __init__(self, n, rng, count=N_SHADOW):
        self.rng, self.count = rng, count
        self.mats = np.zeros((count, n, n))
        self.path = np.zeros((count, n))
        self._clear()

    def _clear(self):
        self.rows, self.coef, self.paths = [], [], []
        self.age, self.pre = [], 1.0

    def add(self, steps, w, rates, mu_eff, h):
        """steps, w sorted as in the kernel; rates = (c_c, c_1, c_mu)."""
        cc, c1, cmu = rates
        keep = 1.0 - c1 - cmu
        wb = np.stack([w[self.rng.permutation(len(w))]
                       for _ in range(self.count)])
        self.path = ((1.0 - cc) * self.path
                     + h * np.sqrt(cc * (2.0 - cc) * mu_eff)
                     * (np.maximum(wb, 0.0) @ steps))
        self.age = [a * keep for a in self.age] + [1.0]
        self.pre *= keep
        self.rows.append(steps.copy())
        self.coef.append(cmu * wb)
        self.paths.append(np.sqrt(c1) * self.path)
        if len(self.rows) >= BLOCK:
            self.flush()

    def scale(self, factor):
        self.flush()
        self.mats *= factor
        self.path *= np.sqrt(factor)

    def flush(self):
        if not self.rows:
            return
        y, age = np.vstack(self.rows), np.array(self.age)
        coef = np.hstack([a * c for a, c in zip(age, self.coef)])
        paths = np.stack(self.paths)
        self.mats *= self.pre
        for b in range(self.count):
            self.mats[b] += (y.T * coef[b]) @ y
            self.mats[b] += (paths[:, b].T * age) @ paths[:, b]
        self._clear()

    def noise(self):
        """Deviations from the mean, corrected for the estimated mean."""
        self.flush()
        k = self.count
        return (self.mats - self.mats.mean(0)) * np.sqrt(k / (k - 1.0))


class RankMeasure:
    """Read-only callback, see module docstring."""

    def __init__(self, seed, every=20, shadows=True):
        self.rng = np.random.default_rng(90_000 + seed)
        self.every, self.points = every, []
        self.use_shadows, self.shadows = shadows, None
        self.max_err, self.agree = 0.0, []
        self.horizons = 0.0            # sum of c, in units of 1 / c

    def attach(self, s):
        assert s._update_interval == 1
        self.shadows = Shadows(s._number_of_variables, self.rng)
        self._keep(s)

    def _keep(self, s):
        self.old = dict(
            basis=s._basis, core=s._core.copy(), psi=s._psi.copy(),
            rates=(s._lr_cov, s._lr_rank_one, s._lr_rank_mu),
            weights=s._weights.ravel().copy(), streak=s._streak,
            rank=s.rank, total=s._rescale_total)

    def __call__(self, s):
        o = self.old
        k = s._rescale_total - o['total']
        path = s._path_cov / 2.0 ** k
        steps = s._steps[np.argsort(s._fitness)]
        upd = self._update_terms(s, o, steps)
        if self.use_shadows:
            self.shadows.add(steps, upd['w'], o['rates'], s._mu_eff,
                             upd['h'])
        self.horizons += o['rates'][1] + o['rates'][2]
        if s._opt_iter % self.every == 0:
            self.points.append(self._measure(s, o, steps, path, upd, k))
            if len(self.points) >= MAX_POINTS:
                self.every *= 2
                self.points = [p for p in self.points
                               if p['iteration'] % self.every == 0]
        if k and self.use_shadows:
            self.shadows.scale(4.0 ** k)
        self._keep(s)

    @staticmethod
    def _update_terms(s, o, steps):
        """Rescaled weights and decay rate, as in the kernel."""
        n = steps.shape[1]
        w, u, core, psi = o['weights'].copy(), o['basis'], o['core'], o['psi']
        neg = w < 0
        if neg.any():
            inv = 1.0 / np.maximum(psi, 1e-15)
            y = steps[neg]
            wood = np.diag(1.0 / np.maximum(core, 1e-15)) + (u.T * inv) @ u
            rhs = u.T @ (inv[:, None] * y.T)
            q = ((y ** 2 * inv).sum(1)
                 - (rhs * np.linalg.solve(wood, rhs)).sum(0))
            w[neg] *= np.minimum(1.0, n / (np.maximum(q, 0.0) + 1e-15))
        lr_cov, c1, cmu = o['rates']
        ps = np.linalg.norm(s._path_sigma) / np.sqrt(max(
            1.0 - (1.0 - s._lr_sigma) ** (2.0 * s._opt_iter), 1e-15))
        h = float(ps < (1.4 + 2.0 / (n + 1.0)) * s._expected_path_length)
        return {'w': w, 'h': h, 'decay': c1 + cmu * w.sum()
                - (1.0 - h) * c1 * lr_cov * (2.0 - lr_cov)}

    def _measure(self, s, o, steps, path, upd, k):
        u, core, psi, w = o['basis'], o['core'], o['psi'], upd['w']
        n, r = u.shape
        _, c1, cmu = o['rates']
        keep = 1.0 - upd['decay']
        delta = (c1 * path ** 2 + cmu * (w[:, None] * steps ** 2).sum(0)
                 + keep * ((u ** 2 * core).sum(1) + psi))
        ky = (c1 * np.outer(path, path @ u)
              + cmu * steps.T @ (w[:, None] * (steps @ u)) + keep * u * core)
        q, _ = np.linalg.qr(ky)
        n_aug = min(2 * r, n) - r
        exact = n_aug - 1 <= len(steps)
        if n_aug > 0:
            cand = np.vstack([path[None], steps[:max(n_aug - 1, 0)]])
            if len(cand) < n_aug:            # library: randn, other stream
                cand = np.vstack([cand, self.rng.standard_normal(
                    (n_aug - len(cand), n))])
            aug = cand.T
            for _ in range(3):
                aug = aug - q @ (q.T @ aug)
            uh = np.hstack([q, np.linalg.qr(aug)[0]])
        else:
            uh = q
        pa, ya = uh.T @ path, steps @ uh
        proj = uh.T @ u
        shat = (c1 * np.outer(pa, pa) + cmu * ya.T @ (w[:, None] * ya)
                + keep * (proj * core) @ proj.T)
        shat = 0.5 * (shat + shat.T)
        if exact and s._opt_iter > 1:
            self._compare(s, uh, shat, delta, k)

        tol = s._low_rank_energy_tolerance
        level = int(s._low_rank_bootstrap_quantile * (N_FLIP - 1))
        signs = self.rng.integers(0, 2, (N_FLIP, len(w))) * 2.0 - 1.0
        noise = self.shadows.noise()

        # Measure of the library: diagonal removed in the basis uh
        ev, vec = np.linalg.eigh((uh.T * delta) @ uh)
        b = (vec / np.sqrt(np.maximum(ev, 1e-15))) @ vec.T
        spec = eig_abs(off(b @ shat @ b))
        yb = ya @ b
        flips = np.sort([eig_abs(off(cmu * (yb.T * (e * w)) @ yb))[0]
                         for e in signs])
        ub = uh @ b
        acc = np.sort([eig_abs(off(ub.T @ m @ ub))[0]
                       for m in noise])
        # Part from unequal variances: whitening with the diagonal of B only
        bd = 1.0 / np.sqrt(np.diag((uh.T * delta) @ uh))
        spec_d = eig_abs(off(shat * np.outer(bd, bd)))

        # Same with the diagonal removed in the coordinates
        d = 1.0 / np.sqrt(np.maximum(delta, 1e-300))
        p, _ = np.linalg.qr(uh * d[:, None])
        lr = p.T @ ((uh * d[:, None]) @ shat @ (uh * d[:, None]).T)
        diag_lr = ((uh @ shat) * uh).sum(1) * d ** 2
        spec_c = eig_abs(lr @ p - (p.T * diag_lr) @ p)
        yd = steps * d
        yp = yd @ p

        def coord(e):
            m = cmu * (yp.T * (e * w)) @ yp
            v = cmu * ((e * w)[:, None] * yd ** 2).sum(0)
            return eig_abs(m - (p.T * v) @ p)[0]

        flips_c = np.sort([coord(e) for e in signs])
        pd_ = p * d[:, None]
        acc_c = np.sort([eig_abs(pd_.T @ m @ pd_ - (p.T * (
            np.diag(m) * d ** 2)) @ p)[0] for m in noise])
        # Largest noise direction in the whole space (the low-rank part
        # follows the leading directions, so this is the upper reference)
        acc_f = np.sort([eig_abs(off(m * np.outer(d, d)))[0]
                         for m in noise])

        rank = {'r_code': energy_rank(spec, flips[level], tol),
                'r_h1': energy_rank(spec, acc[-1], tol),
                'r_h2': energy_rank(spec_c, flips_c[level], tol),
                'r_h12': energy_rank(spec_c, acc_c[-1], tol),
                'r_h12f': energy_rank(spec_c, acc_f[-1], tol)}
        self._sign(s, o, rank['r_code'])
        e, ed = (spec ** 2).sum(), (spec_d ** 2).sum()
        c = c1 + cmu
        return {'iteration': s._opt_iter,
                'f_best': float(s._result['optimal_value']), 'rank': r,
                'c': c, 'd': upd['decay'], 'horizons': self.horizons,
                'spec1': spec[0], 'tau': flips[level],
                'tau_med': np.median(flips), 'acc_med': np.median(acc),
                'acc_max': acc[-1], 'V': 1.0 - ed / e if e > 0 else np.nan,
                'specc1': spec_c[0], 'tauc': flips_c[level],
                'tauc_med': np.median(flips_c),
                'accc_med': np.median(acc_c), 'accc_max': acc_c[-1],
                'accf_med': np.median(acc_f), 'accf_max': acc_f[-1],
                'lg_var': np.log10(delta.max() / max(delta.min(), 1e-300)),
                **rank}

    def _compare(self, s, uh, shat, delta, k):
        """Largest relative error of core and psi against the solver."""
        ev, vec = np.linalg.eigh(shat)
        ev, vec = np.maximum(ev[::-1], 0.0)[:s.rank], vec[:, ::-1][:, :s.rank]
        u = uh @ vec
        d = (u ** 2 * ev).sum(1)
        pos = d > 0
        a = min(1.0, (delta[pos] / (d[pos] + 1e-15)).min()) if pos.any() else 1
        core, psi = a * ev * 4.0 ** k, np.maximum(delta - a * d, 0) * 4.0 ** k
        err = max(np.abs(core - s._core).max() / max(s._core.max(), 1e-300),
                  np.abs((psi - s._psi) / (delta * 4.0 ** k)).max())
        self.max_err = max(self.max_err, float(err))

    def _sign(self, s, o, proposal):
        """Sign of proposal - rank against the pressure in the solver,
        read from the change of the streak (own flips, so not exact)."""
        p, q = o['streak'], s._streak
        if s.rank != o['rank']:
            true = np.sign(s.rank - o['rank'])
        elif q > p and q >= 1:
            true = 1
        elif q < p and q <= -1:
            true = -1
        else:
            true = 0
        proposal = min(proposal, s._number_of_variables)
        self.agree.append(true == np.sign(proposal - o['rank']))


# %% Runs

def tasks(stage):
    n = {'T9a': NDIM, 'T9b': T3_N}[stage]
    funcs = ['Ellipsoid', 'Rotated Ellipsoid']
    cfgs = [t8_fixed(stage, funcs, f, n)
            for f in ((1, 16, 64) if stage == 'T9a' else (16, 64))]
    if stage == 'T9b':
        cfgs.append(t8_rule(stage, funcs, 'A', n))
    seeds = (240, 241) if stage == 'T9a' else (240,)
    out = [(g, lab, kw, s0, f, n, seed) for g, lab, kw, s0, fs in cfgs
           for f in fs for seed in seeds]
    # Control: no correlation and equal variances; only settings whose runs
    # last well over 3 / c generations (n=300, f=16 reaches only 3.2)
    control = {'T9a': ('f=16', 'f=64'), 'T9b': ('f=64', 'Regel A')}[stage]
    out += [(g, lab, kw, s0, 'Sphere', n, seed) for g, lab, kw, s0, _ in cfgs
            if conf(lab) in control for seed in seeds]
    return out


def conf(label):
    return ('Regel A' if 'rule=A' in label
            else 'f=' + label.split(' f1u=')[1].split()[0])


def run(task):
    m = RankMeasure(task[6])
    row = {'conf': conf(task[1]), 'exception': ''}
    t0 = perf_counter()
    try:
        row.update(run_single(task, trace=False, callback=m))
    except Exception as exc:          # solver crash; keep the points
        row.update({'group': task[0], 'label': task[1], 'function': task[4],
                    'n': task[5], 'seed': task[6],
                    'exception': f'{type(exc).__name__}: {exc}'})
    row.update({'total_time': perf_counter() - t0, 'max_err': m.max_err,
                'agree': float(np.mean(m.agree)) if m.agree else np.nan})
    pts = [{'conf': row['conf'], 'function': task[4], 'n': task[5],
            'seed': task[6], **p} for p in m.points]
    return row, pts


def run_all(todo, workers, name):
    CSV.mkdir(parents=True, exist_ok=True)
    rows, pts, t0 = [], [], perf_counter()
    order = {'Rotated Ellipsoid': 0, 'Ellipsoid': 1}
    todo = sorted(todo, key=lambda t: order.get(t[4], 2))
    print(f'{name}: {len(todo)} runs, {workers} workers', flush=True)
    keep_awake(True)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run, t) for t in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                row, p = fut.result()
                rows.append(row)
                pts += p
                # rewritten after every run, so an abort loses little
                pd.DataFrame(rows).to_csv(CSV / f'{name}_runs.csv',
                                          index=False)
                pd.DataFrame(pts).to_csv(CSV / f'{name}_points.csv',
                                         index=False)
                print(f'[{i}/{len(todo)} {perf_counter() - t0:6.0f}s] '
                      f'n={row["n"]} {row["conf"]:8s} {row["function"]:18s} '
                      f's={row["seed"]} ok={row.get("success")} '
                      f'it={row.get("iterations")} '
                      f'r={row.get("mean_rank", np.nan):.1f} '
                      f'err={row["max_err"]:.1e} agree={row["agree"]:.2f} '
                      f't={row["total_time"]:.0f}s {row["exception"]}',
                      flush=True)
    finally:
        keep_awake(False)
    print(f'done in {perf_counter() - t0:.0f}s', flush=True)


# %% Checks

def check():
    ok = True

    def report(good, text):
        nonlocal ok
        ok &= bool(good)
        print(f'{"OK " if good else "BAD"} {text}', flush=True)

    # 1. bitwise unchanged runs, 2. reconstruction of the update
    cases = [(100, 16, 'Ellipsoid', None), (100, 16, 'Rotated Ellipsoid',
             3000), (100, 'A', 'Ellipsoid', None),
             (100, 1, 'Rotated Ellipsoid',
             3000), (100, 64, 'Sphere', None),
             (300, 64, 'Ellipsoid', 3000)]
    for n, f, fname, iters in cases:
        cfg = (t8_rule if f == 'A' else t8_fixed)(
            'check', [], *((f, n)))
        kw = dict(cfg[2])
        if iters:
            kw['maximum_iterations'] = iters
        task = ('check', cfg[1], kw, cfg[3], fname, n, 239)
        m = RankMeasure(239)
        a = run_single(task, trace=False)
        b = run_single(task, trace=False, callback=m)
        name = f'{fname}, n={n}, {conf(cfg[1])}'
        report(all(a[k] == b[k] for k in KEYS),
               f'{name}: run unchanged, {a["iterations"]} iterations, '
               f'max. rank {a["max_rank"]}')
        report(m.max_err < 1e-10,
               f'    core and psi reproduced, max. error {m.max_err:.1e}')
        report(np.mean(m.agree) > 0.8,
               f'    same sign of the rank pressure in '
               f'{np.mean(m.agree):.2f} of {len(m.agree)} generations')

    # 3. shadows (shared steps, permuted weights) against independent
    # random selection with fresh steps, elementwise; no formula involved
    rng = np.random.default_rng(1)
    for n, f in ((100, 16), (100, 64), (300, 64)):
        s = _fresh(None, n, 1)            # library rates and weights
        w, mu = np.sort(s._weights.ravel())[::-1], s._mu_eff
        cc, c1, cmu = s._lr_cov, f * s._lr_rank_one, f * s._lr_rank_mu
        c, lam, m = c1 + cmu, len(w), 40
        sh = Shadows(m, rng, N_SHADOW)
        q = 20_000                        # independent matrix entries
        ref, p1, p2 = np.zeros(q), np.zeros(q), np.zeros(q)
        e, k = np.maximum(w, 0), np.sqrt(cc * (2 - cc) * mu)
        for _ in range(int(5 / c)):
            sh.add(rng.standard_normal((lam, m)), w, (cc, c1, cmu), mu, 1.0)
            y1, y2 = rng.standard_normal((2, lam, q))
            p1, p2 = ((1 - cc) * p1 + k * e @ y1, (1 - cc) * p2 + k * e @ y2)
            ref = (1 - c) * ref + c1 * p1 * p2 + cmu * (w @ (y1 * y2))
        iu = np.triu_indices(m, 1)
        got, want = sh.noise()[:, iu[0], iu[1]].std(), ref.std()
        report(abs(got / want - 1) < 0.2,
               f'shadow noise n={n}, f={f}: {got:.3e}, independent '
               f'simulation {want:.3e}')
    print('CHECK OK' if ok else 'CHECK FAILED')
    return ok


def pilot():
    """2000 iterations per n with and without measurement (time only)."""
    todo = []
    for stage in ('T9a', 'T9b'):
        for t in tasks(stage):
            if t[6] == 240 and t[4] != 'Sphere':
                kw = {**t[2], 'maximum_iterations': 2000}
                todo.append(('pilot', t[1], kw, t[3], t[4], t[5], 238))
    run_all(todo, 5, 'pilot')


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'check':
        sys.exit(0 if check() else 1)
    if what == 'pilot':
        pilot()
    else:
        run_all(tasks(what), int(sys.argv[2]) if len(sys.argv) > 2 else 5,
                what)
