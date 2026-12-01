"""Stage K (PLAN_KOVARIANZ.md): properties of the covariance matrix
C = U diag(S) U^T + diag(psi) of DLR-CMA-ES (and C = _cov of CMA-ES) during
real runs: symmetry, positive definiteness, conditioning, orthonormality
of U.

Usage (from studies/parameter_study):
    python diagnostics/cov_checks.py --selftest    checker on synthetic matrices
    python diagnostics/cov_checks.py --bitcheck    K0: runs with/without callback
    python diagnostics/cov_checks.py --smoke       K0: all K1 configs, n=20, seed 0
    python diagnostics/cov_checks.py --k1 [workers]   stage K1 (175 runs)
    python diagnostics/cov_checks.py --k2pilot        K2 timing pilot (seed 0)
    python diagnostics/cov_checks.py --k2 [workers]   stage K2 (stress tests)

Output of checked runs: one trace per run in csv_data/results/K/traces/
(one row per checked covariance update), one summary row per run in
csv_data/results/K/K.csv (K0 checks write to csv_data/results/K/K0/).

Callback rules (PLAN.md, section 3; CLAUDE.md, section 8.1): CovCheck only
reads solver attributes and does all linear algebra with numpy on copies.
It must never call solver methods or numba functions that draw random
numbers (_lanczos_spectrum_extremes uses randn in numba).

Update detection: tell() runs the update with the old _update_interval and
then refreshes the interval after a rank change, before the callback runs.
The test _opt_iter % _update_interval == 0 in the callback would therefore
miss exactly the rank-change updates. For DLR an update is detected by
identity instead: tell() assigns a new array to _basis in every update.
CMA-ES updates _basis in place, but its interval is fixed, so the modulo
test is exact there. Both counts are logged per run.
"""

import os
import sys

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent.parent      # studies/parameter_study
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from study import (NDIM, SMOOTH, cma, default_pop, dlr, n_seeds,  # noqa
                   run_single)

K_DIR = HERE / 'csv_data' / 'results' / 'K'
EPS = np.finfo(np.float64).eps

# %% Limits (PLAN_KOVARIANZ.md, section 3)

S1_MAX = 1e-14            # relative asymmetry
P4_REL = 1e-12            # psi_i <= P4_REL * mean(psi) counts as zero
C1_WARN = 1e14            # condition number warning
O1_OK, O1_WARN = 1e-12, 1e-8


def p2_min(n):
    """Relative definiteness limit n * eps (below: numerically only PSD)."""
    return n * EPS


def o1_level(o1):
    if o1 <= O1_OK:
        return 'ok'
    if o1 <= O1_WARN:
        return 'warn'
    return 'error'


# %% Known Hessian roots (PLAN_KOVARIANZ.md, section 5)

def hessian_root(fname, n):
    """Matrix B with f(x) = ||B x||^2 up to a constant, i.e. H ~ B^T B;
    None if the Hessian is not constant. cond(B C B^T) equals
    cond(H^(1/2) C H^(1/2)) (same spectrum)."""
    if fname == 'Sphere':
        return np.eye(n)
    if fname == 'Ellipsoid':
        return np.diag(np.sqrt(10.0 ** (6.0 * np.arange(n) / (n - 1.0))))
    if fname == 'Bent-Cigar':
        d = np.full(n, 1e3)
        d[0] = 1.0
        return np.diag(d)
    if fname == 'Discus':
        d = np.ones(n)
        d[0] = 1e3
        return np.diag(d)
    if fname == 'Rotated Ellipsoid':
        return np.tril(np.ones((n, n)))
    return None


# %% Checks on one state

def _eig_extremes(a):
    """Smallest and largest eigenvalue of the symmetric part of a."""
    ev = np.linalg.eigvalsh(0.5 * (a + a.T))
    return float(ev[0]), float(ev[-1])


def _cond(lmin, lmax):
    return lmax / lmin if lmin > 0.0 else float('inf')


def check_state(U, S, psi=None, H_sqrt=None, C=None):
    """All quantities of PLAN_KOVARIANZ.md, section 3, for one state.

    U, S       basis (n x r) and core eigenvalues (length r)
    psi        diagonal (length n) or None (CMA-ES)
    H_sqrt     B with H ~ B^T B (for C3) or None
    C          full covariance matrix (CMA-ES _cov, or a test matrix);
               default: C = (U * S) @ U.T + diag(psi)
    Inputs are not modified. O3 (rank change) is set by CovCheck.
    """
    U = np.array(U, dtype=np.float64)
    S = np.array(S, dtype=np.float64)
    n, r = U.shape
    if C is None:
        C = (U * S) @ U.T
        if psi is not None:
            C = C + np.diag(psi)
    else:
        C = np.array(C, dtype=np.float64)

    out = {'n': n, 'r': r}
    nrm = np.linalg.norm(C)
    out['S1'] = float(np.linalg.norm(C - C.T) / nrm) if nrm > 0 else 0.0

    Cs = 0.5 * (C + C.T)
    lmin, lmax = _eig_extremes(Cs)
    out['lam_min'] = lmin                          # P1
    out['lam_max'] = lmax
    out['P2'] = lmin / lmax if lmax > 0 else float('nan')
    try:
        np.linalg.cholesky(Cs)
        out['P3'] = 1
    except np.linalg.LinAlgError:
        out['P3'] = 0

    if psi is not None:
        psi = np.asarray(psi, dtype=np.float64)
        pmean = float(psi.mean())
        out['P4'] = int(np.sum(psi <= P4_REL * pmean))
        out['psi_min'] = float(psi.min())
        out['psi_mean'] = pmean
        # P6: Weyl, lam_min(C) >= min psi, up to eigvalsh rounding
        out['P6'] = int(lmin >= out['psi_min'] - n * EPS * lmax)
    else:
        out['P4'] = -1
        out['psi_min'] = out['psi_mean'] = float('nan')
        out['P6'] = -1
    out['P5'] = int(np.sum(S == 0.0))
    out['S_min'] = float(S.min()) if S.size else float('nan')
    out['S_max'] = float(S.max()) if S.size else float('nan')

    out['C1'] = _cond(lmin, lmax)
    if H_sqrt is not None:
        out['C3'] = _cond(*_eig_extremes(H_sqrt @ Cs @ H_sqrt.T))
    else:
        out['C3'] = float('nan')

    G = U.T @ U - np.eye(r)
    out['O1'] = float(np.abs(G).max()) if r else 0.0
    out['O2'] = float(np.linalg.norm(G))
    return out


def lanczos_extremes(U, S, psi, v0):
    """numpy replica of seamaze's _lanczos_spectrum_extremes (DLR-CMA-ES,
    used for the MAX_COND_NUM_EXCEEDED stop), same steps and clipping, but
    with the start vector v0 passed in instead of drawn from the numba
    generator (C2, PLAN_KOVARIANZ.md). Returns (max_eval, min_eval)."""
    dim = U.shape[0]
    k = min(dim, 20)
    alpha, beta = np.zeros(k), np.zeros(k)
    Q = np.zeros((dim, k))
    nv = np.linalg.norm(v0)
    if nv < 1e-15:
        return float(psi.max()), float(psi.min())
    Q[:, 0] = v0 / nv
    cur = k
    for i in range(k):
        q = Q[:, i]
        w = U @ (S * (U.T @ q)) + psi * q
        for p in range(2):                  # full reorthogonalization twice
            for j in range(i + 1):
                proj = Q[:, j] @ w
                w = w - proj * Q[:, j]
                if p == 0 and j == i:
                    alpha[i] = proj
        if i < k - 1:
            b = np.linalg.norm(w)
            beta[i + 1] = b
            if b < 1e-15:                   # happy breakdown
                cur = i + 1
                break
            Q[:, i + 1] = w / b
    T = np.diag(alpha[:cur])
    if cur > 1:
        T += np.diag(beta[1:cur], 1) + np.diag(beta[1:cur], -1)
    ev = np.linalg.eigvalsh(T)
    mn = max(float(ev[0]), 1e-15)
    return max(float(ev[-1]), mn), mn


def cond_stop(max_eval, min_eval):
    """The library's MAX_COND_NUM_EXCEEDED criterion (check_termination)."""
    floor = max_eval * EPS
    return int(max_eval <= 0.0 or min_eval < floor
               or max_eval / (min_eval + floor) >= 1.0 / EPS)


def verdict(row):
    """Pass/fail of each check against the limits of section 3."""
    n = row['n']
    return {
        'S1_ok': row['S1'] <= S1_MAX,
        'P1_ok': row['lam_min'] > 0.0,
        'P2_ok': row['P2'] > p2_min(n),
        'P3_ok': row['P3'] == 1,
        'P6_ok': row['P6'] != 0,
        'C1_warn': row['C1'] >= C1_WARN,
        'O1': o1_level(row['O1']),
        }


# %% Callback

STATE_COLS = ('S1', 'lam_min', 'lam_max', 'P2', 'P3', 'P4', 'psi_min',
              'psi_mean', 'P5', 'S_min', 'S_max', 'P6', 'C1', 'C3', 'O1',
              'O2')
# C2: Lanczos estimate (numpy replica, own generator) vs exact eigvalsh;
# stop flags = library criterion evaluated with Lanczos / exact values
LZ_COLS = ('lz_max', 'lz_min', 'C2_max', 'C2_min', 'stop_lz', 'stop_ex')
TRACE_COLS = ('update', 'iteration', 'evals', 'f_best', 'sigma', 'rank',
              'interval', 'O3', 'rank_changes_since_row') + STATE_COLS + \
    LZ_COLS


class CovCheck:
    """Read-only callback: checks the covariance state after every
    `every`-th covariance update (see module docstring for the update
    detection). lanczos=True adds C2 (DLR only) with an own generator
    seeded by lz_seed."""

    def __init__(self, every=1, H_sqrt=None, lanczos=False, lz_seed=0):
        self.every = every
        self.H_sqrt = H_sqrt
        self.lanczos = lanczos
        self._lz_rng = np.random.default_rng(lz_seed)
        self.rows = []
        self.n_updates = 0            # detected (identity / modulo for CMA-ES)
        self.n_updates_modulo = 0     # plan formula, for comparison
        self.wall = 0.0               # time spent in the checks
        self._is_dlr = None
        self._last_basis = None
        self._last_rank = None
        self._changes_since_row = 0

    def attach(self, solver):
        """Called once after construction, before the first iteration."""
        self._is_dlr = hasattr(solver, '_psi')
        self._last_basis = solver._basis
        self._last_rank = getattr(solver, 'rank', solver._number_of_variables)

    def __call__(self, s):
        it = s._opt_iter
        modulo = it % s._update_interval == 0
        self.n_updates_modulo += modulo
        if self._is_dlr:
            updated = s._basis is not self._last_basis
            self._last_basis = s._basis
        else:
            updated = modulo
        if not updated:
            return
        t0 = perf_counter()
        self.n_updates += 1
        rank = getattr(s, 'rank', s._number_of_variables)
        changed = int(rank != self._last_rank)
        self._last_rank = rank
        self._changes_since_row += changed
        if (self.n_updates - 1) % self.every:
            self.wall += perf_counter() - t0
            return
        lz = dict.fromkeys(LZ_COLS, float('nan'))
        if self._is_dlr:
            U, S, psi = s._basis.copy(), s._core.copy(), s._psi.copy()
            st = check_state(U, S, psi, self.H_sqrt)
            if self.lanczos:
                mx, mn = lanczos_extremes(
                    U, S, psi, self._lz_rng.standard_normal(U.shape[0]))
                lz = {'lz_max': mx, 'lz_min': mn,
                      'C2_max': abs(mx - st['lam_max']) / st['lam_max'],
                      'C2_min': (abs(mn - st['lam_min']) / st['lam_min']
                                 if st['lam_min'] > 0 else float('inf')),
                      'stop_lz': cond_stop(mx, mn),
                      'stop_ex': cond_stop(st['lam_max'], st['lam_min'])}
        else:
            st = check_state(s._basis.copy(), s._core.copy(), None,
                             self.H_sqrt, C=s._cov.copy())
        row = {'update': self.n_updates, 'iteration': it,
               'evals': it * s._pop_size,
               'f_best': float(s._result['optimal_value']),
               'sigma': float(s._sigma), 'rank': rank,
               'interval': s._update_interval, 'O3': changed,
               'rank_changes_since_row': self._changes_since_row}
        row.update({k: st[k] for k in STATE_COLS})
        row.update(lz)
        self.rows.append(row)
        self._changes_since_row = 0
        self.wall += perf_counter() - t0


# %% Checked single run

def _safe(label):
    return (label.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))


def trace_path(task, out_dir=K_DIR):
    group, label, _, _, fname, n, seed = task
    return (out_dir / 'traces' /
            f'{fname.replace(" ", "_")}__n{n}__{_safe(label)}__s{seed}.csv')


SUMMARY_COLS = ('n_checked', 'max_S1', 'min_P1', 'min_P2', 'n_P3_fail',
                'n_P4_pos', 'max_P4', 'min_psi', 'n_P5_pos', 'n_P6_fail',
                'max_C1', 'final_C1', 'final_C3', 'max_O1',
                'max_O1_rank_change', 'max_O1_no_change', 'final_O1',
                'max_C2_max', 'max_C2_min', 'med_C2_min', 'n_stop_lz',
                'n_stop_ex', 'n_stop_diff')


def summarize(rows):
    """Worst values over all checked updates of one run (fixed columns)."""
    if not rows:
        out = dict.fromkeys(SUMMARY_COLS, float('nan'))
        out['n_checked'] = 0
        return out

    def col(k):
        return np.array([r[k] for r in rows], dtype=float)

    o3 = col('rank_changes_since_row') > 0
    o1 = col('O1')
    p4 = col('P4')
    lz = np.isfinite(col('lz_max'))
    s_lz, s_ex = col('stop_lz'), col('stop_ex')
    c2max, c2min = col('C2_max')[lz], col('C2_min')[lz]
    nan = float('nan')
    return {
        'n_checked': len(rows),
        'max_S1': col('S1').max(),
        'min_P1': col('lam_min').min(),
        'min_P2': np.nanmin(col('P2')),
        'n_P3_fail': int((col('P3') == 0).sum()),
        'n_P4_pos': int((p4 > 0).sum()),
        'max_P4': int(p4.max()),
        'min_psi': np.nanmin(col('psi_min')) if np.isfinite(
            col('psi_min')).any() else nan,
        'n_P5_pos': int((col('P5') > 0).sum()),
        'n_P6_fail': int((col('P6') == 0).sum()),
        'max_C1': col('C1').max(),
        'final_C1': rows[-1]['C1'],
        'final_C3': rows[-1]['C3'],
        'max_O1': o1.max(),
        'max_O1_rank_change': o1[o3].max() if o3.any() else nan,
        'max_O1_no_change': o1[~o3].max() if (~o3).any() else nan,
        'final_O1': rows[-1]['O1'],
        'max_C2_max': float(c2max.max()) if lz.any() else nan,
        'max_C2_min': float(c2min.max()) if lz.any() else nan,
        'med_C2_min': float(np.median(c2min)) if lz.any() else nan,
        'n_stop_lz': int(s_lz[lz].sum()) if lz.any() else -1,
        'n_stop_ex': int(s_ex[lz].sum()) if lz.any() else -1,
        'n_stop_diff': int((s_lz[lz] != s_ex[lz]).sum()) if lz.any() else -1,
        }


def run_checked(task, every=1, out_dir=K_DIR, lanczos=False):
    """Run one task with CovCheck, write the trace, return the summary row
    (run_single row + check statistics). A key '_every' in the task's
    kwargs overrides `every` (stage K2)."""
    group, label, kwargs, s0, fname, n, seed = task
    kwargs = dict(kwargs)
    every = kwargs.pop('_every', every)
    task = (group, label, kwargs, s0, fname, n, seed)
    cc = CovCheck(every=every, H_sqrt=hessian_root(fname, n),
                  lanczos=lanczos, lz_seed=30_000 + seed)
    row = run_single(task, trace=False, callback=cc)
    path = trace_path(task, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=TRACE_COLS)
        w.writeheader()
        w.writerows(cc.rows)
    row.update({'every': every, 'n_updates': cc.n_updates,
                'n_updates_modulo': cc.n_updates_modulo,
                'check_time': cc.wall})
    row.update(summarize(cc.rows))
    return row


def run_checked_k2(task):
    return run_checked(task, out_dir=K2_DIR, lanczos=True)


def run_k1(workers=4):
    """Stage K1: all tasks of k1_tasks() with CovCheck (every update).
    Appends to csv_data/results/K/K.csv."""
    run_stage('K', k1_tasks(), run_checked, K_DIR / 'K.csv', workers)


def run_k2(workers=4, tasks=None, csv_name='K2.csv'):
    """Stage K2 (stress tests, C2 on): csv_data/results/K2/K2.csv."""
    run_stage('K2', k2_tasks() if tasks is None else tasks, run_checked_k2,
              K2_DIR / csv_name, workers)


def run_stage(stage, all_tasks, worker, path, workers):
    """Run tasks in parallel; one row per finished run is appended to path;
    finished tasks (label|function|n|seed) are skipped, so a restart
    resumes."""
    import json
    from concurrent.futures import as_completed
    from run_study import ORDER, keep_awake, load_done
    from study import task_key

    folder = HERE / 'results' / stage
    folder.mkdir(parents=True, exist_ok=True)
    if path.name == f'{stage}.csv':           # manifest for progress.py
        (folder / f'{stage}_tasks.json').write_text(
            json.dumps([[t[1], t[4]] for t in all_tasks]), encoding='utf-8')
    done = load_done(path)
    tasks = [t for t in all_tasks if task_key(t) not in done]
    tasks.sort(key=lambda t: (-t[5], ORDER.get(t[4], 9)))  # large n first
    print(f'{stage}: {len(tasks)} tasks to run ({len(done)} already done), '
          f'{workers} workers', flush=True)
    t0 = perf_counter()
    keep_awake(True)
    fh = writer = None
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(worker, t): t for t in tasks}
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    row = fut.result()
                except Exception as exc:          # keep the stage running
                    print(f'FAILED {task_key(futures[fut])}: {exc!r}',
                          flush=True)
                    continue
                if writer is None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    new = not path.exists()
                    fh = open(path, 'a', newline='')
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        writer.writeheader()
                writer.writerow(row)
                fh.flush()
                warn = ('   <-- WALL CAP' if row['stop'] ==
                        'MAX_WALL_TIME_REACHED' else '')
                print(f'[{i}/{len(tasks)} {perf_counter() - t0:7.0f}s] '
                      f'{row["label"]:50s} {row["function"]:18s} '
                      f'n={row["n"]} s={row["seed"]} ok={row["success"]} '
                      f'upd={row["n_updates"]:6d} '
                      f't={row["wall_time"]:6.1f}s '
                      f'chk={row["check_time"]:6.1f}s {row["stop"]}{warn}',
                      flush=True)
    finally:
        keep_awake(False)
        if fh:
            fh.close()
    print(f'done in {perf_counter() - t0:.0f}s', flush=True)


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


# %% Configurations of stage K1 (PLAN_KOVARIANZ.md, section 4)

def k1_configs(n=NDIM):
    return [dlr('K', SMOOTH, 'adaptive', n=n),
            dlr('K', SMOOTH, 'adaptive', interval=1, n=n),
            dlr('K', SMOOTH, 'full', interval=1, n=n),
            dlr('K', SMOOTH, 10, interval=1, n=n),
            cma('K', SMOOTH, interval=1)]


def k1_tasks(n=NDIM):
    return [(g, lab, kw, s0, f, n, seed)
            for g, lab, kw, s0, fs in k1_configs(n) for f in fs
            for seed in range(n_seeds(f))]


# %% Stage K2: stress tests (PLAN_KOVARIANZ.md, section 4)

K2_DIR = HERE / 'csv_data' / 'results' / 'K2'
K2_SEEDS = range(3)
K2_DIMS = [30, 300, 600]            # changed from {30, 300, 1000}, 01.12.2026
K2_RANDOM_ITERS = 20_000
K2_OVER_ITERS = 60_000
K2_DIM_ITERS = 5_000
K2_DIM_EVERY = 20
NO_STOP = {'fitness_threshold': -np.inf, 'sigma_threshold': 0.0}


def _tag(cfg, tag, **extra):
    """Configuration with a label suffix and extra kwargs (new label,
    PLAN.md rule 10)."""
    g, lab, kw, s0, fs = cfg
    return ('K2', f'{lab} | {tag}', {**kw, **extra}, s0, fs)


def k2_groups():
    """(test name, configurations, dimensions)."""
    over = ['Ellipsoid', 'Rotated Ellipsoid', 'Discus']
    big = ['Ellipsoid', 'Rotated Ellipsoid']
    return [
        # capped at 60 000 iterations (01.12.2026): sigma reaches its floor
        # 1e-15 after ~40 000 iterations; the full budget hit the wall cap
        ('over', [_tag(dlr('K2', over), 'over60k', **NO_STOP,
                       maximum_iterations=K2_OVER_ITERS),
                  _tag(cma('K2', over), 'over60k', **NO_STOP,
                       maximum_iterations=K2_OVER_ITERS)], [NDIM]),
        ('random', [_tag(dlr('K2', ['Random']), 'random',
                         maximum_iterations=K2_RANDOM_ITERS, **NO_STOP),
                    _tag(cma('K2', ['Random']), 'random',
                         maximum_iterations=K2_RANDOM_ITERS, **NO_STOP)],
         [NDIM]),
        ('highrank', [dlr('K2', ['Ellipsoid'], 'adaptive', tol=1e-3)],
         [NDIM]),
        ('bigpop', [dlr('K2', big, 'adaptive', lam=136),
                    cma('K2', big, lam=136)], [NDIM]),
        ] + [
        # library default population 4 + 3 ln n per dimension (14, 21, 23)
        ('dim', [_tag(dlr('K2', big, lam=default_pop(n), n=n),
                      f'it={K2_DIM_ITERS}', maximum_iterations=K2_DIM_ITERS,
                      _every=K2_DIM_EVERY),
                 _tag(cma('K2', big, lam=default_pop(n)),
                      f'it={K2_DIM_ITERS}', maximum_iterations=K2_DIM_ITERS,
                      _every=K2_DIM_EVERY)], [n])
        for n in K2_DIMS]


def k2_tasks(groups=None):
    out = []
    for name, cfgs, dims in k2_groups():
        if groups is not None and name not in groups:
            continue
        for g, lab, kw, s0, fs in cfgs:
            for f in fs:
                for n in dims:
                    for seed in K2_SEEDS:
                        out.append((g, lab, kw, s0, f, n, seed))
    return out


# %% Self-test of the checker (also collected by pytest)

def _orth(n, r, rng):
    return np.linalg.qr(rng.standard_normal((n, r)))[0]


def test_good_state():
    rng = np.random.default_rng(1)
    n, r = 50, 5
    U = _orth(n, r, rng)
    S = rng.uniform(1.0, 10.0, r)
    psi = rng.uniform(0.5, 2.0, n)
    st = check_state(U, S, psi)
    v = verdict(st)
    assert v['S1_ok'] and v['P1_ok'] and v['P2_ok'] and v['P3_ok']
    assert v['P6_ok'] and not v['C1_warn'] and v['O1'] == 'ok'
    assert st['P4'] == 0 and st['P5'] == 0
    assert st['lam_min'] >= psi.min() * (1 - 1e-12)
    return {k: st[k] for k in ('S1', 'lam_min', 'psi_min', 'P2', 'C1', 'O1')}


def test_rotated_column():
    """Rotate u_0 towards u_1 (inside span U): O1 ~ theta."""
    rng = np.random.default_rng(2)
    n, r = 50, 5
    psi = np.ones(n)
    out = {}
    for theta, level in ((1e-6, 'error'), (1e-10, 'warn')):
        U = _orth(n, r, rng)
        U[:, 0] = np.cos(theta) * U[:, 0] + np.sin(theta) * U[:, 1]
        st = check_state(U, np.ones(r), psi)
        assert verdict(st)['O1'] == level, (theta, st['O1'])
        assert abs(st['O1'] - theta) < 1e-3 * theta + 1e-15, st['O1']
        out[theta] = st['O1']
    return out


def test_zero_psi_orthogonal():
    """psi_i = 0 and e_i orthogonal to span U: row i of C is exactly zero,
    so C is singular (only PSD) and Cholesky fails."""
    rng = np.random.default_rng(3)
    n, r, i = 50, 5, 7
    U = np.insert(_orth(n - 1, r, rng), i, 0.0, axis=0)
    S = rng.uniform(1.0, 10.0, r)
    psi = rng.uniform(0.5, 2.0, n)
    psi[i] = 0.0
    st = check_state(U, S, psi)
    v = verdict(st)
    assert abs(st['lam_min']) <= n * EPS * st['lam_max'], st['lam_min']
    assert not v['P2_ok'] and not v['P3_ok'], st
    assert st['P4'] == 1 and v['O1'] == 'ok' and v['P6_ok']
    return {k: st[k] for k in ('lam_min', 'lam_max', 'P2', 'P3', 'P4')}


def test_asymmetric():
    rng = np.random.default_rng(4)
    n = 50
    A = rng.standard_normal((n, n))
    C = A @ A.T + 1e-3 * rng.standard_normal((n, n))
    st = check_state(np.eye(n), np.ones(n), None, C=C)
    assert not verdict(st)['S1_ok'] and st['S1'] > 1e-6, st['S1']
    # control: the symmetric part passes
    st0 = check_state(np.eye(n), np.ones(n), None, C=0.5 * (C + C.T))
    assert verdict(st0)['S1_ok'], st0['S1']
    return st['S1']


def test_hessian_orientation():
    """C = H^-1 gives cond(B C B^T) = 1; B^T C B would not for the
    (non-symmetric) Rotated Ellipsoid root."""
    n = 30
    out = {}
    for fname in ('Ellipsoid', 'Rotated Ellipsoid', 'Bent-Cigar', 'Discus'):
        B = hessian_root(fname, n)
        C = np.linalg.inv(B.T @ B)
        w, V = np.linalg.eigh(0.5 * (C + C.T))
        st = check_state(V, w, None, H_sqrt=B, C=C)
        assert abs(st['C3'] - 1.0) < 1e-6, (fname, st['C3'])
        out[fname] = st['C3']
    B = hessian_root('Rotated Ellipsoid', n)
    wrong = _cond(*_eig_extremes(B.T @ np.linalg.inv(B.T @ B) @ B))
    assert wrong > 10.0, wrong
    out['wrong orientation'] = wrong
    return out


def test_lanczos_replica():
    """The numpy replica must reproduce the library's numba Lanczos when
    given the same start vector (numba generator seeded identically)."""
    from numba import njit
    from seamaze.optimizers._dlrcmaes import _lanczos_spectrum_extremes
    from study import _seed_numba

    @njit
    def numba_randn(n):
        return np.random.randn(n)

    rng = np.random.default_rng(5)
    out = {}
    for n, r in ((30, 3), (100, 10), (100, 100), (600, 40)):
        U = np.ascontiguousarray(_orth(n, r, rng))
        S = rng.uniform(0.0, 100.0, r)
        psi = rng.uniform(1e-4, 1.0, n)
        _seed_numba(7)
        v0 = numba_randn(n)
        _seed_numba(7)
        lib = _lanczos_spectrum_extremes(U, S, psi)
        rep = lanczos_extremes(U, S, psi, v0)
        err = max(abs(lib[0] - rep[0]) / lib[0], abs(lib[1] - rep[1]) / lib[1])
        assert err < 1e-8, (n, r, lib, rep)
        out[f'n={n} r={r} rel. diff'] = err
    return out


def selftest():
    tests = [test_good_state, test_rotated_column, test_zero_psi_orthogonal,
             test_asymmetric, test_hessian_orientation, test_lanczos_replica]
    ok = True
    for t in tests:
        try:
            res = t()
            print(f'PASS {t.__name__}')
            if not isinstance(res, dict):
                res = {'value': res}
            for k, v in res.items():
                print(f'      {k}: {v:.3g}')
        except AssertionError as exc:
            ok = False
            print(f'FAIL {t.__name__}: {exc}')
    print('SELFTEST OK' if ok else 'SELFTEST FAILED')
    return ok


# %% K0 checks

KEYS = ('iterations', 'f_best', 'final_rank', 'mean_rank', 'mean_interval',
        'stop')
K0_DIR = K_DIR / 'K0'


def _plain(task):
    return run_single(task, trace=False)


def _checked_k0(task):
    return run_checked(task, out_dir=K0_DIR)


def bitcheck(workers=4):
    """DLR Standard, seed 0, Ellipsoid and Rotated Ellipsoid, n = 100: runs
    with and without CovCheck must agree exactly."""
    g, lab, kw, s0, _ = dlr('K', [])
    tasks = [(g, lab, kw, s0, f, NDIM, 0)
             for f in ('Ellipsoid', 'Rotated Ellipsoid')]
    t0 = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        fa = [pool.submit(_plain, t) for t in tasks]
        fb = [pool.submit(_checked_k0, t) for t in tasks]
        plain = [f.result() for f in fa]
        checked = [f.result() for f in fb]
    append_rows(K0_DIR / 'K0_bitcheck.csv', checked)
    ok = True
    for a, b in zip(plain, checked):
        same = all(a[k] == b[k] for k in KEYS)
        ok &= same
        print(f'{a["function"]:18s} {"IDENTICAL" if same else "DIFFERENT"}')
        for k in KEYS:
            mark = '' if a[k] == b[k] else '   <-- differs'
            print(f'    {k:14s} {a[k]!r:>24} {b[k]!r:>24}{mark}')
        print(f'    updates: identity {b["n_updates"]}, modulo '
              f'{b["n_updates_modulo"]}, checked {b["n_checked"]}; '
              f'wall {a["wall_time"]:.1f}s / {b["wall_time"]:.1f}s, '
              f'check time {b["check_time"]:.1f}s')
    print(f'BITCHECK {"OK" if ok else "FAILED"} '
          f'({perf_counter() - t0:.0f}s)')
    return ok


def smoke(n=20, workers=5):
    """Tool check only: every K1 configuration once (Ellipsoid, seed 0,
    small n) must run through and produce trace rows."""
    tasks = [(g, lab, kw, s0, 'Ellipsoid', n, 0)
             for g, lab, kw, s0, _ in k1_configs(n)]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_checked_k0, tasks))
    append_rows(K0_DIR / 'K0_smoke.csv', rows)
    for r in rows:
        print(f'{r["label"]:50s} it={r["iterations"]:5d} '
              f'upd={r["n_updates"]:5d} mod={r["n_updates_modulo"]:5d} '
              f'chk={r["n_checked"]:5d} {r["stop"]}')
    return rows


def k2_pilot(workers=4):
    """Timing pilot before K2 (seed 0, one run per test type, the expensive
    cases); rows go to K2_pilot.csv and are not reused as K2 results."""
    pick = {('over', 'Ellipsoid'), ('random', 'Random'),
            ('dim', 'Ellipsoid'), ('dim', 'Rotated Ellipsoid')}
    tasks = []
    for name, cfgs, dims in k2_groups():
        for g, lab, kw, s0, fs in cfgs:
            if not lab.startswith('DLR'):
                continue
            for f in fs:
                if (name, f) not in pick or (name == 'dim'
                                             and max(dims) != max(K2_DIMS)):
                    continue
                tasks.append((g, lab, kw, s0, f, max(dims), 0))
    run_k2(workers, tasks, csv_name='K2_pilot.csv')


if __name__ == '__main__':
    args = sys.argv[1:]
    if '--selftest' in args:
        sys.exit(0 if selftest() else 1)
    elif '--bitcheck' in args:
        sys.exit(0 if bitcheck() else 1)
    elif '--smoke' in args:
        smoke()
    elif '--k1' in args:
        rest = [a for a in args if not a.startswith('--')]
        run_k1(int(rest[0]) if rest else 4)
    elif '--k2pilot' in args:
        k2_pilot()
    elif '--k2' in args:
        rest = [a for a in args if not a.startswith('--')]
        run_k2(int(rest[0]) if rest else 4)
    else:
        print(__doc__)
