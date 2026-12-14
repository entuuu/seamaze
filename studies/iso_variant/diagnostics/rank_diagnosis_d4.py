"""Stage D4: rank statistics without the self-terms of the candidates.

D3 showed: the new candidate directions deviate by about 2 % from psi_0 on
every function, including the random one. Explanation to be checked here
[conjecture]: the candidates are built from the evolution path p and the
best steps y_i, and along its own direction a rank-one term contributes
about n times more than along a random direction (c1 |p|^2 / psi ~ c1 n
= 0.0195 for n = 100). The noise bootstrap flips only the signs of the
rank-mu terms, so this self-term is not covered.

Recorded per generation (in addition to D3): for the path candidate
(column r of the augmented basis, built from p) and the first step
candidate (column r + 1) the deviation M_jj / psi_0 - 1 and the predicted
self-term c1 (u_j^T p)^2 / psi_0 resp. c_mu w_1 (u_j^T y_1)^2 / psi_0.

Statistics (x = mu / psi_0, M in the coordinates of the augmented basis):
    pathcount     |x - 1| of all eigenvalues; noise bootstrap with random
                  signs on the rank-mu terms AND on the rank-one path term;
                  rank = number above the threshold
    offdiag       as the library: W = M / psi_0 - I, diagonal removed (this
                  removes the variance of the learned directions and the
                  self-terms of the candidates); |eig| with the energy rule;
                  noise: bootstrap (with path term), diagonal removed
    offdiagcount  as offdiag, rank = number above the threshold
Options as D2/D3: selection='deviation', rank_ref='background', k_step='B'.

Usage (from studies/iso_variant):
    python diagnostics/rank_diagnosis_d4.py [iters] [workers]
        > results/D4/rank_diagnosis_d4.txt
Per-generation records (every 10th) in csv_data/results/traces/D4/.
"""
import os, sys
os.environ['NUMBA_DISABLE_JIT'] = '1'
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
import csv
import types as _t
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T), str(T / 'variants')]
import numpy as np
import study_iso, study  # noqa: F401  (study_iso patches study)

TRACES = T / 'csv_data' / 'results' / 'traces' / 'D4'
OPTIONS = dict(selection='deviation', rank_ref='background', k_step='B')
FUNCTIONS = ['Random', 'Sphere', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid',
             'Rosenbrock']
SIZE, QUANTILE = 32, 0.95

src = (T / 'variants' / 'dlr_variant_iso.py').read_text(encoding='utf-8')
a = '        # Signal spectrum: relative deviation from the remainder\n'
b = '        # Apply a soft filter to the signal spectrum\n'
assert src.count(a) == 1 and src.count(b) == 1
src = (src[:src.index(a)]
       + '        sigma_dev, noise_threshold = _HOOK(evals, evecs, m_hat, '
         'steps_aug, weights_sorted, lr_rank_mu, psi_ref, floor, path_aug, '
         'lr_rank_one, rank)\n'
       + src[src.index(b):])


def bootstrap(steps_aug, w, cmu, path_aug, c1, psi, offdiag):
    """Quantile of max |eig| of (c_mu sum_i s_i w_i y_i y_i^T
    + c1 s_0 p p^T) / psi in the augmented coordinates, random signs s."""
    out = np.empty(SIZE)
    for k in range(SIZE):
        s = 2. * (np.random.rand(w.size + 1) > .5) - 1.
        m = (cmu * steps_aug.T @ ((w * s[:-1])[:, None] * steps_aug)
             + c1 * s[-1] * np.outer(path_aug, path_aug)) / psi
        if offdiag:
            m = m - np.diag(np.diag(m))
        out[k] = np.abs(np.linalg.eigvalsh(0.5 * (m + m.T))).max()
    return np.sort(out)[int(QUANTILE * (SIZE - 1))]


def stat_pathcount(ev, M, Y, w, cmu, psi, fl, p, c1):
    x = np.maximum(ev, fl) / psi
    return np.abs(x - 1.), bootstrap(Y, w, cmu, p, c1, psi, False), 'count'


def stat_offdiag(ev, M, Y, w, cmu, psi, fl, p, c1, mode='energy'):
    W = M / psi - np.eye(M.shape[0])
    W = W - np.diag(np.diag(W))
    vals = np.abs(np.linalg.eigvalsh(0.5 * (W + W.T)))
    return vals, bootstrap(Y, w, cmu, p, c1, psi, True), mode


def stat_offdiagcount(*args):
    return stat_offdiag(*args, mode='count')


STATS = dict(pathcount=stat_pathcount, offdiag=stat_offdiag,
             offdiagcount=stat_offdiagcount)


def run(stat, fname, iters):
    m = _t.ModuleType('proto')
    exec(compile(src, 'proto', 'exec'), m.__dict__)
    steps = []

    def hook(ev, V, M, Y, w, cmu, psi, fl, p, c1, rank):
        values, thr, mode = STATS[stat](ev, M, Y, w, cmu, psi, fl, p, c1)
        values = np.sort(values)[::-1]
        top = list(values[:3]) + [np.nan] * (3 - min(3, values.size))
        rec = dict(n_cand=values.size, s1=top[0], s2=top[1], s3=top[2],
                   thr=thr, n_above=int((values > thr).sum()))
        # Path candidate (column rank) and first step candidate (rank + 1)
        for name, j in (('path', rank), ('step', rank + 1)):
            if j < M.shape[0]:
                rec[f'{name}_dev'] = M[j, j] / psi - 1.
                rec[f'{name}_self'] = (c1 * p[j] ** 2 / psi if name == 'path'
                                       else cmu * w[0] * Y[0, j] ** 2 / psi)
        steps.append(rec)
        if mode == 'count':
            return (values > thr).astype(float), 0.
        return values, thr

    energy = m._energy_rank_selection

    def proposal(**kwargs):
        r = energy(**kwargs)
        steps[-1]['proposal'] = int(r)
        return r

    m._HOOK = hook
    m._energy_rank_selection = proposal
    study._solver_class = lambda name: m.DLRCMAESIso
    study.wall_cap = lambda n: 1800.0
    gens = []

    def cb(s):
        gens.append(dict(it=s._opt_iter, rank=s.rank, streak=s._streak,
                         f=float(s._result['optimal_value'])))

    kw = dict(number_of_individuals=17, update_interval=1,
              maximum_iterations=iters, **OPTIONS)
    row = study.run_single(('D4', stat, kw, .3, fname, 100, 0), trace=False,
                           callback=cb)
    k = min(len(steps), len(gens))
    rec = [{**gens[i], **steps[i]} for i in range(k)]

    TRACES.mkdir(parents=True, exist_ok=True)
    cols = ['it', 'rank', 'proposal', 'streak', 'n_cand', 'n_above', 's1',
            's2', 's3', 'thr', 'path_dev', 'path_self', 'step_dev',
            'step_self', 'f']
    with open(TRACES / f'{fname.replace(" ", "_")}__{stat}.csv', 'w',
              newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rec[::10])

    rank = np.array([r['rank'] for r in rec])
    prop = np.array([r.get('proposal', r['rank']) for r in rec])

    def med(key):
        v = np.array([r.get(key, np.nan) for r in rec], float)
        return np.nanmedian(v) if np.isfinite(v).any() else np.nan

    at6000 = rec[min(k, 6000) - 1]
    return (f'{fname:<18}{stat:<13}{k:>6} {row["f_best"]:9.2e} '
            f'{rank[-1]:>4}{rank.max():>4}{rank.mean():>6.1f} '
            f'{np.mean(prop > rank):>5.2f}{np.mean(prop < rank):>5.2f} '
            f'{at6000["rank"]:>4}{at6000["f"]:>10.2e}  '
            f'{med("path_dev"):>9.4f}{med("path_self"):>9.4f}'
            f'{med("step_dev"):>9.4f}{med("step_self"):>9.4f}  '
            f'{row["wall_time"]:.0f}s {row["stop"]}')


HEADER = (f'{"function":<18}{"stat":<13}{"gens":>6} {"f_end":>9} '
          f'{"rank":>4}{"max":>4}{"mean":>6} {"up":>4} {"down":>4} '
          f'{"r@6k":>4}{"f@6k":>10}  {"path_dev":>9}{"self":>9}'
          f'{"step_dev":>9}{"self":>9}')

if __name__ == '__main__':
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(f'# D4, {iters} iterations, options {OPTIONS}', flush=True)
    print('# up/down: fraction of generations with a proposal above/below '
          'the current rank; path_dev, step_dev: median deviation M_jj/psi_0'
          ' - 1 of the path / first step candidate; self: median predicted '
          'self-term c1 (u^T p)^2/psi_0 resp. c_mu w_1 (u^T y_1)^2/psi_0',
          flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(run, s, f, iters) for f in FUNCTIONS for s in STATS]
        out = [x.result() for x in as_completed(fs)]
    print(HEADER)
    print('\n'.join(sorted(out)))
