"""Stage D3: why does the adaptive rank of the iso variant stay at 1?

Same mechanism as rank_statistics.py (JIT disabled, the statistic block of
the kernel replaced by a hook), plus a record of every generation:
    n_cand      number of candidate directions (eigenvalues of M, = 2r)
    s1, s2, s3  the three largest raw values of the statistic
    thr         noise threshold (bootstrap quantile, same scale)
    n_above     candidates with value > thr
    proposal    rank proposed by the rule (before restriction/hysteresis)
    streak      hysteresis counter after the step (+5 needed to go up)
    rank, f     rank and best f after the step
Statistics (x = mu / psi_0, psi_0 = (1 - d) psi the background):
    plan      |x - 1|, energy rule (PLAN.md 2.4)
    log       |ln x|, energy rule
    kl        g(x) = x - 1 - ln x, energy rule
    rho       |rho| with rho = (x - 1) / (x + 1) = tanh(ln(x) / 2), energy
              rule; bounded and symmetric in long/short like the
              correlations of the library statistic
    klcount   g(x), rank = number of candidates with g > threshold
    logcount  |ln x| (noise whitened with M as in rank_statistics.py),
              rank = number above threshold
For plan/kl/rho/klcount the noise is the bootstrap of one generation:
value of 1 + nu / psi_0, nu the eigenvalues of c_mu sum_i +-w_i y_i y_i^T.
Options of all runs: selection='deviation', rank_ref='background',
k_step='B' (as stage D2).

Usage (from studies/iso_variant):
    python diagnostics/rank_diagnosis.py [iters] [workers]
        > results/D3/rank_diagnosis.txt
Per-generation records (every 10th generation) go to
csv_data/results/traces/D3/ (local, git-ignored).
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
sys.path[:0] = [str(T), str(T / 'variants'), str(T / 'diagnostics')]
import numpy as np
import rank_statistics as rs                 # src with the hook, noise, g
import study

TRACES = T / 'csv_data' / 'results' / 'traces' / 'D3'
OPTIONS = dict(selection='deviation', rank_ref='background', k_step='B')
FUNCTIONS = ['Random', 'Sphere', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid',
             'Rosenbrock']


def noise_values(Y, w, cmu, psi, value, size=32, q=.95):
    """Bootstrap quantile of max_j value(1 + nu_j / psi)."""
    if Y.shape[0] < Y.shape[1]:
        Y = np.linalg.qr(Y.T, mode='r').T
    S = 2. * (np.random.rand(size, w.size) > .5) - 1.
    B = cmu * np.einsum('mi,bm,mj->bij', Y, w * S, Y, optimize=True) / psi
    x = np.maximum(1. + np.linalg.eigvalsh(B), 1e-12)
    return np.sort(value(x).max(axis=1))[int(q * (size - 1))]


def rho_abs(x):
    return np.abs((x - 1.) / (x + 1.))


def stat_plan(ev, V, M, Y, w, cmu, psi, fl):
    x = np.maximum(ev, fl) / psi
    return np.abs(x - 1.), noise_values(Y, w, cmu, psi,
                                        lambda z: np.abs(z - 1.)), 'energy'


def stat_log(ev, V, M, Y, w, cmu, psi, fl):
    s, t = rs.log(ev, V, M, Y, w, cmu, psi, fl)
    return s, t, 'energy'


def stat_kl(ev, V, M, Y, w, cmu, psi, fl):
    x = np.maximum(ev, fl) / psi
    return rs.g(x), noise_values(Y, w, cmu, psi, rs.g), 'energy'


def stat_rho(ev, V, M, Y, w, cmu, psi, fl):
    x = np.maximum(ev, fl) / psi
    return rho_abs(x), noise_values(Y, w, cmu, psi, rho_abs), 'energy'


def stat_klcount(ev, V, M, Y, w, cmu, psi, fl):
    s, t, _ = stat_kl(ev, V, M, Y, w, cmu, psi, fl)
    return s, t, 'count'


def stat_logcount(ev, V, M, Y, w, cmu, psi, fl):
    s, t = rs.log(ev, V, M, Y, w, cmu, psi, fl)
    return s, t, 'count'


STATS = dict(plan=stat_plan, log=stat_log, kl=stat_kl, rho=stat_rho,
             klcount=stat_klcount, logcount=stat_logcount)


def run(stat, fname, iters):
    m = _t.ModuleType('proto')
    exec(compile(rs.src, 'proto', 'exec'), m.__dict__)
    steps = []                                   # one dict per update

    def hook(ev, V, M, Y, w, cmu, psi, fl):
        values, thr, mode = STATS[stat](ev, V, M, Y, w, cmu, psi, fl)
        values = np.sort(values)[::-1]
        above = int((values > thr).sum())
        top = list(values[:3]) + [np.nan] * (3 - min(3, values.size))
        steps.append(dict(n_cand=values.size, s1=top[0], s2=top[1],
                          s3=top[2], thr=thr, n_above=above))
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
    study.wall_cap = lambda n: 1200.0
    gens = []

    def cb(s):
        gens.append(dict(it=s._opt_iter, rank=s.rank, streak=s._streak,
                         f=float(s._result['optimal_value'])))

    kw = dict(number_of_individuals=17, update_interval=1,
              maximum_iterations=iters, **OPTIONS)
    row = study.run_single(('D3', stat, kw, .3, fname, 100, 0), trace=False,
                           callback=cb)
    k = min(len(steps), len(gens))
    rec = [{**gens[i], **steps[i]} for i in range(k)]

    TRACES.mkdir(parents=True, exist_ok=True)
    path = TRACES / f'{fname.replace(" ", "_")}__{stat}.csv'
    cols = ['it', 'rank', 'proposal', 'streak', 'n_cand', 'n_above', 's1',
            's2', 's3', 'thr', 'f']
    with open(path, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rec[::10])

    rank = np.array([r['rank'] for r in rec])
    prop = np.array([r.get('proposal', r['rank']) for r in rec])
    s1 = np.array([r['s1'] / r['thr'] if r['thr'] > 0 else np.inf
                   for r in rec])
    s2 = np.array([r['s2'] / r['thr'] if r['thr'] > 0 else np.inf
                   for r in rec])
    above = np.array([r['n_above'] for r in rec])
    at6000 = rec[min(k, 6000) - 1]
    return (f'{fname:<18}{stat:<9}{k:>6} {row["f_best"]:9.2e} '
            f'{rank[-1]:>4}{rank.max():>4} '
            f'{np.mean(prop > rank):>6.2f}{np.mean(prop < rank):>6.2f} '
            f'{np.median(above):>6.1f}{np.median(s1):>8.2f}'
            f'{np.median(s2):>8.2f} {at6000["rank"]:>4}'
            f'{at6000["f"]:>10.2e}  {row["wall_time"]:.0f}s {row["stop"]}')


HEADER = (f'{"function":<18}{"stat":<9}{"gens":>6} {"f_end":>9} '
          f'{"rank":>4}{"max":>4} {"up":>5} {"down":>5} {"above":>5}'
          f'{"s1/thr":>8}{"s2/thr":>8} {"r@6k":>4}{"f@6k":>10}')

if __name__ == '__main__':
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(f'# D3, {iters} iterations, options {OPTIONS}', flush=True)
    print('# up/down: fraction of generations in which the rule proposes a '
          'larger/smaller rank than the current one; above: median number '
          'of candidates above the noise threshold; s1/thr, s2/thr: median '
          'ratio of the largest / second largest value to the threshold '
          '(<1: below the noise)', flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(run, s, f, iters) for f in FUNCTIONS for s in STATS]
        out = [x.result() for x in as_completed(fs)]
    print(HEADER)
    print('\n'.join(sorted(out)))
