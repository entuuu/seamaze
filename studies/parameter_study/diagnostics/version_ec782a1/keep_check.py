"""Kept runs of stages A and B (CMA-ES, fixed and full rank, computed on
9c36985) must be bitwise reproducible on ec782a1. Seed 0 only.
Run from studies/parameter_study."""
import sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')
import pandas as pd
from study import FIXED_RANKS, SMOOTH, cma, dlr, run_single


def run(task):
    return run_single(task, trace=False)


if __name__ == '__main__':
    F = ['Sphere', 'Discus', 'Rotated Ellipsoid', 'Rosenbrock']
    cfgs = [cma('A', SMOOTH), cma('B', SMOOTH, lam=136),
            cma('B', ['Rastrigin'], lam=544),
            dlr('A', SMOOTH, 'full', interval=1),
            dlr('B', F, 'full', lam=68),
            dlr('B', ['Rastrigin'], 'full', lam=544)]
    cfgs += [dlr('A', F, r, interval=k) for r in FIXED_RANKS for k in (None, 1)]
    tasks = [(g, lab, kw, s0, f, 100, 0)
             for g, lab, kw, s0, fs in cfgs for f in fs]
    with ProcessPoolExecutor(5) as pool:
        n = pd.DataFrame(list(pool.map(run, tasks)))
    kw = dict(float_precision='round_trip')
    o = pd.concat([pd.read_csv('csv_data/results/A/A.csv', **kw),
                   pd.read_csv('csv_data/results/B/B.csv', **kw)])
    m = n.merge(o, on=['label', 'function', 'seed'])
    m['same'] = (m.iterations_x == m.iterations_y) & (m.f_best_x == m.f_best_y)
    print(f'{len(tasks)} runs, {len(m)} matched, bitwise identical '
          f'{int(m.same.sum())}')
    print(m[~m.same][['label', 'function', 'iterations_x', 'iterations_y',
                      'f_best_x', 'f_best_y']].to_string())
