"""Rerun a sample of stage A / B on the merged library (upstream 0b77d7d) and
compare run by run with the stored results (9c36985). Writes nothing to
results/. Run from studies/parameter_study."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
import study
from study import SMOOTH, cma, dlr, run_single
from seamaze.optimizers import CMAES

OUT = Path(__file__).resolve().parent
_orig = study._solver_class


def _cls(name):
    return CMAES if name == 'cmaes_lib' else _orig(name)


def run(task):
    study._solver_class = _cls
    return run_single(task, trace=False)


def main():
    cfgs = []
    g, lab, kw, s0, f = cma('A', SMOOTH)
    cfgs.append((g, lab, kw | {'_solver': 'cmaes_lib'}, s0, f))
    for iv in (None, 1):
        cfgs += [dlr('A', SMOOTH, 'full', interval=iv),
                 dlr('A', SMOOTH, 50, interval=iv),
                 dlr('A', SMOOTH, 'adaptive', interval=iv)]
    cfgs += [dlr('A', SMOOTH, 1), dlr('A', SMOOTH, 5)]
    cfgs.append(dlr('B', SMOOTH, 'adaptive', lam=136))
    tasks = [(g, lab, kw, s0, f, 100, s)
             for g, lab, kw, s0, fs in cfgs for f in fs for s in range(3)]
    print(len(tasks), 'runs', flush=True)
    with ProcessPoolExecutor(5) as pool:
        new = pd.DataFrame(list(pool.map(run, tasks)))
    new.to_csv('csv_data/diagnostics/version_0b77d7d/version_check.csv', index=False)

    old = pd.concat([pd.read_csv("csv_data/results/A/A.csv", float_precision="round_trip"),
                     pd.read_csv("csv_data/results/B/B.csv", float_precision="round_trip")])
    m = new.merge(old, on=['label', 'function', 'seed'],
                  suffixes=('_n', '_o'))
    m['same'] = ((m.iterations_n == m.iterations_o)
                 & (m.f_best_n == m.f_best_o))
    rows = []
    for (lab, f), x in m.groupby(['label', 'function'], sort=False):
        on, oo = x[x.success_n == 1], x[x.success_o == 1]
        rows.append((lab, f, f'{int(x.same.sum())}/{len(x)}',
                     f'{len(oo)}->{len(on)}',
                     oo.evals_o.median(), on.evals_n.median(),
                     on.evals_n.median() / oo.evals_o.median(),
                     x.mean_rank_o.mean(), x.mean_rank_n.mean()))
    r = pd.DataFrame(rows, columns=['label', 'function', 'identical',
                                    'success', 'evals_old', 'evals_new',
                                    'ratio', 'rank_old', 'rank_new'])
    pd.set_option('display.width', 250, 'display.max_rows', 500,
                  'display.max_colwidth', 60)
    print(r.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
