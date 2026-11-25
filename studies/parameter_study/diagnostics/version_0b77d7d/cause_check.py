"""Which upstream change (Woodbury regularization 968ee8f or bootstrap
whitening ec782a1) causes the differences? Copies of the merged
_dlrcmaes.py with one change reverted each. Run from studies/parameter_study."""
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
import study
from study import dlr, run_single

OUT = Path(__file__).resolve().parent
src = Path('../../seamaze/optimizers/_dlrcmaes.py').resolve().read_text(
    encoding='utf-8')

NEW_W = '''        # Enforce symmetry
        woodbury = 0.5 * (woodbury + woodbury.T)

        # Scale the Woodbury matrix
        woodbury_scale = maximum(nmax(nabs(woodbury)), 1e-15)
        woodbury /= woodbury_scale

        # Add a small relative regularization
        for i in range(rank):
            woodbury[i, i] += 1e-12

'''
REVERT = {
    'nowood': [(NEW_W, ''),
               ('solve(woodbury, rhs / woodbury_scale)', 'solve(woodbury, rhs)')],
    'nowhite': [('steps_white = steps_aug @ inv_sqrt_diag',
                 'steps_white = steps_aug')],
    }
REVERT['neither'] = REVERT['nowood'] + REVERT['nowhite']


def write():
    for name, reps in REVERT.items():
        t = src
        for old, new in reps:
            assert t.count(old) == 1, (name, old, t.count(old))
            t = t.replace(old, new)
        (OUT / f'dlr_{name}.py').write_text(t, encoding='utf-8')


_orig = study._solver_class
_cache = {}


def _cls(name):
    if name in REVERT:
        if name not in _cache:
            spec = importlib.util.spec_from_file_location(
                f'dlr_{name}', OUT / f'dlr_{name}.py')
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f'dlr_{name}'] = mod
            spec.loader.exec_module(mod)
            _cache[name] = mod.DLRCMAES
        return _cache[name]
    return _orig(name)


def run(task):
    study._solver_class = _cls
    r = run_single(task, trace=False)
    r['variant'] = task[2]['_solver']
    return r


if __name__ == '__main__':
    write()
    F = ['Discus', 'Ellipsoid', 'Rotated Ellipsoid']
    cfgs = [dlr('A', F, 'full', interval=1),
            dlr('A', ['Ellipsoid'], 'adaptive', interval=1),
            dlr('A', ['Ellipsoid'], 'adaptive')]
    tasks = [(g, lab, kw | {'_solver': v}, s0, f, 100, s)
             for g, lab, kw, s0, fs in cfgs for f in fs for s in range(3)
             for v in ('dlr', 'nowood', 'nowhite', 'neither')]
    print(len(tasks), 'runs', flush=True)
    with ProcessPoolExecutor(5) as pool:
        d = pd.DataFrame(list(pool.map(run, tasks)))
    d.to_csv('csv_data/diagnostics/version_0b77d7d/cause_check.csv', index=False)
    a = pd.read_csv('csv_data/results/A/A.csv', float_precision='round_trip')
    a = a[a.label.isin(d.label) & (a.seed < 3)].assign(variant='old 9c36985')
    al = pd.concat([a, d])
    al['label'] = al.label.str.replace('DLR | lam=17 | s0=0.3 | ', '')
    pd.set_option('display.width', 250)
    order = ['old 9c36985', 'neither', 'nowhite', 'nowood', 'dlr']
    for col in ('evals', 'mean_rank'):
        print('\n' + col, '(median, 3 seeds)')
        print(al[al.function.isin(F)].pivot_table(
            index=['label', 'function'], columns='variant', values=col,
            aggfunc='median')[order].dropna().round(1).to_string())
    m = d[d.variant == 'neither'].merge(a, on=['label', 'function', 'seed'])
    print('\nneither == old 9c36985 exactly:',
          int(((m.iterations_x == m.iterations_y) &
               (m.f_best_x == m.f_best_y)).sum()), '/', len(m))
