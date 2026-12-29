"""Checks before stages V3 and V4 (PLAN_DREIERVERGLEICH.md, section 5).

1. CMA-ES and DLR Standard on the Sphere, n = 300, seed 0, equal the stored
   F2 runs bitwise.
2. LM-MA-ES gets the same start point as the other two.
3. The rotation is orthogonal at n = 300.
4. Time per generation of LM-MA-ES over 2000 generations (5 processes are not
   simulated, so this is a lower bound).

Usage (from studies/parameter_tuning): python diagnostics/check_V3.py
"""
import os
import sys
from pathlib import Path

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import study_tune  # noqa: E402
from study_tune import lmma, run_single  # noqa: E402
from study import FUNCTIONS, cma, dlr  # noqa: E402

N, LAM = 300, 21
F2 = ROOT.parent / 'parameter_study' / 'csv_data' / 'results' / 'F2' / 'F2.csv'
KEYS = ('iterations', 'evals', 'f_best', 'final_rank', 'mean_rank',
        'final_sigma')


class _Start:
    """First evaluated mean of the solver: read before the first update."""

    def __init__(self):
        self.x0 = None

    def attach(self, solver):
        optimize = solver.optimize

        def wrapped(x0):
            self.x0 = np.array(x0)
            return optimize(x0)
        solver.optimize = wrapped

    def __call__(self, solver):
        pass


def task(cfg, fname, seed=0, **extra):
    return ('check', cfg[1], {**cfg[2], **extra}, cfg[3], fname, N, seed)


def main():
    ok, starts = True, {}
    old = pd.read_csv(F2, float_precision='round_trip')
    cfgs = {'C': cma('check', [], lam=LAM), 'S': dlr('check', [], lam=LAM, n=N),
            'L': lmma('check', [], N)}
    for m in 'CS':
        starts[m] = _Start()
        row = run_single(task(cfgs[m], 'Sphere'), trace=False,
                         callback=starts[m])
        ref = old[(old.label == cfgs[m][1]) & (old.function == 'Sphere')
                  & (old.seed == 0)]
        good = len(ref) == 1 and all(row[k] == ref.iloc[0][k] for k in KEYS)
        ok &= good
        print(f'1. {m} equals F2: {good} ({row["evals"]} evaluations, '
              f'f = {row["f_best"]!r})', flush=True)

    starts['L'] = _Start()
    run_single(task(cfgs['L'], 'Sphere', maximum_iterations=50), trace=False,
               callback=starts['L'])
    good = all(np.array_equal(starts['L'].x0, starts[m].x0) for m in 'CS')
    ok &= good
    print(f'2. same start point: {good}', flush=True)

    turned = FUNCTIONS['Turned Ellipsoid'](N)
    r = np.array([turned.turn(e) for e in np.eye(N)])
    err = np.abs(r @ r.T - np.eye(N)).max()
    ok &= err < 1e-13
    print(f'3. rotation orthogonal: {err < 1e-13} (error {err:.1e})',
          flush=True)

    for fname in ('Ellipsoid', 'Turned Ellipsoid'):
        row = run_single(task(cfgs['L'], fname, maximum_iterations=2000),
                         trace=False)
        print(f'4. LM-MA-ES, {fname}: {row["time_per_iter_ms"]:.2f} ms per '
              f'generation', flush=True)
    print('V3 CHECKS OK' if ok else 'V3 CHECKS FAILED')
    return ok


if __name__ == '__main__':
    assert study_tune.default_pop(N) == LAM
    sys.exit(0 if main() else 1)
