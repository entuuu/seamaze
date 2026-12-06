"""Run a stage of the learning-rate study in parallel (PLAN.md).

Usage (from studies/learning_rate_study):
    python run_lr.py <stage> [workers]    stage L0 or L1, default 5 workers
    python run_lr.py idcheck              variant (lr_factor=1) == library

Results: csv_data/results/<stage>/<stage>.csv, traces (seed 0, every 10
iterations) in csv_data/results/traces/<stage>/ (csv_data/ is git-ignored);
console output to results/logs/<stage>.log (redirect). Finished tasks are
skipped, so an interrupted stage resumes with the same command. Windows is
kept awake while the stage runs.
"""

import os
import sys

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import csv
import ctypes
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from study_lr import (beta, build_tasks, diag_only, lr, lr_rel, run_single,
                      split, task_key)

from study import TRACE_COLS, cma, dlr   # parameter study (path: study_lr)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
CSV = HERE / 'csv_data' / 'results'

# Expensive first for load balancing: function, then configuration
ORDER_F = {'Rosenbrock': 0, 'Ellipsoid': 1, 'Rotated Ellipsoid': 2}
ORDER_C = {'adaptive': 1, 'full': 2}


def _order(task):
    """CMA-ES first (most expensive at n = 300), then DLR Standard, full
    rank, r = 1; small factors first (they need the most evaluations)."""
    label = task[1]
    c = 0 if label.startswith('CMA') else next(
        (v for k, v in ORDER_C.items() if f'| {k} |' in label), 9)
    return (ORDER_F.get(task[4], 9), c, task[2].get('lr_factor', 1.0))


def load_done(path):
    if not path.exists():
        return set()
    with open(path, newline='') as fh:
        return {f"{r['label']}|{r['function']}|{r['n']}|{r['seed']}"
                for r in csv.DictReader(fh)}


def keep_awake(on):
    if os.name != 'nt':
        return
    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(
        es_continuous | (es_system_required if on else 0))


def trace_path(task):
    group, label, _, _, fname, _, seed = task
    safe = (label.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))
    return (CSV / 'traces' / group /
            f'{fname.replace(" ", "_")}__{safe}__s{seed}.csv')


def run_task(task):
    """run_single with the trace returned (seed 0) and written here, so all
    data of this study stays in this folder."""
    row = run_single(task, trace=task[6] == 0)
    rows = row.pop('_trace', None)
    if rows is not None:
        path = trace_path(task)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(TRACE_COLS)
            w.writerows(rows)
    row['lr_factor'] = task[2].get('lr_factor', 1.0)
    if 'lr_beta' in task[2]:
        row['lr_beta'] = task[2]['lr_beta']
    return row


def run_stage(stage, workers):
    folder = RESULTS / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = CSV / stage / f'{stage}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(path)
    all_tasks = build_tasks(stage)
    (folder / f'{stage}_tasks.json').write_text(
        json.dumps([[t[1], t[4], t[6]] for t in all_tasks]),
        encoding='utf-8')
    tasks = sorted((t for t in all_tasks if task_key(t) not in done),
                   key=_order)
    print(f'{stage}: {len(tasks)} tasks to run ({len(done)} already done), '
          f'{workers} workers', flush=True)
    t0 = perf_counter()
    keep_awake(True)
    try:
        _run_pool(tasks, workers, path, t0)
    finally:
        keep_awake(False)
    print(f'done in {perf_counter() - t0:.0f}s', flush=True)


def _run_pool(tasks, workers, path, t0):
    writer, fh = None, None
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_task, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as exc:          # keep the stage running
                print(f'FAILED {task_key(futures[fut])}: {exc!r}',
                      flush=True)
                continue
            if writer is None:
                new = not path.exists()
                fh = open(path, 'a', newline='')
                writer = csv.DictWriter(fh, fieldnames=list(row))
                if new:
                    writer.writeheader()
            writer.writerow(row)
            fh.flush()
            print(f'[{i}/{len(tasks)} {perf_counter() - t0:7.0f}s] '
                  f'{row["label"]:58s} {row["function"]:18s} '
                  f's={row["seed"]} ok={row["success"]} '
                  f'f={row["f_best"]:.2e} evals={row["evals"]:8d} '
                  f'r={row["mean_rank"]:5.1f} k={row["mean_interval"]:4.1f} '
                  f't={row["wall_time"]:6.1f}s {row["stop"]}', flush=True)
    if fh:
        fh.close()


KEYS = ('iterations', 'f_best', 'final_rank', 'mean_rank', 'mean_interval',
        'final_sigma')


def id_check():
    """Variants in their neutral setting must equal the library bitwise
    (PLAN.md, sections 3, 5, 8), Rotated Ellipsoid, n = 30, seed 3:
    dlr_lr (f = 1): DLR Standard, DLR full rank (interval 1); cma_lr and
    cma_lrrel (f = 1): CMA-ES (interval 1); dlr_lrbeta (beta = 0): DLR
    Standard (rank changes, so the weight refresh runs)."""
    ok = True
    pairs = [(c, lr(c, 1)) for c in (dlr('check', [], 'adaptive'),
                                     dlr('check', [], 'full', interval=1,
                                         n=30),
                                     cma('check', []))]
    std = dlr('check', [], 'adaptive')
    pairs += [(cma('check', []), lr_rel(cma('check', []), 1)),
              (std, beta(std, 0)),
              # L4: all factors 1 == library, all 16 == dlr_lr f = 16
              (std, split(std, 'ones', (1, 1, 1, 1, None))),
              (lr(std, 16), split(std, 'all16', (16, 16, 16, 16, None))),
              # L5: f_d = 16 with weights from the rates == L4a-d
              (split(std, 'L4a-d'), diag_only(std, 16))]
    for cfg, var in pairs:
        a = run_single(('check', cfg[1], cfg[2], cfg[3], 'Rotated Ellipsoid',
                        30, 3), trace=False)
        b = run_single(('check', var[1], var[2], var[3], 'Rotated Ellipsoid',
                        30, 3), trace=False)
        same = all(a[k] == b[k] for k in KEYS)
        ok &= same
        print(f'{var[1]:62s} iters {a["iterations"]} / {b["iterations"]}, '
              f'f {a["f_best"]!r} / {b["f_best"]!r}: '
              f'{"IDENTICAL" if same else "DIFFERENT"}', flush=True)
    ok &= weight_check()
    print('IDCHECK OK' if ok else 'IDCHECK FAILED')
    return ok


def weight_check():
    """L4: weights of control K (rates 1, lr_w = 16) and of L4a (largest
    rates) equal those of dlr_lr with f = 16; prints the weight sums of
    all L4 rows (PLAN.md, stage L4), n = 100, lambda = 17."""
    import importlib

    import numpy as np
    from study_lr import ROWS_L4

    from study import default_pop
    from seamaze.benchmarks import Sphere

    def weights(module, **kw):
        cls = importlib.import_module(module).DLRCMAES
        s = cls(number_of_variables=100, objective=Sphere(100),
                number_of_individuals=default_pop(100),
                min_log_level='critical', **kw)
        return s._weights.ravel()

    ref = weights('dlr_variant_lr', lr_factor=16.0)
    ok = True
    for name, (ou, mu, od, md, w) in ROWS_L4.items():
        for wt in dict.fromkeys((w, None)):     # used weights, then 'rates'
            wts = weights('dlr_variant_lrsplit', lr_one_u=ou, lr_mu_u=mu,
                          lr_one_d=od, lr_mu_d=md, lr_w=wt)
            line = (f'weights {name:7s} w={wt!s:5s} sum neg '
                    f'{wts[wts < 0].sum():+.4f}, sum pos '
                    f'{wts[wts > 0].sum():.4f}')
            if wt is not None:
                same = np.array_equal(wts, ref)
                ok &= same
                line += f'  == f=16: {"IDENTICAL" if same else "DIFFERENT"}'
            print(line, flush=True)
    base = weights('dlr_variant_lr', lr_factor=1.0)
    print(f'weights f=1     sum neg {base[base < 0].sum():+.4f}; '
          f'f=16 sum neg {ref[ref < 0].sum():+.4f}', flush=True)
    # L5: weights from the diagonal rates (lr_w = None), n = 100 and 300
    from study_lr import FACTORS_L5A, FACTORS_L5B, N_L2
    for n, fds in ((100, [16] + FACTORS_L5A), (N_L2, FACTORS_L5B)):
        for fd in fds:
            cls = importlib.import_module('dlr_variant_lrsplit').DLRCMAES
            s = cls(number_of_variables=n, objective=Sphere(n),
                    number_of_individuals=default_pop(n),
                    min_log_level='critical', lr_one_d=fd, lr_mu_d=fd)
            w = s._weights.ravel()
            print(f'weights L5 n={n} f_d={fd:<3d} sum neg '
                  f'{w[w < 0].sum():+.4f}', flush=True)
    return ok


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'L0'
    if stage == 'idcheck':
        sys.exit(0 if id_check() else 1)
    run_stage(stage, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
