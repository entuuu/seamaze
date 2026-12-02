"""Stage F (PLAN_SKALIERUNG.md): pilot, duration estimate and the night run.

Usage (from studies/parameter_study):
    python run_night_F.py pilot            F0: timing pilot, sequential
    python run_night_F.py plan [workers]   task list and duration estimate
                                           from the pilot (runs nothing)
    python run_night_F.py night [workers]  F1 sequentially in this process,
                                           then F2 and F3 together in one
                                           pool (default 5 workers), then
                                           the F1 drift check

Results: csv_data/results/<stage>/<stage>.csv (F0, F1, F2, F3), the drift
check in csv_data/results/F1/F1_drift.csv, traces in
csv_data/results/traces/<stage>/. Log: results/logs/F_night.log (night),
results/logs/F0_pilot.log (pilot); everything is also printed.
Finished tasks (label|function|n|seed in the CSV) are skipped, so an
interrupted night is resumed with the same command.
"""

import os
import sys

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import csv
import heapq
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np

from run_study import keep_awake, load_done
from study import (BUDGET_FACTOR, F_DIMS, build_tasks, build_tasks_dims,
                   cma_default_interval, default_pop, run_single, task_key)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
CSV = HERE / 'csv_data' / 'results'
LOGS = RESULTS / 'logs'

_LOG = None


def log(msg):
    print(msg, flush=True)
    if _LOG is not None:
        with open(_LOG, 'a', encoding='utf-8') as fh:
            fh.write(msg + '\n')


def csv_path(stage, name=None):
    return CSV / stage / f'{name or stage}.csv'


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def fmt(row, i, total, t0):
    extra = ''
    if 'iter_ms_mean' in row:
        extra = (f' ms/it={row["iter_ms_mean"]:8.2f} '
                 f'(med {row["iter_ms_median"]:8.2f})')
    return (f'[{i}/{total} {perf_counter() - t0:7.0f}s] n={row["n"]:<5d}'
            f'{row["label"]:58s} {row["function"]:18s} s={row["seed"]} '
            f'ok={row["success"]} f={row["f_best"]:.2e} '
            f'evals={row["evals"]:9d} r={row["mean_rank"]:6.1f}/'
            f'{row["max_rank"]:<4d} k={row["mean_interval"]:4.1f} '
            f't={row["wall_time"]:7.1f}s{extra} {row["stop"]}')


def write_manifest(stage, tasks):
    """Task manifest for progress.py."""
    folder = RESULTS / stage
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{stage}_tasks.json').write_text(
        json.dumps([[t[1], t[4]] for t in tasks]), encoding='utf-8')


# %% Sequential part (F0, F1, drift check): one process, numba compiled once

def run_sequential(tasks, path, title):
    done = load_done(path)
    todo = [t for t in tasks if task_key(t) not in done]
    log(f'{title}: {len(todo)} tasks to run ({len(tasks) - len(todo)} '
        f'already done), sequential')
    t0 = perf_counter()
    for i, task in enumerate(todo, 1):
        try:
            row = run_single(task)
        except Exception as exc:              # keep the night running
            log(f'FAILED {task_key(task)}: {exc!r}')
            continue
        append_row(path, row)
        log(fmt(row, i, len(todo), t0))
    log(f'{title} done in {perf_counter() - t0:.0f}s')


# %% Parallel part (F2 + F3 in one pool)

def run_parallel(tasks, workers, order_key):
    paths = {t[0]: csv_path(t[0]) for t in tasks}
    done = set().union(*(load_done(p) for p in set(paths.values())))
    todo = sorted((t for t in tasks if task_key(t) not in done),
                  key=order_key)
    log(f'F2+F3: {len(todo)} tasks to run ({len(tasks) - len(todo)} '
        f'already done), {workers} workers, longest first')
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_single, t): t for t in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            task = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:
                log(f'FAILED {task_key(task)}: {exc!r}')
                continue
            append_row(paths[task[0]], row)
            log(fmt(row, i, len(todo), t0))
    log(f'F2+F3 done in {perf_counter() - t0:.0f}s')


# %% Duration model (pilot times x expected evaluations) [conjecture]

# Expected evaluations to the target (millions). n = 300: PLAN_SKALIERUNG.md,
# section 2 (extrapolated from n = 30 and 100). DLR r = 1 on the Ellipsoid:
# CMA-ES value x 0.69 (ratio at n = 100, stage A). n = 1000: exponent from
# stage A (n = 100) and the n = 300 values, (lo, hi).
EVALS = {
    (300, 'cma', 'Sphere'): (0.04, 0.04),
    (300, 'cma', 'Bent-Cigar'): (0.2, 0.35),
    (300, 'cma', 'Discus'): (0.5, 0.8),
    (300, 'cma', 'Ellipsoid'): (2.7, 2.7),
    (300, 'cma', 'Rotated Ellipsoid'): (0.45, 0.45),
    (300, 'dlr', 'Sphere'): (0.04, 0.04),
    (300, 'dlr', 'Bent-Cigar'): (0.2, 0.35),
    (300, 'dlr', 'Discus'): (0.5, 0.8),
    (300, 'dlr', 'Ellipsoid'): (5.0, 5.0),
    (300, 'dlr', 'Rotated Ellipsoid'): (3.4, 3.4),
    (300, 'r1', 'Sphere'): (0.04, 0.04),
    (300, 'r1', 'Bent-Cigar'): (0.2, 0.35),
    (300, 'r1', 'Discus'): (0.5, 0.8),
    (300, 'r1', 'Ellipsoid'): (1.9, 1.9),
    (1000, 'cma', 'Sphere'): (0.15, 0.15),
    (1000, 'dlr', 'Sphere'): (0.15, 0.15),
    (1000, 'dlr', 'Bent-Cigar'): (1.2, 4.1),
    (1000, 'dlr', 'Discus'): (3.3, 8.9),
    }
PAR_SLOWDOWN = (1.1, 1.5)      # parallel load vs. sequential pilot


def kind(task):
    label = task[1]
    if label.startswith('CMA'):
        return 'cma'
    return 'r1' if '| r=1 |' in label else 'dlr'


def pilot_times():
    """ms per iteration (mean after warm-up) from F0, per (kind, n), and the
    DLR Standard long-run trace (wall time vs. iteration) at n = 300."""
    path = csv_path('F0')
    if not path.exists():
        return None, None
    import pandas as pd
    df = pd.read_csv(path)
    short = df[df.iterations <= 1000]
    ms = {}
    for _, r in short.iterrows():
        ms[('cma' if r.label.startswith('CMA') else 'dlr', int(r.n))] = \
            r.iter_ms_mean
    traces = sorted((CSV / 'traces' / 'F0').glob(
        'Ellipsoid__DLR*it-20000*__n300__s0.csv'))
    tr = pd.read_csv(traces[0]) if traces else None
    return ms, tr


def iter_ms(task, ms, tr):
    """(lo, hi) ms per iteration of a task, sequential."""
    _, label, _, _, fname, n, _ = task
    k = kind(task)
    if k == 'cma':
        v = ms[('cma', n)]
        return v, v
    base = ms[('dlr', n)]                     # DLR Standard, low rank
    if k == 'dlr' and fname == 'Ellipsoid':
        # The pilot covers only the early phase. At n = 100 (stage A) DLR
        # Standard on the Ellipsoid cost 6.5x DLR r = 1 per iteration
        # because the rank grew late; upper bound 10x [conjecture].
        late = base
        if n == 300 and tr is not None:
            tail = tr[tr.iteration >= tr.iteration.max() * 0.75]
            late = (1e3 * np.diff(tail.wall).mean()
                    / np.diff(tail.iteration).mean())
        return max(base, late), max(10 * base, late)
    if k == 'dlr' and fname == 'Rotated Ellipsoid':
        return base, 2 * base                 # rank ~4 at n = 100
    return base, base


def task_seconds(task, ms, tr):
    """(lo, hi) seconds of one task under parallel load."""
    _, _, kw, _, fname, n, _ = task
    lam = kw.get('number_of_individuals') or default_pop(n)
    e_lo, e_hi = EVALS[(n, kind(task), fname)]
    budget = BUDGET_FACTOR * n / 1e6
    t_lo, t_hi = iter_ms(task, ms, tr)
    return (min(e_lo, budget) * 1e6 / lam * t_lo / 1e3 * PAR_SLOWDOWN[0],
            min(e_hi, budget) * 1e6 / lam * t_hi / 1e3 * PAR_SLOWDOWN[1])


def lpt_makespan(durations, workers):
    """Wall time of a pool that takes tasks in the given order."""
    heap = [0.0] * workers
    for d in durations:
        heapq.heapreplace(heap, heap[0] + d)
    return max(heap)


def f1_seconds(ms):
    """(lo, hi) seconds of F1: CMA-ES from the pilot, cost ~ n^3 per
    iteration above n = 1000 (eigendecomposition) [conjecture]; DLR runs
    from the pilot at n = 300/1000, scaled ~ n (r fixed)."""
    lo = hi = 0.0
    for t in build_tasks_dims('F1'):
        _, label, kw, _, _, n, _ = t
        iters = kw['maximum_iterations']
        if label.startswith('CMA'):
            ref_n = 300 if n <= 300 else 1000
            c = ms[('cma', ref_n)] * (n / ref_n) ** (2 if n < ref_n else 3)
            if '| int=auto' in label:     # update every k-th iteration
                k = cma_default_interval(n, kw['number_of_individuals'])
                c = (c / k, 2 * c / k)
            else:
                c = (c, c)
        else:
            ref_n = 300 if n <= 300 else 1000
            base = ms[('dlr', ref_n)] * n / ref_n
            c = (base, 5 * base) if '| full |' in label else (base, 2 * base)
        lo += iters * c[0] / 1e3
        hi += iters * c[1] / 1e3
    return lo, hi


def plan(workers):
    ms, tr = pilot_times()
    if ms is None:
        print('No pilot results; run "python run_night_F.py pilot" first.')
        return
    print('Pilot, ms per iteration (mean after warm-up, sequential):')
    for key in sorted(ms):
        print(f'  {key[0]:4s} n={key[1]:<5d} {ms[key]:9.2f}')
    if tr is not None:
        print(f'  DLR Standard, Ellipsoid, n=300: rank at it. '
              f'{int(tr.iteration.iloc[-1])}: {int(tr["rank"].iloc[-1])}, '
              f'max {int(tr["rank"].max())}')
    tasks = build_tasks_dims('F2') + build_tasks_dims('F3')
    est = {task_key(t): task_seconds(t, ms, tr) for t in tasks}
    tasks.sort(key=lambda t: -est[task_key(t)][1])
    print(f'\nF2 + F3: {len(tasks)} tasks, estimated seconds (lo-hi):')
    groups = {}
    for t in tasks:
        g = (t[0], t[1], t[4])
        lo, hi = est[task_key(t)]
        a = groups.setdefault(g, [0, 0, 0])
        a[0] += 1
        a[1] += lo
        a[2] += hi
    for (g, lab, f), (k, lo, hi) in groups.items():
        print(f'  {g} {lab:52s} {f:18s} x{k}  {lo/3600:5.2f}-{hi/3600:5.2f} h')
    cpu = [sum(est[task_key(t)][i] for t in tasks) for i in (0, 1)]
    wall = [lpt_makespan([est[task_key(t)][i] for t in tasks], workers)
            for i in (0, 1)]
    f1 = f1_seconds(ms)
    print(f'\nF1 sequential:      {f1[0]/3600:5.2f}-{f1[1]/3600:5.2f} h')
    print(f'F2+F3 CPU time:     {cpu[0]/3600:5.2f}-{cpu[1]/3600:5.2f} h')
    print(f'F2+F3 wall time:    {wall[0]/3600:5.2f}-{wall[1]/3600:5.2f} h '
          f'({workers} workers, longest first)')
    print(f'Total:              {(f1[0]+wall[0])/3600:5.2f}-'
          f'{(f1[1]+wall[1])/3600:5.2f} h')


# %% Entry points

def pilot():
    global _LOG
    LOGS.mkdir(parents=True, exist_ok=True)
    _LOG = LOGS / 'F0_pilot.log'
    log(f'--- F0 pilot {datetime.now():%Y-%m-%d %H:%M} ---')
    tasks = build_tasks_dims('F0')
    # timing runs first (n ascending), the long DLR run last
    tasks.sort(key=lambda t: (t[2]['maximum_iterations'], t[5]))
    write_manifest('F0', tasks)
    keep_awake(True)
    try:
        run_sequential(tasks, csv_path('F0'), 'F0')
    finally:
        keep_awake(False)


def night(workers):
    global _LOG
    LOGS.mkdir(parents=True, exist_ok=True)
    _LOG = LOGS / 'F_night.log'
    log(f'--- F night {datetime.now():%Y-%m-%d %H:%M}, {workers} workers ---')
    f1 = build_tasks_dims('F1')
    f23 = build_tasks_dims('F2') + build_tasks_dims('F3')
    for stage, ts in (('F1', f1), ('F2', [t for t in f23 if t[0] == 'F2']),
                      ('F3', [t for t in f23 if t[0] == 'F3'])):
        write_manifest(stage, ts)
    ms, tr = pilot_times()
    if ms is not None:
        order = lambda t: -task_seconds(t, ms, tr)[1]    # noqa: E731
    else:                                    # fallback: Ellipsoid, CMA first
        order = lambda t: (t[4] != 'Ellipsoid', kind(t) != 'cma')  # noqa
    keep_awake(True)
    try:
        run_sequential(f1, csv_path('F1'), 'F1')
        run_parallel(f23, workers, order)
        # Drift check: CMA-ES interval 1 at n = 300 again, after the load
        drift = [t for t in build_tasks('F1', n=300)
                 if t[1].startswith('CMA') and '| int=1 |' in t[1]]
        run_sequential(drift, csv_path('F1', 'F1_drift'), 'F1 drift')
    finally:
        keep_awake(False)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    if cmd == 'pilot':
        pilot()
    elif cmd == 'plan':
        plan(workers)
    elif cmd == 'night':
        night(workers)
    else:
        print(__doc__)
