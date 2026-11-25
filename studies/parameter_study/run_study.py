"""Run a study stage in parallel and append results to a CSV (PLAN.md).

Usage (from studies/parameter_study):
    python run_study.py <stage> [workers] [max_seeds]
    python run_study.py repro        reproducibility check (two equal runs)
    python run_study.py tracecheck   trace callback must not change a run

Stages: see study.STAGES (A, B, C, D, E, E_timing). Seeds per function come
from study.SEEDS; max_seeds caps them (e.g. 1 for a quick check).
Results: csv_data/results/<stage>/<stage>.csv, console output to
results/logs/<stage>.log (redirect), traces to
csv_data/results/traces/<stage>/ (csv_data/ is git-ignored).

While a stage runs, Windows is asked not to enter sleep (only for the
lifetime of this process; no power settings are changed).

Finished tasks (same key in the CSV) are skipped, so an interrupted stage is
resumed by starting the same command again.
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

from study import build_tasks, run_single, task_key, dlr, cma

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
CSV = HERE / 'csv_data' / 'results'     # git-ignored raw data

# Expensive functions first for better load balancing
ORDER = {'Rastrigin': 0, 'Ellipsoid': 1, 'Rosenbrock': 2,
         'Rotated Ellipsoid': 3}


def load_done(path):
    if not path.exists():
        return set()
    with open(path, newline='') as fh:
        return {f"{r['label']}|{r['function']}|{r['n']}|{r['seed']}"
                for r in csv.DictReader(fh)}


def keep_awake(on):
    """Ask Windows not to sleep while this process runs (no-op elsewhere)."""
    if os.name != 'nt':
        return
    es_continuous, es_system_required = 0x80000000, 0x00000001
    flags = es_continuous | (es_system_required if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def run_stage(stage, workers, max_seeds):
    folder = RESULTS / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = CSV / stage / f'{stage}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(path)
    all_tasks = build_tasks(stage, max_seeds)
    # Manifest for progress.py (avoids importing the library there)
    (folder / f'{stage}_tasks.json').write_text(
        json.dumps([[t[1], t[4]] for t in all_tasks]), encoding='utf-8')
    tasks = [t for t in all_tasks if task_key(t) not in done]
    tasks.sort(key=lambda t: (ORDER.get(t[4], 9), -(t[2].get(
        'number_of_individuals') or 0)))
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
        futures = {pool.submit(run_single, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as exc:          # keep the study running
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
                  f'{row["label"]:48s} {row["function"]:18s} '
                  f's={row["seed"]} ok={row["success"]} '
                  f'f={row["f_best"]:.2e} evals={row["evals"]:8d} '
                  f'r={row["mean_rank"]:5.1f} k={row["mean_interval"]:4.1f} '
                  f't={row["wall_time"]:6.1f}s {row["stop"]}', flush=True)
    if fh:
        fh.close()


KEYS = ('iterations', 'f_best', 'final_rank', 'mean_rank', 'mean_interval')


def repro_check():
    """Two identical runs in separate processes must agree exactly."""
    task = ('check', 'repro', dlr('check', [])[2], 0.3, 'Rotated Ellipsoid',
            30, 3)
    with ProcessPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(run_single, [task, task], [False, False])
    for k in KEYS:
        print(f'{k:14s} {a[k]!r:>25} {b[k]!r:>25}')
    print('REPRODUCIBLE' if all(a[k] == b[k] for k in KEYS)
          else 'NOT REPRODUCIBLE')


def trace_check():
    """Runs with and without trace recording must agree exactly."""
    ok = True
    for cfg in (dlr('check', []), cma('check', [])):
        task = ('check', cfg[1], cfg[2], cfg[3], 'Ellipsoid', 30, 0)
        a = run_single(task, trace=False)
        b = run_single(task, trace=True)
        same = all(a[k] == b[k] for k in KEYS)
        ok &= same
        print(f'{cfg[1]:45s} iters {a["iterations"]} / {b["iterations"]}, '
              f'trace rows {len(b["_trace"])}: '
              f'{"IDENTICAL" if same else "DIFFERENT"}')
    print('TRACE OK' if ok else 'TRACE CHANGES RESULTS')


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'A'
    if stage == 'repro':
        repro_check()
    elif stage == 'tracecheck':
        trace_check()
    else:
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        max_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else None
        run_stage(stage, workers, max_seeds)
