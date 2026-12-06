"""Stage D (PLAN.md, section 5): exact condition of C at large learning-rate
factors. Is the stability of DLR-CMA-ES at large f real, or does the
Lanczos-based MAX_COND_NUM_EXCEEDED check of DLR (CLAUDE.md, section 8,
item 9) only stop too late?

Reuses CovCheck of the parameter study (../parameter_study/diagnostics/
cov_checks.py, stage K): a read-only callback that, after every `every`-th
covariance update, computes the exact spectrum of C with numpy on copies,
a numpy replica of the library's Lanczos estimate with its own generator,
and the library's stop criterion evaluated with both (stop_ex, stop_lz).
Runs stay bitwise unchanged (checked against L1/L2 in analyze_D.py).

Usage (from studies/learning_rate_study):
    python diagnostics/cond_check.py [workers]       D1 and D2

Output: csv_data/results/D/D.csv (one row per run: run_single row plus
check summary) and csv_data/results/D/traces/ (one row per checked update).
"""

import os
import sys

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parents[1]           # learning_rate_study
for _p in (str(HERE), str(HERE.parent / 'parameter_study' / 'diagnostics')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import study_lr  # noqa: E402,F401  (paths, solver wrapper for 'cma_lr')
from study_lr import lr, task_key  # noqa: E402
from study import cma, default_pop, dlr  # noqa: E402
import cov_checks as K  # noqa: E402
from run_lr import keep_awake, load_done  # noqa: E402

D_DIR = HERE / 'csv_data' / 'results' / 'D'
SEEDS = 3

# D1: n = 100, factor 16 for DLR (largest L1 factor), factor 8 for CMA-ES
# (largest factor with a success in L1); every update checked.
FUNCS_D1 = ['Discus', 'Ellipsoid', 'Rotated Ellipsoid', 'Rosenbrock']
# D2: n = 300, the L2 factors 64 and 256; every 5th update (dense eigvalsh
# at n = 300 costs ~20 ms).
FUNCS_D2 = ['Discus', 'Ellipsoid']
EVERY = {'D1': 1, 'D2': 5}


def configs():
    d1 = [lr(dlr('D1', FUNCS_D1, 'adaptive'), 16),
          lr(dlr('D1', FUNCS_D1, 1), 16),
          lr(dlr('D1', FUNCS_D1, 'full', interval=1), 16),
          lr(cma('D1', FUNCS_D1), 8)]
    lam = default_pop(300)
    d2 = [lr(c, f) for f in (64, 256)
          for c in (dlr('D2', FUNCS_D2, 'adaptive', lam=lam, n=300),
                    dlr('D2', FUNCS_D2, 1, lam=lam, n=300))]
    return [(c, 100) for c in d1] + [(c, 300) for c in d2]


def build_tasks():
    return [(g, lab, kw, s0, fname, n, seed)
            for (g, lab, kw, s0, funcs), n in configs()
            for fname in funcs for seed in range(SEEDS)]


def run_task(task):
    row = K.run_checked(task, every=EVERY[task[0]], out_dir=D_DIR,
                        lanczos=True)
    row['lr_factor'] = task[2]['lr_factor']
    return row


def main(workers):
    path = D_DIR / 'D.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(path)
    tasks = [t for t in build_tasks() if task_key(t) not in done]
    # expensive first: n = 300, then Rosenbrock, full rank and CMA-ES
    tasks.sort(key=lambda t: (-t[5], t[4] != 'Rosenbrock',
                              '| adaptive |' in t[1] or '| r=1 |' in t[1]))
    print(f'D: {len(tasks)} tasks to run ({len(done)} already done), '
          f'{workers} workers', flush=True)
    t0 = perf_counter()
    keep_awake(True)
    writer, fh = None, None
    try:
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
                print(f'[{i}/{len(tasks)} {perf_counter() - t0:6.0f}s] '
                      f'{row["label"]:58s} {row["function"]:18s} '
                      f'n={row["n"]} s={row["seed"]} ok={row["success"]} '
                      f'it={row["iterations"]:6d} '
                      f'maxC1={row["max_C1"]:.2e} '
                      f'stop_ex={row["n_stop_ex"]} stop_lz={row["n_stop_lz"]} '
                      f'checks={row["n_checked"]} '
                      f't={row["wall_time"]:6.1f}s {row["stop"]}', flush=True)
    finally:
        keep_awake(False)
        if fh:
            fh.close()
    print(f'done in {perf_counter() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
