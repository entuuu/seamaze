"""Run a stage of the iso study in parallel (PLAN.md, section 4).

Usage (from studies/iso_variant):
    python run_iso.py <stage> [workers]     stages: study_iso.STAGES
Results: csv_data/results/<stage>/<stage>.csv; traces (seed 0, every 10
iterations) in csv_data/results/traces/<stage>/; console output to
results/logs/<stage>.log (redirect). Finished tasks are skipped, so an
interrupted stage resumes with the same command. Never run two studies at
the same time (PLAN.md, rule 3).
"""

import sys

import study_iso                      # sets sys.path and thread variables
from study_iso import NDIM, build_tasks, run_single, task_key
from run_study import keep_awake, load_done  # ../parameter_study

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import log

import numpy as np
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
CSV = HERE / 'csv_data' / 'results'

TRACE_EVERY = 10
TRACE_SEEDS = {0}
TRACE_STAGES = {'I1', 'I2', 'I3', 'I4', 'I5', 'I5L', 'I4n', 'Ip', 'I4p',
                'D1', 'I7', 'I8a'}
# overlap_e1 = ||U^T e_1|| (the short direction of Discus; for other
# functions without meaning), n_short = number of kept eigenvalues lam < psi,
# n_confirmed = kept directions with |ln(lam / psi)| > ln 5 (or probe_tau)
TRACE_COLS = ('iteration', 'evals', 'f_best', 'sigma', 'rank', 'interval',
              'lam_max', 'lam_min', 'psi', 'cond', 'overlap_e1', 'n_short',
              'n_confirmed', 'wall')

# Columns of a run_single row (a crashed run gets the same ones)
ROW_KEYS = ('group', 'label', 'function', 'n', 'seed', 'pop', 's0', 'sigma0',
            'success', 'f_best', 'iterations', 'evals', 'budget',
            'final_rank', 'mean_rank', 'max_rank', 'mean_interval',
            'final_sigma', 'wall_time', 'time_per_iter_ms', 'stop')
TIMING_KEYS = ('warmup', 'measured_iters', 'iter_ms_median', 'iter_ms_mean')
ISO_KEYS = ('final_lam_max', 'final_lam_min', 'final_psi', 'final_cond',
            'max_cond', 'nonpos_eig', 'psi_clamped', 'reorth',
            'trace_dev_max')
# Stages I7, I8a: first iteration (multiple of TRACE_EVERY) with at least one
# confirmed direction and with rank <= 2; empty if never or not adaptive iso
PROBE_STAGES = {'I7', 'I8a'}
PROBE_KEYS = ('first_confirmed', 'first_rank2')
NAN = float('nan')


def spectrum(solver):
    """(lam_max, lam_min, psi, cond) of the iso variant, else NaN."""
    lam = getattr(solver, '_lam', None)
    if lam is None:
        return NAN, NAN, NAN, NAN
    top, low, psi = float(lam.max()), float(lam.min()), float(solver._psi_iso)
    if lam.size < solver._number_of_variables:
        return top, low, psi, max(top, psi) / min(low, psi)
    return top, low, psi, top / low


def short_directions(solver):
    """(||U^T e_1||, number of lam_j < psi) of the iso variant, else NaN."""
    lam = getattr(solver, '_lam', None)
    if lam is None:
        return NAN, NAN
    n_short = (int((lam < solver._psi_iso).sum())
               if lam.size < solver._number_of_variables else NAN)
    return float(np.linalg.norm(solver._basis[0])), n_short


def confirmed_directions(solver):
    """Kept directions that count as confirmed by the probe rule, else NaN."""
    lam = getattr(solver, '_lam', None)
    if lam is None or lam.size >= solver._number_of_variables:
        return NAN
    tau = getattr(solver, '_probe_tau', log(5.0))
    return int((np.abs(np.log(lam / solver._psi_iso)) > tau).sum())


class Recorder:
    """Read-only callback: trace, largest condition number (both every
    TRACE_EVERY iterations), final state of the iso variant. start_rotation
    R: the run starts at R^T x0 instead of x0 (rotated functions)."""

    def __init__(self, trace, start_rotation=None):
        self.start_rotation = start_rotation
        self.rows = [] if trace else None
        self.max_cond = NAN
        self.first = dict.fromkeys(PROBE_KEYS, '')
        self.solver = None
        self.t0 = perf_counter()

    def attach(self, solver):
        self.solver = solver
        if self.start_rotation is not None:
            optimize, rot = solver.optimize, self.start_rotation
            solver.optimize = lambda x0: optimize(rot.T @ x0)
        self.t0 = perf_counter()

    def __call__(self, s):
        if s._opt_iter % TRACE_EVERY:
            return
        spec = spectrum(s)
        if spec[3] == spec[3]:
            self.max_cond = max(spec[3], 0.0 if self.max_cond
                                != self.max_cond else self.max_cond)
        confirmed = confirmed_directions(s)
        if confirmed == confirmed:
            if self.first['first_confirmed'] == '' and confirmed >= 1:
                self.first['first_confirmed'] = s._opt_iter
            if self.first['first_rank2'] == '' and s.rank <= 2:
                self.first['first_rank2'] = s._opt_iter
        if self.rows is not None:
            self.rows.append((
                s._opt_iter, s._opt_iter * s._pop_size,
                float(s._result['optimal_value']), float(s._sigma),
                getattr(s, 'rank', s._number_of_variables),
                s._update_interval, *spec, *short_directions(s),
                confirmed, perf_counter() - self.t0))

    def columns(self):
        s = self.solver
        if s is None or not hasattr(s, '_lam'):
            return dict.fromkeys(ISO_KEYS, '')
        return dict(zip(ISO_KEYS, (
            *spectrum(s), self.max_cond, s._count_nonpos_eig,
            s._count_psi_clamped, s._count_reorth, s._trace_dev_max)))


def trace_path(task):
    group, label, _, _, fname, _, seed = task
    safe = (label.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))
    return (CSV / 'traces' / group /
            f'{fname.replace(" ", "_")}__{safe}__s{seed}.csv')


def crash_row(task, rec, exc, wall):
    """A run that raised counts as a failure."""
    group, label, _, s0, fname, n, seed = task
    row = dict.fromkeys(ROW_KEYS, NAN)
    s = rec.solver
    if s is not None:
        row.update(pop=s._pop_size, iterations=s._opt_iter,
                   evals=s._opt_iter * s._pop_size,
                   f_best=float(s._result['optimal_value']))
    row.update(group=group, label=label, function=fname, n=n, seed=seed,
               s0=s0, success=0, wall_time=wall,
               stop=f'EXCEPTION {type(exc).__name__}: {exc}')
    return row


def run_task(task):
    """run_single without its own trace files (they would go to the
    parameter study) plus the iso columns."""
    rec = Recorder(task[0] in TRACE_STAGES and task[6] in TRACE_SEEDS,
                   study_iso.rotation_of(task[4], task[5]))
    t0 = perf_counter()
    try:
        row = run_single(task, trace=False, callback=rec)
    except Exception as exc:
        row = crash_row(task, rec, exc, perf_counter() - t0)
    row = {**dict.fromkeys(ROW_KEYS + TIMING_KEYS, ''), **row,
           **rec.columns()}
    if task[0] in PROBE_STAGES:
        row.update(rec.first)
    if rec.rows:
        path = trace_path(task)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(TRACE_COLS)
            w.writerows(rec.rows)
    return row


def _cost(task):
    """Expensive first: at n > 100 the Ellipsoid and the rotated runs of the
    library, then interval 1 before default, high rank first."""
    kw, fname, n = task[2], task[4], task[5]
    slow = n > NDIM and (fname == 'Ellipsoid' or fname in
                         study_iso.ROTATIONS)
    return (not slow, kw.get('update_interval') != 1,
            -kw.get('low_rank_init_dimension', 0))


def run_stage(stage, workers):
    path = CSV / stage / f'{stage}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(path)
    tasks = sorted((t for t in build_tasks(stage) if task_key(t) not in done),
                   key=_cost)
    print(f'{stage}: {len(tasks)} tasks to run ({len(done)} already done), '
          f'{workers} workers', flush=True)
    t0 = perf_counter()
    keep_awake(True)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_task, t): t for t in tasks}
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    row = fut.result()
                except Exception as exc:      # keep the stage running
                    print(f'FAILED {task_key(futures[fut])}: {exc!r}',
                          flush=True)
                    continue
                new = not path.exists()
                with open(path, 'a', newline='') as fh:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(f'[{i}/{len(tasks)} {perf_counter() - t0:6.0f}s] '
                      f'{row["label"]:52s} {row["function"]:18s} '
                      f's={row["seed"]} ok={row["success"]} '
                      f'f={row["f_best"]:.2e} evals={row["evals"]:8} '
                      f't={row["wall_time"]:6.1f}s '
                      f'ms={row["time_per_iter_ms"]:5.2f} {row["stop"]}',
                      flush=True)
    finally:
        keep_awake(False)
    print(f'done in {perf_counter() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    run_stage(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
