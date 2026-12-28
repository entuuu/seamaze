"""Run a stage of the tuning study in parallel (PLAN.md).

Usage (from studies/parameter_tuning):
    python run_tune.py <stage> [workers]   e.g. T0p, T0h; default 4 workers
    python run_tune.py idcheck             variant == library and L variants
    python run_tune.py ratecheck           checks of the rate rule (T8)
    python run_tune.py capcheck            checks of the rank cap (T11)
    python run_tune.py factorcheck         constant factors above 64 (T11r)

Results: csv_data/results/<stage>/<stage>.csv, traces in
csv_data/results/traces/<stage>/; console output to results/logs/<stage>.log
(redirect). Finished tasks are skipped, so an interrupted stage resumes
with the same command. Windows is kept awake while the stage runs.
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

from study_tune import (POINTS, TRACE_SEEDS, TRACE_STAGES, build_tasks,
                        run_single, task_key, tune)

import space
from study import TRACE_COLS, cma, dlr   # parameter study (path: study_tune)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
CSV = HERE / 'csv_data' / 'results'

# Expensive first for load balancing
ORDER_F = {'Ellipsoid': 0, 'Rosenbrock': 1, 'Rotated Ellipsoid': 2,
           'Turned Ellipsoid': 0}


def _order(task):
    return (ORDER_F.get(task[4], 9), task[2].get('low_rank_energy_tolerance',
                                                 1.0))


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


class _Progress:
    """Read-only callback: last iteration, population and best value, so a
    run that raises still yields its consumed evaluations."""

    def __init__(self):
        self.iters, self.pop, self.f_best = 0, None, float('nan')

    def __call__(self, s):
        self.iters, self.pop = s._opt_iter, s._pop_size
        self.f_best = float(s._result['optimal_value'])


# Columns of a run_single row (crash rows must have the same columns)
ROW_KEYS = ('group', 'label', 'function', 'n', 'seed', 'pop', 's0', 'sigma0',
            'success', 'f_best', 'iterations', 'evals', 'budget',
            'final_rank', 'mean_rank', 'max_rank', 'mean_interval',
            'final_sigma', 'wall_time', 'time_per_iter_ms', 'stop')


def _crash_row(task, prog, exc, wall):
    """Failed run with the evaluations consumed until the exception
    (PLAN.md, section 8: crashes count as failures)."""
    group, label, kwargs, s0, fname, n, seed = task
    pop = prog.pop or kwargs.get('number_of_individuals')
    nan = float('nan')
    row = dict.fromkeys(ROW_KEYS, nan)
    row.update({'group': group, 'label': label, 'function': fname, 'n': n,
                'seed': seed, 'pop': pop, 's0': s0, 'success': 0,
                'f_best': prog.f_best, 'iterations': prog.iters,
                'evals': prog.iters * pop, 'budget': nan,
                'wall_time': wall,
                'stop': f'EXCEPTION {type(exc).__name__}: {exc}'})
    return row


def run_task(task):
    """run_single with the trace returned and written here, so all data of
    this study stays in this folder. An exception in the solver gives a
    failed row instead of a missing one."""
    prog = _Progress()
    t0 = perf_counter()
    try:
        row = run_single(task, trace=(task[6] in TRACE_SEEDS
                                      or task[0] in TRACE_STAGES),
                         callback=prog)
    except Exception as exc:                  # solver crash, e.g. LinAlgError
        row = _crash_row(task, prog, exc, perf_counter() - t0)
        if 'maximum_iterations' in task[2]:
            row['budget'] = task[2]['maximum_iterations'] * row['pop']
        return row
    rows = row.pop('_trace', None)
    if rows is not None:
        path = trace_path(task)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(TRACE_COLS)
            w.writerows(rows)
    # run_single reports the budget of study.py; the real one follows from
    # the iteration cap of the task (T1/T2: 1e4 n)
    if 'maximum_iterations' in task[2]:
        row['budget'] = task[2]['maximum_iterations'] * row['pop']
    return row


def _extra_columns(task):
    """Parameter values of a tuning configuration (empty for library
    configurations)."""
    point = POINTS.get(task[1])
    if point is None:
        return {k: '' for k in space.NAMES}
    return dict(point)


def run_stage(stage, workers):
    folder = RESULTS / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = CSV / stage / f'{stage}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(path)
    all_tasks = build_tasks(stage)
    if stage == 'T1':
        from study_tune import t1_design
        (folder / 'T1_trajectories.json').write_text(
            json.dumps(t1_design(), indent=1), encoding='utf-8')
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
            task = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:          # keep the stage running
                print(f'FAILED {task_key(task)}: {exc!r}', flush=True)
                continue
            row.update(_extra_columns(task))
            if writer is None:
                new = not path.exists()
                fh = open(path, 'a', newline='')
                writer = csv.DictWriter(fh, fieldnames=list(row))
                if new:
                    writer.writeheader()
            writer.writerow(row)
            fh.flush()
            print(f'[{i}/{len(tasks)} {perf_counter() - t0:7.0f}s] '
                  f'{row["label"][:110]:110s} {row["function"]:18s} '
                  f's={row["seed"]} ok={row["success"]} '
                  f'f={row["f_best"]:.2e} evals={row["evals"]:8d} '
                  f'r={row["mean_rank"]:5.1f} k={row["mean_interval"]:4.1f} '
                  f't={row["wall_time"]:6.1f}s {row["stop"]}', flush=True)
    if fh:
        fh.close()


KEYS = ('iterations', 'f_best', 'final_rank', 'mean_rank', 'mean_interval',
        'final_sigma')


def _as_tune(cfg, **changes):
    """Same configuration on dlr_variant_tune with the given parameters
    (everything else at the library default), full budget."""
    g, lab, kw, s0, fs = cfg
    point = {**space.default_point(), **changes}
    _, tlab, tkw, _, _ = tune(g, point, fs, budget_factor=None)
    tkw = {**kw, **tkw, '_solver': 'dlr_tune'}
    return (g, f'{lab} | {tlab}', tkw, s0, fs)


def _lr(cfg, factor):
    g, lab, kw, s0, fs = cfg
    return (g, f'{lab} | lr={factor:g}',
            {**kw, '_solver': 'dlr_lr', 'lr_factor': float(factor)}, s0, fs)


def _lrsplit_diag(cfg, fd):
    g, lab, kw, s0, fs = cfg
    return (g, f'{lab} | d={fd:g}',
            {**kw, '_solver': 'dlr_lrsplit', 'lr_one_d': float(fd),
             'lr_mu_d': float(fd), 'lr_w': None}, s0, fs)


def id_check():
    """PLAN.md, section 4: Rotated Ellipsoid, n = 30, seed 3.
    IDENTICAL expected:
      library DLR Standard          == tune, all defaults
      library DLR full, interval 1  == tune, all defaults
      dlr_lr, lr_factor = 16        == tune, all four factors 16
      dlr_lrsplit, f_d = 16 (L5)    == tune, g1 = gmu = 16
      library DLR, interval 1       == tune, kappa = 0
    DIFFERENT expected (the new arguments act):
      library DLR Standard          vs tune, pup = 1, pdown = 10
      library DLR Standard          vs tune, kappa = 2"""
    std = dlr('check', [], 'adaptive')
    full1 = dlr('check', [], 'full', interval=1, n=30)
    int1 = dlr('check', [], 'adaptive', interval=1)
    # kappa = 0 on DLR Standard (no update_interval, so the rule is used)
    std_k0 = _as_tune(std, kappa=0.0)
    pairs = [
        (std, _as_tune(std), True),
        (full1, _as_tune(full1), True),
        (_lr(std, 16), _as_tune(std, f1u=16.0, fmuu=16.0), True),
        (_lrsplit_diag(std, 16), _as_tune(std, g1=16.0, gmu=16.0), True),
        (int1, std_k0, True),
        (std, _as_tune(std, pup=1, pdown=10), False),
        (std, _as_tune(std, kappa=2.0), False),
        ]
    ok = True
    for cfg, var, expect_same in pairs:
        a = run_single(('check', cfg[1], cfg[2], cfg[3], 'Rotated Ellipsoid',
                        30, 3), trace=False)
        b = run_single(('check', var[1], var[2], var[3], 'Rotated Ellipsoid',
                        30, 3), trace=False)
        same = all(a[k] == b[k] for k in KEYS)
        good = same == expect_same
        ok &= good
        print(f'{"OK " if good else "BAD"} {cfg[1][:40]:40s} vs '
              f'{var[1][-60:]:60s} iters {a["iterations"]} / '
              f'{b["iterations"]}, rank {a["mean_rank"]:.2f} / '
              f'{b["mean_rank"]:.2f}, int {a["mean_interval"]:.2f} / '
              f'{b["mean_interval"]:.2f}: '
              f'{"IDENTICAL" if same else "DIFFERENT"}', flush=True)
    ok &= seed_check()
    print('IDCHECK OK' if ok else 'IDCHECK FAILED')
    return ok


def seed_check():
    """Start points of the tuning seeds (>= 100) differ from those of the
    evaluation seeds (0-9); same rule as run_single."""
    import numpy as np
    x = {s: np.random.default_rng(10_000 + s).uniform(-5, 5, 100)
         for s in list(range(10)) + list(range(100, 110))}
    clash = [(a, b) for a in range(10) for b in range(100, 110)
             if np.array_equal(x[a], x[b])]
    print(f'seed check: start point x0[0] seed 0 = {x[0][0]:+.4f}, '
          f'seed 100 = {x[100][0]:+.4f}; equal pairs: {len(clash)}',
          flush=True)
    return not clash


# Factors c_1(m) / c_1 and c_mu(m) / c_mu of the rules, computed by hand
# from Eq. (36), (37) outside this code (PLAN_RATENREGEL.md, section 2):
# (rule, n, r): (factor on c_1, factor on c_mu)
RATE_TABLE = {('A', 30, 1): (9.0, 9.8), ('A', 30, 4): (3.8, 4.2),
              ('B', 30, 30): (1.1, 1.2),
              ('A', 100, 1): (39.5, 41.6), ('A', 100, 4): (16.2, 17.0),
              ('A', 100, 100): (1.6, 1.6), ('B', 100, 1): (26.5, 27.9),
              ('B', 100, 10): (7.0, 7.3), ('B', 100, 100): (1.6, 1.6),
              ('A', 300, 1): (155.4, 161.3), ('A', 300, 10): (28.9, 30.0),
              ('B', 300, 4): (52.3, 54.3), ('A', 300, 300): (2.1, 2.2)}


def _fresh(rule, n, r):
    """New solver of the rate variant at rank r (never run)."""
    from study import _solver_class, default_pop
    return _solver_class('dlr_tunerate')(
        number_of_variables=n, objective=lambda x: 0.0, initial_sigma=1.0,
        number_of_individuals=default_pop(n), low_rank_init_dimension=r,
        interval_kappa=0.0, rate_rule=rule, min_log_level='critical')


class _RateCheck:
    """Read-only callback: after every generation the rates of the low-rank
    part, the diagonal and the weights equal those of a new solver at the
    current rank."""

    def __init__(self, rule, n):
        self.rule, self.n, self.ref = rule, n, {}
        self.changes, self.bad, self.last = 0, 0, None

    def __call__(self, s):
        import numpy as np
        r = s.rank
        self.changes += self.last is not None and r != self.last
        self.last = r
        if r not in self.ref:
            # the constructor draws from the global numpy RNG
            state = np.random.get_state()
            f = _fresh(self.rule, self.n, r)
            np.random.set_state(state)
            self.ref[r] = (f._lr_cov, f._lr_rank_one, f._lr_rank_mu,
                           f._weights.copy())
        cov, one, mu, w = self.ref[r]
        self.bad += not (s._lr_cov == cov and s._update_interval == 1
                         and s._lr_rank_one == s._lr_rank_one_diag == one
                         and s._lr_rank_mu == s._lr_rank_mu_diag == mu
                         and np.array_equal(s._weights, w))


def rate_check():
    """PLAN_RATENREGEL.md, section 4."""
    import numpy as np
    from study_tune import default_pop, ruled, t8_fixed, t8_rule
    ok = True

    def report(good, text):
        nonlocal ok
        ok &= bool(good)
        print(f'{"OK " if good else "BAD"} {text}', flush=True)

    # 1. rule off and constant rates through the rule path == tunescale
    for fname, n, seed in (('Rotated Ellipsoid', 30, 3),
                           ('Ellipsoid', 100, 230), ('Discus', 100, 230)):
        base = t8_fixed('check', [], 16, n)
        a = run_single(('check', base[1], base[2], base[3], fname, n, seed),
                       trace=False)
        for rule in (None, 'const'):
            cfg = ruled(base, rule)
            b = run_single(('check', cfg[1], cfg[2], cfg[3], fname, n, seed),
                           trace=False)
            report(all(a[k] == b[k] for k in KEYS),
                   f'{fname}, n={n}: rule={rule} == tunescale f=16, '
                   f'iters {a["iterations"]} / {b["iterations"]}, '
                   f'rank max {a["max_rank"]} / {b["max_rank"]}')

    # 2. table, and the rates of the paper at r = 1 (diagonal) and r = n
    for (rule, n, r), (f1, fmu) in RATE_TABLE.items():
        s = _fresh(rule, n, r)
        g1 = s._lr_rank_one / s._lr_rank_one_base
        gmu = s._lr_rank_mu / s._lr_rank_mu_base
        report(abs(g1 - f1) <= 0.051 and abs(gmu - fmu) <= 0.051,
               f'table rule={rule} n={n} r={r}: {g1:.2f} / {gmu:.2f}, '
               f'expected {f1} / {fmu}')
    for n in (30, 100, 300):
        for r, m in ((1, n), (n, n * (n + 1) / 2)):
            s = _fresh('A', n, r)
            paper = 1 / (2 * (m / n + 1) * (n + 1) ** 0.75 + s._mu_eff / 2)
            report(np.isclose(s._lr_rank_one, paper, rtol=1e-14, atol=0),
                   f'paper rate n={n} m={m:g}: {s._lr_rank_one:.6e}')

    # 3. consistent rates after every rank change
    for rule, fname, n in (('A', 'Ellipsoid', 100), ('B', 'Ellipsoid', 100),
                           ('A', 'Rotated Ellipsoid', 30)):
        cfg = t8_rule('check', [], rule, n)
        chk = _RateCheck(rule, n)
        task = ('check', cfg[1], cfg[2], cfg[3], fname, n, 230)
        b = run_single(task, trace=False, callback=chk)
        a = run_single(task, trace=False)
        report(chk.bad == 0 and chk.changes > 0,
               f'{fname}, n={n}, rule={rule}: {chk.bad} wrong of '
               f'{b["iterations"]} generations, {chk.changes} rank changes, '
               f'ok={b["success"]}, evals={b["evals"]}')
        report(all(a[k] == b[k] for k in KEYS),
               '    callback leaves the run unchanged')
    print('RATECHECK OK' if ok else 'RATECHECK FAILED')
    return ok


def cap_check():
    """PLAN_N1000.md, section 6: a cap at n changes nothing, a cap at 20
    holds and the rates of rule A still follow the rank."""
    from study_tune import capped, t8_rule
    ok = True
    for fname, n, seed in (('Ellipsoid', 100, 230),
                           ('Rotated Ellipsoid', 30, 230)):
        base = t8_rule('check', [], 'A', n)
        rows = []
        for cfg in (base, capped(base, n), capped(base, 20)):
            chk = _RateCheck('A', n)
            rows.append(run_single(('check', cfg[1], cfg[2], cfg[3], fname,
                                    n, seed), trace=False, callback=chk))
            rows[-1]['bad'] = chk.bad
        a, b, c = rows
        good = (all(a[k] == b[k] for k in KEYS) and c['max_rank'] <= 20
                and not any(r['bad'] for r in rows))
        ok &= good
        print(f'{"OK " if good else "BAD"} {fname}, n={n}: no cap / cap n / '
              f'cap 20: iterations {a["iterations"]} / {b["iterations"]} / '
              f'{c["iterations"]}, max. rank {a["max_rank"]} / '
              f'{b["max_rank"]} / {c["max_rank"]}, wrong rates '
              f'{a["bad"]} / {b["bad"]} / {c["bad"]}', flush=True)
    print('CAPCHECK OK' if ok else 'CAPCHECK FAILED')
    return ok


class _AllRates:
    """Read-only callback: rates of the low-rank part, the diagonal and the
    weights are all f times the library rates in every generation."""

    def __init__(self, f, n):
        # library rates: a new solver with all factors at 1 (the attributes
        # _lr_*_base of a running solver already contain the factor)
        lib = _fresh(None, n, 1)
        self.one, self.mu = f * lib._lr_rank_one, f * lib._lr_rank_mu
        self.bad = 0

    def __call__(self, s):
        from math import isclose
        self.bad += not (
            all(isclose(x, self.one, rel_tol=1e-14) for x in
                (s._lr_rank_one, s._lr_rank_one_diag, s._lr_weights[0]))
            and all(isclose(x, self.mu, rel_tol=1e-14) for x in
                    (s._lr_rank_mu, s._lr_rank_mu_diag, s._lr_weights[1])))


def factor_check():
    """Constant factor above 64: every rate follows the factor (T11r), the
    old configuration (t8_fixed) fails this, and the run equals the one
    through the code path of the rate rules."""
    from study_tune import ruled, t8_fixed, t11_fixed
    ok = True
    for f, n in ((32, 100), (128, 100), (128, 300)):
        rows = []
        new = t11_fixed('check', [], f, n)
        for cfg in (new, ruled(new, 'const'), t8_fixed('check', [], f, n)):
            chk = _AllRates(f, n)
            task = ('check', cfg[1], cfg[2], cfg[3], 'Discus', n, 230)
            rows.append(run_single(task, trace=False, callback=chk))
            rows[-1]['bad'] = chk.bad
        a, b, old = rows
        good = (all(a[k] == b[k] for k in KEYS) and a['bad'] == b['bad'] == 0
                and (old['bad'] > 0) == (f > 64))
        ok &= good
        print(f'{"OK " if good else "BAD"} f={f}, n={n}, Discus: evals '
              f'{a["evals"]} / rule path {b["evals"]} / t8_fixed '
              f'{old["evals"]}; generations with a wrong rate {a["bad"]} / '
              f'{b["bad"]} / {old["bad"]}', flush=True)
    print('FACTORCHECK OK' if ok else 'FACTORCHECK FAILED')
    return ok


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'T0p'
    if stage == 'idcheck':
        sys.exit(0 if id_check() else 1)
    if stage == 'ratecheck':
        sys.exit(0 if rate_check() else 1)
    if stage == 'factorcheck':
        sys.exit(0 if factor_check() else 1)
    if stage == 'capcheck':
        sys.exit(0 if cap_check() else 1)
    run_stage(stage, int(sys.argv[2]) if len(sys.argv) > 2 else 4)
