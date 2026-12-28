"""DLR-CMA-ES parameter study (seamaze v0.0.13): settings, configurations
of stages A-E and the single-run worker. See PLAN.md.

A configuration is a tuple (group, label, kwargs, s0, functions):
    group      stage name ('A', 'B', ...)
    label      unique label, see make_label()
    kwargs     solver keyword arguments; '_solver' selects the solver class
    s0         initial step size as a fraction of the search range width
    functions  list of function names
A task is (group, label, kwargs, s0, function, n, seed).
"""

import os

# Avoid BLAS/numba oversubscription in parallel workers (must precede numpy)
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Solver copies (corrected CMA-ES, DLR variants) live in ./variants
_VARIANTS = str(HERE / 'variants')
if _VARIANTS not in sys.path:
    sys.path.insert(0, _VARIANTS)

import csv
from math import ceil, log
from time import perf_counter

import numpy as np
from numba import njit

from seamaze.benchmarks import (
    BentCigar, Discus, Ellipsoid, Rastrigin, Rosenbrock, RotatedEllipsoid,
    Sphere)
from seamaze.optimizers import CMAES, DLRCMAES

# %% Global settings (PLAN.md, section 3)

NDIM = 100
TARGET = 1e-8
BUDGET_FACTOR = 3e4            # evaluation budget = BUDGET_FACTOR * n
WALL_CAP = 2700                # safety cap per run at n = 100 (seconds)
S0_DEFAULT = 0.3               # sigma0 = S0 * width of the search range
TOL_DEFAULT = 1e-2             # library default low_rank_energy_tolerance
TRACE_EVERY = 10               # trace interval (iterations), seed 0 only
TRACE_SEEDS = {0}
# Stage F (PLAN_SKALIERUNG.md): traces for all seeds of F2 and F3, so that
# the run time can be attributed to the rank; none for F1 (timing only)
STAGE_TRACE_SEEDS = {'F0': {0}, 'F1': set(), 'F2': {0, 1, 2}, 'F3': {0, 1}}
# Overrides for runs with a fixed number of iterations (as in stage K2)
NO_STOP = {'fitness_threshold': -np.inf, 'sigma_threshold': 0.0}

class RandomObjective:
    """Stage K2 (PLAN_KOVARIANZ.md): f(x) = uniform random number, i.e.
    random selection without information. Own generator, reseeded per run
    by run_single; does not touch the global numpy or numba generators."""

    def __init__(self, n):
        self.ndim = n
        self.bounds = (np.full(n, -5.0), np.full(n, 5.0))
        self._rng = np.random.default_rng(0)

    def reseed(self, seed):
        self._rng = np.random.default_rng(20_000 + seed)

    def __call__(self, x):
        return float(self._rng.random())


FUNCTIONS = {
    'Random': RandomObjective,
    'Sphere': Sphere,
    'Bent-Cigar': BentCigar,
    'Discus': Discus,
    'Ellipsoid': Ellipsoid,
    'Rotated Ellipsoid': RotatedEllipsoid,
    'Rosenbrock': Rosenbrock,
    'Rastrigin': Rastrigin,
    }
SMOOTH = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid',
          'Rosenbrock']
ALL = SMOOTH + ['Rastrigin']

# Seeds per function (Rosenbrock depends strongly on the start point)
SEEDS = {'Rosenbrock': 10}
DEFAULT_SEEDS = 5


def n_seeds(fname):
    return SEEDS.get(fname, DEFAULT_SEEDS)


def wall_cap(n):
    """Safety cap per run, grows with n^2."""
    return WALL_CAP * max(1.0, (n / 100) ** 2)


def default_pop(n):
    return 4 + int(3 * log(n))


LAM0 = default_pop(NDIM)       # 17


# %% Labels and configurations

def make_label(solver, lam, s0, interval, rank=None, tol=None):
    """Unique label, e.g. 'DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 |
    int=auto' or 'CMA-ES korr. | lam=17 | s0=0.3 | int=1'."""
    parts = [solver, f'lam={lam}', f's0={s0:g}']
    if rank is not None:
        parts.append(rank)
    if tol is not None:
        parts.append(f'tol={tol:g}')
    parts.append(f'int={"auto" if interval is None else interval}')
    return ' | '.join(parts)


def cma(group, funcs, lam=LAM0, s0=S0_DEFAULT, interval=1):
    """Library CMA-ES (path fix included since ec782a1). interval=None:
    library default (ceil(sqrt(1/c_c)) = 6 at n = 100)."""
    kw = {'_solver': 'cmaes_fixed', 'number_of_individuals': lam}
    if interval is not None:
        kw['update_interval'] = interval
    return (group, make_label('CMA-ES korr.', lam, s0, interval), kw, s0,
            funcs)


def dlr(group, funcs, rank='adaptive', lam=LAM0, s0=S0_DEFAULT,
        interval=None, tol=TOL_DEFAULT, n=NDIM):
    """Library DLR-CMA-ES. rank: 'adaptive', 'full' or an int (fixed rank).
    interval=None: adaptive interval (library default)."""
    kw = {'number_of_individuals': lam}
    if rank == 'adaptive':
        kw['low_rank_energy_tolerance'] = tol
        rank_txt, tol_txt = 'adaptive', tol
    else:
        r = n if rank == 'full' else int(rank)
        kw['low_rank_is_adaptive'] = False
        kw['low_rank_init_dimension'] = r
        rank_txt, tol_txt = ('full' if rank == 'full' else f'r={r}'), None
    if interval is not None:
        kw['update_interval'] = interval
    return (group, make_label('DLR', lam, s0, interval, rank_txt, tol_txt),
            kw, s0, funcs)


FIXED_RANKS = [1, 2, 5, 10, 25, 50]

# Best fixed rank r* per function from stage A (adaptive interval; most
# successes, then fewest evaluations, ties within 3 % -> smaller rank).
# Written by analysis/analyze_A.py; stages B and E need it.
_R_STAR_FILE = HERE / 'results' / 'A' / 'r_star.json'
R_STAR = ({k: int(v) for k, v in __import__('json').loads(
    _R_STAR_FILE.read_text(encoding='utf-8')).items()}
    if _R_STAR_FILE.exists() else {})


def _r_star(fname):
    if fname not in R_STAR:
        raise RuntimeError(f'R_STAR[{fname!r}] missing: run and analyse '
                           'stage A first (PLAN.md, stage B)')
    return R_STAR[fname]


def stageA_configs():
    """Rank ladder: CMA-ES, full rank, fixed ranks, adaptive rank; every DLR
    configuration with adaptive interval and with interval 1."""
    cfgs = [cma('A', ALL)]
    for interval in (None, 1):
        cfgs.append(dlr('A', ALL, 'full', interval=interval))
        for r in FIXED_RANKS:
            cfgs.append(dlr('A', SMOOTH, r, interval=interval))
        cfgs.append(dlr('A', ALL, 'adaptive', interval=interval))
    return cfgs


LAMS_B = [34, 68, 136]
LAMS_B_RASTRIGIN = [34, 68, 136, 272, 544]


def stageB_configs():
    """Population size: CMA-ES, full rank, adaptive rank, r* (adaptive
    interval for DLR)."""
    cfgs = []
    for lam in LAMS_B:
        cfgs += [cma('B', SMOOTH, lam=lam),
                 dlr('B', SMOOTH, 'full', lam=lam),
                 dlr('B', SMOOTH, 'adaptive', lam=lam)]
        for f in SMOOTH:
            cfgs.append(dlr('B', [f], _r_star(f), lam=lam))
    for lam in LAMS_B_RASTRIGIN:
        cfgs += [cma('B', ['Rastrigin'], lam=lam),
                 dlr('B', ['Rastrigin'], 'full', lam=lam),
                 dlr('B', ['Rastrigin'], 'adaptive', lam=lam)]
    return cfgs


S0_C = [0.001, 0.01, 0.1, 1.0, 3.0]


def stageC_configs():
    """Initial step size: CMA-ES, full rank, adaptive rank."""
    cfgs = []
    for s0 in S0_C:
        cfgs += [cma('C', ALL, s0=s0),
                 dlr('C', ALL, 'full', s0=s0),
                 dlr('C', ALL, 'adaptive', s0=s0)]
    return cfgs


TOLS_D = [1e-3, 5e-2, 1e-1, 3e-1]
LAMS_D = [LAM0, 68]
FUNCS_D = ['Ellipsoid', 'Rotated Ellipsoid', 'Rosenbrock', 'Rastrigin',
           'Bent-Cigar']


def stageD_configs():
    """Energy tolerance x population size (adaptive rank and interval)."""
    return [dlr('D', FUNCS_D, 'adaptive', lam=lam, tol=tol)
            for tol in TOLS_D for lam in LAMS_D]


INTERVALS_E = [2, 5, 10]
TIMING_FUNCS_E = ['Ellipsoid', 'Rotated Ellipsoid', 'Bent-Cigar']


def stageE_configs():
    """Fixed update intervals 2, 5, 10 (1 and adaptive come from stage A),
    plus CMA-ES with the library default interval (6)."""
    cfgs = [cma('E', ALL, interval=None)]
    for k in INTERVALS_E:
        cfgs += [cma('E', ALL, interval=k),
                 dlr('E', SMOOTH, 'full', interval=k),
                 dlr('E', ALL, 'adaptive', interval=k)]
        for f in SMOOTH:
            cfgs.append(dlr('E', [f], _r_star(f), interval=k))
    return cfgs


def stageE_timing_configs():
    """Clean timing (seed 0, 1 worker): all interval settings of stage E
    including interval 1 and adaptive, on TIMING_FUNCS_E."""
    base = [cma('Et', [], interval=None)]
    for k in [None, 1] + INTERVALS_E:
        if k is not None:
            base.append(cma('Et', [], interval=k))
        base += [dlr('Et', [], 'full', interval=k),
                 dlr('Et', [], 'adaptive', interval=k)]
    cfgs = [(g, lab, kw, s0, TIMING_FUNCS_E) for g, lab, kw, s0, _ in base]
    for k in [None, 1] + INTERVALS_E:
        for f in TIMING_FUNCS_E:
            cfgs.append(dlr('Et', [f], _r_star(f), interval=k))
    return cfgs


S0_R = [0.001, 3.0]


def stageR_configs():
    """Addendum to stages B and C (27.11.2026): on the Rotated Ellipsoid,
    DLR runs with interval 1, to tell the representation (a) from the
    adaptive interval (b). B and C only had DLR with adaptive interval;
    CMA-ES korr. already runs with interval 1 there. The lambda = 17 /
    s0 = 0.3 baselines with interval 1 come from stage A."""
    f = ['Rotated Ellipsoid']
    cfgs = []
    for lam in LAMS_B:
        cfgs += [dlr('R', f, 'full', lam=lam, interval=1),
                 dlr('R', f, 'adaptive', lam=lam, interval=1),
                 dlr('R', f, _r_star(f[0]), lam=lam, interval=1)]
    for s0 in S0_R:
        cfgs += [dlr('R', f, 'full', s0=s0, interval=1),
                 dlr('R', f, 'adaptive', s0=s0, interval=1)]
    return cfgs


V14_RANDOM_ITERS = 20000      # as in stage K2 (random selection)


def _v14(cfg, **extra):
    """Same configuration on seamaze 0.0.14 (variants/dlr_variant_v0014.py,
    made by make_dlr_v0014.py); new label, PLAN.md rule 10."""
    g, lab, kw, s0, fs = cfg
    return ('V14', f'{lab} | v0.0.14', {**kw, '_solver': 'dlr_v0014',
                                       **extra}, s0, fs)


def stageV14_configs():
    """Open questions of BERICHT.md section 6 on seamaze 0.0.14 (02.12.2026).
    Q1/Q2: full rank, interval 1 (Rotated Ellipsoid, Ellipsoid, Discus;
    Rotated Ellipsoid also lambda = 136). Q3: adaptive rank on the Ellipsoid
    (auto and interval 1). Q4: adaptive rank under random selection.
    References on ec782a1 come from stages A, R and K2."""
    rot = ['Rotated Ellipsoid']
    return [
        _v14(dlr('V14', ['Rotated Ellipsoid', 'Ellipsoid', 'Discus'], 'full',
                 interval=1)),
        _v14(dlr('V14', rot, 'full', lam=136, interval=1)),
        _v14(dlr('V14', ['Ellipsoid'], 'adaptive')),
        _v14(dlr('V14', ['Ellipsoid'], 'adaptive', interval=1)),
        _v14(dlr('V14', ['Random'], 'adaptive'),
             maximum_iterations=V14_RANDOM_ITERS,
             fitness_threshold=-np.inf, sigma_threshold=0.0),
        ]


def pilot_configs():
    """Stage 0 timing pilot (seed 0): the most expensive combinations."""
    heavy = ['Ellipsoid', 'Rosenbrock', 'Rastrigin']
    return [dlr('P', heavy, 'adaptive'),
            cma('P', heavy),
            dlr('P', ['Ellipsoid'], 'adaptive', interval=1),
            dlr('P', ['Ellipsoid'], 'full'),
            dlr('P', ['Ellipsoid'], 'full', interval=1),
            dlr('P', ['Rastrigin'], 'adaptive', lam=544)]


# %% Stage F: scaling over the dimension (PLAN_SKALIERUNG.md)
#
# Every F configuration function takes n (lambda = default_pop(n), full rank
# = n). Seeds per configuration are given by the kwargs key '_seeds'
# (stripped in build_tasks); '_warmup' switches on per-iteration timing in
# run_single (iterations after the warm-up are measured).

F_DIMS = {'F0': [300, 1000], 'F1': [100, 300, 1000, 3000], 'F2': [300],
          'F3': [1000]}
F_WARMUP = 30                  # F1: iterations not measured (numba, caches)
F1_MEASURE = 300               # F1: measured iterations (default)
F1_MEASURE_CMA = {1000: 100, 3000: 10}   # F1: CMA-ES at large n
F1_RANKS = [1, 5, 20, 50]
F0_SHORT = 200                 # pilot: iterations per timing run
F0_LONG = 20_000               # pilot: DLR Standard, Ellipsoid, n = 300
F2_FUNCS = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid',
            'Rotated Ellipsoid']
F2_R1_FUNCS = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid']
F3_FUNCS = ['Sphere', 'Bent-Cigar', 'Discus']


def cma_default_interval(n, lam):
    """Library default update interval of CMAES, ceil(sqrt(1/c_c)), with
    c_c from Hansen (56) and mu_eff of the positive default weights."""
    mu = lam // 2
    w = np.log((lam + 1) / 2) - np.log(np.arange(1, mu + 1))
    mu_eff = w.sum() ** 2 / (w ** 2).sum()
    c_c = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
    return ceil(np.sqrt(1 / c_c))


def _fixed(cfg, iters, seeds=1, warmup=None):
    """Run a configuration for exactly iters iterations (no target, no
    sigma stop); the iteration count becomes part of the label."""
    g, lab, kw, s0, fs = cfg
    kw = {**kw, **NO_STOP, 'maximum_iterations': iters, '_seeds': seeds}
    if warmup is not None:
        kw['_warmup'] = warmup
    return (g, f'{lab} | it={iters}', kw, s0, fs)


def _seeds(cfg, seeds):
    g, lab, kw, s0, fs = cfg
    return (g, lab, {**kw, '_seeds': seeds}, s0, fs)


def stageF0_configs(n):
    """Pilot (sequential, seed 0): CMA-ES and DLR Standard on the Ellipsoid,
    F0_SHORT iterations at n = 300 and 1000; DLR Standard F0_LONG iterations
    at n = 300 (does the rank grow?)."""
    lam, f = default_pop(n), ['Ellipsoid']
    cfgs = [_fixed(cma('F0', f, lam=lam), F0_SHORT, warmup=F_WARMUP),
            _fixed(dlr('F0', f, lam=lam, n=n), F0_SHORT, warmup=F_WARMUP)]
    if n == 300:
        cfgs.append(_fixed(dlr('F0', f, lam=lam, n=n), F0_LONG,
                           warmup=F_WARMUP))
    return cfgs


def stageF1_configs(n):
    """Time per iteration over n (Sphere, seed 0, one process). CMA-ES with
    the library default interval k is measured over a multiple of k
    iterations (at least 2k), so that the window holds whole updates."""
    lam, f = default_pop(n), ['Sphere']
    m_cma = F1_MEASURE_CMA.get(n, F1_MEASURE)
    k = cma_default_interval(n, lam)
    m_cma_def = k * max(2, ceil(m_cma / k))
    cfgs = [_fixed(cma('F1', f, lam=lam), F_WARMUP + m_cma, warmup=F_WARMUP),
            _fixed(cma('F1', f, lam=lam, interval=None),
                   F_WARMUP + m_cma_def, warmup=F_WARMUP)]
    dlrs = [dlr('F1', f, r, lam=lam, n=n) for r in F1_RANKS]
    if n <= 1000:
        dlrs.append(dlr('F1', f, 'full', lam=lam, n=n))
    dlrs.append(dlr('F1', f, 'adaptive', lam=lam, n=n))
    cfgs += [_fixed(c, F_WARMUP + F1_MEASURE, warmup=F_WARMUP) for c in dlrs]
    return cfgs


def stageF2_configs(n=300):
    """Time to target at n = 300 (seeds 0-2): CMA-ES interval 1, DLR
    Standard, DLR r = 1 (not on the Rotated Ellipsoid)."""
    lam = default_pop(n)
    return [_seeds(cma('F2', F2_FUNCS, lam=lam), 3),
            _seeds(dlr('F2', F2_FUNCS, lam=lam, n=n), 3),
            _seeds(dlr('F2', F2_R1_FUNCS, 1, lam=lam, n=n), 3)]


def stageF3_configs(n=1000):
    """n = 1000: DLR Standard to target (seeds 0, 1); CMA-ES interval 1 on
    the Sphere (seed 0) as a check of the extrapolation."""
    lam = default_pop(n)
    return [_seeds(dlr('F3', F3_FUNCS, lam=lam, n=n), 2),
            _seeds(cma('F3', ['Sphere'], lam=lam), 1)]


DIM_STAGES = {'F0': stageF0_configs, 'F1': stageF1_configs,
              'F2': stageF2_configs, 'F3': stageF3_configs}


STAGES = {
    'P': pilot_configs,
    'A': stageA_configs,
    'B': stageB_configs,
    'C': stageC_configs,
    'D': stageD_configs,
    'E': stageE_configs,
    'E_timing': stageE_timing_configs,
    'R': stageR_configs,
    'V14': stageV14_configs,
    **DIM_STAGES,
    }


def build_tasks(stage, max_seeds=None, n=NDIM):
    """All tasks of a stage. Seeds per function from SEEDS (optionally capped
    by max_seeds); E_timing uses seed 0 only; a configuration may fix its
    number of seeds with the kwargs key '_seeds'. Stages in DIM_STAGES get
    n passed to their configuration function (call once per n)."""
    tasks = []
    cfgs = STAGES[stage](n) if stage in DIM_STAGES else STAGES[stage]()
    for group, label, kwargs, s0, funcs in cfgs:
        n_fix = kwargs.get('_seeds')
        kwargs = {k: v for k, v in kwargs.items() if k != '_seeds'}
        for fname in funcs:
            if n_fix is not None:
                k = n_fix
            else:
                k = 1 if stage in ('E_timing', 'P') else n_seeds(fname)
            if max_seeds is not None:
                k = min(k, max_seeds)
            for seed in range(k):
                tasks.append((group, label, kwargs, s0, fname, n, seed))
    return tasks


def build_tasks_dims(stage, max_seeds=None):
    """Stage F: tasks for all dimensions F_DIMS[stage]."""
    return [t for n in F_DIMS[stage] for t in build_tasks(stage, max_seeds, n)]


def task_key(task):
    group, label, _, _, fname, n, seed = task
    return f'{label}|{fname}|{n}|{seed}'


# %% Solver classes

def _solver_class(name):
    """Map a solver key to its class (variants are imported lazily)."""
    if name == 'cmaes_fixed':
        # Library CMAES contains the step-size path fix since upstream
        # ec782a1; bitwise identical to the former corrected copy
        # (archiv_9c36985/variants), so the label 'CMA-ES korr.' is kept.
        return CMAES
    if name.startswith('dlr_'):
        import importlib
        return importlib.import_module(f'dlr_variant_{name[4:]}').DLRCMAES
    if name == 'dlr':
        return DLRCMAES
    if name == 'lmmaes':
        from seamaze.optimizers import LMMAES
        return LMMAES
    raise ValueError(name)


# %% Reproducibility and callback

@njit
def _seed_numba(seed):
    np.random.seed(seed)


class _Tracker:
    """Callback that only reads solver attributes (no RNG, no linear
    algebra, so the trajectory is unchanged). Collects rank and interval
    statistics and, if trace is set, a sparse trajectory."""

    def __init__(self, trace=False, timing=False):
        self.rank_sum = self.int_sum = 0
        self.rank_max = 0
        self.count = 0
        self.rows = [] if trace else None
        self.stamps = [] if timing else None   # perf_counter per iteration
        self.t0 = perf_counter()                # reset right before optimize

    def __call__(self, solver):
        if self.stamps is not None:
            self.stamps.append(perf_counter())
        n = solver._number_of_variables
        r = getattr(solver, 'rank', n)
        k = getattr(solver, '_update_interval', 1)   # LMMAES has none
        self.rank_sum += r
        self.int_sum += k
        self.count += 1
        if r > self.rank_max:
            self.rank_max = r
        if self.rows is not None and solver._opt_iter % TRACE_EVERY == 0:
            psi = getattr(solver, '_psi', None)
            self.rows.append((
                solver._opt_iter,
                solver._opt_iter * solver._pop_size,
                float(solver._result['optimal_value']),
                float(solver._sigma), r, k,
                float(psi.min()) if psi is not None else float('nan'),
                float(psi.max()) if psi is not None else float('nan'),
                perf_counter() - self.t0))


# 'wall' (seconds since start of optimize) was added for stage F; older
# trace files lack this last column
TRACE_COLS = ('iteration', 'evals', 'f_best', 'sigma', 'rank', 'interval',
              'psi_min', 'psi_max', 'wall')


def _trace_path(group, label, fname, seed, n=NDIM):
    safe = (label.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))
    dim = '' if n == NDIM else f'__n{n}'
    return (HERE / 'csv_data' / 'results' / 'traces' / group /
            f'{fname.replace(" ", "_")}__{safe}{dim}__s{seed}.csv')


def _iter_timing(stamps, t_start, warmup):
    """Milliseconds per iteration after the warm-up: median and mean of the
    per-iteration differences (the mean includes the expensive update
    iterations when the update interval is > 1, the median does not)."""
    t = np.diff(np.concatenate(([t_start], stamps)))[warmup:]
    if t.size == 0:
        return {'measured_iters': 0, 'iter_ms_median': float('nan'),
                'iter_ms_mean': float('nan')}
    return {'measured_iters': int(t.size),
            'iter_ms_median': 1e3 * float(np.median(t)),
            'iter_ms_mean': 1e3 * float(t.mean())}


# %% Single run

def run_single(task, trace=None, callback=None):
    """Run one task and return a result row. trace=None: write a trace for
    seeds in TRACE_SEEDS; True/False forces it on/off (no file is written
    when forced on, the rows are returned under '_trace').
    callback: optional extra read-only callback, called after the tracker
    in every iteration; if it has a method attach(solver), that is called
    once after the solver is constructed (stage K, cov_checks.py)."""

    group, label, kwargs, s0, fname, n, seed = task
    kwargs = dict(kwargs)
    solver_cls = _solver_class(kwargs.pop('_solver', 'dlr'))
    # Optional overrides of the fixed settings (stage K2); absent = default
    over = {k: kwargs.pop(k) for k in ('fitness_threshold', 'sigma_threshold',
                                       'maximum_iterations') if k in kwargs}
    # Stage F: per-iteration timing after `warmup` iterations
    warmup = kwargs.pop('_warmup', None)
    kwargs.pop('_seeds', None)
    # Tuning study, stage T1b: offset of the solver RNG seeds only; the
    # start point still follows `seed` (absent = 0, runs unchanged)
    rng_seed = seed + kwargs.pop('_rng_offset', 0)

    problem = FUNCTIONS[fname](n)
    if hasattr(problem, 'reseed'):
        problem.reseed(seed)
    lower, upper = np.asarray(problem.bounds[0]), np.asarray(problem.bounds[1])
    width = float(np.mean(upper - lower))
    sigma0 = s0 * width

    # Seed all RNGs used by the solver (own RNG, global numpy, numba)
    np.random.seed(rng_seed)
    _seed_numba(rng_seed)
    x0 = np.random.default_rng(10_000 + seed).uniform(lower, upper)

    pop = kwargs.get('number_of_individuals') or default_pop(n)
    budget = int(BUDGET_FACTOR * n)
    max_iter = over.get('maximum_iterations', ceil(budget / pop))

    write_trace = (trace is None
                   and seed in STAGE_TRACE_SEEDS.get(group, TRACE_SEEDS))
    tracker = _Tracker(trace=bool(trace) or write_trace,
                       timing=warmup is not None)
    if callback is None:
        cb = tracker
    else:
        def cb(s):
            tracker(s)
            callback(s)
    solver = solver_cls(
        number_of_variables=n,
        objective=problem.__call__,
        initial_sigma=sigma0,
        maximum_iterations=max_iter,
        maximum_wall_time=wall_cap(n),
        fitness_threshold=over.get('fitness_threshold', TARGET),
        fitness_window_size=50,
        tolerance=0.0,               # disables both plateau criteria
        sigma_threshold=over.get('sigma_threshold', 1e-14),
        min_log_level='critical',
        callback=cb,
        random_state=rng_seed,
        **kwargs)
    if callback is not None and hasattr(callback, 'attach'):
        callback.attach(solver)

    t0 = perf_counter()
    tracker.t0 = t0
    res = solver.optimize(x0)
    wall = perf_counter() - t0

    if write_trace:
        path = _trace_path(group, label, fname, seed, n)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(TRACE_COLS)
            w.writerows(tracker.rows)

    iters = res['iterations']
    cnt = max(tracker.count, 1)
    row = {
        'group': group, 'label': label, 'function': fname, 'n': n,
        'seed': seed, 'pop': pop, 's0': s0, 'sigma0': sigma0,
        'success': int(res['optimal_value'] < TARGET),
        'f_best': float(res['optimal_value']),
        'iterations': iters,
        'evals': iters * pop,     # evaluations = iterations x population
        'budget': budget,
        'final_rank': getattr(solver, 'rank', n),
        'mean_rank': tracker.rank_sum / cnt,
        'max_rank': tracker.rank_max,
        'mean_interval': tracker.int_sum / cnt,
        'final_sigma': float(solver._sigma),
        'wall_time': wall,
        'time_per_iter_ms': 1e3 * wall / max(iters, 1),
        'stop': res['solver_info'],
        }
    if warmup is not None:
        row['warmup'] = warmup
        row.update(_iter_timing(tracker.stamps, t0, warmup))
    if trace:
        row['_trace'] = tracker.rows
    return row
