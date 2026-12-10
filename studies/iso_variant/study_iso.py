"""Stage I (PLAN.md, section 4): configurations and tasks.

Reuses the settings, run_single and make_label of the parameter study
(../parameter_study/study.py, not changed). The solver is the variant
variants/dlr_variant_iso.py (class DLRCMAESIso), solver key 'dlr_iso'.

A configuration is (group, label, kwargs, s0, functions), a task is
(group, label, kwargs, s0, function, n, seed), as in study.py.

References for I1 and I2 (same functions, n, seeds, target, budget) are
not run again but read from ../parameter_study/csv_data/results: stage A
(CMA-ES interval 1; library DLR r = 1, 10, 50, n with interval 1 and
default) and stage E (CMA-ES default interval).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_PARAM = HERE.parent / 'parameter_study'
for _p in (str(_PARAM), str(HERE / 'variants'), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import study  # noqa: E402  (path set above)
from study import (  # noqa: E402
    LAM0, NDIM, S0_DEFAULT, SMOOTH, TOL_DEFAULT, _fixed, cma, dlr,
    make_label, n_seeds, run_single, task_key)

from rotated import Rotated, haar_rotation  # noqa: E402

__all__ = ['STAGES', 'build_tasks', 'run_single', 'task_key', 'iso']

# study._solver_class expects the class name DLRCMAES in every variant;
# the iso class has its own name (run_single looks this up at call time,
# worker processes import this module too)
_library_solver_class = study._solver_class


def _solver_class(name):
    if name == 'dlr_iso':
        from dlr_variant_iso import DLRCMAESIso
        return DLRCMAESIso
    return _library_solver_class(name)


study._solver_class = _solver_class


def iso(group, funcs, rank, interval=None, lam=LAM0, s0=S0_DEFAULT, n=NDIM):
    """DLR-CMA-ES with isotropic remainder. rank: 'adaptive', 'full' or an
    int. interval=None: rank-dependent default as in the library."""
    kw = {'_solver': 'dlr_iso', 'number_of_individuals': lam}
    if rank == 'adaptive':
        kw['low_rank_energy_tolerance'] = TOL_DEFAULT
        rank_txt, tol = 'adaptive', TOL_DEFAULT
    else:
        r = n if rank == 'full' else int(rank)
        kw['low_rank_is_adaptive'] = False
        kw['low_rank_init_dimension'] = r
        rank_txt, tol = ('full' if rank == 'full' else f'r={r}'), None
    if interval is not None:
        kw['update_interval'] = interval
    return (group, make_label('DLR-Iso', lam, s0, interval, rank_txt, tol),
            kw, s0, funcs)


# %% I1 full rank, I2 fixed rank

RANKS_I2 = [1, 10, 50]


def stageI1_configs():
    return [iso('I1', SMOOTH, 'full', interval=k) for k in (1, None)]


def stageI2_configs():
    """r = 1 only with interval 1: the default interval is 1 there too
    (ceil(sqrt(r / (n c_c))) = 1 for r <= 3), the runs would be equal."""
    return [iso('I2', SMOOTH, r, interval=k)
            for r in RANKS_I2 for k in (1, None) if (r, k) != (1, None)]


# %% I3 rotations, I4 adaptive rank (PLAN.md, section 5, step 5; DRAFT: the
# ranks of I3 are to be fixed with the user after I1 and I2)

ROTATED_BASE = ['Ellipsoid', 'Discus', 'Bent-Cigar', 'Rosenbrock']
N_ROTATIONS = 3
ROTATIONS = {f'{f} R{k}': (f, 1000 + k)        # name: (function, Haar seed)
             for f in ROTATED_BASE for k in range(1, N_ROTATIONS + 1)}
RANKS_I3 = ['full', 1, 10]


def rotation_of(fname, n):
    """Rotation matrix of a rotated function, None for the others.
    run_iso.py starts rotated runs at R^T x0, so that f~ = f(R x) starts
    at the same function value as the unrotated run with this seed."""
    if fname not in ROTATIONS:
        return None
    return haar_rotation(n, ROTATIONS[fname][1])


def _make_rotated(fname):
    def make(n):
        base = study.FUNCTIONS[ROTATIONS[fname][0]](n)
        return Rotated(base, rotation_of(fname, n))
    return make


for _f in ROTATIONS:
    study.FUNCTIONS.setdefault(_f, _make_rotated(_f))


def stageI3_configs():
    """Rotated functions, interval 1; the unrotated runs come from stage A
    (CMA-ES, library) and I1 / I2 (iso)."""
    f = list(ROTATIONS)
    cfgs = [cma('I3', f)]
    for r in RANKS_I3:
        cfgs += [dlr('I3', f, r, interval=1), iso('I3', f, r, interval=1)]
    return cfgs


def stageI4_configs():
    """Adaptive rank: iso on the functions of I1 (library from stage A),
    iso and library on the rotated functions."""
    f = list(ROTATIONS)
    cfgs = []
    for k in (1, None):
        cfgs += [iso('I4', SMOOTH, 'adaptive', interval=k),
                 iso('I4', f, 'adaptive', interval=k),
                 dlr('I4', f, 'adaptive', interval=k)]
    return cfgs


# %% Pilots (short, for the run time estimate)

PILOT_ITERS = 20_000


def _capped(cfg, iters):
    """Same configuration, stopped after iters iterations at the latest."""
    g, lab, kw, s0, fs = cfg
    return (g, f'{lab} | max_it={iters}', {**kw, 'maximum_iterations': iters},
            s0, fs)


def stageIp_configs():
    """Every I1/I2 configuration, seed 0, at most PILOT_ITERS iterations."""
    cfgs = stageI1_configs() + stageI2_configs()
    return [_capped(('Ip', *c[1:]), PILOT_ITERS) for c in cfgs]


def stageI4p_configs():
    """Pilot for I4: adaptive rank, interval 1, seed 0, capped."""
    return [_capped(iso('I4p', SMOOTH, 'adaptive', interval=1), PILOT_ITERS)]


def stageIt_configs():
    """Time per iteration on this machine (Ellipsoid, seed 0, run with one
    worker): CMA-ES, library and iso, 300 iterations after a warm-up."""
    f = ['Ellipsoid']
    cfgs = [cma('It', f), cma('It', f, interval=None)]
    for r in (1, 10, 50, 'full'):
        for k in (1, None):
            if (r, k) != (1, None):
                cfgs += [dlr('It', f, r, interval=k),
                         iso('It', f, r, interval=k)]
    return [_fixed(c, 330, warmup=30) for c in cfgs]


def stageIr_configs():
    """Do the stage A references reproduce on this machine? (seed 0)"""
    return [cma('Ir', ['Sphere', 'Bent-Cigar']),
            dlr('Ir', ['Sphere', 'Bent-Cigar'], 1, interval=1),
            dlr('Ir', ['Sphere', 'Bent-Cigar'], 10, interval=1)]


# stage: (configurations, number of seeds or None = study.SEEDS)
STAGES = {'I1': (stageI1_configs, None),
          'I2': (stageI2_configs, None),
          'I3': (stageI3_configs, None),
          'I4': (stageI4_configs, None),
          'Ip': (stageIp_configs, 1),
          'I4p': (stageI4p_configs, 1),
          'It': (stageIt_configs, 1),
          'Ir': (stageIr_configs, 1),
          # same as It / Ir, own result files for the second machine
          'It_ryzen': (stageIt_configs, 1),
          'Ir_ryzen': (stageIr_configs, 1)}


def build_tasks(stage, n=NDIM):
    """All tasks of a stage. Seeds as in the parameter study (5, Rosenbrock
    10), so that every run has its reference run in stage A."""
    make, seeds = STAGES[stage]
    tasks = []
    for group, label, kwargs, s0, funcs in make():
        kwargs = {k: v for k, v in kwargs.items() if k != '_seeds'}
        for fname in funcs:
            for seed in range(seeds or n_seeds(fname)):
                tasks.append((group, label, kwargs, s0, fname, n, seed))
    return tasks
