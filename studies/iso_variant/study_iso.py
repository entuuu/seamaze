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
from math import log
from pathlib import Path

HERE = Path(__file__).resolve().parent
_PARAM = HERE.parent / 'parameter_study'
for _p in (str(_PARAM), str(HERE / 'variants'), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import study  # noqa: E402  (path set above)
from study import (  # noqa: E402
    LAM0, NDIM, S0_DEFAULT, SMOOTH, TOL_DEFAULT, _fixed, cma, default_pop,
    dlr, make_label, n_seeds, run_single, task_key)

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


# Options of the variant (PLAN.md 2.6): default and short label text
OPTION_DEFAULTS = {'selection': 'largest', 'k_step': 'A',
                   'rank_ref': 'trace', 'sampling': 'two',
                   'rank_rule': 'energy', 'augment': 'best'}
OPTION_LABELS = {'selection': 'sel', 'k_step': 'K', 'rank_ref': 'ref',
                 'sampling': 'z', 'rank_rule': 'rule', 'augment': 'aug'}


def iso(group, funcs, rank, interval=None, lam=LAM0, s0=S0_DEFAULT, n=NDIM,
        start=None, factor=None, wait=None, **options):
    """DLR-CMA-ES with isotropic remainder. rank: 'adaptive', 'full' or an
    int. interval=None: rank-dependent default as in the library.
    start: start rank of an adaptive run (low_rank_init_dimension),
    appended to the label as ' | r0=...'; None keeps the library default.
    factor, wait: threshold (as a factor, probe_tau = ln factor) and
    waiting time of the probe rule, appended to the label; None keeps
    the defaults 5 and 1000.
    options: selection, k_step, rank_ref, sampling, rank_rule, augment
    (PLAN.md 2.6, 2.7); only values other than the default are passed and
    appended to the label, so the labels of the default runs (I1, I2, Ip)
    stay unchanged."""
    unknown = set(options) - set(OPTION_DEFAULTS)
    assert not unknown, unknown
    options = {k: v for k, v in options.items() if v != OPTION_DEFAULTS[k]}
    kw = {'_solver': 'dlr_iso', 'number_of_individuals': lam, **options}
    if rank == 'adaptive':
        kw['low_rank_energy_tolerance'] = TOL_DEFAULT
        if start is not None:
            kw['low_rank_init_dimension'] = start
        rank_txt, tol = 'adaptive', TOL_DEFAULT
    else:
        r = n if rank == 'full' else int(rank)
        kw['low_rank_is_adaptive'] = False
        kw['low_rank_init_dimension'] = r
        rank_txt, tol = ('full' if rank == 'full' else f'r={r}'), None
    if interval is not None:
        kw['update_interval'] = interval
    label = make_label('DLR-Iso', lam, s0, interval, rank_txt, tol)
    for key in OPTION_DEFAULTS:            # fixed order
        if key in options:
            label += f' | {OPTION_LABELS[key]}={options[key]}'
    if rank == 'adaptive' and start is not None:
        label += f' | r0={start}'
    if factor is not None:
        kw['probe_tau'] = log(factor)
        label += f' | fac={factor:g}'
    if wait is not None:
        kw['probe_wait'] = wait
        label += f' | wait={wait}'
    return (group, label, kw, s0, funcs)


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


# %% I5 fixed rank with the selection found in stage D (PLAN.md, section 4)

RANKS_I5 = [10, 50]
SELECTIONS_I5 = ('deviation', 'kl')


def stageI5_configs():
    """Iso with the new eigenpair selection and K-step form B, interval 1,
    on the functions of I1/I2 and the rotated ones of I3 (380 runs)."""
    f = SMOOTH + list(ROTATIONS)
    return [iso('I5', f, r, interval=1, selection=s, k_step='B')
            for r in RANKS_I5 for s in SELECTIONS_I5]


def stageI5L_configs():
    """Library DLR at rank 50 on the rotated functions, the missing
    reference for I5 (I3 has the library only at full rank, 1 and 10)."""
    return [dlr('I5L', list(ROTATIONS), 50, interval=1)]


# %% I4n adaptive rank with the probe rule (PLAN.md 2.7 and section 4)

def stageI4n_configs():
    """Adaptive rank with the probe rule (PLAN.md 2.7) on the functions
    of I1 and the rotated ones of I3; library adaptive rotated."""
    f = SMOOTH + list(ROTATIONS)
    return [iso('I4n', f, 'adaptive', interval=1, start=10,
                rank_rule='probe', selection='logdev', k_step='B',
                augment='worst'),
            dlr('I4n', list(ROTATIONS), 'adaptive', interval=1)]


# %% I6 sensitivity of the probe rule to its two constants (PLAN.md 4)

FACTORS_I6 = (3, 5, 8, 12)
WAITS_I6 = (500, 1000, 2000)
FUNCS_I6 = ['Bent-Cigar', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid',
            'Rosenbrock']
RANDOM_ITERS_I6 = 20_000


def stageI6_configs():
    """Threshold factor x waiting time, everything else as in I4n, 5 seeds.
    The pair (5, 1000) is I4n (seeds 0-4) and runs here only on the random
    function, which has no target and stops after RANDOM_ITERS_I6
    iterations (it must stay at a small rank)."""
    cfgs = []
    for factor in FACTORS_I6:
        for wait in WAITS_I6:
            def make(funcs):
                return iso('I6', funcs, 'adaptive', interval=1, start=10,
                           factor=factor, wait=wait, rank_rule='probe',
                           selection='logdev', k_step='B', augment='worst')
            if (factor, wait) != (5, 1000):
                cfgs.append(make(FUNCS_I6))
            cfgs.append(_fixed(make(['Random']), RANDOM_ITERS_I6))
    return cfgs


# %% I7 larger dimension and waiting time, I8a automatic interval (PLAN.md 4)

# waiting times: kappa / c_mu for kappa = 0.02, 0.05, 0.10 and the fixed 1000
# (1 / c_mu = 1469, 5008, 9899; at n = 300 kappa = 0.10 is 990, i.e. the
# fixed 1000; at n = 100 the runs with 1000 exist, stages I4n and I6)
WAITS_I7 = {100: (29, 73, 147), 200: (100, 250, 501, 1000),
            300: (198, 495, 1000)}
# control with a longer wait (kappa = 0.7), Rotated Ellipsoid only
WAITS_I7_LONG = {200: 3506, 300: 6929}
WAITS_I7_ELLIPSOID = {100: WAITS_I7[100], 200: (250, 1000)}
FUNCS_I7 = ['Bent-Cigar', 'Discus', 'Rotated Ellipsoid']
RANDOM_ITERS_I7 = {100: 20_000, 200: 68_000, 300: 135_000}   # 13.6 / c_mu


def _dim(cfg, n):
    """Same configuration in dimension n (build_tasks reads '_n')."""
    g, lab, kw, s0, fs = cfg
    return (g, lab, {**kw, '_n': n}, s0, fs)


def _iso_probe(group, funcs, n, wait=None, interval=1):
    """Recommended iso variant (as in I4n) in dimension n."""
    return _dim(iso(group, funcs, 'adaptive', interval=interval,
                    lam=default_pop(n), n=n, start=10, wait=wait,
                    rank_rule='probe', selection='logdev', k_step='B',
                    augment='worst'), n)


def stageI7_configs():
    """n = 100, 200, 300 x waiting time, 3 seeds; CMA-ES and the library
    (adaptive, interval 1) at n = 200, their runs at n = 300 are stage F2
    of the parameter study."""
    cfgs = []
    for n, waits in WAITS_I7.items():
        for w in waits:
            cfgs.append(_iso_probe('I7', FUNCS_I7, n, w))
            cfgs.append(_fixed(_iso_probe('I7', ['Random'], n, w),
                               RANDOM_ITERS_I7[n]))
    for n, waits in WAITS_I7_ELLIPSOID.items():
        cfgs += [_iso_probe('I7', ['Ellipsoid'], n, w) for w in waits]
    for n, w in WAITS_I7_LONG.items():
        cfgs.append(_iso_probe('I7', ['Rotated Ellipsoid'], n, w))
    n, f = 200, FUNCS_I7 + ['Ellipsoid']
    cfgs.append(_dim(cma('I7', f, lam=default_pop(n)), n))
    cfgs.append(_dim(dlr('I7', f + ['Discus R1'], 'adaptive', interval=1,
                         lam=default_pop(n), n=n), n))
    return cfgs


def stageI8a_configs():
    """Existing automatic update interval (skipped generations are dropped),
    3 seeds; compared with interval 1 from I4n (n = 100) and I7 (n = 200,
    wait 1000)."""
    return [_iso_probe('I8a', FUNCS_I7 + ['Ellipsoid'], 100, interval=None),
            _iso_probe('I8a', FUNCS_I7, 200, interval=None)]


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


# %% Stage D, diagnosis before I3/I4 (PLAN.md, section 4)

# D1: fixed rank, every combination of eigenpair selection and K-step form,
# seed 0, interval 1, at most PILOT_ITERS iterations as in the pilot
D1_RANKS = {'Discus': (1, 10), 'Ellipsoid': (1, 10, 50),
            'Bent-Cigar': (1, 10), 'Rotated Ellipsoid': (1, 10)}
D1_SELECTIONS = ('largest', 'deviation', 'kl')
D1_K_STEPS = ('A', 'B')


def stageD1_configs():
    """54 combinations. The 7 default ones (largest, A) outside Discus are
    the pilot runs of stage Ip (same label, same code by test U8) and are
    read from there by the analysis; Discus runs again because its trace
    needs the new overlap column (overlap_e1)."""
    cfgs = []
    for fname, ranks in D1_RANKS.items():
        for r in ranks:
            for sel in D1_SELECTIONS:
                for k in D1_K_STEPS:
                    if (sel, k) == ('largest', 'A') and fname != 'Discus':
                        continue
                    cfgs.append(_capped(
                        iso('D1', [fname], r, interval=1, selection=sel,
                            k_step=k), PILOT_ITERS))
    return cfgs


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
          'I5': (stageI5_configs, None),
          'I5L': (stageI5L_configs, None),
          'I4n': (stageI4n_configs, None),
          'I6': (stageI6_configs, 5),
          'I7': (stageI7_configs, 3),
          'I8a': (stageI8a_configs, 3),
          'Ip': (stageIp_configs, 1),
          'I4p': (stageI4p_configs, 1),
          'D1': (stageD1_configs, 1),
          'It': (stageIt_configs, 1),
          'Ir': (stageIr_configs, 1),
          # same as It / Ir, own result files for the second machine
          'It_ryzen': (stageIt_configs, 1),
          'Ir_ryzen': (stageIr_configs, 1)}


def build_tasks(stage, n=NDIM):
    """All tasks of a stage. Seeds as in the parameter study (5, Rosenbrock
    10), so that every run has its reference run in stage A. A configuration
    with '_n' (stages I7, I8a) runs in that dimension instead of n."""
    make, seeds = STAGES[stage]
    tasks = []
    for group, label, kwargs, s0, funcs in make():
        dim = kwargs.get('_n', n)
        kwargs = {k: v for k, v in kwargs.items()
                  if k not in ('_seeds', '_n')}
        for fname in funcs:
            for seed in range(seeds or n_seeds(fname)):
                tasks.append((group, label, kwargs, s0, fname, dim, seed))
    return tasks
