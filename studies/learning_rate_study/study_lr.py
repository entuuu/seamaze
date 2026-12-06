"""Learning-rate study (PLAN.md): configurations of stages L0 and L1.

Reuses the settings, run_single and make_label of the parameter study
(../parameter_study/study.py). The solver is the variant
variants/dlr_variant_lr.py (made by variants/make_dlr_lr.py) with the
constructor argument lr_factor (factor on c_1 and c_mu).

A configuration is (group, label, kwargs, s0, functions), a task is
(group, label, kwargs, s0, function, n, seed), as in study.py.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_PARAM = HERE.parent / 'parameter_study'
for _p in (str(_PARAM), str(HERE / 'variants')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import study  # noqa: E402  (path set above)
from study import (  # noqa: E402
    NDIM, cma, default_pop, dlr, n_seeds, run_single, task_key)

__all__ = ['STAGES', 'build_tasks', 'run_single', 'task_key', 'lr']

# The CMA-ES control variant (variants/cma_variant_lr.py) is selected by
# the solver key 'cma_lr'. study._solver_class only knows 'cmaes_fixed',
# 'dlr' and 'dlr_*', so it is wrapped here; run_single looks the function
# up at call time. Worker processes import this module through run_lr.py,
# so they get the same wrapper. Existing keys behave unchanged.
_solver_class_param = study._solver_class


def _solver_class(name):
    # 'cma_lr': factor only; 'cma_lrrel': factor + Hansen's relative
    # condition stop (stage LC). DLR variants ('dlr_lr', 'dlr_lrbeta') go
    # through the 'dlr_*' rule of study.py.
    if name in ('cma_lr', 'cma_lrrel'):
        import importlib
        return importlib.import_module(f'cma_variant_{name[4:]}').CMAES
    return _solver_class_param(name)


study._solver_class = _solver_class

FACTORS_L0 = [1, 2, 4, 8, 16, 32]
FUNCS_L0 = ['Sphere', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid']

# Chosen after the pilot (PLAN.md, section 8): 32 fails on the Rotated
# Ellipsoid and makes full rank worse on the Sphere
FACTORS_L1 = [1, 4, 8, 16]
FUNCS_L1 = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid',
            'Rotated Ellipsoid', 'Rosenbrock']


def lr(cfg, factor):
    """Same configuration on the variant with lr_factor = factor (DLR or
    CMA-ES control); the factor becomes part of the label (never reuse a
    label)."""
    g, lab, kw, s0, fs = cfg
    solver = 'cma_lr' if kw.get('_solver') == 'cmaes_fixed' else 'dlr_lr'
    return (g, f'{lab} | lr={factor:g}',
            {**kw, '_solver': solver, 'lr_factor': float(factor)}, s0, fs)


def _base(group, funcs):
    """DLR Standard (adaptive, interval auto), r = 1 (interval auto, = 1
    here), full rank with interval 1."""
    return [dlr(group, funcs, 'adaptive'),
            dlr(group, funcs, 1),
            dlr(group, funcs, 'full', interval=1)]


def stageL0_configs():
    return [lr(c, f) for f in FACTORS_L0 for c in _base('L0', FUNCS_L0)]


def stageL1_configs():
    if not FACTORS_L1:
        raise RuntimeError('FACTORS_L1 not set: analyse the pilot L0 first')
    return [lr(c, f) for f in FACTORS_L1
            for c in _base('L1', FUNCS_L1) + [cma('L1', FUNCS_L1)]]


# L2 (PLAN.md, section 5): n = 300, lambda = 21 as in stage F2 of the
# parameter study. Factor 1 is not rerun: the F2 runs (same configuration
# and seeds) serve as reference, the variant equals the library at f = 1.
# DLR factors reach up to the heuristic ratio of degrees of freedom
# (n(n+1)/2 / 2n ~ 75 at n = 300); CMA-ES only up to 16, where it failed
# everywhere at n = 100.
N_L2 = 300
FACTORS_L2_DLR = [4, 16, 32, 64, 128, 256]   # 128, 256 added after L2
FACTORS_L2_CMA = [4, 8, 16]
FUNCS_L2 = ['Sphere', 'Discus', 'Ellipsoid']


def stageL2_configs():
    lam = default_pop(N_L2)
    cfgs = [lr(c, f) for f in FACTORS_L2_DLR
            for c in (dlr('L2', FUNCS_L2, 'adaptive', lam=lam, n=N_L2),
                      dlr('L2', FUNCS_L2, 1, lam=lam, n=N_L2))]
    cfgs += [lr(cma('L2', FUNCS_L2, lam=lam), f) for f in FACTORS_L2_CMA]
    return cfgs


# LC (PLAN.md, section 5): CMA-ES control with Hansen's relative condition
# stop, for the factors at which cma_lr stopped at the absolute bound
FACTORS_L1C = [8, 16]
FACTORS_L2C = [16, 32, 64]


def lr_rel(cfg, factor):
    """CMA-ES configuration on cma_variant_lrrel (factor + relative stop)."""
    g, lab, kw, s0, fs = cfg
    return (g, f'{lab} | stop=rel | lr={factor:g}',
            {**kw, '_solver': 'cma_lrrel', 'lr_factor': float(factor)},
            s0, fs)


def stageL1c_configs():
    return [lr_rel(cma('L1c', FUNCS_L1), f) for f in FACTORS_L1C]


def stageL2c_configs():
    lam = default_pop(N_L2)
    return [lr_rel(cma('L2c', FUNCS_L2, lam=lam), f) for f in FACTORS_L2C]


# L3 (PLAN.md, section 5): DLR Standard with the rank-dependent factor
# (n/r)^beta on c_1, c_mu (variants/dlr_variant_lrbeta.py)
BETAS_L3 = [0.5, 0.75, 1.0]


def beta(cfg, b):
    g, lab, kw, s0, fs = cfg
    return (g, f'{lab} | beta={b:g}',
            {**kw, '_solver': 'dlr_lrbeta', 'lr_beta': float(b)}, s0, fs)


def stageL3_configs():
    return [beta(dlr('L3', FUNCS_L1, 'adaptive'), b) for b in BETAS_L3]


# L4 (PLAN.md, section 5): separate factors for the low-rank part (u) and
# the target diagonal (d), and for c_1 and c_mu (variants/
# dlr_variant_lrsplit.py); DLR Standard only. Row: (lr_one_u, lr_mu_u,
# lr_one_d, lr_mu_d, lr_w), lr_w None = weights from the largest rates.
# All rows use the weights of f = 16 (lr_w = 16): with weights from its
# own rates, L4b-1 would have a negative weight sum of -2.88 instead of
# -0.91 (alpha_mu_eff binds instead of alpha_mu); see results/logs/
# idcheck.log. So all rows, K and L1 f = 16 share the same weights.
ROWS_L4 = {'L4a-d': (1, 1, 16, 16, 16),
           'L4a-u': (16, 16, 1, 1, 16),
           'L4b-1': (16, 1, 16, 1, 16),
           'L4b-mu': (1, 16, 1, 16, 16),
           'K': (1, 1, 1, 1, 16)}


def split(cfg, name, row=None):
    g, lab, kw, s0, fs = cfg
    ou, mu, od, md, w = ROWS_L4[name] if row is None else row
    wl = 'rates' if w is None else f'{w:g}'
    return (g, f'{lab} | {name} | lr1u={ou:g} lrmuu={mu:g} lr1d={od:g} '
               f'lrmud={md:g} | w={wl}',
            {**kw, '_solver': 'dlr_lrsplit', 'lr_one_u': float(ou),
             'lr_mu_u': float(mu), 'lr_one_d': float(od),
             'lr_mu_d': float(md), 'lr_w': None if w is None else float(w)},
            s0, fs)


def stageL4_configs():
    return [split(dlr('L4', FUNCS_L1, 'adaptive'), name) for name in ROWS_L4]


# L5 (PLAN.md, section 5): own factor f_d on the variances only (target
# diagonal), low-rank part at 1, weights from the largest rates (lr_w =
# None); DLR Standard only. f_d = 16 at n = 100 is L4a-d (same weights).
FACTORS_L5A = [4, 64, 256]
FACTORS_L5B = [16, 64, 256]


def diag_only(cfg, fd):
    return split(cfg, f'L5-d{fd:g}', (1, 1, fd, fd, None))


def stageL5a_configs():
    return [diag_only(dlr('L5a', FUNCS_L1, 'adaptive'), f)
            for f in FACTORS_L5A]


def stageL5b_configs():
    lam = default_pop(N_L2)
    return [diag_only(dlr('L5b', FUNCS_L2, 'adaptive', lam=lam, n=N_L2), f)
            for f in FACTORS_L5B]


# stage: (configurations, seed cap, n)
STAGES = {'L0': (stageL0_configs, 1, NDIM),
          'L1': (stageL1_configs, None, NDIM),
          'L2': (stageL2_configs, 3, N_L2),
          'L1c': (stageL1c_configs, None, NDIM),
          'L2c': (stageL2c_configs, 3, N_L2),
          'L3': (stageL3_configs, None, NDIM),
          'L4': (stageL4_configs, None, NDIM),
          'L5a': (stageL5a_configs, None, NDIM),
          'L5b': (stageL5b_configs, 3, N_L2)}


def build_tasks(stage):
    """All tasks of a stage; seeds per function from study.SEEDS, capped by
    the stage (L0: seed 0 only, L2: seeds 0-2)."""
    make, cap, n = STAGES[stage]
    tasks = []
    for group, label, kwargs, s0, funcs in make():
        for fname in funcs:
            k = n_seeds(fname) if cap is None else min(cap, n_seeds(fname))
            tasks += [(group, label, kwargs, s0, fname, n, seed)
                      for seed in range(k)]
    return tasks
