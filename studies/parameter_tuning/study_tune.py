"""Stage T (PLAN.md): configurations and tasks.

Reuses the settings, run_single and make_label of the parameter study
(../parameter_study/study.py). The tuned solver is the variant
variants/dlr_variant_tune.py (made by variants/make_dlr_tune.py), the
parameter space is in space.py.

A configuration is (group, label, kwargs, s0, functions), a task is
(group, label, kwargs, s0, function, n, seed), as in study.py. Unlike
study.py, every stage lists its seeds explicitly (tuning on seeds >= 100,
evaluation on seeds 0-4, PLAN.md, section 6).
"""

import sys
from math import ceil
from pathlib import Path

import numpy as np
from scipy.fft import dct

HERE = Path(__file__).resolve().parent
_PARAM = HERE.parent / 'parameter_study'
_LR_STUDY = HERE.parent / 'learning_rate_study'
_LR = _LR_STUDY / 'variants'
for _p in (str(_LR_STUDY), str(_PARAM), str(_LR), str(HERE / 'variants'),
           str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import study  # noqa: E402  (path set above)
from study import (  # noqa: E402
    LAM0, NDIM, S0_DEFAULT, SMOOTH, cma, default_pop, dlr, run_single,
    task_key)
# Importing study_lr also registers the solver key 'cma_lr' (T3)
from study_lr import lr as lr_factor  # noqa: E402

from seamaze.benchmarks import Ackley, Griewank, SumOfDiffPowers  # noqa: E402

import space  # noqa: E402

__all__ = ['STAGES', 'build_tasks', 'run_single', 'task_key', 'tune',
           'POINTS']

# Hold-out functions (PLAN.md, section 6); run_single looks the function up
# in study.FUNCTIONS at call time, worker processes import this module too
HOLDOUT = ['Sum of Diff Powers', 'Ackley']
study.FUNCTIONS.setdefault('Sum of Diff Powers', SumOfDiffPowers)
study.FUNCTIONS.setdefault('Ackley', Ackley)

BUDGET_TUNE = 1e4          # evaluation budget factor in T1/T2 (x n)
RNG_OFFSET = 1000          # solver RNG seed offset per dummy level (T1b)

# label -> parameter point (for the CSV columns, filled when configurations
# are built in the main process)
POINTS = {}


def tune(group, point, funcs, budget_factor=BUDGET_TUNE, lam=LAM0,
         n=NDIM, s0=S0_DEFAULT, dummy_rng=False, rank='adaptive'):
    """DLR-CMA-ES (adaptive rank, adaptive interval) on dlr_variant_tune
    with the parameters of `point`. budget_factor=None: full budget of
    study.py (3e4 n). dummy_rng=True: the dummy level D offsets the solver
    RNG seeds by RNG_OFFSET * D (start point unchanged), so a dummy step
    measures pure seed noise (stage T1b); D = 0 gives the runs and label
    of stage T1. rank: 'adaptive' (default, label unchanged), 'full' or an
    int (fixed rank, stage T2b)."""
    kw = {'_solver': 'dlr_tune', 'number_of_individuals': lam,
          **space.to_kwargs(point)}
    btxt = 'full' if budget_factor is None else f'{budget_factor:g}n'
    if budget_factor is not None:
        kw['maximum_iterations'] = ceil(budget_factor * n / lam)
    label = (f'DLR-tune | lam={lam} | s0={s0:g} | B={btxt} | '
             f'{space.short(point)}')
    if dummy_rng and point['dummy']:
        kw['_rng_offset'] = RNG_OFFSET * int(point['dummy'])
        label += f' | rng+{kw["_rng_offset"]}'
    if rank != 'adaptive':
        r = n if rank == 'full' else int(rank)
        kw['low_rank_is_adaptive'] = False
        kw['low_rank_init_dimension'] = r
        label += ' | r=full' if rank == 'full' else f' | r={r}'
    POINTS[label] = dict(point)
    return (group, label, kw, s0, funcs)


# %% T0 (PLAN.md, section 6): pilot and hold-out check

# Most expensive corner for the run time: slow rates, low tolerance and
# quantile (high rank), large bootstrap, fast rank increase, interval 1
EXPENSIVE = {'f1u': 1.0, 'fmuu': 1.0, 'g1': 1.0, 'gmu': 1.0, 'tol': 1e-3,
             'quant': 0.5, 'bsize': 128, 'pup': 1, 'pdown': 10,
             'kappa': 0.0, 'dummy': 0}


def stageT0p_configs():
    pts = [space.default_point(), space.corner(0), space.corner(3),
           EXPENSIVE]
    return [tune('T0p', p, SMOOTH) for p in pts]


def stageT0h_configs():
    """Library CMA-ES (interval 1) and DLR Standard on the hold-out
    functions, full budget."""
    return [cma('T0h', HOLDOUT), dlr('T0h', HOLDOUT, 'adaptive')]


# %% T1 (PLAN.md, section 6): Morris screening

T1_R = 8                   # trajectories
_T1_DESIGN = None


def t1_design():
    """Chosen trajectories (deterministic, fixed RNG seed in space.py);
    run_tune.py writes them to results/T1/T1_trajectories.json."""
    global _T1_DESIGN
    if _T1_DESIGN is None:
        _T1_DESIGN = space.select_trajectories(r=T1_R)
    return _T1_DESIGN


def with_budget(cfg, budget_factor=BUDGET_TUNE, n=NDIM):
    """Library configuration with the reduced budget of T1/T2."""
    g, lab, kw, s0, fs = cfg
    lam = kw['number_of_individuals']
    return (g, f'{lab} | B={budget_factor:g}n',
            {**kw, 'maximum_iterations': ceil(budget_factor * n / lam)},
            s0, fs)


def stageT1_configs():
    """All points of the chosen trajectories (duplicates removed by
    build_tasks), plus the references CMA-ES (interval 1) and DLR Standard
    (= tune at the library defaults, bitwise identical, T0), same budget."""
    cfgs = [tune('T1', space.point_from_index(idx), SMOOTH)
            for tr in t1_design()['trajectories'] for idx in tr['points']]
    cfgs += [with_budget(cma('T1', SMOOTH)),
             tune('T1', space.default_point(), SMOOTH)]
    return cfgs


def stageT1b_configs():
    """T1 design points with dummy level D != 0, rerun with the solver RNG
    offset by the dummy (PLAN.md, section 10, T1b). In T1 the dummy did not
    reach the solver, so a dummy step repeated identical runs and its
    effect was exactly 0. Points with D = 0 are unchanged and taken from
    T1."""
    pts = [space.point_from_index(idx)
           for tr in t1_design()['trajectories'] for idx in tr['points']]
    return [tune('T1b', p, SMOOTH, dummy_rng=True) for p in pts
            if p['dummy']]


# %% T2 (PLAN.md, section 6 and 10): racing over kappa, quantile and the
# coupled learning-rate factors f_u = f1u = fmuu, g = g1 = gmu (user
# decision 09.12.2026); the other parameters stay at the library defaults

T2_GRID = {'f_u': (2.52, 6.35, 16.0), 'g': (1.0, 2.52, 6.35),
           'kappa': (0.0, 0.5, 1.0), 'quant': (0.95, 0.99)}
T2_EXTRA = [{'f_u': 1.0, 'g': 1.0, 'kappa': 1.0, 'quant': 0.95},  # library
            {'f_u': 1.0, 'g': 64.0, 'kappa': 1.0, 'quant': 0.95}]  # L5 f_d=64
T2_SEED0 = 110             # round i (from 1) runs seed T2_SEED0 + i - 1


def t2_point(f_u, g, kappa, quant):
    p = space.default_point()
    p.update({'f1u': f_u, 'fmuu': f_u, 'g1': g, 'gmu': g, 'kappa': kappa,
              'quant': quant})
    return p


def stageT2_configs():
    """Racing candidates (grid + library default + L5 point) and the CMA-ES
    reference (interval 1), budget 1e4 n. The library default comes first
    (race.py keeps it as the reference for the constraint)."""
    from itertools import product
    pts = [t2_point(**c) for c in T2_EXTRA]
    pts += [t2_point(*v) for v in product(*T2_GRID.values())]
    cfgs = [tune('T2', p, SMOOTH) for p in pts]
    return cfgs, with_budget(cma('T2', SMOOTH))


# %% T2b (PLAN.md, section 10): one parameter at a time around the T2 choice
# (f_u = 16, g = 1, quantile 0.95, kappa = 0), with the parameters of T1
# and of the parameter study that were not raced

T2B_WINNER = dict(f_u=16.0, g=1.0, kappa=0.0, quant=0.95)
T2B_TOL = (1e-3, 0.1, 0.3)         # standard 0.01
T2B_PDOWN = (1, 4, 10)             # standard 2
T2B_RANK = (1, 'full')             # standard adaptive
T2B_S0 = (0.1, 1.0)                # standard 0.3
T2B_LAM = (34,)                    # standard 17


def stageT2b_configs():
    """Winner and its one-at-a-time variants; DLR Standard (library default
    point) and CMA-ES (interval 1) at every sigma_0 and lambda used, all
    with budget 1e4 n."""
    win = t2_point(**T2B_WINNER)
    std = space.default_point()
    cfgs = [tune('T2b', win, SMOOTH), tune('T2b', std, SMOOTH),
            with_budget(cma('T2b', SMOOTH))]
    for key, levels in (('tol', T2B_TOL), ('pdown', T2B_PDOWN)):
        for v in levels:
            cfgs.append(tune('T2b', {**win, key: v}, SMOOTH))
    for r in T2B_RANK:
        cfgs.append(tune('T2b', win, SMOOTH, rank=r))
    for s0 in T2B_S0:
        cfgs += [tune('T2b', win, SMOOTH, s0=s0),
                 tune('T2b', std, SMOOTH, s0=s0),
                 with_budget(cma('T2b', SMOOTH, s0=s0))]
    for lam in T2B_LAM:
        cfgs += [tune('T2b', win, SMOOTH, lam=lam),
                 tune('T2b', std, SMOOTH, lam=lam),
                 with_budget(cma('T2b', SMOOTH, lam=lam))]
    return cfgs


# %% T3 (PLAN.md, section 0.3 and 6): evaluation of the T2 choice on seeds
# not used for tuning, full budget 3e4 n. DLR f = 16 and CMA-ES f = 4 carry
# the labels of L1/L2, so their finished runs can be reused by the analysis

T3_LAM = 68                # T3b
T3_N = 300                 # T3c
T3_FUNCS_C = ['Sphere', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid']


def t3_win(group, funcs, lam=LAM0):
    return tune(group, t2_point(**T2B_WINNER), funcs, budget_factor=None,
                lam=lam)


def t3_f16(group, funcs, lam=LAM0, n=NDIM):
    return lr_factor(dlr(group, funcs, 'adaptive', lam=lam, n=n), 16)


def t3_cma4(group, funcs, lam=LAM0):
    return lr_factor(cma(group, funcs, lam=lam), 4)


def stageT3a_configs():
    return [t3_win('T3a', SMOOTH + ['Rastrigin'])]


def stageT3b_configs():
    return [t3_win('T3b', SMOOTH, T3_LAM), t3_f16('T3b', SMOOTH, T3_LAM),
            t3_cma4('T3b', SMOOTH, T3_LAM)]


def stageT3c_configs():
    """n = 300; f = 16 and CMA-ES f = 4 only where L2 has no runs."""
    lam = default_pop(T3_N)
    return [t3_win('T3c', T3_FUNCS_C, lam),
            t3_f16('T3c', ['Rotated Ellipsoid'], lam, T3_N),
            t3_cma4('T3c', ['Rotated Ellipsoid'], lam)]


def stageT3d_configs():
    return [t3_win('T3d', HOLDOUT), dlr('T3d', HOLDOUT, 'adaptive'),
            t3_f16('T3d', HOLDOUT), cma('T3d', HOLDOUT),
            t3_cma4('T3d', HOLDOUT)]


# %% T3e (PLAN.md, section 10): stability limit of the learning-rate factor
# on Rosenbrock for larger populations, W with f_u varied (tuning seeds)

T3E_LAM = (34, 68, 136)
T3E_F = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def stageT3e_configs():
    return [tune('T3e', t2_point(**{**T2B_WINNER, 'f_u': f}), ['Rosenbrock'],
                 budget_factor=None, lam=lam)
            for lam in T3E_LAM for f in T3E_F]


# %% T3f (PLAN.md, section 10): counter-test to T3e. The first failing f per
# lambda again, on the variant that keeps C at order 1 (same algorithm
# mathematically), same seeds

T3F_CASES = ((34, 32.0), (68, 16.0), (136, 8.0))
T3F_EXPONENT = 20


def rescaled(cfg, exponent=T3F_EXPONENT):
    g, lab, kw, s0, fs = cfg
    new = f'{lab} | rescale={exponent}'
    POINTS[new] = POINTS[lab]
    return (g, new, {**kw, '_solver': 'dlr_tunescale',
                     'rescale_exponent': exponent}, s0, fs)


def stageT3f_configs():
    return [rescaled(tune('T3f', t2_point(**{**T2B_WINNER, 'f_u': f}),
                          ['Rosenbrock'], budget_factor=None, lam=lam))
            for lam, f in T3F_CASES]


# %% T3g, T3h (PLAN.md, section 10): W with rescaling on the failed T3b case
# (evaluation seeds), and larger learning-rate factors with rescaling

T3H_F = (16.0, 32.0, 64.0)


def stageT3g_configs():
    return [rescaled(t3_win('T3g', ['Rosenbrock'], T3_LAM))]


def stageT3h_configs():
    cfgs = [rescaled(tune('T3h', t2_point(**{**T2B_WINNER, 'f_u': f}),
                          SMOOTH, budget_factor=None)) for f in T3H_F]
    return cfgs + [tune('T3h', space.default_point(), SMOOTH,
                        budget_factor=None), cma('T3h', SMOOTH)]


# %% T5 (PLAN.md, section 10): population size and learning-rate factor
# together, with rescaling; references DLR Standard and CMA-ES at lambda = 17

T5_LAM = (8, 12, 17, 24, 34)
T5_F = (8.0, 16.0, 32.0)


def stageT5_configs():
    cfgs = [rescaled(tune('T5', t2_point(**{**T2B_WINNER, 'f_u': f}),
                          SMOOTH, budget_factor=None, lam=lam))
            for lam in T5_LAM for f in T5_F]
    return cfgs + [tune('T5', space.default_point(), SMOOTH,
                        budget_factor=None), cma('T5', SMOOTH)]


# %% T6 (PLAN.md, section 10): three parameters around W, with rescaling:
# faster variances (g), c_1 and c_mu separately, c_c

T6_G = ((16.0, 2.52), (16.0, 6.35), (6.35, 2.52), (6.35, 6.35))  # (f_u, g)
T6_C = ((4.0, 16.0), (8.0, 16.0), (16.0, 4.0), (16.0, 8.0),
        (32.0, 16.0), (64.0, 16.0))                      # (f_1, f_mu)
T6_CC = (0.25, 0.5, 2.0, 4.0)                            # factor on c_c


def with_cc(cfg, factor):
    g, lab, kw, s0, fs = cfg
    new = f'{lab} | cc={factor:g}'
    POINTS[new] = POINTS[lab]
    return (g, new, {**kw, '_solver': 'dlr_tunecc',
                     'cc_factor': float(factor)}, s0, fs)


def stageT6_configs():
    win = t2_point(**T2B_WINNER)
    pts = [win]
    pts += [t2_point(**{**T2B_WINNER, 'f_u': f, 'g': g}) for f, g in T6_G]
    pts += [{**win, 'f1u': f1, 'fmuu': fm} for f1, fm in T6_C]
    cfgs = [rescaled(tune('T6', p, SMOOTH, budget_factor=None)) for p in pts]
    cfgs += [with_cc(cfgs[0], c) for c in T6_CC]
    return cfgs + [tune('T6', space.default_point(), SMOOTH,
                        budget_factor=None), cma('T6', SMOOTH)]


# %% T7 (PLAN.md, section 10): run time against the energy tolerance, one
# process; per-iteration times without the first T7_WARMUP iterations

T7_TOL = (0.01, 0.1, 0.3)
T7_WARMUP = 50


def timed(cfg):
    g, lab, kw, s0, fs = cfg
    return (g, lab, {**kw, '_warmup': T7_WARMUP}, s0, fs)


def stageT7a_configs():
    win, std = t2_point(**T2B_WINNER), space.default_point()
    return [timed(tune('T7a', {**p, 'tol': t}, SMOOTH, budget_factor=None))
            for p in (win, std) for t in T7_TOL]


def stageT7b_configs():
    win = t2_point(**T2B_WINNER)
    return [timed(tune('T7b', {**win, 'tol': t},
                       ['Ellipsoid', 'Rotated Ellipsoid'],
                       budget_factor=None, lam=default_pop(T3_N)))
            for t in T7_TOL]


# %% T8 (PLAN_RATENREGEL.md): learning rates from n and the rank, against
# constant factors; all DLR runs except DLR Standard with rescaling

def ruled(cfg, rule):
    """Configuration of rescaled() on dlr_variant_tunerate with rate_rule
    (None and 'const' only for the identity checks)."""
    g, lab, kw, s0, fs = cfg
    new = f'{lab} | rule={rule}'
    POINTS[new] = POINTS[lab]
    return (g, new, {**kw, '_solver': 'dlr_tunerate', 'rate_rule': rule},
            s0, fs)


def t8_fixed(group, funcs, f, n):
    """W with the constant factor f instead of 16. Only for f <= 64: above,
    space.to_kwargs caps the diagonal rates at F_DIAG_MAX = 64 (T8p, T8c
    with f = 128 and T11a with f = 256, 512 ran like that). Use t11_fixed
    for larger factors."""
    return rescaled(tune(group, t2_point(**{**T2B_WINNER, 'f_u': float(f)}),
                         funcs, budget_factor=None, lam=default_pop(n)))


def t8_rule(group, funcs, rule, n):
    return ruled(t8_fixed(group, funcs, 1, n), rule)


def stageT8p_configs():
    funcs = ['Rosenbrock', 'Rotated Ellipsoid']
    return [t8_rule('T8p', funcs, 'A', T3_N),
            t8_fixed('T8p', funcs, 128, T3_N)]


def _t8_main(group, n, factors):
    lam = default_pop(n)
    return ([t8_rule(group, SMOOTH, r, n) for r in ('A', 'B')]
            + [t8_fixed(group, SMOOTH, f, n) for f in factors]
            + [tune(group, space.default_point(), SMOOTH,
                    budget_factor=None, lam=lam),
               cma(group, SMOOTH, lam=lam)])


def stageT8a_configs():
    return (_t8_main('T8a', NDIM, (16, 32))
            + [lr_factor(cma('T8a', SMOOTH), 4)])


def stageT8b_configs():
    return _t8_main('T8b', T8_N_SMALL, (4, 8, 16))


def stageT8c_configs():
    return ([t8_rule('T8c', SMOOTH, r, T3_N) for r in ('A', 'B')]
            + [t8_fixed('T8c', SMOOTH, f, T3_N) for f in (16, 64, 128)])


# %% T11 (PLAN_N1000.md): rate rule A against constant factors at n = 1000,
# all with the rank cap T11_RMAX

T11_N, T11_RMAX, T11_PILOT_ITER = 1000, 20, 2000
T11_FACTORS = (64, 256, 512)
T11_FUNCS = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid']


def capped(cfg, rmax=T11_RMAX):
    """Same configuration with low_rank_max_dimension = rmax."""
    g, lab, kw, s0, fs = cfg
    new = f'{lab} | rmax={rmax}'
    POINTS[new] = POINTS[lab]
    return (g, new, {**kw, 'low_rank_max_dimension': rmax}, s0, fs)


def t11_fixed(group, funcs, f, n):
    """Constant factor f on all four rates, without the cap of the diagonal
    rates in space.to_kwargs; own label (`fd`)."""
    g, lab, kw, s0, fs = t8_fixed(group, funcs, f, n)
    new = f'{lab} | fd={f:g}'
    POINTS[new] = POINTS[lab]
    return (g, new, {**kw, 'lr_one_d': float(f), 'lr_mu_d': float(f)}, s0,
            fs)


def stageT11r_configs():
    """Repeats the factors above 64 of T11a with uncapped diagonal rates."""
    return [capped(t11_fixed('T11r', T11_FUNCS, f, T11_N))
            for f in T11_FACTORS if f > 64]


def stageT8r_configs():
    """Repeats f = 128 of T8c with uncapped diagonal rates; no rank cap, as
    in T8c."""
    return [t11_fixed('T8r', SMOOTH, 128, T3_N)]


def stageT11b_configs():
    """Rotated Ellipsoid: rule A and the best constant factor of T11a/r."""
    funcs = ['Rotated Ellipsoid']
    return [capped(t8_rule('T11b', funcs, 'A', T11_N)),
            capped(t11_fixed('T11b', funcs, 512, T11_N))]


def stageT11c_configs():
    """Rotated Ellipsoid with the small factor 64 (last test of T11)."""
    return [capped(t8_fixed('T11c', ['Rotated Ellipsoid'], 64, T11_N))]


def stageT11p_configs():
    ells = ['Ellipsoid', 'Rotated Ellipsoid']
    n = T11_N
    # Most expensive case the cap allows: rank held at the cap (start there,
    # no way down). A fixed rank would skip the rank selection and its 32
    # eigendecompositions, so the rank stays adaptive.
    g, lab, kw, s0, fs = capped(rescaled(tune(
        'T11p', {**t2_point(**{**T2B_WINNER, 'f_u': 64.0}),
                 'pdown': 10 ** 6},
        ['Ellipsoid'], budget_factor=None, lam=default_pop(n))))
    held = (g, f'{lab} | r0={T11_RMAX}',
            {**kw, 'low_rank_init_dimension': T11_RMAX}, s0, fs)
    POINTS[held[1]] = POINTS[lab]
    out = []
    for g, lab, kw, s0, fs in (capped(t8_rule('T11p', ells, 'A', n)),
                               capped(t8_fixed('T11p', ells, 64, n)), held):
        new = f'{lab} | it={T11_PILOT_ITER}'
        POINTS[new] = POINTS[lab]
        out.append(timed((g, new, {**kw, 'maximum_iterations':
                                   T11_PILOT_ITER}, s0, fs)))
    return out


def stageT11k_configs():
    return [capped(t8_rule('T11k', ['Ellipsoid'], 'A', T3_N))]


def stageT11a_configs():
    return ([capped(t8_rule('T11a', T11_FUNCS, 'A', T11_N))]
            + [capped(t8_fixed('T11a', T11_FUNCS, f, T11_N))
               for f in T11_FACTORS])


# %% V (PLAN_VERGLEICH.md): DLR against LM-MA-ES at n = 1000

class _Turned:
    """f(Rx) with R = orthonormal DCT * permutation * random signs. R is
    the same for all methods and seeds; bounds as for f."""

    base = None

    def __init__(self, n):
        self._f = self.base(n)
        self.ndim, self.bounds = n, self._f.bounds
        rng = np.random.default_rng(30_000)
        self._sign = rng.choice([-1.0, 1.0], n)
        self._perm = rng.permutation(n)

    def turn(self, x):
        return dct((self._sign * x)[self._perm], norm='ortho')

    def __call__(self, x):
        return self._f(self.turn(np.asarray(x)))


TURNED = []
for _name in ('Ellipsoid', 'Discus', 'Bent-Cigar', 'Sum of Diff Powers'):
    TURNED.append(f'Turned {_name}')
    study.FUNCTIONS[TURNED[-1]] = type('Turned', (_Turned,), {
        'base': study.FUNCTIONS[_name]})
study.FUNCTIONS.setdefault('Griewank', Griewank)

V_LONG = ['Ellipsoid', 'Turned Ellipsoid', 'Rosenbrock', 'Rotated Ellipsoid']
V_MID = ['Sphere', 'Discus', 'Bent-Cigar', 'Sum of Diff Powers',
         'Turned Discus', 'Turned Bent-Cigar', 'Turned Sum of Diff Powers']
V_MULTI = ['Rastrigin', 'Ackley', 'Griewank']
V_BUDGET = ((V_LONG, 3e4), (V_MID, 1e4), (V_MULTI, 2e3))    # factor x n


def lmma(group, funcs, n):
    """Library LM-MA-ES with default parameters."""
    lam = default_pop(n)
    return (group, f'LM-MA-ES | lam={lam} | s0={S0_DEFAULT:g}',
            {'_solver': 'lmmaes', 'number_of_individuals': lam},
            S0_DEFAULT, funcs)


def stageV0_configs():
    """LM-MA-ES with the settings of its paper (target 1e-10)."""
    g, lab, kw, s0, fs = lmma('V0', ['Sphere', 'Ellipsoid', 'Discus',
                                     'Bent-Cigar', 'Sum of Diff Powers',
                                     'Rosenbrock', 'Turned Ellipsoid'], V0_N)
    return [(g, f'{lab} | target=1e-10', {**kw, 'fitness_threshold': 1e-10},
             s0, fs)]


def _v_configs(group):
    out, lam = [], default_pop(T11_N)
    for funcs, factor in V_BUDGET:
        for cfg in (capped(t8_rule(group, funcs, 'A', T11_N)),
                    capped(tune(group, space.default_point(), funcs,
                                budget_factor=None, lam=lam)),
                    lmma(group, funcs, T11_N)):
            out.append(with_budget(cfg, factor, T11_N))
    return out


def stageV1_configs():
    return _v_configs('V1')


def stageV2_configs():
    return _v_configs('V2')


V3_TURNED = ['Turned Bent-Cigar', 'Turned Discus', 'Turned Ellipsoid']


def stageV3_configs():
    """CMA-ES, DLR Standard and LM-MA-ES at n = 300
    (PLAN_DREIERVERGLEICH.md). CMA-ES and DLR on the other functions come
    from F2; same labels."""
    lam = default_pop(T3_N)
    return [lmma('V3', ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid',
                        'Rotated Ellipsoid'] + V3_TURNED, T3_N),
            study.dlr('V3', V3_TURNED, lam=lam, n=T3_N),
            study.cma('V3', V3_TURNED, lam=lam)]


def stageV4_configs():
    """The same three algorithms on Rosenbrock, seeds of T8c."""
    lam = default_pop(T3_N)
    return [lmma('V4', ['Rosenbrock'], T3_N),
            study.dlr('V4', ['Rosenbrock'], lam=lam, n=T3_N),
            study.cma('V4', ['Rosenbrock'], lam=lam)]


V0_N = 128

# Seeds per function: tuning seeds from 100, Rosenbrock twice as many
SEEDS_T1 = {f: [100, 101] for f in SMOOTH}
SEEDS_T1['Rosenbrock'] = [100, 101, 102, 103]
SEEDS_T2B = {f: [120, 121, 122] for f in SMOOTH}
SEEDS_T2B['Rosenbrock'] = [120, 121, 122, 123, 124, 125]
# Evaluation seeds as in stage A (T3)
SEEDS_T3 = {f: list(range(5)) for f in SMOOTH + ['Rastrigin'] + HOLDOUT}
SEEDS_T3['Rosenbrock'] = list(range(10))
SEEDS_T3H = {f: [140, 141, 142] for f in SMOOTH}
SEEDS_T3H['Rosenbrock'] = [140, 141, 142, 143, 144, 145]
SEEDS_T5 = {f: [150, 151, 152] for f in SMOOTH}
SEEDS_T5['Rosenbrock'] = [150, 151, 152, 153, 154, 155]
SEEDS_T6 = {f: [160, 161, 162] for f in SMOOTH}
SEEDS_T6['Rosenbrock'] = [160, 161, 162, 163, 164, 165]
T8_N_SMALL = 30
SEEDS_T8 = {f: list(range(210, 215)) for f in SMOOTH}
SEEDS_T8['Rosenbrock'] = list(range(210, 230))
# n = 300: seeds of F2, so its CMA-ES and DLR Standard runs are reused
SEEDS_T8C = {f: [0, 1, 2] for f in SMOOTH}
SEEDS_T8C['Rosenbrock'] = list(range(210, 215))

# stage: (configurations, seeds (list, or dict function -> list), n)
STAGES = {'T0p': (stageT0p_configs, [100], NDIM),
          'T0h': (stageT0h_configs, [0], NDIM),
          'T1': (stageT1_configs, SEEDS_T1, NDIM),
          'T1b': (stageT1b_configs, SEEDS_T1, NDIM),
          'T2b': (stageT2b_configs, SEEDS_T2B, NDIM),
          'T3a': (stageT3a_configs, SEEDS_T3, NDIM),
          'T3b': (stageT3b_configs, SEEDS_T3, NDIM),
          'T3c': (stageT3c_configs, [0, 1, 2], T3_N),
          'T3d': (stageT3d_configs, SEEDS_T3, NDIM),
          'T3e': (stageT3e_configs, [130, 131, 132, 133, 134], NDIM),
          'T3f': (stageT3f_configs, [130, 131, 132, 133, 134], NDIM),
          'T3g': (stageT3g_configs, SEEDS_T3, NDIM),
          'T3h': (stageT3h_configs, SEEDS_T3H, NDIM),
          'T5': (stageT5_configs, SEEDS_T5, NDIM),
          'T6': (stageT6_configs, SEEDS_T6, NDIM),
          'T7a': (stageT7a_configs, [170, 171, 172], NDIM),
          'T7b': (stageT7b_configs, [170, 171], T3_N),
          'T8p': (stageT8p_configs, [230], T3_N),
          'T8a': (stageT8a_configs, SEEDS_T8, NDIM),
          'T8b': (stageT8b_configs, SEEDS_T8, T8_N_SMALL),
          'T8c': (stageT8c_configs, SEEDS_T8C, T3_N),
          'T11p': (stageT11p_configs, [0], T11_N),
          'T11k': (stageT11k_configs, [0, 1, 2], T3_N),
          'T11a': (stageT11a_configs, [0, 1, 2], T11_N),
          'T11r': (stageT11r_configs, [0, 1, 2], T11_N),
          'T8r': (stageT8r_configs, SEEDS_T8C, T3_N),
          'T11b': (stageT11b_configs, [0, 1], T11_N),
          'T11c': (stageT11c_configs, [0, 1], T11_N),
          'V0': (stageV0_configs, [10, 11, 12, 13, 14], V0_N),
          'V1': (stageV1_configs, [10], T11_N),
          'V2': (stageV2_configs, [11, 12], T11_N),
          'V3': (stageV3_configs, [0, 1, 2], T3_N),
          'V4': (stageV4_configs, SEEDS_T8C, T3_N)}

# Seeds with a trace (every 10 iterations)
TRACE_SEEDS = {100, 0, 130, 140, 150, 160, 210, 230}
# Stages with a trace for every seed (share of generations at the rank cap)
TRACE_STAGES = {'T11k', 'T11a', 'T11r', 'T11b',
                'T11c', 'V1', 'V2', 'V3', 'V4'}


def build_tasks(stage):
    """All tasks of a stage, each (label, function, seed) only once."""
    make, seeds, n = STAGES[stage]
    tasks, seen = [], set()
    for group, label, kwargs, s0, funcs in make():
        for fname in funcs:
            for seed in (seeds[fname] if isinstance(seeds, dict) else seeds):
                task = (group, label, kwargs, s0, fname, n, seed)
                if task_key(task) not in seen:
                    seen.add(task_key(task))
                    tasks.append(task)
    return tasks
