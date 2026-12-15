"""Task lists of study_iso and the rotated start of run_iso (I3, I4)."""

import numpy as np
import pytest

import study_iso
from run_iso import Recorder
from study import FUNCTIONS
from study_iso import ROTATIONS, build_tasks, rotation_of, task_key


@pytest.mark.parametrize('stage, count', [('I1', 70), ('I2', 175),
                                          ('D1', 47), ('I5', 380),
                                          ('I5L', 60), ('I4n', 155),
                                          ('I6', 335)])
def test_task_counts(stage, count):
    tasks = build_tasks(stage)
    assert len(tasks) == count


@pytest.mark.parametrize('stage', ['I1', 'I2', 'I3', 'I4', 'D1', 'I5', 'I5L',
                                   'I4n', 'I6'])
def test_keys_are_unique(stage):
    keys = [task_key(t) for t in build_tasks(stage)]
    assert len(keys) == len(set(keys))


def test_i5_options_and_references():
    """I5 (fixed rank 10/50, new selection, K-step form B): options reach
    the solver; no label collides with the default runs of I2/I3; I5L is
    the library at rank 50 on the rotated functions."""
    tasks = build_tasks('I5')
    old = {task_key(t) for s in ('I2', 'I3') for t in build_tasks(s)}
    for _, label, kw, _, _, _, _ in tasks:
        assert kw['k_step'] == 'B' and kw['selection'] in ('deviation', 'kl')
        assert kw['update_interval'] == 1
        assert kw['low_rank_init_dimension'] in (10, 50)
        assert 'maximum_iterations' not in kw
    assert not {task_key(t) for t in tasks} & old
    lib = build_tasks('I5L')
    assert {t[4] for t in lib} == set(ROTATIONS)
    assert all(t[2]['low_rank_init_dimension'] == 50 and
               t[2].get('_solver') != 'dlr_iso' for t in lib)


def test_i4n_options_and_library():
    """I4n (adaptive rank with the probe rule, PLAN.md 2.7): the 95 iso runs
    carry the probe options and start rank 10 and are adaptive; the 60
    library runs (adaptive, rotated) carry no iso options."""
    tasks = build_tasks('I4n')
    iso_tasks = [t for t in tasks if t[2].get('_solver') == 'dlr_iso']
    lib_tasks = [t for t in tasks if t[2].get('_solver') != 'dlr_iso']
    assert len(iso_tasks) == 95 and len(lib_tasks) == 60
    for _, label, kw, _, _, _, _ in iso_tasks:
        assert kw['rank_rule'] == 'probe'
        assert kw['selection'] == 'logdev'
        assert kw['k_step'] == 'B'
        assert kw['augment'] == 'worst'
        assert kw['low_rank_init_dimension'] == 10
        assert 'low_rank_is_adaptive' not in kw
        assert kw['update_interval'] == 1
        assert 'maximum_iterations' not in kw
        assert label.endswith(' | r0=10')
    options = set(study_iso.OPTION_DEFAULTS)
    for _, _, kw, _, fname, _, _ in lib_tasks:
        assert not options & set(kw)
        assert 'low_rank_is_adaptive' not in kw
        assert kw['update_interval'] == 1
        assert fname in ROTATIONS
    assert {t[4] for t in lib_tasks} == set(ROTATIONS)
    old = {task_key(t) for s in ('I2', 'I3', 'I4', 'I5')
           for t in build_tasks(s)}
    assert not {task_key(t) for t in iso_tasks} & old


def test_i6_grid_of_threshold_and_wait():
    """I6 (sensitivity of the probe rule): 4 factors x 3 waits on 5
    functions and the random function, 5 seeds; (5, 1000) only on the
    random function (the others are I4n); all other settings as I4n."""
    tasks = build_tasks('I6')
    reference = next(t[2] for t in build_tasks('I4n')
                     if t[2].get('_solver') == 'dlr_iso')
    grid = {}
    for _, label, kw, _, fname, _, _ in tasks:
        factor, wait = round(np.exp(kw['probe_tau']), 9), kw['probe_wait']
        assert f' | fac={factor:g} | wait={wait}' in label
        assert all(kw[k] == v for k, v in reference.items())
        assert (kw.get('maximum_iterations') == 20_000) == (fname == 'Random')
        grid.setdefault((factor, wait), set()).add(fname)
    assert len(grid) == 12
    for key, funcs in grid.items():
        assert funcs == ({'Random'} if key == (5, 1000)
                         else {'Random', *study_iso.FUNCS_I6})
    old = {task_key(t) for t in build_tasks('I4n')}
    assert not {task_key(t) for t in tasks} & old


def test_d1_options_reach_the_solver_and_the_label():
    """Diagnosis D1 (fixed rank, all selections and K-step forms): the
    default runs keep the pilot label, the others carry their options."""
    tasks = build_tasks('D1')
    pilot = {task_key(t) for t in build_tasks('Ip')}
    combos = set()
    for _, label, kw, _, fname, _, _ in tasks:
        sel, k = kw.get('selection', 'largest'), kw.get('k_step', 'A')
        combos.add((fname, kw['low_rank_init_dimension'], sel, k))
        assert ('sel=' in label) == (sel != 'largest')
        assert ('K=' in label) == (k != 'A')
        assert kw['maximum_iterations'] == 20_000
        assert kw['update_interval'] == 1
    # 9 (function, rank) cases x 6 option pairs, minus 7 taken from the pilot
    assert len(combos) == 47
    default = [t for t in tasks if 'sel=' not in t[1] and 'K=' not in t[1]]
    assert {t[4] for t in default} == {'Discus'}
    assert all(task_key(t) in pilot for t in default)
    for fname, ranks in study_iso.D1_RANKS.items():
        for r in ranks:
            if fname == 'Discus':
                continue
            label = study_iso._capped(
                study_iso.iso('D1', [fname], r, interval=1),
                study_iso.PILOT_ITERS)[1]
            assert f'{label}|{fname}|100|0' in pilot


@pytest.mark.parametrize('name', ROTATIONS)
def test_rotated_run_starts_at_same_value(name):
    """Rotated run from R^T x0 = unrotated run from x0."""
    n = 100
    base, rotated = FUNCTIONS[ROTATIONS[name][0]](n), FUNCTIONS[name](n)
    x0 = np.random.default_rng(10_000).uniform(-5.0, 5.0, n)

    class Solver:
        _lam = None

        def optimize(self, x):
            self.start = x

    solver = Solver()
    Recorder(False, rotation_of(name, n)).attach(solver)
    solver.optimize(x0)
    assert rotated(solver.start) == pytest.approx(base(x0), rel=1e-10)


def test_unrotated_start_is_unchanged():
    assert rotation_of('Ellipsoid', 100) is None
    assert study_iso.n_seeds('Rosenbrock') == 10
