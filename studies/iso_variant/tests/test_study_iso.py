"""Task lists of study_iso and the rotated start of run_iso (I3, I4)."""

import numpy as np
import pytest

import study_iso
from run_iso import Recorder
from study import FUNCTIONS
from study_iso import ROTATIONS, build_tasks, rotation_of, task_key


@pytest.mark.parametrize('stage, count', [('I1', 70), ('I2', 175)])
def test_task_counts(stage, count):
    tasks = build_tasks(stage)
    assert len(tasks) == count


@pytest.mark.parametrize('stage', ['I1', 'I2', 'I3', 'I4'])
def test_keys_are_unique(stage):
    keys = [task_key(t) for t in build_tasks(stage)]
    assert len(keys) == len(set(keys))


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
