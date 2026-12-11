"""Library copy with rotation hook (variants/dlr_variant_ident_rot.py):
with rotation=None every iteration must be bitwise equal to the library
(PLAN.md 3, item 2). n = 100, 500 iterations."""

import numpy as np
import pytest

import dlr_variant_ident_rot as rot
import seamaze.optimizers._dlrcmaes as lib
from run_helpers import run_history
from seamaze.benchmarks import Rosenbrock, RotatedEllipsoid, Sphere

CONFIGS = {
    'default (adaptive)': {},
    'adaptive, interval 1': dict(update_interval=1),
    'r=10, interval 1': dict(low_rank_init_dimension=10,
                             low_rank_is_adaptive=False, update_interval=1),
    'r=n, interval 1': dict(low_rank_init_dimension=100,
                            low_rank_is_adaptive=False, update_interval=1),
    }


@pytest.mark.parametrize('config', CONFIGS)
@pytest.mark.parametrize('benchmark', [Sphere, Rosenbrock, RotatedEllipsoid],
                         ids=lambda b: b.__name__)
def test_bitwise_identical(benchmark, config):
    n = 100
    x0 = np.random.default_rng(10_000).uniform(-5.0, 5.0, n)
    runs = [run_history(cls, benchmark(n).__call__, x0, seed=0,
                        maximum_iterations=500, **CONFIGS[config])
            for cls in (lib.DLRCMAES, lib.DLRCMAES, rot.DLRCMAES)]
    (s_lib, h_lib), (_, h_again), (s_rot, h_rot) = runs

    # The comparison is meaningful only if the library repeats itself
    assert np.array_equal(h_lib, h_again)
    assert h_lib.shape[0] == 500

    assert np.array_equal(h_lib, h_rot)
    for name in ('_mean', '_path_sigma', '_path_cov', '_basis', '_core',
                 '_psi'):
        assert np.array_equal(getattr(s_lib, name), getattr(s_rot, name))
