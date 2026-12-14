"""U8 Defaults (PLAN.md 2.6, section 4): with the default options the variant
must run bitwise as at commit a53711d (before the options). The reference
file comes from git. n = 100, 500 iterations."""

import importlib.util
import subprocess

import numpy as np
import pytest

import dlr_variant_iso as iso
from iso_helpers import ISO_DIR
from rotated import haar_rotation
from run_helpers import run_history
from seamaze.benchmarks import Ellipsoid, Rosenbrock, RotatedEllipsoid

COMMIT = 'a53711d'
N = 100
STATE = ('_mean', '_path_sigma', '_path_cov', '_sigma', '_basis', '_lam',
         '_psi_iso', 'rank', '_streak', '_count_nonpos_eig',
         '_count_psi_clamped', '_count_reorth', '_trace_perp',
         '_trace_dev_max')


def fixed(r, **kwargs):
    return dict(low_rank_init_dimension=r, low_rank_is_adaptive=False,
                **kwargs)


CONFIGS = {
    'r=1, interval 1': fixed(1, update_interval=1),
    'r=10, interval 1': fixed(10, update_interval=1),
    'r=10': fixed(10),
    'r=50, interval 1': fixed(50, update_interval=1),
    'r=n, interval 1': fixed(N, update_interval=1),
    'r=n': fixed(N),
    'adaptive, interval 1': dict(update_interval=1),
    'adaptive': {},
    'adaptive from r=n': dict(low_rank_init_dimension=N, update_interval=1),
    'r=10, rotation': fixed(10, update_interval=1,
                            rotation=haar_rotation(N, 5)),
    }
EXPLICIT = dict(selection='largest', k_step='A', rank_ref='trace',
                sampling='two', rank_rule='energy', augment='best',
                probe_tau=iso.PROBE_TAU, probe_wait=1000)


@pytest.fixture(scope='module')
def old(tmp_path_factory):
    """The variant as generated at COMMIT."""
    source = subprocess.run(
        ['git', 'show', f'{COMMIT}:./variants/dlr_variant_iso.py'],
        cwd=ISO_DIR, capture_output=True, check=True).stdout
    path = tmp_path_factory.mktemp('old') / 'dlr_variant_iso_old.py'
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not hasattr(module, 'SELECTIONS')
    return module


@pytest.mark.parametrize('config', CONFIGS)
@pytest.mark.parametrize('benchmark', [Ellipsoid, Rosenbrock,
                                       RotatedEllipsoid],
                         ids=lambda b: b.__name__)
def test_bitwise_identical(old, benchmark, config):
    x0 = np.random.default_rng(10_000).uniform(-5.0, 5.0, N)
    runs = [run_history(cls, benchmark(N).__call__, x0, seed=0,
                        maximum_iterations=500, **CONFIGS[config], **options)
            for cls, options in ((old.DLRCMAESIso, {}),
                                 (old.DLRCMAESIso, {}),
                                 (iso.DLRCMAESIso, {}),
                                 (iso.DLRCMAESIso, EXPLICIT))]
    s_old, h_old = runs[0]
    assert h_old.shape[0] == 500

    # The comparison is meaningful only if the old version repeats itself
    assert np.array_equal(h_old, runs[1][1])

    for s_new, h_new in runs[2:]:
        assert np.array_equal(h_old, h_new)
        for name in STATE:
            assert np.array_equal(getattr(s_old, name),
                                  getattr(s_new, name)), name


@pytest.mark.parametrize('name', EXPLICIT)
def test_unknown_option_is_rejected(name):
    with pytest.raises(ValueError, match=name):
        iso.DLRCMAESIso(4, lambda x: 0.0, min_log_level='critical',
                        **{name: 'x'})
