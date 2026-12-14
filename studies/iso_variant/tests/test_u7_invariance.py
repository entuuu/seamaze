"""U7 Coupled rotation invariance, hypothesis H2 (PLAN.md 2.5, section 4).

Run A: f, start m0. Run B: f(R x), start R^T m0, rotation hook R. All
n-dimensional random vectors of B are R^T times those of A, so a rotation
invariant method gives f(x_A) = f(R x_B) in every iteration, up to
roundoff. Criterion: relative difference <= 1e-8 over 300 iterations.

Deviation from PLAN.md 3.2 (z1 "not rotated"): z1 = U^T z with an extra
n-dimensional z, see run_helpers.CoupledNormals. With the literal rule the
runs differ from iteration 1-2 on only because qr/eigh fix the column signs
of U differently in A and B (recorded below as "z1 as in plan").

Start state: C_0 = I. At the first update C^+ has the eigenvalue 1 - d with
multiplicity n - lambda, so for mu < r < n - (lambda - mu) the choice of
the r largest eigenpairs is not unique and is decided by roundoff (no
property of the rotation). r = 10 is therefore asserted from a start state
with distinct eigenvalues and only recorded from C_0 = I.

Negative test with the library copy ident_rot: it must deviate for a Haar
rotation. Control: for a signed permutation (which maps diagonal matrices
to diagonal matrices) it must NOT deviate; this shows that the deviation
comes from the diagonal and not from the test setup.

The iso variant is tested with fixed and with adaptive rank (start r = 1),
and with the options of PLAN.md 2.6: selection, k_step and rank_ref with
coupled runs, sampling='one' without CoupledNormals.
"""

import numpy as np
import pytest

import dlr_variant_ident_rot as lib
import dlr_variant_iso as iso
from iso_helpers import dense_c, write_protocol
from rotated import Rotated, haar_rotation
from run_helpers import run_history
from seamaze.benchmarks import Ellipsoid, Rosenbrock

N = 20
TOL = 1e-8
BENCHMARKS = [Ellipsoid, Rosenbrock]
RECORDS = []

HAAR = haar_rotation(N, 11)
_rng = np.random.default_rng(12)
SIGNED_PERMUTATION = (np.eye(N)[_rng.permutation(N)]
                      * _rng.choice((-1.0, 1.0), N)[:, None])
M0 = np.random.default_rng(13).uniform(-1.0, 1.0, N)

by_name = pytest.mark.parametrize('benchmark', BENCHMARKS,
                                  ids=lambda b: b.__name__)


def fixed(r):
    return dict(low_rank_init_dimension=r, low_rank_is_adaptive=False)


def distinct_state(rotation):
    """Start state (rotated by R^T) with distinct eigenvalues of C."""
    def prepare(solver):
        rng = np.random.default_rng(77)
        r = solver.rank
        basis, _ = np.linalg.qr(rng.standard_normal((N, r)))
        solver._basis = np.ascontiguousarray(rotation.T @ basis)
        solver._lam = np.geomspace(0.5, 3.0, r)
        solver._psi_iso = 0.7
        solver._path_cov[:] = rotation.T @ rng.standard_normal(N)
    return prepare


def compare(label, solver_cls, benchmark, rotation, coupled=True,
            distinct=False, **kwargs):
    """Run A and B; returns (max rel. difference, solver A, solver B)."""
    f = benchmark(N)
    kwargs = dict(coupled=coupled, initial_sigma=0.5, update_interval=1,
                  **kwargs)
    state = distinct_state if distinct else lambda q: None
    s_a, a = run_history(solver_cls, f.__call__, M0,
                         prepare=state(np.eye(N)), **kwargs)
    s_b, b = run_history(solver_cls, Rotated(f, rotation).__call__,
                         rotation.T @ M0, rotation=rotation,
                         prepare=state(rotation), **kwargs)
    assert a.shape == b.shape and a.shape[0] == 300
    diff = np.abs(a[:, 0] - b[:, 0]) / np.abs(a[:, 0])
    bad = np.flatnonzero(diff > TOL)
    first = str(bad[0] + 1) if bad.size else '-'
    RECORDS.append(f'{label:<52}{benchmark.__name__:<12}{a[-1, 0]:>10.1e}'
                   f'{diff.max():>11.1e}{first:>12}')
    return diff.max(), s_a, s_b


def assert_rotated_state(s_a, s_b, rotation):
    """Final mean and covariance of B are those of A, rotated by R^T."""
    c_a = dense_c(s_a._basis, s_a._lam, s_a._psi_iso)
    c_b = dense_c(s_b._basis, s_b._lam, s_b._psi_iso)
    diff = np.linalg.norm(c_b - rotation.T @ c_a @ rotation)
    assert diff <= TOL * np.linalg.norm(c_a)
    assert (np.linalg.norm(s_b._mean - rotation.T @ s_a._mean)
            <= TOL * np.linalg.norm(s_a._mean))


@by_name
@pytest.mark.parametrize('r', [1, 3, 5, N])
def test_iso_is_rotation_invariant(benchmark, r):
    diff, s_a, s_b = compare(f'iso r={r}, Haar', iso.DLRCMAESIso, benchmark,
                             HAAR, **fixed(r))
    assert diff <= TOL
    assert_rotated_state(s_a, s_b, HAAR)


@by_name
def test_iso_is_rotation_invariant_distinct_start(benchmark):
    diff, s_a, s_b = compare(
        'iso r=10, Haar, distinct eigenvalues', iso.DLRCMAESIso, benchmark,
        HAAR, distinct=True, **fixed(10))
    assert diff <= TOL
    assert_rotated_state(s_a, s_b, HAAR)


@by_name
def test_iso_adaptive_is_rotation_invariant(benchmark):
    diff, s_a, s_b = compare('iso adaptive, Haar', iso.DLRCMAESIso,
                             benchmark, HAAR)
    assert s_a.rank == s_b.rank
    assert diff <= TOL
    assert_rotated_state(s_a, s_b, HAAR)


OPTIONS = {
    'deviation': dict(selection='deviation'),
    'kl': dict(selection='kl'),
    'B': dict(k_step='B'),
    'deviation, B': dict(selection='deviation', k_step='B'),
    'kl, B': dict(selection='kl', k_step='B'),
    }


@by_name
@pytest.mark.parametrize('option', OPTIONS)
@pytest.mark.parametrize('r', [1, 5])
def test_iso_options_are_rotation_invariant(benchmark, option, r):
    """Options of PLAN.md 2.6 (a, b) at fixed rank."""
    diff, s_a, s_b = compare(f'iso r={r}, {option}, Haar', iso.DLRCMAESIso,
                             benchmark, HAAR, **fixed(r), **OPTIONS[option])
    assert diff <= TOL
    assert_rotated_state(s_a, s_b, HAAR)


ADAPTIVE_OPTIONS = {
    'background': dict(rank_ref='background'),
    'background, deviation': dict(rank_ref='background',
                                  selection='deviation'),
    'background, deviation, B': dict(rank_ref='background',
                                     selection='deviation', k_step='B'),
    }


@by_name
@pytest.mark.parametrize('option', ADAPTIVE_OPTIONS)
def test_iso_adaptive_options_are_rotation_invariant(benchmark, option):
    """Options of PLAN.md 2.6 (a-c) with adaptive rank (start r = 1)."""
    diff, s_a, s_b = compare(f'iso adaptive, {option}, Haar',
                             iso.DLRCMAESIso, benchmark, HAAR,
                             **ADAPTIVE_OPTIONS[option])
    assert s_a.rank == s_b.rank
    assert diff <= TOL
    assert_rotated_state(s_a, s_b, HAAR)


PROBE = dict(rank_rule='probe', selection='logdev', augment='worst',
             k_step='B', rank_ref='background', low_rank_init_dimension=5,
             probe_tau=float(np.log(1.5)), probe_wait=30)


@by_name
def test_iso_probe_rule_is_rotation_invariant(benchmark):
    """Probe rule (PLAN.md 2.7), start rank 5; small tau and wait so that
    the rank moves within the 300 iterations."""
    diff, s_a, s_b = compare('iso probe rule (start 5, tau ln 1.5, wait 30)'
                             ', Haar', iso.DLRCMAESIso, benchmark, HAAR,
                             **PROBE)
    assert s_a.rank == s_b.rank
    assert diff <= TOL
    assert_rotated_state(s_a, s_b, HAAR)


SAMPLING_ONE = {'r=1': fixed(1), 'r=5': fixed(5), f'r={N}': fixed(N),
                'adaptive': {}}


@by_name
@pytest.mark.parametrize('config', SAMPLING_ONE)
def test_iso_sampling_one_without_coupling(benchmark, config):
    """sampling='one' (PLAN.md 2.6 d): y = C^(1/2) z needs no
    CoupledNormals, the rotation hook on z is enough."""
    diff, s_a, s_b = compare(f'iso {config}, sampling one (uncoupled), Haar',
                             iso.DLRCMAESIso, benchmark, HAAR,
                             coupled=False, sampling='one',
                             **SAMPLING_ONE[config])
    assert s_a.rank == s_b.rank
    assert diff <= TOL
    assert_rotated_state(s_a, s_b, HAAR)


LIBRARY = {'r=1': fixed(1), 'r=3': fixed(3), f'r={N}': fixed(N),
           'adaptive': {}}


@by_name
@pytest.mark.parametrize('config', LIBRARY)
def test_library_deviates_for_haar_rotation(benchmark, config):
    diff, *_ = compare(f'library {config}, Haar', lib.DLRCMAES, benchmark,
                       HAAR, **LIBRARY[config])
    assert diff > 1e-2


@by_name
@pytest.mark.parametrize('config', LIBRARY)
def test_library_control_signed_permutation(benchmark, config):
    diff, *_ = compare(f'library {config}, signed permutation',
                       lib.DLRCMAES, benchmark, SIGNED_PERMUTATION,
                       **LIBRARY[config])
    assert diff <= TOL


@by_name
def test_record_only(benchmark):
    """Cases without assertion (see module docstring)."""
    for r in (1, 5):
        compare(f'(rec) iso r={r}, Haar, z1 as in plan', iso.DLRCMAESIso,
                benchmark, HAAR, coupled=False, **fixed(r))
    compare('(rec) iso r=10, Haar, C_0 = I (tie)', iso.DLRCMAESIso,
            benchmark, HAAR, **fixed(10))


def test_write_protocol():
    """Runs last (file order)."""
    write_protocol('U7_invariance.txt', [
        f'U7: f vs f(R x), coupled runs, n={N}, interval 1, 300 iterations, '
        f'one seed',
        'max diff = max over iterations of the rel. difference of the best '
        'f per generation;',
        'first = first iteration with difference > 1e-8; (rec) = recorded '
        'only',
        f'{"case":<52}{"function":<12}{"f_end":>10}{"max diff":>11}'
        f'{"first":>12}', *sorted(RECORDS)])
