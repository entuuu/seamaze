"""U4 Library DLR-CMA-ES at full rank, hypothesis H4 (PLAN.md 2.5, section 4).

The library (seamaze ec782a1, _adaptive_bug_step) stores
C = U diag(core) U^T + diag(psi). Its update splits the target as
C^+ = L + (1 - d) diag(psi) with the low-rank part
L = (1 - d) U diag(core) U^T + c1 p p^T + cmu sum_i w_i y_i y_i^T and clips
negative eigenvalues of L to 0. H4: at r = n the update equals C^+ only if
L is positive semidefinite.

Criterion (PLAN.md): document the deviation, no failure. Protocols in
results/unit_tests/U4_*.txt. Only the control case "L positive definite"
asserts exactness (consistency check of the explanation).
"""

import numpy as np
import pytest

import seamaze.optimizers._dlrcmaes as lib
from seamaze.benchmarks import Ellipsoid, Rosenbrock
from iso_helpers import (
    dense_cplus, iso_step, make_iso, random_state, rel_err, solver_cplus,
    update_inputs, write_protocol)


def lib_dense(basis, core, psi):
    """C = U diag(core) U^T + diag(psi) of the library."""
    c = (basis * core) @ basis.T + np.diag(psi)
    return 0.5 * (c + c.T)


def lib_solver(n, **kwargs):
    kwargs.setdefault('min_log_level', 'critical')
    return lib.DLRCMAES(
        n, kwargs.pop('objective', lambda x: float(x @ x)),
        low_rank_init_dimension=n, low_rank_is_adaptive=False,
        update_interval=1, **kwargs)


def lib_step(solver, basis, core, psi, inputs):
    return lib._adaptive_bug_step(
        np.ascontiguousarray(basis), core, psi, inputs['steps'],
        inputs['sorting'], solver._weights, inputs['path_cov'],
        solver._lr_cov, solver._lr_rank_one, solver._lr_rank_mu,
        int(solver._low_rank_max_dimension), False,
        float(solver._low_rank_energy_tolerance),
        int(solver._low_rank_bootstrap_size),
        float(solver._low_rank_bootstrap_quantile), 0,
        update_switch=inputs['update_switch'])


def neg_fraction(matrix):
    """Fraction of eigenvalues < -1e-14 * max |eigenvalue|."""
    evals = np.linalg.eigvalsh(matrix)
    return float(np.mean(evals < -1e-14 * np.abs(evals).max()))


def _single(n, rng, state, neg_scale):
    """One library and one iso update from the same C, same inputs."""
    solver = lib_solver(n)
    basis, core, psi_vec = state
    c = lib_dense(basis, core, psi_vec)

    # Inputs: steps ~ N(0, C) via the eigendecomposition of C
    evals, evecs = np.linalg.eigh(c)
    inputs = update_inputs(make_iso(n, n), evecs, evals, 1.0, rng, neg_scale)
    cplus, _, keep, _ = solver_cplus(solver, c, inputs)
    low = cplus - keep * np.diag(psi_vec)  # library L

    b_new, c_new, p_new, *_ = lib_step(solver, basis, core, psi_vec, inputs)
    dev_lib = rel_err(lib_dense(b_new, c_new, p_new), cplus)

    iso_solver = make_iso(n, n)
    u_i, l_i, s_i, *_ = iso_step(iso_solver, evecs, evals, 1.0, inputs)
    dev_iso = rel_err((u_i * l_i) @ u_i.T, cplus)
    return dev_lib, dev_iso, neg_fraction(low)


@pytest.mark.parametrize('n', [8, 20])
def test_library_single_update_protocol(n):
    """Start state (core = 0, psi = 1) and a mixed state; no assertion on
    the deviation (PLAN.md: document, no failure)."""
    rng = np.random.default_rng(4000 + n)
    lines = [f'U4 single updates at r = n = {n}: rel. Frobenius deviation '
             f'from dense C^+',
             f'{"state":<22}{"neg_scale":>10}{"dev library":>14}'
             f'{"dev iso":>12}{"neg. eig. L":>13}']
    for label, make in (
            ('start (core=0,psi=1)',
             lambda: (random_state(n, n, rng)[0], np.zeros(n), np.ones(n))),
            ('mixed (core,psi>0)',
             lambda: (random_state(n, n, rng)[0],
                      rng.uniform(0.0, 3.0, n), rng.uniform(0.2, 2.0, n)))):
        for neg_scale in (1.0, 2.0):
            for _ in range(3):
                dev_lib, dev_iso, frac = _single(n, rng, make(), neg_scale)
                lines.append(f'{label:<22}{neg_scale:>10.1f}{dev_lib:>14.3e}'
                             f'{dev_iso:>12.1e}{frac:>13.2f}')
                assert dev_iso <= 1e-12
    write_protocol(f'U4_library_single_n{n}.txt', lines)


@pytest.mark.parametrize('n', [8, 20])
def test_library_exact_when_low_rank_part_psd(n):
    """Control: negative-weight steps tiny, core > 0 => L positive definite
    => the library update is exact."""
    rng = np.random.default_rng(4100 + n)
    state = (random_state(n, n, rng)[0], rng.uniform(0.5, 3.0, n),
             rng.uniform(0.2, 2.0, n))
    dev_lib, dev_iso, frac = _single(n, rng, state, neg_scale=1e-4)
    assert frac == 0.0
    assert dev_lib <= 1e-12
    assert dev_iso <= 1e-12


@pytest.mark.parametrize('n', [8, 20])
@pytest.mark.parametrize('benchmark', [Ellipsoid, Rosenbrock],
                         ids=lambda b: b.__name__)
def test_library_along_run_protocol(monkeypatch, n, benchmark):
    """Every update of a 150-iteration library run at r = n."""
    original = lib._adaptive_bug_step
    records = []

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        (basis, core, psi, steps, sorting, weights, path_cov, lr_cov,
         lr_rank_one, lr_rank_mu) = args[:10]
        cplus, _, keep, _ = dense_cplus(
            lib_dense(basis, core, psi), steps, sorting, weights, path_cov,
            lr_cov, lr_rank_one, lr_rank_mu, kwargs['update_switch'])
        low = cplus - keep * np.diag(psi)  # library L
        records.append((rel_err(lib_dense(*result[:3]), cplus),
                        neg_fraction(low)))
        return result

    monkeypatch.setattr(lib, '_adaptive_bug_step', spy)
    problem = benchmark(n)
    solver = lib_solver(n, objective=problem.__call__,
                        maximum_iterations=150, tolerance=0.0,
                        sigma_threshold=0.0, random_state=7)
    solver.optimize(np.full(n, 0.5))

    dev, frac = np.array(records).T
    write_protocol(
        f'U4_library_run_{benchmark.__name__}_n{n}.txt',
        [f'U4: every library update at r = n against dense C^+ '
         f'({benchmark.__name__}, n={n}, 150 iterations, seed 7)',
         f'updates checked                  : {dev.size}',
         f'rel. Frob. deviation  max/median : {dev.max():.3e} / '
         f'{np.median(dev):.3e}',
         f'updates with deviation > 1e-12   : {np.mean(dev > 1e-12):.2f}',
         f'updates with L indefinite        : {np.mean(frac > 0):.2f}',
         f'neg. eigenvalue fraction of L    : mean {frac.mean():.2f}, '
         f'max {frac.max():.2f}',
         f'deviation where L psd  (max)     : '
         f'{dev[frac == 0].max() if (frac == 0).any() else float("nan"):.3e}'])
    assert dev.size >= 100
