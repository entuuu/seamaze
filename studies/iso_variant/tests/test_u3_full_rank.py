"""U3 Full rank, hypothesis H1 (PLAN.md 2.5, section 4).

At r = n and update interval 1, one update of DLRCMAESIso yields exactly
the CMA-ES matrix C^+ (as a matrix), including negative weights with
rescaling. Checked (a) for single kernel calls with random states and
(b) for every update along real runs (spy on _iso_bug_step).
Criterion: relative Frobenius error <= 1e-12.
"""

import numpy as np
import pytest

import dlr_variant_iso as iso
from seamaze.benchmarks import Ellipsoid, Rosenbrock
from iso_helpers import (
    dense_c, dense_cplus, iso_step, make_iso, random_state, rel_err,
    solver_cplus, update_inputs, write_protocol)

TOL = 1e-12


@pytest.mark.parametrize('n', [8, 20, 50])
@pytest.mark.parametrize('h', [0.0, 1.0])
@pytest.mark.parametrize('neg_scale', [1.0, 3.0])
def test_single_update_full_rank(n, h, neg_scale):
    """(a) One kernel update at r = n equals the dense C^+."""
    rng = np.random.default_rng(3000 + n + int(10 * neg_scale + h))
    solver = make_iso(n, n)
    basis, lam, psi = random_state(n, n, rng, (0.1, 50.0), 1.0)
    inputs = update_inputs(solver, basis, lam, psi, rng, neg_scale, h)
    cplus, w, _, _ = solver_cplus(solver, dense_c(basis, lam, psi), inputs)
    if neg_scale > 1.0:
        assert (w[w < 0] / solver._weights.ravel()[w < 0] < 1.0).any()

    u_new, lam_new, psi_new, r_new, *_ = iso_step(
        solver, basis, lam, psi, inputs)

    assert r_new == n
    assert psi_new == psi  # psi has no effect and stays unchanged at r = n
    assert rel_err(dense_c(u_new, lam_new, psi_new), cplus) <= TOL


@pytest.mark.parametrize('n', [8, 20])
@pytest.mark.parametrize('benchmark', [Ellipsoid, Rosenbrock],
                         ids=lambda b: b.__name__)
def test_every_update_along_run(monkeypatch, n, benchmark):
    """(b) Every update of a 150-iteration run at r = n equals C^+."""
    original = iso._iso_bug_step
    errors = []

    def spy(*args):
        result = original(*args)
        (basis, lam, psi, steps, sorting, weights, path_cov, lr_cov,
         lr_rank_one, lr_rank_mu) = args[:10]
        update_switch = args[16]
        cplus, *_ = dense_cplus(
            dense_c(basis, lam, psi), steps, sorting, weights, path_cov,
            lr_cov, lr_rank_one, lr_rank_mu, update_switch)
        errors.append(rel_err(dense_c(*result[:3]), cplus))
        return result

    monkeypatch.setattr(iso, '_iso_bug_step', spy)
    problem = benchmark(n)
    solver = make_iso(n, n, objective=problem.__call__,
                      maximum_iterations=150, tolerance=0.0,
                      sigma_threshold=0.0, random_state=7)
    solver.optimize(np.full(n, 0.5))

    errors = np.array(errors)
    lam = solver._lam
    write_protocol(
        f'U3_full_rank_run_{benchmark.__name__}_n{n}.txt',
        [f'U3 (b): every update at r = n against dense C^+ '
         f'({benchmark.__name__}, n={n}, 150 iterations, seed 7)',
         f'updates checked      : {errors.size}',
         f'max rel. Frob. error : {errors.max():.3e}',
         f'median               : {np.median(errors):.3e}',
         f'final cond(C)        : {lam.max() / lam.min():.3e}',
         f'count_nonpos_eig     : {solver._count_nonpos_eig}',
         f'count_reorth         : {solver._count_reorth}'])

    assert errors.size >= 100
    assert errors.max() <= TOL
    assert solver._count_nonpos_eig == 0
