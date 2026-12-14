"""U2 Update formulas (PLAN.md 2.3, section 4).

(a) The three closed formulas of PLAN.md 2.3 against dense matrices, for
    an arbitrary orthonormal augmented basis Uhat and an arbitrary new
    basis: Galerkin matrix M = Uhat^T C^+ Uhat (including the isotropic
    part), tr C^+, tr(P_perp C^+) (robust form).
(b) The kernel _iso_bug_step for r < n against the dense C^+:
    U_new orthonormal, U_new^T C^+ U_new = diag(lam_new) (this holds iff
    the kernel's Galerkin matrix is Uhat^T C^+ Uhat and the negative
    weights are rescaled with the exact y^T C^(-1) y), the robust trace
    (against a 100-digit reference) and the trace difference,
    psi_new = tr(P_perp C^+) / (n - r).
Criterion: relative error <= 1e-12.
"""

import numpy as np
import pytest

from iso_helpers import (
    dense_c, exact_trace_perp, iso_step, make_iso, random_state, rel_err,
    solver_cplus, update_inputs, write_protocol)

TOL = 1e-12
TRACE_RECORDS = []

# (n, r, update_switch, neg_scale)
CASES = [
    (8, 1, 1.0, 1.0),
    (8, 3, 0.0, 2.0),
    (8, 7, 1.0, 2.0),
    (20, 1, 1.0, 1.0),
    (20, 6, 0.0, 1.5),
    (20, 10, 1.0, 2.0),
    (20, 15, 1.0, 1.0),
    (40, 4, 1.0, 2.0),
    (40, 20, 0.0, 1.0),
    (40, 39, 1.0, 2.0),
    ]


def _galerkin_formula(uhat, basis, lam, psi, keep, c1, cmu, w, path, steps):
    """M = Uhat^T C^+ Uhat by the formula of PLAN.md 2.3, step 3."""
    a = uhat.T @ basis
    pa = uhat.T @ path
    ya = steps @ uhat
    m = keep * ((a * lam) @ a.T + psi * (np.eye(uhat.shape[1]) - a @ a.T))
    m += c1 * np.outer(pa, pa) + cmu * ya.T @ (w[:, None] * ya)
    return m


def _trace_perp_formula(u_new, basis, lam, psi, keep, c1, cmu, w, path,
                        steps):
    """Robust tr(P_perp C^+) by the formula of PLAN.md 2.3, step 6."""
    n, r_old = basis.shape
    r_new = u_new.shape[1]

    def perp(v):
        return v - u_new @ (u_new.T @ v)

    old = np.sum(lam * np.sum(perp(basis) ** 2, axis=0))
    old += psi * (n - r_old - r_new + np.sum((u_new.T @ basis) ** 2))
    p = perp(path)
    trace_mu = np.sum(w * np.sum(perp(steps.T) ** 2, axis=0))
    return keep * old + c1 * p @ p + cmu * trace_mu


@pytest.mark.parametrize('n, r, h, neg_scale', CASES)
def test_formulas_against_dense(n, r, h, neg_scale):
    """(a) Formulas for M, tr C^+ and tr(P_perp C^+) against dense."""
    rng = np.random.default_rng(1000 + n + r)
    solver = make_iso(n, r)
    basis, lam, psi = random_state(n, r, rng, (0.05, 20.0), 1.3)
    inputs = update_inputs(solver, basis, lam, psi, rng, neg_scale, h)
    cplus, w, keep, _ = solver_cplus(solver, dense_c(basis, lam, psi),
                                     inputs)
    steps = inputs['steps'][inputs['sorting']]
    path = inputs['path_cov']
    args = (keep, solver._lr_rank_one, solver._lr_rank_mu, w, path, steps)

    # Arbitrary augmented basis: half from span(U), half random
    r_hat = min(2 * r, n)
    mix = np.hstack((basis[:, : r_hat // 2],
                     rng.standard_normal((n, r_hat - r_hat // 2))))
    uhat, _ = np.linalg.qr(mix)
    m_formula = _galerkin_formula(uhat, basis, lam, psi, *args)
    assert rel_err(m_formula, uhat.T @ cplus @ uhat) <= TOL

    # tr C^+
    trace_formula = (
        keep * (lam.sum() + (n - r) * psi)
        + solver._lr_rank_one * path @ path
        + solver._lr_rank_mu * np.sum(w * np.sum(steps ** 2, axis=1)))
    assert rel_err(trace_formula, np.trace(cplus)) <= TOL

    # tr(P_perp C^+) for an arbitrary new basis of rank r_new < n
    for r_new in sorted({1, r, max(1, n - 1)}):
        u_new, _ = np.linalg.qr(rng.standard_normal((n, r_new)))
        dense = np.trace((np.eye(n) - u_new @ u_new.T) @ cplus)
        robust = _trace_perp_formula(u_new, basis, lam, psi, *args)
        assert rel_err(robust, dense) <= TOL


@pytest.mark.parametrize('n, r, h, neg_scale', CASES)
def test_kernel_against_dense(n, r, h, neg_scale):
    """(b) One kernel update for r < n against the dense C^+."""
    rng = np.random.default_rng(2000 + n + r)
    solver = make_iso(n, r)
    basis, lam, psi = random_state(n, r, rng, (0.05, 20.0), 1.3)
    inputs = update_inputs(solver, basis, lam, psi, rng, neg_scale, h)
    cplus, w, keep, _ = solver_cplus(solver, dense_c(basis, lam, psi),
                                     inputs)

    # The scenario must exercise the rescaling of negative weights
    if neg_scale > 1.0:
        assert (w[w < 0] / solver._weights.ravel()[w < 0] < 1.0).any()

    (u_new, lam_new, psi_new, r_new, _, n_nonpos, n_clamped, _,
     trace_robust, trace_diff, *_) = iso_step(solver, basis, lam, psi,
                                              inputs)

    assert r_new == r
    assert n_nonpos == 0 and n_clamped == 0
    assert np.abs(u_new.T @ u_new - np.eye(r)).max() <= TOL
    assert (np.diff(lam_new) <= 0.0).all()

    # Galerkin condition: U_new^T C^+ U_new = diag(lam_new)
    galerkin = u_new.T @ cplus @ u_new
    assert (np.linalg.norm(galerkin - np.diag(lam_new))
            <= TOL * np.linalg.norm(cplus))

    # Traces. Reference with exactly orthonormalized bases; the dense
    # trace((I - U U^T) C^+) with the float U is not accurate enough near
    # full rank (see exact_trace_perp) and only checked loosely
    exact_perp = exact_trace_perp(
        u_new, basis, lam, psi, inputs['steps'][inputs['sorting']], w,
        inputs['path_cov'], keep, solver._lr_rank_one, solver._lr_rank_mu)
    dense_perp = np.trace((np.eye(n) - u_new @ u_new.T) @ cplus)
    TRACE_RECORDS.append(
        f'{n:>3}{r:>4}{h:>4.0f}{neg_scale:>6.1f}'
        f'{rel_err(trace_robust, exact_perp):>11.2e}'
        f'{rel_err(dense_perp, exact_perp):>11.2e}'
        f'{rel_err(trace_diff, exact_perp):>12.2e}')
    assert rel_err(trace_robust, exact_perp) <= TOL
    assert rel_err(dense_perp, exact_perp) <= 1e-10
    assert rel_err(trace_diff + lam_new.sum(), np.trace(cplus)) <= TOL
    assert rel_err(trace_diff, exact_perp) <= 1e-10
    assert psi_new == pytest.approx(trace_robust / (n - r), rel=1e-15)


def test_write_trace_protocol():
    """Runs after the kernel cases above (file order)."""
    write_protocol('U2_trace_perp.txt', [
        'U2 (b): tr(P_perp C^+) of one kernel update, rel. error vs '
        '100-digit reference with exactly orthonormal bases',
        'robust = kernel value; dense = trace((I - U U^T) C^+)',
        f'{"n":>3}{"r":>4}{"h":>4}{"neg":>6}{"robust":>11}'
        f'{"dense":>11}{"difference":>12}',
        *TRACE_RECORDS])
