"""U6 Near full rank (PLAN.md 2.3 step 6, section 4).

r = n - 1 and n - 5, condition number of C up to 1e12. Compares three
ways to get tr(P_perp C^+) for the new basis of the kernel:
    robust      kernel formula of PLAN.md 2.3, step 6 (used for psi)
    difference  tr C^+ - sum(selected eigenvalues) (kernel control value)
    dense       trace((I - U U^T) C^+) with the dense float C^+
each against a 100-digit reference with exactly orthonormalized bases.
Steps with negative weight are scaled by 0.5, so
that no rescaling occurs (it would need y^T C^-1 y, which a dense solve
gets only to ~1e-4 at condition 1e12). Criterion (PLAN.md): record the
deviations.
Protocol: results/unit_tests/U6_near_full_rank.txt. The test asserts only
that the kernel produced a valid state (psi > 0, no clamping).
"""

import numpy as np

from iso_helpers import (
    dense_c, exact_trace_perp, iso_step, make_iso, random_state, rel_err,
    solver_cplus, update_inputs, write_protocol)

# spectrum name -> (lam_range, psi); condition number of C = 1e12
SPECTRA = {
    'long  lam in [1,1e12], psi=1': ((1.0, 1e12), 1.0),
    'short lam in [1e-12,1], psi=1': ((1e-12, 1.0), 1.0),
    'wide  lam in [1e-6,1e6], psi=1': ((1e-6, 1e6), 1.0),
    }


def _state(n, r, rng, lam_range, psi):
    """Random state whose eigenvalues include both ends of lam_range."""
    basis, lam, psi = random_state(n, r, rng, lam_range, psi)
    lam[0], lam[-1] = lam_range
    return basis, lam, psi


def test_near_full_rank_protocol():
    lines = [
        'U6: tr(P_perp C^+) near full rank, rel. error vs exact reference',
        f'{"n":>3}{"r":>4}  {"spectrum":<32}{"robust":>11}{"difference":>12}'
        f'{"dense":>11}{"eps*scale":>11}{"psi_new":>11}{"nonpos":>7}',
        'reference: 100 digits, bases orthonormalized exactly',
        'eps*scale = eps * lambda_max(C^+) / tr(P_perp C^+): error to expect',
        '  in "difference" and "dense" from roundoff / the orthonormality',
        '  defect of U']
    for n in (20, 50):
        for r in (n - 1, n - 5):
            for k, (name, (lam_range, psi)) in enumerate(SPECTRA.items()):
                rng = np.random.default_rng(6000 + 10 * n + r + k)
                solver = make_iso(n, r)
                basis, lam, psi = _state(n, r, rng, lam_range, psi)
                # neg_scale 0.5: y^T C^-1 y ~ n/4 < n, so no rescaling of
                # the negative weights; the reference does not depend on
                # an ill-conditioned dense solve
                inputs = update_inputs(solver, basis, lam, psi, rng, 0.5)
                cplus, w, keep, _ = solver_cplus(
                    solver, dense_c(basis, lam, psi), inputs)
                assert np.array_equal(w, solver._weights.ravel())

                (u_new, lam_new, psi_new, _, _, n_nonpos, n_clamped, _,
                 robust, diff, *_) = iso_step(solver, basis, lam, psi,
                                              inputs)

                ref_args = (
                    u_new, basis, lam, psi,
                    inputs['steps'][inputs['sorting']], w,
                    inputs['path_cov'], keep, solver._lr_rank_one,
                    solver._lr_rank_mu)
                exact = exact_trace_perp(*ref_args)
                dense = np.trace((np.eye(n) - u_new @ u_new.T) @ cplus)
                scale = (np.finfo(float).eps * np.linalg.eigvalsh(cplus)[-1]
                         / exact)

                lines.append(
                    f'{n:>3}{r:>4}  {name:<32}{rel_err(robust, exact):>11.2e}'
                    f'{rel_err(diff, exact):>12.2e}'
                    f'{rel_err(dense, exact):>11.2e}{scale:>11.2e}'
                    f'{psi_new:>11.2e}'
                    f'{n_nonpos:>7}')
                assert psi_new > 0.0 and n_clamped == 0
    write_protocol('U6_near_full_rank.txt', lines)
