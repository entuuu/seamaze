"""U5 KL optimality at fixed basis, hypothesis H3 (PLAN.md 2.5, section 4).

For the basis U returned by the kernel, (M, psi) = (diag(lam_new),
psi_new) should minimize
    J(M, psi) = tr(C^(-1) C^+) + ln|C|,  C = U M U^T + psi (I - U U^T),
over symmetric positive definite M and psi > 0. 1000 random
perturbations (of M, of psi, or both; relative size 1e-4 ... 1e-1) must
not decrease J. The objective is evaluated densely.
"""

import numpy as np
import pytest

from iso_helpers import (
    dense_c, iso_step, make_iso, random_state, solver_cplus, update_inputs,
    write_protocol)

N_PERTURB = 1000


def objective(c, cplus):
    """tr(C^(-1) C^+) + ln|C| via Cholesky."""
    chol = np.linalg.cholesky(c)
    x = np.linalg.solve(chol, cplus)
    trace = np.trace(np.linalg.solve(chol.T, x))
    return trace + 2.0 * np.sum(np.log(np.diag(chol)))


@pytest.mark.parametrize('n, r', [(8, 2), (20, 3), (20, 10), (20, 19)])
def test_no_perturbation_is_better(n, r):
    rng = np.random.default_rng(5000 + n + r)
    solver = make_iso(n, r)
    basis, lam, psi = random_state(n, r, rng, (0.05, 20.0), 1.3)
    inputs = update_inputs(solver, basis, lam, psi, rng, 2.0, 1.0)
    cplus, *_ = solver_cplus(solver, dense_c(basis, lam, psi), inputs)

    u_new, lam_new, psi_new, *_ = iso_step(solver, basis, lam, psi, inputs)
    perp = np.eye(n) - u_new @ u_new.T
    m_opt = np.diag(lam_new)
    j_opt = objective(dense_c(u_new, lam_new, psi_new), cplus)

    better, skipped, margins = 0, 0, []
    for _ in range(N_PERTURB):
        eps = 10.0 ** rng.uniform(-4.0, -1.0)
        mode = rng.integers(3)  # 0: M only, 1: psi only, 2: both
        m = m_opt.copy()
        psi_p = psi_new
        if mode != 1:
            s = rng.standard_normal((r, r))
            s = 0.5 * (s + s.T)
            m = m_opt + eps * np.linalg.norm(m_opt) * s / np.linalg.norm(s)
        if mode != 0:
            psi_p = psi_new * np.exp(eps * rng.choice((-1.0, 1.0)))
        if np.linalg.eigvalsh(m)[0] <= 0.0:
            skipped += 1
            continue
        c = u_new @ m @ u_new.T + psi_p * perp
        margin = (objective(0.5 * (c + c.T), cplus) - j_opt) / abs(j_opt)
        margins.append(margin)
        if margin < -1e-13:
            better += 1

    margins = np.array(margins)
    write_protocol(
        f'U5_kl_n{n}_r{r}.txt',
        [f'U5: KL optimality at fixed basis (n={n}, r={r}), '
         f'{N_PERTURB} perturbations, rel. size 1e-4..1e-1',
         f'J(opt)                      : {j_opt:.12e}',
         f'perturbations evaluated     : {margins.size} '
         f'(skipped, M not PD: {skipped})',
         f'better than opt (< -1e-13)  : {better}',
         f'min rel. increase of J      : {margins.min():.3e}'])
    assert better == 0
