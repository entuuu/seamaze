"""U11 Reference of the rank statistic, option rank_ref (PLAN.md 2.6 c,
section 4).

- C^+ - psi_0 I has rank at most r + 1 + lambda (dense, psi_0 =
  (1 - d) psi): the background psi_0 is exact.
- rank_ref='background': psi_ref = psi_0, the signal spectrum and the
  bootstrap threshold against the dense computation with psi_0 (r >= n/2,
  also r = n with psi known and with psi unknown, i.e. a start at r = n;
  intermediates via tests/nojit_probe.py).
- In the compiled kernel: the direction of the rank pressure (streak after
  one step) against the dense statistic with psi_0.
"""

import numpy as np
import pytest

from iso_helpers import (
    dense_c, iso_step, make_iso, random_state, run_probe, solver_cplus,
    update_inputs)
from run_helpers import seed_all
from test_adaptive_rank import TOL_ENERGY, naive_threshold


@pytest.mark.parametrize('n, r', [(60, 1), (60, 5), (60, 20)])
def test_background_is_exact(n, r):
    rng = np.random.default_rng(11_000 + r)
    solver = make_iso(n, r)
    basis, lam, psi = random_state(n, r, rng, (0.01, 100.0), 1.7)
    inputs = update_inputs(solver, basis, lam, psi, rng, 2.0)
    cplus, _, keep, _ = solver_cplus(solver, dense_c(basis, lam, psi), inputs)
    sv = np.linalg.svd(cplus - keep * psi * np.eye(n), compute_uv=False)
    bound = r + 1 + solver._pop_size
    assert bound < n
    assert sv[bound] <= 1e-12 * sv[0]


@pytest.fixture(scope='module')
def probe():
    return run_probe('u11')


def test_background_reference_against_dense(probe):
    for rec in probe:
        assert rec['psi_ref'] <= 1e-12, rec
        assert rec['threshold'] <= 1e-12, rec
        assert rec['signal'] <= 1e-12, rec
    assert any(not rec['known'] for rec in probe)


@pytest.mark.parametrize('r', [10, 15, 19])
def test_direction_of_rank_pressure(r):
    """Streak after one step = sign(dense proposed rank - rank)."""
    n, signs = 20, []
    solver = make_iso(n, r)
    assert solver._low_rank_energy_tolerance == TOL_ENERGY
    for case in range(20):
        rng = np.random.default_rng(12_000 + 1000 * r + case)
        lam = (np.full(r, 20.0) if case % 2 == 0
               else np.geomspace(0.02, 200.0, r))
        lam = lam * rng.uniform(0.9, 1.1, r)
        state = random_state(n, r, rng, psi=1.0, lam=lam)
        inputs = update_inputs(solver, *state, rng)
        cplus, w, keep, _ = solver_cplus(solver, dense_c(*state), inputs)
        psi_zero = keep * state[2]
        seed_all(case)
        streak = iso_step(solver, *state, inputs, adaptive=True,
                          rank_ref='background')[4]
        seed_all(case)
        threshold = naive_threshold(inputs['steps'][inputs['sorting']], w,
                                    solver._lr_rank_mu, psi_zero)
        evals = np.linalg.eigvalsh(cplus)
        signal = np.sort(np.abs(evals / psi_zero - 1.0))[::-1]
        energy = np.cumsum(np.maximum(signal - threshold, 0.0) ** 2)
        proposed = (1 if energy[-1] <= 1e-15 else
                    1 + int(np.argmax(energy >= (1.0 - TOL_ENERGY)
                                      * energy[-1])))
        expected = np.sign(min(proposed, n) - r)
        assert streak == expected
        signs.append(expected)
    assert len(set(signs)) > 1
