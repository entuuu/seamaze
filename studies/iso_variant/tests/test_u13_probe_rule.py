"""U13 Probe rule for the adaptive rank (PLAN.md 2.7).

Options rank_rule='probe' (with probe_tau, probe_wait), selection='logdev'
and augment='worst'. Checked:
- the rule in single kernel steps against the dense computation:
  confirmed = kept pairs (largest |ln x|, x = mu / psi_0) with |ln x| >
  tau; proposal = confirmed + 1; a smaller proposal waits probe_wait
  generations; the wait restarts after a shrink; hysteresis of the library
  (r >= n/2, so the augmented basis spans R^n and M has the eigenvalues of
  C^+);
- selection='logdev' against the dense choice;
- the candidate order of augment='worst' (tests/nojit_probe.py, u13aug);
- the generator version against the prototype of stage D8, same seed,
  bitwise (both as numpy code, tests/nojit_probe.py, u13proto);
- invalid option values are rejected.
"""

import numpy as np
import pytest

import dlr_variant_iso as iso
from iso_helpers import (
    dense_c, iso_step, make_iso, random_state, rel_err, run_probe,
    solver_cplus, update_inputs)
from run_helpers import seed_all

N, R = 20, 10
TAU = float(iso.PROBE_TAU)


def probe_case(n_confirmed, seed):
    """State with n_confirmed basis eigenvalues far from psi (x = 30 or
    1/30, |ln x| = 3.4 > ln 5) and the rest near psi (x = 1.2)."""
    rng = np.random.default_rng(seed)
    solver = make_iso(N, R)
    far = np.where(np.arange(n_confirmed) % 2 == 0, 30.0, 1.0 / 30.0)
    lam = np.r_[far, np.full(R - n_confirmed, 1.2)]
    state = random_state(N, R, rng, psi=1.0, lam=lam)
    inputs = update_inputs(solver, *state, rng)
    cplus, _, keep, _ = solver_cplus(solver, dense_c(*state), inputs)
    log_x = np.abs(np.log(np.linalg.eigvalsh(cplus) / (keep * state[2])))
    kept = np.argsort(-log_x)[:R]
    return solver, state, inputs, int((log_x[kept] > TAU).sum())


def probe_step(solver, state, inputs, streak=0, below=0, wait=1000):
    seed_all(1)
    out = iso_step(solver, *state, inputs, adaptive=True, streak=streak,
                   rank_rule='probe', selection='logdev', probe_wait=wait,
                   probe_below=below)
    return out[3], out[4], out[10]          # rank, streak, probe_below


@pytest.mark.parametrize('n_confirmed', [4, 9, 10])
def test_dense_count_matches_construction(n_confirmed):
    """Guard for the cases below: the dense count is the constructed one."""
    assert probe_case(n_confirmed, 100 + n_confirmed)[3] == n_confirmed


def test_all_confirmed_grows():
    """confirmed = r: proposal r + 1, upward pressure."""
    rank, streak, below = probe_step(*probe_case(R, 110)[:3])
    assert (rank, streak, below) == (R, 1, 0)


def test_probe_unconfirmed_keeps_rank():
    """confirmed = r - 1: proposal = r, no pressure; the streak decays and
    the wait counter restarts."""
    rank, streak, below = probe_step(*probe_case(R - 1, 109)[:3], streak=2,
                                     below=500)
    assert (rank, streak, below) == (R, 1, 0)


def test_smaller_proposal_waits():
    """confirmed = 4: proposal 5 < r, held at r while below < wait."""
    rank, streak, below = probe_step(*probe_case(4, 104)[:3], below=0,
                                     wait=1000)
    assert (rank, streak, below) == (R, 0, 1)


def test_smaller_proposal_after_wait():
    """Wait over: the proposal is passed on, downward pressure."""
    rank, streak, below = probe_step(*probe_case(4, 104)[:3], below=999,
                                     wait=1000)
    assert (rank, streak, below) == (R, -1, 1000)


def test_shrink_restarts_wait():
    """Second downward step in a row: rank r - 1, the counter restarts."""
    rank, streak, below = probe_step(*probe_case(4, 104)[:3], streak=-1,
                                     below=999, wait=1000)
    assert (rank, streak, below) == (R - 1, 0, 0)


def test_logdev_prefers_short_over_long():
    """Spectrum (psi_0 = 1) where the two measures disagree at the cut:
    x = 0.3 (|ln x| 1.20, |x - 1| 0.70) against x = 1.9 (|ln x| 0.64,
    |x - 1| 0.90); one place left besides x = 10."""
    evals = np.array([10.0, 1.9, 1.02, 1.0, 0.99, 0.3])
    code = {s: iso.SELECTIONS.index(s) for s in ('deviation', 'logdev')}
    pick = {s: set(iso._iso_select(evals, 1.0, evals.sum(), 1e-12, 10, 2, c))
            for s, c in code.items()}
    assert pick['logdev'] == {0, 5}
    assert pick['deviation'] == {0, 1}


@pytest.mark.parametrize('r', [6, 9])
def test_logdev_selection_against_dense(r):
    """With r >= n/2 the n - r eigenvalues outside the basis stay close to
    psi_0, so here both measures keep the same set; checked is the update
    against the dense choice."""
    n = 12
    for case in range(5):
        rng = np.random.default_rng(13_000 + 10 * r + case)
        solver = make_iso(n, r)
        state = random_state(n, r, rng, (0.01, 100.0), 1.0)
        inputs = update_inputs(solver, *state, rng, 2.0)
        cplus, _, keep, _ = solver_cplus(solver, dense_c(*state), inputs)
        evals, evecs = np.linalg.eigh(cplus)
        log_x = np.abs(np.log(evals / (keep * state[2])))
        order = np.argsort(-log_x)
        assert log_x[order[r - 1]] - log_x[order[r]] > 1e-8
        sel = order[:r]
        psi = (np.trace(cplus) - evals[sel].sum()) / (n - r)
        u, lam, psi_new, *_ = iso_step(solver, *state, inputs,
                                       selection='logdev')
        assert rel_err(dense_c(u, lam, psi_new),
                       dense_c(evecs[:, sel], evals[sel], psi)) <= 1e-12


def test_augment_order():
    res = run_probe('u13aug')
    assert res['best']['columns'] == 3 and res['worst']['columns'] == 4
    assert res['best']['err'] <= 1e-12 and res['worst']['err'] <= 1e-12


def test_equals_prototype_d8():
    res = run_probe('u13proto')
    assert res['rows'] == 1500
    assert len(res['ranks']) > 3            # the rule was active
    assert res['equal'] and res['same_basis']


@pytest.mark.parametrize('name, value', [
    ('rank_rule', 'x'), ('augment', 'x'), ('probe_tau', 0.0),
    ('probe_wait', -1), ('probe_wait', 2.5)])
def test_invalid_options(name, value):
    with pytest.raises(ValueError, match=name):
        iso.DLRCMAESIso(4, lambda x: 0.0, min_log_level='critical',
                        **{name: value})
