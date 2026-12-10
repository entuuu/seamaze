"""Adaptive rank of the iso variant (PLAN.md 2.4, phase 2).

The restriction, hysteresis and rank step are copied from the library by
the generator; tested here is what differs from the library: the noise
threshold, the statistic |eig(M / psi_ref - I)| with its reference
variance, and the update at a changed rank.
"""

import numpy as np
import pytest

import dlr_variant_iso as iso
from iso_helpers import (
    NO_ROTATION, dense_c, make_iso, random_state, rel_err, solver_cplus,
    update_inputs)
from run_helpers import run_history, seed_all
from seamaze.benchmarks import Ellipsoid, Sphere

TOL_ENERGY, SIZE, QUANTILE = 1e-2, 32, 0.95


def step(solver, basis, lam, psi, inputs, adaptive, streak=0):
    return iso._iso_bug_step(
        np.ascontiguousarray(basis), lam, float(psi), inputs['steps'],
        inputs['sorting'], solver._weights, inputs['path_cov'],
        solver._lr_cov, solver._lr_rank_one, solver._lr_rank_mu,
        solver._number_of_variables, adaptive, TOL_ENERGY, SIZE, QUANTILE,
        streak, inputs['update_switch'], NO_ROTATION)


def naive_threshold(steps, weights, lr_rank_mu, psi_ref):
    """The bootstrap written out with full matrices (numpy)."""
    noise = []
    for _ in range(SIZE):
        signs = 2.0 * (np.random.rand(weights.size) > 0.5) - 1.0
        m = lr_rank_mu * steps.T @ ((weights * signs)[:, None] * steps)
        noise.append(np.abs(np.linalg.eigvalsh(m / psi_ref)).max())
    return np.sort(noise)[int(QUANTILE * (SIZE - 1))]


@pytest.mark.parametrize('m, dim', [(12, 5), (12, 12), (12, 13), (12, 40)])
def test_noise_threshold(m, dim):
    """Including dim > m, where the kernel uses the m x m problem."""
    rng = np.random.default_rng(m + dim)
    steps = rng.standard_normal((m, dim))
    weights = rng.standard_normal(m)
    seed_all(5)
    got = iso._iso_noise_threshold(steps, weights, 0.03, 1.7, SIZE, QUANTILE)
    seed_all(5)
    assert rel_err(got, naive_threshold(steps, weights, 0.03, 1.7)) <= 1e-12


@pytest.mark.parametrize('n, r', [(20, 1), (20, 6), (20, 19), (20, 20)])
def test_unchanged_rank_gives_fixed_rank_update(n, r):
    """One step from streak 0 cannot change the rank, so the update must be
    that of the fixed rank, bit by bit."""
    rng = np.random.default_rng(n + r)
    solver = make_iso(n, r)
    state = random_state(n, r, rng, (0.1, 10.0), 1.0)
    inputs = update_inputs(solver, *state, rng)
    out = []
    for adaptive in (False, True):
        seed_all(3)
        out.append(step(solver, *state, inputs, adaptive))
    assert out[1][3] == r
    for a, b in zip(out[0][:3], out[1][:3]):
        assert np.array_equal(a, b)


def reference_rank(solver, basis, lam, psi, inputs):
    """Proposed rank by PLAN.md 2.4, dense; for r >= n/2, where the
    augmented basis spans R^n and M has the eigenvalues of C^+."""
    n, r = basis.shape
    cplus, w, *_ = solver_cplus(solver, dense_c(basis, lam, psi), inputs)
    evals = np.linalg.eigvalsh(cplus)[::-1]
    if r < n:
        psi_ref = evals[r:].sum() / (n - r)
    else:
        psi_ref = evals[-max(1, n // 10):].mean()
    threshold = naive_threshold(inputs['steps'][inputs['sorting']], w,
                                solver._lr_rank_mu, psi_ref)
    signal = np.sort(np.abs(evals / psi_ref - 1.0))[::-1]
    energy = np.cumsum(np.maximum(signal - threshold, 0.0) ** 2)
    if energy[-1] <= 1e-15:
        return 1
    return 1 + int(np.argmax(energy >= (1.0 - TOL_ENERGY) * energy[-1]))


@pytest.mark.parametrize('r', [10, 15, 19, 20])
def test_direction_of_rank_pressure(r):
    """Streak after one step = sign(proposed rank - rank)."""
    n, signs = 20, []
    solver = make_iso(n, r)
    for case in range(20):
        rng = np.random.default_rng(1000 * r + case)
        big = case % 2 == 0
        lam = np.full(r, 20.0) if big else np.geomspace(0.5, 200.0, r)
        lam = lam * rng.uniform(0.9, 1.1, r)
        state = random_state(n, r, rng, psi=1.0, lam=lam)
        inputs = update_inputs(solver, *state, rng)
        seed_all(case)
        streak = step(solver, *state, inputs, True)[4]
        seed_all(case)
        expected = np.sign(reference_rank(solver, *state, inputs) - r)
        assert streak == expected
        signs.append(expected)
    assert -1 in signs


@pytest.mark.parametrize('r, streak, r_new', [
    (1, 4, 2),                       # up
    (3, -1, 2), (20, -1, 19)])       # down (also from full rank)
def test_rank_step(r, streak, r_new):
    """Update with a rank change: state valid, Galerkin condition and
    psi = tr(P_perp C^+) / (n - r_new).

    There is no case 19 -> 20: at r = n - 1 the only direction outside the
    basis is the reference psi_ref itself, so its signal is 0 and the
    statistic proposes at most n - 1.
    """
    n = 20
    rng = np.random.default_rng(50 + r + streak)
    solver = make_iso(n, r)
    if r == 1:                       # one long direction, long path across
        basis, values, psi = random_state(n, r, rng, psi=1.0, lam=[2.0])
        inputs = update_inputs(solver, basis, values, psi, rng)
        path = rng.standard_normal(n)
        path -= basis @ (basis.T @ path)
        inputs['path_cov'] = path * np.sqrt(
            1.0 / solver._lr_rank_one) / np.linalg.norm(path)
    else:                            # one long direction, rest isotropic
        basis, values, psi = random_state(n, r, rng, psi=1.0,
                                          lam=np.r_[50.0, np.ones(r - 1)])
        inputs = update_inputs(solver, basis, values, psi, rng)
    seed_all(1)
    u, lam_new, psi_new, got, streak_new, nonpos, clamped, *_ = step(
        solver, basis, values, psi, inputs, True, streak)
    assert got == r_new and streak_new == 0
    assert u.shape == (n, r_new) and nonpos == 0 and clamped == 0
    cplus, *_ = solver_cplus(solver, dense_c(basis, values, psi), inputs)
    assert (np.linalg.norm(u.T @ cplus @ u - np.diag(lam_new))
            <= 1e-12 * np.linalg.norm(cplus))
    perp = np.trace(cplus) - lam_new.sum()
    assert rel_err(psi_new * (n - r_new), perp) <= 1e-10


@pytest.mark.parametrize('benchmark', [Sphere, Ellipsoid],
                         ids=lambda b: b.__name__)
def test_default_run(benchmark):
    """Default solver (adaptive rank and interval), 500 iterations."""
    solver, rows = run_history(iso.DLRCMAESIso, benchmark(30).__call__,
                               np.full(30, 0.5), maximum_iterations=500)
    print(benchmark.__name__, 'rank max', rows[:, 2].max(), 'f', rows[-1, 0])
    assert rows.shape[0] == 500
    assert rows[-1, 0] < 1e-2 * rows[0, 0]
    assert (np.abs(np.diff(rows[:, 2])) <= 1).all()
    assert solver._count_nonpos_eig == 0 and solver._count_psi_clamped == 0
