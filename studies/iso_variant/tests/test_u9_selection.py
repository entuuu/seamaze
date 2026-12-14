"""U9 Selection of the eigenpairs, option selection (PLAN.md 2.6 a, section 4).

- 'kl' (kernel _iso_select) against a brute force over all subsets, with
  the KL objective sum_sel ln mu + (n - r) ln psi, psi from the trace
  difference. Two cases: candidates span R^n (n = 10, r = 3) and fewer
  candidates than n (6 of 10, the rest of the trace outside the
  candidates). 300 spectra each; hit rates of 'largest' and 'deviation'
  recorded.
- 'kl' in the whole update against the KL objective of U5,
  J(C) = tr(C^(-1) C^+) + ln|C|, over all subsets of eigenpairs of C^+
  (r >= n/2: the augmented basis spans R^n, M has the eigenvalues of C^+).
- 'deviation' in the whole update against the dense selection by
  |mu / psi_0 - 1| (r >= n/2).
- Small rank (augmented basis smaller than R^n): Galerkin condition and
  psi = tr(P_perp C^+) / (n - r) for every selection and both K-steps.
"""

from itertools import combinations

import numpy as np
import pytest

import dlr_variant_iso as iso
from iso_helpers import (
    dense_c, iso_step, make_iso, random_state, rel_err, solver_cplus,
    update_inputs, write_protocol)
from test_u5_kl_optimality import objective

N_SPECTRA = 300
RECORDS = []


def kl_value(evals, subset, trace_total, dim, rank):
    """sum_sel ln mu + (n - r) ln psi with psi by the trace difference."""
    kept = evals[list(subset)]
    psi = (trace_total - kept.sum()) / (dim - rank)
    return np.log(kept).sum() + (dim - rank) * np.log(psi)


def select(evals, psi_zero, trace_total, dim, rank, selection):
    floor = np.finfo(float).eps * evals[0]
    return list(iso._iso_select(evals, psi_zero, trace_total, floor, dim,
                                rank, iso.SELECTIONS.index(selection)))


@pytest.mark.parametrize('dim, n_cand, rank', [(10, 10, 3), (10, 6, 3)])
def test_kl_selection_is_optimal(dim, n_cand, rank):
    """Spectra log-uniform in [1e-2, 1e2] psi_0 (psi_0 = 1); with fewer
    candidates the remaining n - n_cand directions carry a variance
    log-uniform in [1e-1, 1e1] each."""
    rng = np.random.default_rng(9000 + n_cand)
    hits = {'largest': 0, 'deviation': 0, 'kl': 0}
    worst = 0.0
    for _ in range(N_SPECTRA):
        evals = np.sort(10.0 ** rng.uniform(-2.0, 2.0, n_cand))[::-1].copy()
        outside = (dim - n_cand) * 10.0 ** rng.uniform(-1.0, 1.0)
        trace_total = evals.sum() + outside
        values = {s: kl_value(evals, s, trace_total, dim, rank)
                  for s in combinations(range(n_cand), rank)}
        best = min(values.values())
        for name in hits:
            got = kl_value(evals, select(evals, 1.0, trace_total, dim, rank,
                                         name), trace_total, dim, rank)
            gap = (got - best) / max(1.0, abs(best))
            if name == 'kl':
                worst = max(worst, gap)
            hits[name] += gap <= 1e-12
    RECORDS.append(
        f'n={dim}, candidates={n_cand}, r={rank}: optimal in '
        f'{N_SPECTRA} spectra: kl {hits["kl"]}, largest {hits["largest"]}, '
        f'deviation {hits["deviation"]}; max rel. gap of kl {worst:.1e}')
    assert hits['kl'] == N_SPECTRA


def update_case(n, r, seed, lam_range=(0.01, 100.0)):
    """Random state with eigenvalues on both sides of psi = 1, one update."""
    rng = np.random.default_rng(seed)
    solver = make_iso(n, r)
    basis, lam, psi = random_state(n, r, rng, lam_range, 1.0)
    inputs = update_inputs(solver, basis, lam, psi, rng, 2.0)
    cplus, _, keep, _ = solver_cplus(solver, dense_c(basis, lam, psi), inputs)
    return solver, (basis, lam, psi), inputs, cplus, keep


def dense_choice(cplus, subset, n, r):
    """C from the eigenpairs `subset` of C^+ and the remainder."""
    evals, evecs = np.linalg.eigh(cplus)
    subset = list(subset)
    psi = (np.trace(cplus) - evals[subset].sum()) / (n - r)
    return dense_c(evecs[:, subset], evals[subset], psi)


def test_kl_update_minimizes_objective():
    """n = 10, r = 5: all 252 subsets of eigenpairs of C^+."""
    n, r = 10, 5
    differs = 0
    for case in range(10):
        solver, state, inputs, cplus, _ = update_case(n, r, 9100 + case)
        u, lam, psi, *_ = iso_step(solver, *state, inputs, selection='kl')
        j_kl = objective(dense_c(u, lam, psi), cplus)
        j_all = [objective(dense_choice(cplus, s, n, r), cplus)
                 for s in combinations(range(n), r)]
        assert j_kl <= min(j_all) + 1e-12 * abs(min(j_all))
        largest = objective(dense_choice(cplus, range(n - r, n), n, r), cplus)
        differs += largest > j_kl + 1e-12 * abs(j_kl)
    RECORDS.append(f'kl in the update (n={n}, r={r}, 10 cases): J minimal '
                   f'over all subsets in 10, largest worse in {differs}')


@pytest.mark.parametrize('n, r', [(12, 6), (12, 9), (12, 11)])
def test_deviation_update_against_dense(n, r):
    differs = 0
    for case in range(5):
        solver, state, inputs, cplus, keep = update_case(
            n, r, 9200 + 100 * r + case)
        evals = np.linalg.eigvalsh(cplus)
        deviation = np.abs(evals / (keep * state[2]) - 1.0)
        order = np.argsort(-deviation)
        assert deviation[order[r - 1]] - deviation[order[r]] > 1e-8
        u, lam, psi, *_ = iso_step(solver, *state, inputs,
                                   selection='deviation')
        assert rel_err(dense_c(u, lam, psi),
                       dense_choice(cplus, order[:r], n, r)) <= 1e-12
        differs += set(order[:r]) != set(range(n - r, n))
    RECORDS.append(f'deviation in the update (n={n}, r={r}, 5 cases): '
                   f'differs from largest in {differs}')
    assert differs > 0


@pytest.mark.parametrize('selection', iso.SELECTIONS)
@pytest.mark.parametrize('k_step', iso.K_STEPS)
@pytest.mark.parametrize('r', [1, 2, 5])
def test_small_rank_galerkin_and_trace(selection, k_step, r):
    n = 30
    for case in range(3):
        solver, state, inputs, cplus, _ = update_case(n, r, 9300 + case)
        u, lam, psi, rank, _, nonpos, clamped, *_ = iso_step(
            solver, *state, inputs, selection=selection, k_step=k_step)
        assert rank == r and nonpos == 0 and clamped == 0
        assert np.abs(u.T @ u - np.eye(r)).max() <= 1e-12
        assert (np.linalg.norm(u.T @ cplus @ u - np.diag(lam))
                <= 1e-12 * np.linalg.norm(cplus))
        assert rel_err(psi * (n - r), np.trace(cplus) - lam.sum()) <= 1e-10


def test_write_protocol():
    """Runs last (file order)."""
    write_protocol('U9_selection.txt', [
        'U9: selection of the eigenpairs (PLAN.md 2.6 a); spectra '
        'log-uniform in [1e-2, 1e2] psi_0', *RECORDS])
