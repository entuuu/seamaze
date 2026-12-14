"""Shared helpers for the unit tests U1-U12 (PLAN.md, section 4).

Dense references are built from the factors with numpy; the dense CMA-ES
target C^+ uses the exact quadratic forms y^T C^(-1) y for the rescaling
of the negative weights (as the library, PLAN.md 2.3).
"""

import json
import os
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

import dlr_variant_iso as iso

ISO_DIR = Path(__file__).resolve().parents[1]
PROTOCOL_DIR = ISO_DIR / 'results' / 'unit_tests'

NO_ROTATION = np.zeros((0, 0))


def sphere(x):
    """Objective used where only the solver parameters are needed."""
    return float(x @ x)


def make_iso(n, r, **kwargs):
    """DLRCMAESIso with fixed rank r and update interval 1."""
    kwargs.setdefault('min_log_level', 'critical')
    kwargs.setdefault('random_state', 1)
    return iso.DLRCMAESIso(
        n, kwargs.pop('objective', sphere), low_rank_init_dimension=r,
        low_rank_is_adaptive=False, update_interval=1, **kwargs)


def random_state(n, r, rng, lam_range=(0.2, 5.0), psi=1.0, lam=None):
    """Random orthonormal U (n x r), eigenvalues lam (log-uniform), psi."""
    basis, _ = np.linalg.qr(rng.standard_normal((n, r)))
    if lam is None:
        lo, hi = lam_range
        lam = lo * (hi / lo) ** rng.uniform(size=r)
    return np.ascontiguousarray(basis), np.asarray(lam, float), float(psi)


def dense_c(basis, lam, psi):
    """C = U diag(lam) U^T + psi (I - U U^T), psi ignored if r = n."""
    n, r = basis.shape
    c = (basis * lam) @ basis.T
    if r < n:
        c += psi * (np.eye(n) - basis @ basis.T)
    return 0.5 * (c + c.T)


def sample_steps(basis, lam, psi, m, rng):
    """m samples y ~ N(0, C) from the factors (rows)."""
    n, r = basis.shape
    z1 = rng.standard_normal((m, r))
    z2 = rng.standard_normal((m, n))
    steps = (z1 * np.sqrt(lam)) @ basis.T
    if r < n:
        steps += np.sqrt(psi) * (z2 - (z2 @ basis) @ basis.T)
    return steps


def update_inputs(solver, basis, lam, psi, rng, neg_scale=1.0, h=1.0):
    """Random inputs for one covariance update with the solver's weights.

    Returns a dict with steps (unsorted), sorting, path_cov, update_switch.
    Steps with negative weight (after sorting) are scaled by neg_scale.
    """
    pop = solver._pop_size
    steps = sample_steps(basis, lam, psi, pop, rng)
    sorting = rng.permutation(pop).astype(np.int64)
    weights = solver._weights.ravel()
    neg_rows = sorting[weights < 0.0]
    steps[neg_rows] *= neg_scale
    path_cov = sample_steps(basis, lam, psi, 1, rng)[0]
    return dict(steps=steps, sorting=sorting, path_cov=path_cov,
                update_switch=float(h))


def dense_cplus(c, steps, sorting, weights, path_cov, lr_cov, lr_rank_one,
                lr_rank_mu, update_switch):
    """Dense CMA-ES target C^+ (PLAN.md 2.3).

    Returns (C^+, rescaled weights, keep factor 1 - d, low-rank part L
    = C^+ - keep * C).
    """
    n = c.shape[0]
    steps_sorted = steps[sorting]
    w = np.asarray(weights, float).ravel().copy()
    neg = w < 0.0
    if neg.any():
        y_neg = steps_sorted[neg]
        quad = np.einsum('ij,ji->i', y_neg, np.linalg.solve(c, y_neg.T))
        w[neg] *= np.minimum(1.0, n / (quad + 1e-15))
    lr_adj = (1.0 - update_switch) * lr_rank_one * lr_cov * (2.0 - lr_cov)
    keep = 1.0 - (lr_rank_one + lr_rank_mu * w.sum() - lr_adj)
    low = (lr_rank_one * np.outer(path_cov, path_cov)
           + lr_rank_mu * steps_sorted.T @ (w[:, None] * steps_sorted))
    cplus = keep * c + low
    return 0.5 * (cplus + cplus.T), w, keep, low


def solver_cplus(solver, c, inputs):
    """dense_cplus with the solver's weights and learning rates."""
    return dense_cplus(
        c, inputs['steps'], inputs['sorting'], solver._weights,
        inputs['path_cov'], solver._lr_cov, solver._lr_rank_one,
        solver._lr_rank_mu, inputs['update_switch'])


def option_codes(selection='largest', k_step='A', rank_ref='trace'):
    """Options (PLAN.md 2.6) as the integer codes of the kernel."""
    return (iso.SELECTIONS.index(selection), iso.K_STEPS.index(k_step),
            iso.RANK_REFS.index(rank_ref))


def iso_step(solver, basis, lam, psi, inputs, adaptive=False, streak=0,
             psi_known=None, rotation_t=NO_ROTATION, rank_rule='energy',
             augment='best', probe_tau=None, probe_wait=1000, probe_below=0,
             **options):
    """Call the kernel _iso_bug_step like DLRCMAESIso.tell does (fixed rank
    unless adaptive). options: selection, k_step, rank_ref. rotation_t:
    R^T of the rotation hook (random augmentation vectors). rank_rule,
    augment, probe_tau (default ln 5), probe_wait, probe_below: PLAN.md
    2.7."""
    if psi_known is None:
        psi_known = basis.shape[1] < basis.shape[0]
    if probe_tau is None:
        probe_tau = iso.PROBE_TAU
    return iso._iso_bug_step(
        np.ascontiguousarray(basis), np.asarray(lam, float), float(psi),
        inputs['steps'], inputs['sorting'], solver._weights,
        inputs['path_cov'], solver._lr_cov, solver._lr_rank_one,
        solver._lr_rank_mu, int(solver._low_rank_max_dimension), adaptive,
        float(solver._low_rank_energy_tolerance),
        int(solver._low_rank_bootstrap_size),
        float(solver._low_rank_bootstrap_quantile), streak,
        inputs['update_switch'], np.ascontiguousarray(rotation_t),
        *option_codes(**options), psi_known,
        iso.RANK_RULES.index(rank_rule), iso.AUGMENTS.index(augment),
        float(probe_tau), int(probe_wait), int(probe_below))


def rel_err(a, b):
    """Relative error ||a - b|| / ||b|| (Frobenius / Euclid / abs)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _orthonormalize(basis):
    """Columns of basis, orthonormalized in 100-digit arithmetic."""
    out = []
    for col in basis.T:
        v = [Decimal(float(x)) for x in col]
        for _ in range(2):
            for q in out:
                c = _dot(q, v)
                v = [x - c * y for x, y in zip(v, q)]
        length = _dot(v, v).sqrt()
        out.append([x / length for x in v])
    return out


def _dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Decimal(0))


def exact_trace_perp(basis_new, basis_old, lam_old, psi_old, steps_sorted,
                     weights, path_cov, keep, lr_rank_one, lr_rank_mu):
    """Reference for tr(P_perp C^+) in 100-digit arithmetic.

    Both bases are orthonormalized first, so that P_perp and C are what
    PLAN.md 2.1 defines. The plain trace((I - U U^T) C^+) with the float U
    is no valid reference near full rank: U^T U = I holds only to ~1e-15,
    so I - U U^T is no exact projector and a part ~1e-15 lam of the
    variance inside span(U) leaks into the result.
    """
    with localcontext() as ctx:
        ctx.prec = 100
        n, r_new = basis_new.shape
        r_old = basis_old.shape[1]
        q_new = _orthonormalize(basis_new)
        q_old = _orthonormalize(basis_old)

        def dec(v):
            return [Decimal(float(x)) for x in v]

        def perp_sq(v):
            res = v
            for q in q_new:
                c = _dot(q, v)
                res = [x - c * y for x, y in zip(res, q)]
            return _dot(res, res)

        old = sum((Decimal(float(lam)) * perp_sq(q)
                   for lam, q in zip(lam_old, q_old)), Decimal(0))
        overlap = sum((_dot(a, b) ** 2 for a in q_new for b in q_old),
                      Decimal(0))
        old += Decimal(float(psi_old)) * (n - r_old - r_new + overlap)
        total = Decimal(float(keep)) * old
        total += Decimal(float(lr_rank_one)) * perp_sq(dec(path_cov))
        total += Decimal(float(lr_rank_mu)) * sum(
            (Decimal(float(w)) * perp_sq(dec(y))
             for w, y in zip(weights, steps_sorted)), Decimal(0))
        return float(total)


def run_probe(name):
    """Run tests/nojit_probe.py <name> with NUMBA_DISABLE_JIT=1 in a
    subprocess and return its JSON result."""
    env = dict(os.environ, NUMBA_DISABLE_JIT='1')
    proc = subprocess.run(
        [sys.executable, str(ISO_DIR / 'tests' / 'nojit_probe.py'), name],
        env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f'probe {name} failed:\n{proc.stderr}')
    return json.loads(proc.stdout.strip().splitlines()[-1])


def write_protocol(name, lines):
    """Write a protocol file to results/unit_tests and return its path."""
    PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)
    path = PROTOCOL_DIR / name
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return path
