"""Kernel intermediates with numba's JIT disabled (tests U10, U11).

The kernel _iso_bug_step returns only the new state. Its intermediates
(K-step matrix, augmented basis, Galerkin matrix, signal spectrum and noise
threshold of the rank statistic) are read here by replacing the module
functions qr, eigh, _iso_noise_threshold and _energy_rank_selection with
recording wrappers. That works only with NUMBA_DISABLE_JIT=1: the kernels
then run as plain Python and look these names up at call time. Hence a
subprocess (iso_helpers.run_probe):

    NUMBA_DISABLE_JIT=1 python nojit_probe.py u10|u11

prints one JSON object with the measured errors; the tests assert. Same
source as the compiled kernels, numpy arithmetic instead of numba
(fastmath); the criteria are 1e-12 relative.
"""

import json
import os
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'variants'), str(HERE.parent)]
if os.environ.get('NUMBA_DISABLE_JIT') != '1':
    raise SystemExit('run with NUMBA_DISABLE_JIT=1 (iso_helpers.run_probe)')

import numpy as np  # noqa: E402

import dlr_variant_iso as iso  # noqa: E402
import seamaze.optimizers._dlrcmaes as lib  # noqa: E402
from iso_helpers import (  # noqa: E402
    dense_c, iso_step, make_iso, random_state, rel_err, solver_cplus,
    update_inputs)
from rotated import haar_rotation  # noqa: E402


class Recorder:
    """Replace module.name by a wrapper that records the arguments, the
    global numpy random state at entry, and the result."""

    def __init__(self, module, name):
        self.module, self.name = module, name
        self.original = getattr(module, name)
        self.calls = []

    def __enter__(self):
        def wrapper(*args, **kwargs):
            entry = dict(args=args, kwargs=kwargs,
                         state=np.random.get_state())
            entry['result'] = self.original(*args, **kwargs)
            self.calls.append(entry)
            return entry['result']
        setattr(self.module, self.name, wrapper)
        return self

    def __exit__(self, *exc):
        setattr(self.module, self.name, self.original)


def intermediates(module, call, n, r):
    """Run call() with recorded qr/eigh of module; K-step input and output,
    augmented basis Uhat, Galerkin matrix (first eigh input)."""
    with Recorder(module, 'qr') as q, Recorder(module, 'eigh') as e:
        out = call()
    uhat = q.calls[0]['result'][0]
    if min(2 * r, n) > r:
        uhat = np.hstack((uhat, q.calls[1]['result'][0]))
    return dict(out=out, k=q.calls[0]['args'][0],
                q=q.calls[0]['result'][0], uhat=uhat,
                m_hat=e.calls[0]['args'][0], n_qr=len(q.calls))


def iso_parts(solver, basis, lam, psi, inputs, **kwargs):
    n, r = basis.shape
    got = intermediates(
        iso, lambda: iso_step(solver, basis, lam, psi, inputs, **kwargs),
        n, r)
    assert got['out'][7] == 0, 're-orthonormalized basis'
    return got


def lib_parts(solver, basis, core, psi_vec, inputs):
    n, r = basis.shape
    return intermediates(lib, lambda: lib._adaptive_bug_step(
        np.ascontiguousarray(basis), core, psi_vec, inputs['steps'],
        inputs['sorting'], solver._weights, inputs['path_cov'],
        solver._lr_cov, solver._lr_rank_one, solver._lr_rank_mu,
        int(solver._low_rank_max_dimension), False,
        float(solver._low_rank_energy_tolerance),
        int(solver._low_rank_bootstrap_size),
        float(solver._low_rank_bootstrap_quantile), 0,
        update_switch=inputs['update_switch']), n, r)


def sin_max_angle(a, b):
    """Sine of the largest principal angle between span(a) and span(b)
    (orthonormal columns): spectral norm of the projector difference."""
    return float(np.linalg.norm(a @ a.T - b @ b.T, 2))


def probe_u10():
    res = dict(dense=[], library=[])

    # Forms A and B against dense C^+ U and (C^+ - psi_0 I) U; Galerkin
    # matrix against Uhat^T C^+ Uhat. Eigenvalues on both sides of psi.
    for n, r, seed in ((20, 3, 1), (20, 3, 2), (20, 8, 3), (30, 5, 4),
                       (30, 12, 5)):
        rng = np.random.default_rng(10_000 + seed)
        solver = make_iso(n, r)
        basis, lam, psi = random_state(n, r, rng, (0.01, 100.0), 1.3)
        inputs = update_inputs(solver, basis, lam, psi, rng, 2.0)
        cplus, _, keep, _ = solver_cplus(solver, dense_c(basis, lam, psi),
                                         inputs)
        for form in 'AB':
            np.random.seed(seed)
            got = iso_parts(solver, basis, lam, psi, inputs, k_step=form)
            target = cplus if form == 'A' else cplus - keep * psi * np.eye(n)
            uhat = got['uhat']
            res['dense'].append(dict(
                n=n, r=r, form=form, k=rel_err(got['k'], target @ basis),
                m=rel_err(got['m_hat'], uhat.T @ cplus @ uhat),
                orth=float(np.abs(uhat.T @ uhat - np.eye(uhat.shape[1]))
                           .max())))

    # Form B against the library K-step with diagonal psi I and core
    # s = lam - psi > 0; Galerkin matrices: M = S_lib + (1 - d) psi I
    for n, r, seed in ((20, 3, 11), (20, 8, 12), (30, 5, 13)):
        rng = np.random.default_rng(10_000 + seed)
        solver = make_iso(n, r)
        psi = 1.3
        basis, lam, _ = random_state(n, r, rng, (1.5 * psi, 50.0 * psi), psi)
        inputs = update_inputs(solver, basis, lam, psi, rng, 2.0)
        _, _, keep, _ = solver_cplus(solver, dense_c(basis, lam, psi), inputs)
        np.random.seed(seed)
        a = iso_parts(solver, basis, lam, psi, inputs, k_step='B')
        np.random.seed(seed)
        b = lib_parts(solver, basis, lam - psi, np.full(n, psi), inputs)
        aug = a['m_hat'].shape[0]
        res['library'].append(dict(
            n=n, r=r, k=rel_err(a['k'], b['k']),
            uhat=rel_err(a['uhat'], b['uhat']),
            m=rel_err(a['m_hat'] - keep * psi * np.eye(aug), b['m_hat'])))

    # PLAN.md 2.6 b: n = 50, r = 2, lam = (100, 0.01), psi = 1, random
    # selection (random order of the steps), 500 repetitions. Overlap of
    # the K-step basis Q with the short direction.
    n, r = 50, 2
    solver = make_iso(n, r)
    lam, psi = np.array([100.0, 0.01]), 1.0
    rng = np.random.default_rng(20_000)
    overlap = {'A': [], 'B': []}
    for _ in range(500):
        basis, _, _ = random_state(n, r, rng, psi=psi, lam=lam)
        inputs = update_inputs(solver, basis, lam, psi, rng)
        for form in 'AB':
            got = iso_parts(solver, basis, lam, psi, inputs, k_step=form)
            overlap[form].append(float(np.linalg.norm(
                got['q'].T @ basis[:, 1])))
    res['overlap'] = overlap

    # Start C_0 = I with n = 100, r = 30: in form B, K = R U has rank at
    # most 1 + lambda; recorded: numerical rank of K and the rotation
    # equivariance of span(Q) (run B: all vectors rotated by R^T, random
    # augmentation vectors through the rotation hook).
    n, r = 100, 30
    solver = make_iso(n, r)
    rotation = haar_rotation(n, 7)
    rng = np.random.default_rng(30_000)
    basis, _ = np.linalg.qr(rng.standard_normal((n, r)))
    lam, psi = np.ones(r), 1.0
    inputs = update_inputs(solver, basis, lam, psi, rng)
    rot_inputs = dict(inputs, steps=inputs['steps'] @ rotation,
                      path_cov=rotation.T @ inputs['path_cov'])
    start = {}
    for form in 'AB':
        np.random.seed(1)
        a = iso_parts(solver, basis, lam, psi, inputs, k_step=form)
        np.random.seed(1)
        b = iso_parts(solver, rotation.T @ basis, lam, psi, rot_inputs,
                      k_step=form, rotation_t=rotation.T)
        sv = np.linalg.svd(a['k'], compute_uv=False)
        start[form] = dict(
            pop=int(solver._pop_size),
            k_rank=int((sv > 1e-12 * sv[0]).sum()),
            sv_min_rel=float(sv[-1] / sv[0]),
            q_orth=float(np.abs(a['q'].T @ a['q'] - np.eye(r)).max()),
            span_q=sin_max_angle(rotation.T @ a['q'], b['q']),
            span_uhat=sin_max_angle(rotation.T @ a['uhat'], b['uhat']))
    res['start'] = start
    return res


def naive_threshold(steps, weights, lr_rank_mu, psi_ref, size, quantile):
    """The bootstrap with full matrices (numpy, global random state)."""
    noise = []
    for _ in range(size):
        signs = 2.0 * (np.random.rand(weights.size) > 0.5) - 1.0
        m = lr_rank_mu * steps.T @ ((weights * signs)[:, None] * steps)
        noise.append(np.abs(np.linalg.eigvalsh(m / psi_ref)).max())
    return np.sort(noise)[int(quantile * (size - 1))]


def probe_u11():
    """rank_ref='background': psi_ref = psi_0, signal spectrum and noise
    threshold against dense C^+ (r >= n/2, so Uhat spans R^n)."""
    res = []
    for (n, r, seed, known), selection in product(
            ((20, 10, 1, True), (20, 15, 2, True), (20, 19, 3, True),
             (20, 20, 4, True), (20, 20, 5, False)),
            ('largest', 'deviation')):
        rng = np.random.default_rng(40_000 + seed)
        solver = make_iso(n, r)
        basis, lam, psi = random_state(n, r, rng, (0.05, 50.0), 1.3)
        inputs = update_inputs(solver, basis, lam, psi, rng, 2.0)
        cplus, w, keep, _ = solver_cplus(solver, dense_c(basis, lam, psi),
                                         inputs)
        evals = np.linalg.eigvalsh(cplus)[::-1]
        psi_zero = (keep * psi if known
                    else evals[-max(1, n // 10):].mean())

        np.random.seed(seed)
        with Recorder(iso, '_iso_noise_threshold') as noise, \
                Recorder(iso, '_energy_rank_selection') as energy:
            iso_step(solver, basis, lam, psi, inputs, adaptive=True,
                     psi_known=known, rank_ref='background',
                     selection=selection)
        call = noise.calls[0]
        np.random.set_state(call['state'])
        threshold = naive_threshold(
            inputs['steps'][inputs['sorting']], w, solver._lr_rank_mu,
            psi_zero, int(solver._low_rank_bootstrap_size),
            float(solver._low_rank_bootstrap_quantile))
        signal = energy.calls[0]['kwargs']['eigenvalues']
        signal_ref = np.maximum(
            np.sort(np.abs(evals / psi_zero - 1.0))[::-1] - threshold, 0.0)
        res.append(dict(
            n=n, r=r, known=known, selection=selection,
            psi_ref=abs(call['args'][3] - psi_zero) / psi_zero,
            threshold=rel_err(call['result'], threshold),
            signal=float(np.abs(signal - signal_ref).max()
                         / np.abs(evals / psi_zero - 1.0).max()),
            n_signal=int((signal_ref > 0).sum())))
    return res


def probe_u13aug():
    """augment (PLAN.md 2.7): columns of the augmentation matrix (input of
    the second qr call) against the expected candidates, projected onto
    the complement of the K-step basis Q: path, then the steps in the order
    best, 2nd best, ... ('best') or worst, best, 2nd worst, ... ('worst')."""
    res = {}
    n, r = 20, 3
    rng = np.random.default_rng(50_000)
    solver = make_iso(n, r)
    basis, lam, psi = random_state(n, r, rng, (0.1, 10.0), 1.0)
    inputs = update_inputs(solver, basis, lam, psi, rng)
    ys = inputs['steps'][inputs['sorting']]
    order = {'best': [ys[0], ys[1]],
             'worst': [ys[-1], ys[0], ys[-2]]}
    for augment, cand in order.items():
        with Recorder(iso, 'qr') as q:
            iso_step(solver, basis, lam, psi, inputs, augment=augment)
        qk = q.calls[0]['result'][0]
        aug = q.calls[1]['args'][0]
        expected = [inputs['path_cov']] + cand
        errs = []
        for j, v in enumerate(expected):
            v = v - qk @ (qk.T @ v)
            errs.append(rel_err(aug[:, j], v))
        res[augment] = dict(columns=int(aug.shape[1]), err=max(errs))
    return res


def probe_u13proto():
    """The probe rule in the generator (rank_rule='probe',
    selection='logdev', augment='worst') against the prototype of stage D8
    (hook in the statistic block, selection and candidate order patched as
    text), same seed, run on Rotated Ellipsoid n = 30. Both run as numpy
    code here, so the runs must be bitwise equal. A small tau and wait
    make the rank move within the run."""
    sys.path.insert(0, str(HERE.parent / 'diagnostics'))
    import types
    import rank_probe_d6 as d6
    import rank_probe_fixed as fx
    from run_helpers import run_history
    from seamaze.benchmarks import RotatedEllipsoid

    tau, wait, n, iters = float(np.log(1.5)), 30, 30, 1500
    proto = types.ModuleType('proto')
    exec(compile(fx.SRC_WORST, 'proto', 'exec'), proto.__dict__)
    proto._CAND = d6.worst_first
    state = dict(below=0, last_rank=None)

    def hook(ev, V, M, Y, w, cmu, psi, fl, p, c1, rank):
        logx = np.abs(np.log(np.maximum(ev, fl) / psi))
        kept = np.argsort(-logx)[:rank]
        confirmed = int((logx[kept] > tau).sum())
        wanted = confirmed + 1
        if state['last_rank'] is not None and rank < state['last_rank']:
            state['below'] = 0
        state['below'] = state['below'] + 1 if wanted < rank else 0
        proposal = (rank if wanted < rank and state['below'] < wait
                    else wanted)
        state['last_rank'] = rank
        return np.ones(proposal), 0.

    proto._HOOK = hook
    common = dict(low_rank_init_dimension=5, update_interval=1,
                  rank_ref='background', k_step='B',
                  maximum_iterations=iters)
    x0 = np.random.default_rng(10_000).uniform(-5.0, 5.0, n)
    f = RotatedEllipsoid(n).__call__
    s_a, h_a = run_history(proto.DLRCMAESIso, f, x0, seed=3,
                           selection='deviation', **common)
    s_b, h_b = run_history(iso.DLRCMAESIso, f, x0, seed=3,
                           selection='logdev', rank_rule='probe',
                           augment='worst', probe_tau=tau, probe_wait=wait,
                           **common)
    return dict(equal=bool(np.array_equal(h_a, h_b)),
                same_basis=bool(np.array_equal(s_a._basis, s_b._basis)),
                ranks=sorted({int(x) for x in h_b[:, 2]}),
                rows=int(h_b.shape[0]))


if __name__ == '__main__':
    probe = {'u10': probe_u10, 'u11': probe_u11, 'u13aug': probe_u13aug,
             'u13proto': probe_u13proto}[sys.argv[1]]
    print(json.dumps(probe()))
