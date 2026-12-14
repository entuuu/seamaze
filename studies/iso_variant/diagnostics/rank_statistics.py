"""Prototype of rank statistics for the iso variant (n = 100, seed 0).
Runs with NUMBA_DISABLE_JIT=1. The statistic block of the generated file is
replaced by a hook; everything else (bootstrap size, quantile, energy rule,
hysteresis) stays.

    plan      |eig(M / psi - I)|, noise / psi (PLAN.md 2.4)
    log       |ln(eig(M) / psi)|, noise whitened with M
    logcount  as log, but rank = number of values above the noise threshold
    corr      correlation matrix of M in the augmented basis without its
              diagonal (closest analogue of the library statistic)
    kl        g(x) = x - 1 - ln x with x = eig(M) / psi (KL divergence per
              direction); bootstrap with x = 1 + nu / psi, nu the
              eigenvalues of the bootstrap matrix; x <= 0 is set to 1e-12
              and counted (column 'x<=0') (PLAN.md 4, stage D2)
    library   DLR-CMA-ES of the library, for comparison

psi is the reference psi_ref of the kernel: with rank_ref='trace' the
remainder at the current rank, with rank_ref='background' psi_0 =
(1 - d) psi (PLAN.md 2.6 c).

Usage (from studies/iso_variant):
    python diagnostics/rank_statistics.py > results/rank_statistics.txt
        (first version: 6000 iterations, default options)
    python diagnostics/rank_statistics.py --iters 20000 --selection deviation
        --rank-ref background --k-step B --stats plan,log,logcount,corr,kl
        --wall-cap 1200 > results/D2/rank_statistics_D2.txt
        (stage D2; the K-step form follows the result of D1: form B)
"""
import os, sys
os.environ['NUMBA_DISABLE_JIT'] = '1'
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[v] = '1'
import argparse
from pathlib import Path
T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T), str(T / 'variants')]
import types as _t
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import study_iso, study
study.wall_cap = lambda n: 240.0

def hook_source(call):
    """The generated variant with the statistic block (signal spectrum and
    noise threshold of the default rank rule 'energy') replaced by the line
    `call`, indented like the block (the block sits inside a branch since
    the probe rule, PLAN.md 2.7)."""
    text = (T / 'variants' / 'dlr_variant_iso.py').read_text(encoding='utf-8')
    a = '# Signal spectrum: relative deviation from the remainder\n'
    b = '# Apply a soft filter to the signal spectrum\n'
    assert text.count(a) == 1 and text.count(b) == 1
    i, j = text.index(a), text.index(b)
    start = text.rindex('\n', 0, i) + 1
    end = text.rindex('\n', 0, j) + 1
    indent = text[start:i]
    assert not indent.strip() and indent == text[end:j]
    return text[:start] + indent + call + '\n' + text[end:]


src = hook_source('sigma_dev, noise_threshold = _HOOK(evals, evecs, m_hat, '
                  'steps_aug, weights_sorted, lr_rank_mu, psi_ref, floor)')

KL_CLAMPED = [0]   # bootstrap values x <= 0 of the kl statistic (per run)

def noise(Y, w, cmu, offdiag=False, size=32, q=.95):
    if not offdiag and Y.shape[0] < Y.shape[1]:
        Y = np.linalg.qr(Y.T, mode='r').T
    S = 2.*(np.random.rand(size, w.size) > .5) - 1.
    M = cmu*np.einsum('mi,bm,mj->bij', Y, w*S, Y, optimize=True)
    if offdiag:
        i = np.arange(M.shape[1]); M[:, i, i] = 0.
    return np.sort(np.abs(np.linalg.eigvalsh(M)).max(axis=1))[int(q*(size-1))]
def plan(ev, V, M, Y, w, cmu, psi, fl):
    return np.sort(np.abs(ev/psi-1))[::-1], noise(Y/np.sqrt(psi), w, cmu)
def log(ev, V, M, Y, w, cmu, psi, fl):
    e = np.maximum(ev, fl)
    return np.sort(np.abs(np.log(e/psi)))[::-1], noise(Y@V/np.sqrt(e), w, cmu)
def logcount(ev, V, M, Y, w, cmu, psi, fl):
    s, t = log(ev, V, M, Y, w, cmu, psi, fl)
    return (s > t).astype(float), 0.
def corr(ev, V, M, Y, w, cmu, psi, fl):
    d = np.sqrt(np.maximum(np.diag(M), fl))
    C = M/np.outer(d, d); np.fill_diagonal(C, 0.)
    return np.sort(np.abs(np.linalg.eigvalsh(C)))[::-1], noise(Y/d, w, cmu, True)
def g(x):
    return x - 1. - np.log(x)
def kl(ev, V, M, Y, w, cmu, psi, fl, size=32, q=.95):
    signal = np.sort(g(np.maximum(ev, fl)/psi))[::-1]
    if Y.shape[0] < Y.shape[1]:
        Y = np.linalg.qr(Y.T, mode='r').T
    S = 2.*(np.random.rand(size, w.size) > .5) - 1.
    B = cmu*np.einsum('mi,bm,mj->bij', Y, w*S, Y, optimize=True)/psi
    x = 1. + np.linalg.eigvalsh(B)
    KL_CLAMPED[0] += int((x <= 0.).sum())
    x = np.maximum(x, 1e-12)
    return signal, np.sort(g(x).max(axis=1))[int(q*(size-1))]
HOOKS = dict(plan=plan, log=log, logcount=logcount, corr=corr, kl=kl)

def run(variant, fname, iters, options, wall_cap=240.0):
    study.wall_cap = lambda n: wall_cap   # set here: workers do not parse argv
    if variant == 'library':
        cls, options = study.DLRCMAES, {}
    else:
        m = _t.ModuleType('proto'); exec(compile(src, 'proto', 'exec'), m.__dict__); m._HOOK = HOOKS[variant]
        cls = m.DLRCMAESIso
    study._solver_class = lambda name: cls
    KL_CLAMPED[0] = 0
    ranks, fbest = [], []
    def cb(s):
        ranks.append(s.rank); fbest.append(float(s._result['optimal_value']))
    kw = dict(number_of_individuals=17, update_interval=1, maximum_iterations=iters, **options)
    row = study.run_single(('x', variant, kw, .3, fname, 100, 0), trace=False, callback=cb)
    r = np.array(ranks); k = len(r)
    at = min(k, 6000) - 1
    return (f'{fname:<18}{variant:<9} it {k:>6} f {row["f_best"]:9.2e} rank mean {r.mean():5.1f} max {r.max():>3}  at 1%,5%,20%,50%,100%: '
            + ' '.join(f'{r[min(k-1,int(p*k))]:>3}' for p in (.01,.05,.2,.5,1))
            + f'  @6000: rank {r[at]:>3} f {fbest[at]:9.2e}  x<=0 {KL_CLAMPED[0]:>5}'
            + f'  {row["wall_time"]:.0f}s {row["stop"]}')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--iters', type=int, default=6000)
    p.add_argument('--selection', default='largest')
    p.add_argument('--rank-ref', default='trace')
    p.add_argument('--k-step', default='A')
    p.add_argument('--stats', default='plan,log,logcount,corr')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--wall-cap', type=float, default=240.0)
    args = p.parse_args()
    options = {k: v for k, v, d in (('selection', args.selection, 'largest'),
                                    ('rank_ref', args.rank_ref, 'trace'),
                                    ('k_step', args.k_step, 'A')) if v != d}
    variants = ['library'] + args.stats.split(',')
    print(f'# iters {args.iters}, options {options or "default"}, '
          f'statistics {variants}, wall cap {args.wall_cap:g}s', flush=True)
    F = ['Sphere', 'Random', 'Ellipsoid', 'Discus', 'Rotated Ellipsoid', 'Rosenbrock']
    with ProcessPoolExecutor(args.workers) as ex:
        fs = [ex.submit(run, v, f, args.iters, options, args.wall_cap)
              for f in F for v in variants]
        out = []
        for x in as_completed(fs):
            out.append(x.result())
    print('\n'.join(sorted(out)))
