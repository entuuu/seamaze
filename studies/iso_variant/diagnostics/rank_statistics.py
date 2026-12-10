"""Prototype of rank statistics for the iso variant (n = 100, seed 0).
Runs with NUMBA_DISABLE_JIT=1. The statistic block of the generated file is
replaced by a hook; everything else (bootstrap size, quantile, energy rule,
hysteresis) stays.

    plan      |eig(M / psi - I)|, noise / psi (PLAN.md 2.4)
    log       |ln(eig(M) / psi)|, noise whitened with M
    logcount  as log, but rank = number of values above the noise threshold
    corr      correlation matrix of M in the augmented basis without its
              diagonal (closest analogue of the library statistic)
    library   DLR-CMA-ES of the library, for comparison
Usage (from studies/iso_variant):
    python diagnostics/rank_statistics.py > results/rank_statistics.txt
"""
import os, sys
os.environ['NUMBA_DISABLE_JIT'] = '1'
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[v] = '1'
from pathlib import Path
T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T), str(T / 'variants')]
import types as _t
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import study_iso, study
study.wall_cap = lambda n: 240.0

src = (T / 'variants' / 'dlr_variant_iso.py').read_text(encoding='utf-8')
a = '        # Signal spectrum: relative deviation from the remainder\n'
b = '        # Apply a soft filter to the signal spectrum\n'
assert src.count(a) == 1 and src.count(b) == 1
src = (src[:src.index(a)] + '        sigma_dev, noise_threshold = _HOOK(evals, evecs, m_hat, steps_aug, weights_sorted, lr_rank_mu, psi_ref, floor)\n'
       + src[src.index(b):])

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
HOOKS = dict(plan=plan, log=log, logcount=logcount, corr=corr)

def run(variant, fname, iters):
    if variant == 'library':
        cls = study.DLRCMAES
    else:
        m = _t.ModuleType('proto'); exec(compile(src, 'proto', 'exec'), m.__dict__); m._HOOK = HOOKS[variant]
        cls = m.DLRCMAESIso
    study._solver_class = lambda name: cls
    ranks = []
    kw = dict(number_of_individuals=17, update_interval=1, maximum_iterations=iters)
    row = study.run_single(('x', variant, kw, .3, fname, 100, 0), trace=False, callback=lambda s: ranks.append(s.rank))
    r = np.array(ranks); k = len(r)
    return (f'{fname:<18}{variant:<9} it {k:>6} f {row["f_best"]:9.2e} rank mean {r.mean():5.1f} max {r.max():>3}  at 1%,5%,20%,50%,100%: '
            + ' '.join(f'{r[min(k-1,int(p*k))]:>3}' for p in (.01,.05,.2,.5,1)) + f'  {row["wall_time"]:.0f}s {row["stop"]}')

if __name__ == '__main__':
    F = ['Sphere', 'Random', 'Ellipsoid', 'Discus', 'Rotated Ellipsoid', 'Rosenbrock']
    with ProcessPoolExecutor(4) as ex:
        fs = [ex.submit(run, v, f, 6000) for f in F for v in ('library', 'plan', 'log', 'logcount', 'corr')]
        out = []
        for x in as_completed(fs):
            out.append(x.result())
    print('\n'.join(sorted(out)))
