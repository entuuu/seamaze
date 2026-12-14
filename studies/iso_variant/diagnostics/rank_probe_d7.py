"""Stage D7: probe direction (D5, tau = ln 5) from a larger start rank,
with slow shrinking.

D6: without an axis prior, finding a single short direction (Discus e_1)
needs a large enough candidate space (rank 10: 20 candidates, projection
of e_1 about 0.45; rank 1: about 0.15). So start at a medium rank and
shrink where nothing is learned:
    start rank  5 or 10 (adaptive rank on)
    proposal    confirmed + 1 as in D5 (confirmed: kept directions with
                |ln(lambda / psi_0)| > tau, tau = ln 5)
    shrinking   a proposal below the current rank is only passed on after
                it has stayed below for SHRINK_WAIT = 1500 generations in a
                row (until then the current rank is proposed); afterwards
                the hysteresis of the library applies (2 in a row). New
                directions thus get time to collect deviation. 1500 is
                about the learning horizon 1 / c_mu = 1470; with 500 the
                rank fell to 1 before e_1 on Discus was confirmed (about
                900 generations, D1).
Cost measure: mean rank over the run.
Options as D2-D6: selection='deviation', rank_ref='background', k_step='B'.

Usage (from studies/iso_variant):
    python diagnostics/rank_probe_d7.py [iters] [workers]
        > results/D7/rank_probe_d7.txt
Per-generation records (every 10th) in csv_data/results/traces/D7/.
"""
import os, sys
os.environ['NUMBA_DISABLE_JIT'] = '1'
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
import csv
import types as _t
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T), str(T / 'variants'), str(T / 'diagnostics')]
import numpy as np
import rank_diagnosis_d4 as d4      # source with the extended hook call
import study

TRACES = T / 'csv_data' / 'results' / 'traces' / 'D7'
OPTIONS = d4.OPTIONS
FUNCTIONS = d4.FUNCTIONS
TAU = np.log(5.0)
SHRINK_WAIT = 1500
STARTS = (5, 10)


def run(r0, fname, iters):
    m = _t.ModuleType('proto')
    exec(compile(d4.src, 'proto', 'exec'), m.__dict__)
    steps = []
    below = [0]                       # generations in a row below the rank

    def hook(ev, V, M, Y, w, cmu, psi, fl, p, c1, rank):
        x = np.maximum(ev, fl) / psi
        kept = np.argsort(-np.abs(x - 1.0))[:rank]
        confirmed = int((np.abs(np.log(x[kept])) > TAU).sum())
        wanted = confirmed + 1
        below[0] = below[0] + 1 if wanted < rank else 0
        proposal = wanted if (wanted >= rank or below[0] >= SHRINK_WAIT) \
            else rank
        steps.append(dict(confirmed=confirmed, wanted=wanted,
                          proposal=proposal))
        return np.ones(proposal), 0.

    m._HOOK = hook
    study._solver_class = lambda n: m.DLRCMAESIso
    study.wall_cap = lambda n: 1800.0
    gens = []

    def cb(s):
        gens.append(dict(it=s._opt_iter, rank=s.rank, streak=s._streak,
                         overlap=float(np.linalg.norm(s._basis[0])),
                         f=float(s._result['optimal_value'])))

    kw = dict(number_of_individuals=17, update_interval=1,
              maximum_iterations=iters, low_rank_init_dimension=r0,
              **OPTIONS)
    row = study.run_single(('D7', f'r0={r0}', kw, .3, fname, 100, 0),
                           trace=False, callback=cb)
    k = min(len(steps), len(gens))
    rec = [{**gens[i], **steps[i]} for i in range(k)]

    TRACES.mkdir(parents=True, exist_ok=True)
    cols = ['it', 'rank', 'proposal', 'wanted', 'confirmed', 'streak',
            'overlap', 'f']
    with open(TRACES / f'{fname.replace(" ", "_")}__r0-{r0}.csv', 'w',
              newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rec[::10])

    rank = np.array([r['rank'] for r in rec])
    at = {i: rec[min(k, i) - 1] for i in (1000, 6000)}
    ovl = (f'{max(r["overlap"] for r in rec):>6.2f}' if fname == 'Discus'
           else f'{"-":>6}')
    return (f'{fname:<18}{"r0=" + str(r0):<7}{k:>6} {row["evals"]:>8} '
            f'{row["f_best"]:9.2e} {rank[-1]:>4}{rank.max():>4}'
            f'{rank.mean():>6.1f} {at[1000]["rank"]:>5}{at[6000]["rank"]:>5}'
            f'{at[6000]["f"]:>10.2e}{ovl}  {row["wall_time"]:.0f}s '
            f'{row["stop"]}')


HEADER = (f'{"function":<18}{"start":<7}{"gens":>6} {"evals":>8} '
          f'{"f_end":>9} {"rank":>4}{"max":>4}{"mean":>6} {"r@1k":>5}'
          f'{"r@6k":>5}{"f@6k":>10}{"e1":>6}')

if __name__ == '__main__':
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(f'# D7, probe direction with tau = ln 5 from start rank 5 / 10, '
          f'shrinking after {SHRINK_WAIT} generations below, {iters} '
          f'iterations, options {OPTIONS}', flush=True)
    print('# rank: final / max / mean (mean = cost measure); r@1k, r@6k: '
          'rank after 1000 / 6000 generations; e1: largest overlap '
          '||U^T e_1|| during the run (Discus only)', flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(run, r0, f, iters) for f in FUNCTIONS
              for r0 in STARTS]
        out = [x.result() for x in as_completed(fs)]
    print(HEADER)
    print('\n'.join(sorted(out)))
