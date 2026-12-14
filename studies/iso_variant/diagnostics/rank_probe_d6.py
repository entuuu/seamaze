"""Stage D6: probe direction (D5, tau = ln 5) with two additions.

D5: the probe rule grows the rank and keeps the random function at rank 1,
but (i) Discus stays unsolved because at small rank the short direction
e_1 never is a candidate (candidates come from the path and the BEST
steps, which point along long directions), and (ii) the rank grows slowly,
about one direction per 1000 generations.

Variants (all with tau = ln 5, options as D2-D5):
    worst       one candidate more than 2r, and the step candidates are
                taken alternately from the worst and the best steps,
                starting with the worst: at rank 1 the candidates are then
                the learned direction, the path and the worst step. Worst
                steps have large components along short directions.
    grow        several probes while the rank is growing: number of probes
                = 1 + number of directions confirmed in the last 500
                generations; back to one probe once nothing new is
                confirmed (so the extra rank, i.e. extra cost, is only
                temporary)
    worst+grow  both
Recorded: rank (final, max, mean; the mean rank is the cost measure),
the overlap ||U^T e_1|| (Discus) and f.

Usage (from studies/iso_variant):
    python diagnostics/rank_probe_d6.py [iters] [workers]
        > results/D6/rank_probe_d6.txt
Per-generation records (every 10th) in csv_data/results/traces/D6/.
"""
import os, sys
os.environ['NUMBA_DISABLE_JIT'] = '1'
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
import csv
import types as _t
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T), str(T / 'variants'), str(T / 'diagnostics')]
import numpy as np
import rank_diagnosis_d4 as d4      # source with the extended hook call
import study

TRACES = T / 'csv_data' / 'results' / 'traces' / 'D6'
OPTIONS = d4.OPTIONS
FUNCTIONS = d4.FUNCTIONS
TAU = np.log(5.0)
WINDOW = 500
VARIANTS = ('worst', 'grow', 'worst+grow')

A1 = '    max_rank = min(2 * rank, dim)\n'
A2 = '                candidate = steps_sorted[index - 1]\n'
assert d4.src.count(A1) == 1 and d4.src.count(A2) == 1
SRC_WORST = (d4.src
             .replace(A1, '    max_rank = min(2 * rank + 1, dim)\n')
             .replace(A2, '                candidate = _CAND(steps_sorted, '
                          'index - 1)\n'))


def worst_first(steps_sorted, j):
    """Step candidate j: worst, best, 2nd worst, 2nd best, ..."""
    k = j // 2
    return steps_sorted[-1 - k] if j % 2 == 0 else steps_sorted[k]


def run(variant, fname, iters):
    worst, grow = 'worst' in variant, 'grow' in variant
    m = _t.ModuleType('proto')
    exec(compile(SRC_WORST if worst else d4.src, 'proto', 'exec'),
         m.__dict__)
    m._CAND = worst_first
    steps = []
    history = deque(maxlen=WINDOW + 1)       # confirmed counts

    def hook(ev, V, M, Y, w, cmu, psi, fl, p, c1, rank):
        x = np.maximum(ev, fl) / psi
        kept = np.argsort(-np.abs(x - 1.0))[:rank]
        confirmed = int((np.abs(np.log(x[kept])) > TAU).sum())
        history.append(confirmed)
        probes = 1
        if grow:
            probes += max(0, confirmed - history[0])
        proposal = confirmed + probes
        steps.append(dict(confirmed=confirmed, probes=probes,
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
              maximum_iterations=iters, **OPTIONS)
    row = study.run_single(('D6', variant, kw, .3, fname, 100, 0),
                           trace=False, callback=cb)
    k = min(len(steps), len(gens))
    rec = [{**gens[i], **steps[i]} for i in range(k)]

    TRACES.mkdir(parents=True, exist_ok=True)
    cols = ['it', 'rank', 'proposal', 'confirmed', 'probes', 'streak',
            'overlap', 'f']
    name = variant.replace('+', '_')
    with open(TRACES / f'{fname.replace(" ", "_")}__{name}.csv', 'w',
              newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rec[::10])

    rank = np.array([r['rank'] for r in rec])
    at = {i: rec[min(k, i) - 1] for i in (1000, 6000)}
    ovl = (f'{max(r["overlap"] for r in rec):>6.2f}' if fname == 'Discus'
           else f'{"-":>6}')
    return (f'{fname:<18}{variant:<11}{k:>6} {row["evals"]:>8} '
            f'{row["f_best"]:9.2e} {rank[-1]:>4}{rank.max():>4}'
            f'{rank.mean():>6.1f} {at[1000]["rank"]:>5}{at[6000]["rank"]:>5}'
            f'{at[6000]["f"]:>10.2e}{ovl}  {row["wall_time"]:.0f}s '
            f'{row["stop"]}')


HEADER = (f'{"function":<18}{"variant":<11}{"gens":>6} {"evals":>8} '
          f'{"f_end":>9} {"rank":>4}{"max":>4}{"mean":>6} {"r@1k":>5}'
          f'{"r@6k":>5}{"f@6k":>10}{"e1":>6}')

if __name__ == '__main__':
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(f'# D6, probe direction with tau = ln 5, {iters} iterations, '
          f'options {OPTIONS}', flush=True)
    print('# rank: final / max / mean (mean = cost measure); r@1k, r@6k: '
          'rank after 1000 / 6000 generations; e1: largest overlap '
          '||U^T e_1|| during the run (Discus only)', flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(run, v, f, iters) for f in FUNCTIONS
              for v in VARIANTS]
        out = [x.result() for x in as_completed(fs)]
    print(HEADER)
    print('\n'.join(sorted(out)))
