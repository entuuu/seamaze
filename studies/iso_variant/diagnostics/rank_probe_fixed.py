"""Stages D5b, D6b, D7b: the probe-direction rules of D5, D6 and D7 again,
with the two errors found after D7 fixed.

Fixes:
1. Same measure for confirming and for keeping. Confirmation uses
   |ln(lambda / psi_0)| > tau (tau = ln 5). The kernel kept the pairs with
   the largest |x - 1| (selection 'deviation'), which prefers long
   directions, so a confirmed short direction (Discus e_1) could be
   dropped. Here the selection is patched to the largest |ln x| (text
   patch of _iso_select, branch selection == 1), and the hooks count the
   confirmed directions among the same kept set. Rotation invariant.
2. D7 only: the wait before shrinking (1500 generations below the current
   rank) restarts after every actual decrease of the rank (in D7 the
   counter was not reset, the rank fell from 10 to 1 in about 20
   generations).

Rules (options as D2-D7 otherwise: rank_ref='background', k_step='B'):
    D5b        probe rule from rank 1: proposal = confirmed + 1
    D6b-worst  as D5b, one candidate more, step candidates alternately
               worst / best (worst first)
    D6b-grow   as D5b, probes = 1 + directions confirmed in the last 500
               generations
    D6b-both   both
    D7b        as D5b from rank 10, shrinking only after 1500 generations
               below, restarted after every shrink
Seeds: 0; Random with seeds 0, 1, 2 (the random function must stay at a
small rank).

Usage (from studies/iso_variant):
    python diagnostics/rank_probe_fixed.py [iters] [workers]
        > results/D7b/rank_probe_fixed.txt
Per-generation records (every 10th) in csv_data/results/traces/D7b/.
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
import rank_probe_d6 as d6          # worst-first patch
import study

TRACES = T / 'csv_data' / 'results' / 'traces' / 'D7b'
OPTIONS = d4.OPTIONS
TAU = np.log(5.0)
GROW_WINDOW = 500
SHRINK_WAIT = 1500

SEL = '        deviation = nabs(evals / psi_zero - 1.0)\n'
SEL_LOG = ('        deviation = nabs(log(maximum(evals, floor) / psi_zero))'
           '\n')
assert d4.src.count(SEL) == 1 and d6.SRC_WORST.count(SEL) == 1
SRC = d4.src.replace(SEL, SEL_LOG)
SRC_WORST = d6.SRC_WORST.replace(SEL, SEL_LOG)

# name: (start rank, worst, grow, slow shrink, functions)
ALL = ['Random', 'Sphere', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid',
       'Rosenbrock']
RULES = {
    'D5b': (1, False, False, False, ALL),
    'D6b-worst': (1, True, False, False, ALL),
    'D6b-grow': (1, False, True, False, ALL),
    'D6b-both': (1, True, True, False, ALL),
    'D7b': (10, False, False, True, ['Random', 'Sphere', 'Discus',
                                     'Rotated Ellipsoid']),
    }
RANDOM_SEEDS = (0, 1, 2)


def run(rule, fname, seed, iters):
    r0, worst, grow, slow, _ = RULES[rule]
    m = _t.ModuleType('proto')
    exec(compile(SRC_WORST if worst else SRC, 'proto', 'exec'), m.__dict__)
    m._CAND = d6.worst_first
    steps = []
    history = deque(maxlen=GROW_WINDOW + 1)
    state = dict(below=0, last_rank=None)

    def hook(ev, V, M, Y, w, cmu, psi, fl, p, c1, rank):
        logx = np.abs(np.log(np.maximum(ev, fl) / psi))
        kept = np.argsort(-logx)[:rank]          # same as the kernel now
        confirmed = int((logx[kept] > TAU).sum())
        history.append(confirmed)
        probes = 1 + (max(0, confirmed - history[0]) if grow else 0)
        wanted = confirmed + probes
        proposal = wanted
        if slow:
            if state['last_rank'] is not None and rank < state['last_rank']:
                state['below'] = 0               # restart after a shrink
            state['below'] = state['below'] + 1 if wanted < rank else 0
            if wanted < rank and state['below'] < SHRINK_WAIT:
                proposal = rank
        state['last_rank'] = rank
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
    row = study.run_single((rule, rule, kw, .3, fname, 100, seed),
                           trace=False, callback=cb)
    k = min(len(steps), len(gens))
    rec = [{**gens[i], **steps[i]} for i in range(k)]

    TRACES.mkdir(parents=True, exist_ok=True)
    cols = ['it', 'rank', 'proposal', 'wanted', 'confirmed', 'streak',
            'overlap', 'f']
    with open(TRACES / f'{fname.replace(" ", "_")}__{rule}__s{seed}.csv',
              'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rec[::10])

    rank = np.array([r['rank'] for r in rec])
    at = {i: rec[min(k, i) - 1] for i in (1000, 6000)}
    ovl = (f'{max(r["overlap"] for r in rec):>6.2f}' if fname == 'Discus'
           else f'{"-":>6}')
    return (f'{rule:<11}{fname:<18}{seed:>2}{k:>7} {row["evals"]:>8} '
            f'{row["f_best"]:9.2e} {rank[-1]:>4}{rank.max():>4}'
            f'{rank.mean():>6.1f} {at[1000]["rank"]:>5}{at[6000]["rank"]:>5}'
            f'{at[6000]["f"]:>10.2e}{ovl}  {row["wall_time"]:.0f}s '
            f'{row["stop"]}')


HEADER = (f'{"rule":<11}{"function":<18}{"s":>2}{"gens":>7} {"evals":>8} '
          f'{"f_end":>9} {"rank":>4}{"max":>4}{"mean":>6} {"r@1k":>5}'
          f'{"r@6k":>5}{"f@6k":>10}{"e1":>6}')


def tasks(iters):
    for rule, (*_, funcs) in RULES.items():
        for f in funcs:
            for s in (RANDOM_SEEDS if f == 'Random' else (0,)):
                yield rule, f, s, iters


if __name__ == '__main__':
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(f'# D5b/D6b/D7b, probe rules with selection by |ln x| (fix 1) and '
          f'the restarted shrink wait (fix 2, D7b); tau = ln 5, '
          f'{iters} iterations, options {OPTIONS} (selection patched)',
          flush=True)
    print('# rank: final / max / mean (mean = cost measure); r@1k, r@6k: '
          'rank after 1000 / 6000 generations; e1: largest overlap '
          '||U^T e_1|| (Discus only)', flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(run, *t) for t in tasks(iters)]
        out = [x.result() for x in as_completed(fs)]
    print(HEADER)
    print('\n'.join(sorted(out)))
