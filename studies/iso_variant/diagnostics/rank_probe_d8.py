"""Stage D8: last prototype of the probe rule before it goes into the
generator. Combines D7b (start rank 10, a direction is removed only after
it stayed unconfirmed for a waiting time, restarted after every shrink)
with the worst steps as candidates (D6b: Rotated Ellipsoid 138k instead of
320k), and tests a shorter wait so the random function shrinks faster.

Same fixed implementation as rank_probe_fixed.py (kept directions and
confirmation both by |ln(lambda / psi_0)|, tau = ln 5).
    D8-w1500    start 10, worst steps, wait 1500 (= D7b + worst steps)
    D8-w1000    start 10, worst steps, wait 1000
    D8-nw1000   start 10, no worst steps, wait 1000 (effect of the wait)
Functions: Random (seeds 0-2), Sphere, Discus, Rotated Ellipsoid; for the
two rules with worst steps also Ellipsoid and Rosenbrock (check that
nothing breaks). Options otherwise: rank_ref='background', k_step='B'.

Usage (from studies/iso_variant):
    python diagnostics/rank_probe_d8.py [iters] [workers]
        > results/D8/rank_probe_d8.txt
Per-generation records (every 10th) in csv_data/results/traces/D8/.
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
import rank_probe_fixed as fx       # patched sources (selection by |ln x|)
import rank_probe_d6 as d6
import study

TRACES = T / 'csv_data' / 'results' / 'traces' / 'D8'
OPTIONS = fx.OPTIONS
TAU = fx.TAU
BASE = ['Random', 'Sphere', 'Discus', 'Rotated Ellipsoid']
MORE = BASE + ['Ellipsoid', 'Rosenbrock']
# name: (worst steps, wait, functions); start rank 10 for all
RULES = {'D8-w1500': (True, 1500, MORE),
         'D8-w1000': (True, 1000, MORE),
         'D8-nw1000': (False, 1000, BASE)}
START = 10


def run(rule, fname, seed, iters):
    worst, wait, _ = RULES[rule]
    m = _t.ModuleType('proto')
    exec(compile(fx.SRC_WORST if worst else fx.SRC, 'proto', 'exec'),
         m.__dict__)
    m._CAND = d6.worst_first
    steps = []
    state = dict(below=0, last_rank=None)

    def hook(ev, V, M, Y, w, cmu, psi, fl, p, c1, rank):
        logx = np.abs(np.log(np.maximum(ev, fl) / psi))
        kept = np.argsort(-logx)[:rank]
        confirmed = int((logx[kept] > TAU).sum())
        wanted = confirmed + 1
        if state['last_rank'] is not None and rank < state['last_rank']:
            state['below'] = 0
        state['below'] = state['below'] + 1 if wanted < rank else 0
        proposal = (rank if wanted < rank and state['below'] < wait
                    else wanted)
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
              maximum_iterations=iters, low_rank_init_dimension=START,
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


def tasks(iters):
    for rule, (_, _, funcs) in RULES.items():
        for f in funcs:
            for s in (fx.RANDOM_SEEDS if f == 'Random' else (0,)):
                yield rule, f, s, iters


if __name__ == '__main__':
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(f'# D8, start rank {START}, selection and confirmation by |ln x|, '
          f'tau = ln 5, {iters} iterations, options {OPTIONS} (selection '
          f'patched)', flush=True)
    print('# rank: final / max / mean (mean = cost measure); r@1k, r@6k: '
          'rank after 1000 / 6000 generations; e1: largest overlap '
          '||U^T e_1|| (Discus only)', flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(run, *t) for t in tasks(iters)]
        out = [x.result() for x in as_completed(fs)]
    print(fx.HEADER)
    print('\n'.join(sorted(out)))
