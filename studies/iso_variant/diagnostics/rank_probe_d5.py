"""Stage D5: adaptive rank with a probe direction.

After D3/D4 a new direction cannot be judged from one generation: the iso
variant has no memory outside the learned directions. Rule tested here:
the model always keeps one direction more than it has confirmed (the
probe). Learned directions collect their own variance over many
generations; a direction counts as confirmed once |ln(lambda / psi_0)| > tau.

    kept       the rank r candidates the variant keeps (selection
               'deviation': largest |x - 1|, x = mu / psi_0)
    confirmed  kept candidates with |ln x| > tau
    proposal   confirmed + 1 (the probe); the hysteresis of the library
               then decides (5 proposals in a row to grow, 2 to shrink)

The rule depends only on x = mu / psi_0, so it is rotation invariant.
Three thresholds: tau = ln 2, ln 3, ln 5. Options as D2-D4:
selection='deviation', rank_ref='background', k_step='B'.

Usage (from studies/iso_variant):
    python diagnostics/rank_probe_d5.py [iters] [workers]
        > results/D5/rank_probe_d5.txt
Per-generation records (every 10th) in csv_data/results/traces/D5/.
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

TRACES = T / 'csv_data' / 'results' / 'traces' / 'D5'
OPTIONS = d4.OPTIONS
FUNCTIONS = d4.FUNCTIONS
TAUS = {'tau=ln2': np.log(2.0), 'tau=ln3': np.log(3.0),
        'tau=ln5': np.log(5.0)}


def run(name, fname, iters):
    tau = TAUS[name]
    m = _t.ModuleType('proto')
    exec(compile(d4.src, 'proto', 'exec'), m.__dict__)
    steps = []

    def hook(ev, V, M, Y, w, cmu, psi, fl, p, c1, rank):
        x = np.maximum(ev, fl) / psi
        kept = np.argsort(-np.abs(x - 1.0))[:rank]
        logdev = np.sort(np.abs(np.log(x[kept])))[::-1]
        confirmed = int((logdev > tau).sum())
        proposal = confirmed + 1
        steps.append(dict(confirmed=confirmed, proposal=proposal,
                          top=logdev[0], weakest=logdev[-1]))
        return np.ones(proposal), 0.

    m._HOOK = hook
    study._solver_class = lambda n: m.DLRCMAESIso
    study.wall_cap = lambda n: 1800.0
    gens = []

    def cb(s):
        gens.append(dict(it=s._opt_iter, rank=s.rank, streak=s._streak,
                         f=float(s._result['optimal_value'])))

    kw = dict(number_of_individuals=17, update_interval=1,
              maximum_iterations=iters, **OPTIONS)
    row = study.run_single(('D5', name, kw, .3, fname, 100, 0), trace=False,
                           callback=cb)
    k = min(len(steps), len(gens))
    rec = [{**gens[i], **steps[i]} for i in range(k)]

    TRACES.mkdir(parents=True, exist_ok=True)
    cols = ['it', 'rank', 'proposal', 'confirmed', 'streak', 'top',
            'weakest', 'f']
    with open(TRACES / f'{fname.replace(" ", "_")}__{name}.csv', 'w',
              newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rec[::10])

    rank = np.array([r['rank'] for r in rec])
    at = {i: rec[min(k, i) - 1] for i in (1000, 6000)}
    return (f'{fname:<18}{name:<9}{k:>6} {row["evals"]:>8} '
            f'{row["f_best"]:9.2e} {rank[-1]:>4}{rank.max():>4}'
            f'{rank.mean():>6.1f} {at[1000]["rank"]:>5}{at[6000]["rank"]:>5}'
            f'{at[6000]["f"]:>10.2e}  {row["wall_time"]:.0f}s {row["stop"]}')


HEADER = (f'{"function":<18}{"rule":<9}{"gens":>6} {"evals":>8} '
          f'{"f_end":>9} {"rank":>4}{"max":>4}{"mean":>6} {"r@1k":>5}'
          f'{"r@6k":>5}{"f@6k":>10}')

if __name__ == '__main__':
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(f'# D5, probe direction, {iters} iterations, options {OPTIONS}',
          flush=True)
    print('# rank: final / max / mean over the generations; r@1k, r@6k: '
          'rank after 1000 / 6000 generations; f@6k: best f after 6000',
          flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(run, t, f, iters) for f in FUNCTIONS for t in TAUS]
        out = [x.result() for x in as_completed(fs)]
    print(HEADER)
    print('\n'.join(sorted(out)))
