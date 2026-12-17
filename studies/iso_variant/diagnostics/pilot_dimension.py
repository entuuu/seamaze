"""Pilot for stages I7 and I8 (PLAN.md, section 4): when does the probe rule
confirm directions at n = 100, 200, 300, and what does a run cost?

Usage (from studies/iso_variant): python diagnostics/pilot_dimension.py
Seed 90, not a seed of the study; recommended options, start rank 10, wait
1000, population by default_pop(n). 'confirmed' counts kept directions with
|ln(lam / psi)| > ln 5 (every 10 iterations), 'its' are generations.
Output: results/pilot_I7/pilot_dimension.txt. About 6 minutes.
"""
import sys
from math import log
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from study_iso import iso, run_single  # noqa: E402  (sets the paths)
from study import default_pop  # noqa: E402

OUT = HERE / 'results' / 'pilot_I7'
SEED = 90
OPTIONS = dict(rank_rule='probe', selection='logdev', k_step='B',
               augment='worst')


class Watch:
    def __init__(self):
        self.rows = []

    def attach(self, solver):
        self.solver = solver

    def __call__(self, s):
        if s._opt_iter % 10 == 0:
            dev = np.abs(np.log(s._lam / s._psi_iso))
            self.rows.append((s._opt_iter, s.rank, (dev > log(5)).sum()))


def run(fname, n, interval):
    g, label, kw, s0, _ = iso('pilot', [fname], 'adaptive', start=10,
                              interval=interval, lam=default_pop(n), n=n,
                              **OPTIONS)
    w = Watch()
    row = run_single((g, label, kw, s0, fname, n, SEED), trace=False,
                     callback=w)
    it, rank, conf = np.array(w.rows).T

    def first(mask):
        return int(it[np.argmax(mask)]) if mask.any() else None

    horizon = 1 / w.solver._lr_rank_mu
    t1 = first(conf >= 1)
    return (f'{fname:<18} n={n} int={interval or "auto":<4} '
            f'ok={row["success"]} evals={row["evals"] / 1e3:6.0f}k '
            f'its={row["iterations"]:>6} | rank mean {row["mean_rank"]:.1f} '
            f'final {row["final_rank"]} | mean int {row["mean_interval"]:.2f}'
            f' | 1/c_mu={horizon:.0f}, 1st confirmed at {t1} '
            f'({t1 / horizon:.2f}/c_mu), 2nd at {first(conf >= 2)}, 5th at '
            f'{first(conf >= 5)}, rank <= 2 at {first(rank <= 2)} | '
            f'{row["wall_time"]:.0f} s')


if __name__ == '__main__':
    tasks = [(f, n, 1) for n in (100, 200, 300)
             for f in ('Bent-Cigar', 'Discus', 'Rotated Ellipsoid')]
    tasks += [('Discus', 100, None), ('Discus', 200, None)]
    lines = []
    for t in tasks:
        lines.append(run(*t))
        print(lines[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'pilot_dimension.txt').write_text('\n'.join(lines) + '\n',
                                             encoding='utf-8')
