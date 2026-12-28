"""Evaluate T11c (Rotated Ellipsoid, n = 1000, factor 64) against T11b.

Reads the traces (git-ignored) of both stages and writes
results/T11c/T11c_table.txt. Runs are compared per seed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / 'csv_data' / 'results' / 'traces'
LIMIT = 1e10        # criterion fixed before the run (PLAN_N1000.md)
TARGET = 1e-8


def read(stage):
    """Return {(rate, seed): trace} of one stage."""
    out = {}
    for path in sorted((TRACES / stage).glob('*.csv')):
        rate = ('rule A' if 'rule-A' in path.name else
                'f=512' if 'f1u-512' in path.name else 'f=64')
        trace = pd.read_csv(path)
        trace['ratio'] = trace.psi_max / trace.psi_min
        out[rate, int(path.stem.rsplit('s', 1)[1])] = trace
    return out


def main():
    slow, fast = read('T11c'), read('T11b')
    lines = ['Rotated Ellipsoid, n = 1000, rank cap 20', '',
             'rate    seed  best f     evals     psi_max(max)  ratio(end)  '
             'gens with ratio>1e10 (traced every 10)']
    for (rate, seed), d in {**slow, **fast}.items():
        bad = d.iteration[d.ratio > LIMIT]
        span = f'{len(bad)} in {bad.min()}..{bad.max()}' if len(bad) else '-'
        lines.append(f'{rate:7s} {seed:4d}  {d.f_best.iloc[-1]:.3e}  '
                     f'{d.evals.iloc[-1]:.2e}  {d.psi_max.max():12.3g}  '
                     f'{d.ratio.iloc[-1]:10.3g}  {span}')
    lines += ['', 'Same seed, f=64 at the evaluations where the fast run ended']
    for (rate, seed), d in fast.items():
        ref = slow['f=64', seed]
        at = ref.f_best.iloc[(ref.evals - d.evals.iloc[-1]).abs().argmin()]
        lines.append(f'{rate:7s} seed {seed}: {d.f_best.iloc[-1]:.4g}  '
                     f'f=64: {at:.4g}')
    lines += ['', 'Log-linear fit over the last 250000 generations of f=64']
    for (_, seed), d in slow.items():
        t = d[d.iteration > d.iteration.max() - 250000]
        slope = np.polyfit(t.evals, np.log10(t.f_best), 1)[0]
        more = np.log10(TARGET / d.f_best.iloc[-1]) / slope
        lines.append(f'seed {seed}: {slope * 1e6:.3f} decades per 1e6 evals, '
                     f'{more:.2e} more evals to 1e-8 (extrapolated)')
    text = '\n'.join(lines)
    print(text)
    (ROOT / 'results' / 'T11c' / 'T11c_table.txt').write_text(
        text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
