"""Tables for stages I5 (iso, fixed rank 10 / 50 with the new eigenpair
selection and K-step form B) and I4n (iso, adaptive rank with the probe
rule), interval 1, full budget.

Usage (from studies/iso_variant): python analysis/analyze_I5_I4n.py
Own runs: csv_data/results/I5, I5L (library r = 50 rotated), I4n (iso probe
rule; library adaptive rotated). References: CMA-ES and library unrotated
from ../parameter_study/csv_data/results/A; CMA-ES, library and iso with
the old selection ('iso top', largest eigenpairs) from I2 and I3.
Rotated: the three Haar rotations of a function are pooled (15 runs).
Output: results/I5_I4n/I5_I4n_table.txt, I5_I4n_summary.csv.

Evaluation counts: median over the successful runs, (k/N) if not all runs
reached f < 1e-8. ERT = all evaluations / number of successes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OWN = HERE / 'csv_data' / 'results'
PARAM_A = HERE.parent / 'parameter_study' / 'csv_data' / 'results' / 'A'
OUT = HERE / 'results' / 'I5_I4n'

BASE = ' | lam=17 | s0=0.3 | '
PROBE = ('DLR-Iso' + BASE + 'adaptive | tol=0.01 | int=1 | sel=logdev | K=B '
         '| rule=probe | aug=worst | r0=10')
# column name: exact label
CONFIGS = {
    'CMA-ES': 'CMA-ES korr.' + BASE + 'int=1',
    'lib adapt': 'DLR' + BASE + 'adaptive | tol=0.01 | int=1',
    'lib r10': 'DLR' + BASE + 'r=10 | int=1',
    'lib r50': 'DLR' + BASE + 'r=50 | int=1',
    'iso top r10': 'DLR-Iso' + BASE + 'r=10 | int=1',
    'iso top r50': 'DLR-Iso' + BASE + 'r=50 | int=1',
    'iso dev r10': 'DLR-Iso' + BASE + 'r=10 | int=1 | sel=deviation | K=B',
    'iso kl r10': 'DLR-Iso' + BASE + 'r=10 | int=1 | sel=kl | K=B',
    'iso dev r50': 'DLR-Iso' + BASE + 'r=50 | int=1 | sel=deviation | K=B',
    'iso kl r50': 'DLR-Iso' + BASE + 'r=50 | int=1 | sel=kl | K=B',
    'iso probe': PROBE,
    }
SMOOTH = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid',
          'Rosenbrock']
ROTATED = ['Bent-Cigar', 'Discus', 'Ellipsoid', 'Rosenbrock']


def load():
    parts = [pd.read_csv(PARAM_A / 'A.csv')]
    parts += [pd.read_csv(OWN / s / f'{s}.csv')
              for s in ('I2', 'I3', 'I5', 'I5L', 'I4n')]
    d = pd.concat(parts, ignore_index=True)
    names = {label: name for name, label in CONFIGS.items()}
    d = d[d.label.isin(names)].copy()
    d['config'] = d.label.map(names)
    rot = d.function.str.extract(r'^(.*) R(\d)$')
    d['rotation'] = pd.to_numeric(rot[1]).fillna(0).astype(int)
    d['function'] = rot[0].fillna(d.function)
    d['kind'] = np.where(d.rotation > 0, 'rotated', 'unrotated')
    d = d[(d.kind == 'rotated') | d.function.isin(SMOOTH)]
    assert not d.duplicated(['config', 'function', 'rotation',
                             'seed']).any()
    return d


def summarize(d):
    def agg(g):
        ok = g[g.success == 1]
        k = len(ok)
        return pd.Series(dict(
            N=len(g), k=k, med=ok.evals.median() if k else np.nan,
            ert=g.evals.sum() / k if k else np.inf,
            f_med=g.f_best.median(), rank_mean=g.mean_rank.mean(),
            rank_max=g.max_rank.max(), ms=g.time_per_iter_ms.median(),
            wall=g.wall_time.median()))
    return (d.groupby(['kind', 'function', 'config'])
            [['success', 'evals', 'f_best', 'mean_rank', 'max_rank',
              'time_per_iter_ms', 'wall_time']].apply(agg).reset_index())


def fmt(v):
    if not np.isfinite(v):
        return '-'
    return f'{v / 1e6:.2f}M' if v >= 1e6 else f'{v / 1e3:.1f}k'


def cell(r):
    if r is None:
        return 'n/a'
    t = fmt(r.med)
    return t if r.k == r.N else f'{t} ({r.k:.0f}/{r.N:.0f})'


def table(s, kind, functions):
    sk = s[s.kind == kind]
    names = [c for c in CONFIGS if (sk.config == c).any()]
    lines = [f'== {kind}: median evaluations of the successful runs (k/N if '
             f'not all)',
             f'{"config":<13}' + ''.join(f'{f:>19}' for f in functions)]
    get = {(r.function, r.config): r for r in sk.itertuples()}
    for c in names:
        lines.append(f'{c:<13}' + ''.join(
            f'{cell(get.get((f, c))):>19}' for f in functions))
    lines += ['', f'-- {kind}: ERT relative to CMA-ES',
              f'{"config":<13}' + ''.join(f'{f:>19}' for f in functions)]
    for c in names:
        row = []
        for f in functions:
            r, ref = get.get((f, c)), get.get((f, 'CMA-ES'))
            row.append('n/a' if r is None or ref is None else
                       (f'{r.ert / ref.ert:.2f}' if r.k else 'inf'))
        lines.append(f'{c:<13}' + ''.join(f'{x:>19}' for x in row))
    return lines + ['']


def cost(d, s):
    """Rank and time: mean over runs of the mean rank, max rank; ms per
    iteration only for runs on the Ryzen with 5 processes (I3, I5, I5L,
    I4n: rotated)."""
    lines = ['== cost: mean rank (max rank) per configuration with adaptive '
             'rank',
             f'{"config":<13}{"kind":<11}' + ''.join(
                 f'{f:>19}' for f in SMOOTH)]
    for c in ('lib adapt', 'iso probe'):
        for kind in ('unrotated', 'rotated'):
            g = s[(s.config == c) & (s.kind == kind)].set_index('function')
            lines.append(f'{c:<13}{kind:<11}' + ''.join(
                f'{g.rank_mean[f]:.1f} ({g.rank_max[f]:.0f})'.rjust(19)
                if f in g.index else f'{"n/a":>19}' for f in SMOOTH))
    lines += ['', '-- rotated: median wall time per run in s / ms per '
              'iteration (Ryzen, 5 processes, rough)',
              f'{"config":<13}' + ''.join(f'{f:>19}' for f in ROTATED)]
    sr = s[s.kind == 'rotated']
    for c in CONFIGS:
        g = sr[sr.config == c].set_index('function')
        if g.empty:
            continue
        lines.append(f'{c:<13}' + ''.join(
            f'{g.wall[f]:.0f} / {g.ms[f]:.2f}'.rjust(19) for f in ROTATED))
    iso = d[d.config.str.startswith('iso')]
    lines += ['', '== iso counters (sum over all runs): '
              + ', '.join(f'{k} {iso[k].sum():.0f}' for k in
                          ('nonpos_eig', 'psi_clamped', 'reorth'))]
    return lines


def failures(d):
    bad = d[(d.success == 0)]
    t = bad.groupby(['kind', 'function', 'config']).f_best.agg(
        ['size', 'median', 'min', 'max'])
    return ['', '== failed runs: count and best f', t.to_string(
        float_format=lambda v: f'{v:.2e}')]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    s = summarize(d)
    s.to_csv(OUT / 'I5_I4n_summary.csv', index=False)
    lines = (table(s, 'unrotated', SMOOTH) + table(s, 'rotated', ROTATED)
             + cost(d, s) + failures(d))
    text = '\n'.join(lines) + '\n'
    (OUT / 'I5_I4n_table.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
