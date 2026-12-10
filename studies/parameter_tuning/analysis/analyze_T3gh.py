"""Stages T3g and T3h (PLAN.md, section 10): W with rescaled covariance.

T3g: Rosenbrock, lambda = 68, seeds 0-9, against stage B of the parameter
study. T3h: f = 16, 32, 64 with rescaling against DLR Standard and CMA-ES
on new seeds. ERT, q, capped geometric mean and constraint as in
analyze_T3.py. Writes results/T3h/T3gh_table.txt.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_T3 import HERE, LIMIT, NEW, PS, C, geo  # noqa: E402

OUT = HERE / 'results' / 'T3h'
BUDGET = 3e4 * 100


def name(label):
    if label.startswith('CMA'):
        return 'CMA-ES'
    if label.endswith('| rescale=20'):
        f = label.split('f1u=')[1].split()[0]
        return f'f={f}, reskaliert'
    return 'DLR Standard'


def summary(d):
    rows = []
    for (c, f), g in d.groupby(['conf', 'function']):
        k, n = int(g.success.sum()), len(g)
        bad = g[g.success == 0].stop.astype(str).str.split(':').str[0]
        rows.append({'conf': c, 'function': f, 'k': k, 'N': n,
                     'ert': g.evals.sum() / k if k else 2 * n * BUDGET,
                     'rank': g.mean_rank.mean(),
                     'stops': ', '.join(f'{s} {m}' for s, m in
                                        bad.value_counts().items())})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    g = pd.read_csv(NEW / 'T3g' / 'T3g.csv')
    b = pd.read_csv(PS / 'csv_data' / 'results' / 'B' / 'B.csv')
    b = b[(b.function == 'Rosenbrock') & b.label.isin(
        ['DLR | lam=68 | s0=0.3 | adaptive | tol=0.01 | int=auto',
         'CMA-ES korr. | lam=68 | s0=0.3 | int=1'])]
    d = pd.concat([g, b], ignore_index=True)
    d['conf'] = d.label.map(name)
    out += ['== T3g: Rosenbrock, n = 100, lambda = 68, Seeds 0-9 ==',
            summary(d).to_string(index=False), '']

    d = pd.read_csv(NEW / 'T3h' / 'T3h.csv')
    d['conf'] = d.label.map(name)
    s = summary(d)
    ert = s.pivot(index='conf', columns='function', values='ert')[C.SMOOTH]
    k = s.pivot(index='conf', columns='function', values='k')[C.SMOOTH]
    n = s.pivot(index='conf', columns='function', values='N')[C.SMOOTH]
    rank = s.pivot(index='conf', columns='function', values='rank')[C.SMOOTH]
    q = ert / ert.loc['CMA-ES']
    tab = q.round(2).copy()
    tab['geom. Mittel'] = [round(geo(q.loc[c]), 3) for c in q.index]
    out += [f'== T3h: n = 100, lambda = 17, {len(d)} Läufe; q = ERT / ERT '
            'CMA-ES ==', tab.to_string(), '-- k/N --',
            (k.astype(str) + '/' + n.astype(str)).to_string(),
            '-- mittlerer Rang --', rank.round(1).to_string(), '']
    std = 'DLR Standard'
    for c in q.index:
        bad = [f'{f} (ERT {ert.at[c, f] / ert.at[std, f]:.2f}x, '
               f'{k.at[c, f]}/{n.at[c, f]})' for f in C.SMOOTH
               if ert.at[c, f] > LIMIT.get(f, 1.15) * ert.at[std, f]
               or k.at[c, f] < k.at[std, f]]
        out.append(f'Nebenbedingung {c}: ' + ('erfüllt' if not bad else
                                              'verletzt: ' + ', '.join(bad)))
    base = geo(q.loc['f=16, reskaliert'])
    for f in (32, 64):
        r = base / geo(q.loc[f'f={f}, reskaliert'])
        out.append(f'Gewinn von f={f} gegen f=16: {r:.2f}')
    for r in s[s.stops != ''].itertuples():
        out.append(f'Fehlschläge {r.conf}, {r.function}: {r.stops}')
    text = '\n'.join(out) + '\n'
    (OUT / 'T3gh_table.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
