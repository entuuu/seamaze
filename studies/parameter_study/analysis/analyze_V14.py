"""Stage V14: open questions of BERICHT.md (section 6) on seamaze 0.0.14.

Compares the V14 runs (variants/dlr_variant_v0014.py) with the same
configurations on the study version ec782a1 (stages A, B, R, K2).
Output: results/V14/V14_table.txt.

Usage (from studies/parameter_study): python analysis/analyze_V14.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CSV, RESULTS, fmt_k
import numpy as np
import pandas as pd

OUT = RESULTS / 'V14'
SUFFIX = ' | v0.0.14'


def load(stage):
    return pd.read_csv(CSV / stage / f'{stage}.csv')


def stats(d):
    ok = d[d.success == 1]
    return {'k': int(d.success.sum()), 'N': len(d),
            'evals': ok.evals.median() if len(ok) else np.nan,
            'mrank': d.mean_rank.median(), 'maxrank': d.max_rank.median(),
            'frank': d.final_rank.median()}


def pick(df, label, func, seeds=None):
    d = df[(df.label == label) & (df.function == func)]
    if seeds is not None:
        d = d[d.seed.isin(seeds)]
    return d


def main():
    new = load('V14')
    ref = pd.concat([load('A'), load('B'), load('R')], ignore_index=True)
    k2 = load('K2')
    cma = {17: 'CMA-ES korr. | lam=17 | s0=0.3 | int=1',
           136: 'CMA-ES korr. | lam=136 | s0=0.3 | int=1'}
    lines = ['Stufe V14: offene Fragen aus BERICHT.md auf seamaze 0.0.14 '
             '(fc6469f) gegen ec782a1 (Studie).',
             'Median der Evaluierungen erfolgreicher Läufe, k/N, mittlerer '
             'Rang; Faktor = DLR / CMA-ES (Intervall 1, gleiches lambda).',
             '']
    rows = [
        ('1', 'Rotated Ellipsoid', 'DLR | lam=17 | s0=0.3 | full | int=1', 17),
        ('1', 'Rotated Ellipsoid', 'DLR | lam=136 | s0=0.3 | full | int=1',
         136),
        ('2', 'Ellipsoid', 'DLR | lam=17 | s0=0.3 | full | int=1', 17),
        ('2', 'Discus', 'DLR | lam=17 | s0=0.3 | full | int=1', 17),
        ('3', 'Ellipsoid',
         'DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int=auto', 17),
        ('3', 'Ellipsoid',
         'DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int=1', 17),
        ]
    head = (f'{"Frage":5s} {"Funktion":18s} {"Konfiguration":42s} '
            f'{"ec782a1":>22s} {"0.0.14":>22s} {"neu/alt":>7s} '
            f'{"/CMA alt":>8s} {"/CMA neu":>8s}')
    lines += [head, '-' * len(head)]
    for q, func, lab, lam in rows:
        a = stats(pick(ref, lab, func))
        b = stats(pick(new, lab + SUFFIX, func))
        c = stats(pick(ref, cma[lam], func))['evals']
        cfg = lab.replace('DLR | ', '').replace(' | s0=0.3', '')

        def cell(s):
            return (f'{fmt_k(s["evals"])} {s["k"]}/{s["N"]} '
                    f'R{s["mrank"]:.1f}')
        lines.append(
            f'{q:5s} {func:18s} {cfg:42s} {cell(a):>22s} {cell(b):>22s} '
            f'{b["evals"] / a["evals"]:7.2f} {a["evals"] / c:8.2f} '
            f'{b["evals"] / c:8.2f}')
    # Factor adaptive / r = 1 on the Ellipsoid (question 3)
    lines.append('')
    for interval in ('auto', '1'):
        r1 = stats(pick(ref, f'DLR | lam=17 | s0=0.3 | r=1 | int={interval}',
                        'Ellipsoid'))['evals']
        lab = f'DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int={interval}'
        a = stats(pick(ref, lab, 'Ellipsoid'))
        b = stats(pick(new, lab + SUFFIX, 'Ellipsoid'))
        lines.append(f'Frage 3, Ellipsoid, Intervall {interval}: adaptiv / '
                     f'r=1 (r=1 von ec782a1, {fmt_k(r1)}): '
                     f'ec782a1 {a["evals"] / r1:.2f}, 0.0.14 '
                     f'{b["evals"] / r1:.2f}; Endrang {a["frank"]:.0f} -> '
                     f'{b["frank"]:.0f}')
    # Question 4: random selection
    lines.append('')
    lab_old = 'DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int=auto | random'
    lab_new = ('DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int=auto'
               + SUFFIX)
    for seeds, txt in (([0, 1, 2], 'Seeds 0-2'), (None, 'alle Seeds')):
        a = pick(k2, lab_old, 'Random', seeds)
        b = pick(new, lab_new, 'Random', seeds)
        if a.empty and seeds is None:
            continue
        lines.append(
            f'Frage 4, zufällige Selektion ({txt}, 20000 Iterationen): '
            f'mittlerer Rang ec782a1 {a.mean_rank.median():.2f} '
            f'(N={len(a)}), 0.0.14 {b.mean_rank.median():.2f} (N={len(b)}); '
            f'maximaler Rang {a.max_rank.median():.0f} -> '
            f'{b.max_rank.median():.0f}')
    # Same seeds run by run (identity check for the unaffected parts)
    lines.append('')
    lines.append('Einzelläufe (Evaluierungen ec782a1 -> 0.0.14, Seeds 0-4):')
    for q, func, lab, lam in rows:
        a = pick(ref, lab, func).set_index('seed').evals
        b = pick(new, lab + SUFFIX, func).set_index('seed').evals
        pairs = ', '.join(f'{fmt_k(a.get(s, np.nan))}->{fmt_k(b.get(s, np.nan))}'
                          for s in range(5))
        lines.append(f'  {func:18s} {lab.replace("DLR | ", ""):42s} {pairs}')
    text = '\n'.join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'V14_table.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
