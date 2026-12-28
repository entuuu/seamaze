"""Checks of stage V0 (PLAN_VERGLEICH.md, section 6).

1. Runs with the changed tracker are bitwise equal to stored runs.
2. LM-MA-ES needs about as many evaluations as in its paper
   (arXiv:1705.06693, figures 2 and 3, n = 128, read off by eye).
3. LM-MA-ES does not depend on the rotation of the search space.
Also prints the configurations of V1. Writes results/V0/V0_check.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import study_tune as st  # noqa: E402

PAPER = {'Sphere': 10e3, 'Ellipsoid': 2000e3, 'Discus': 1500e3,
         'Bent-Cigar': 330e3, 'Sum of Diff Powers': 160e3,
         'Rosenbrock': 370e3}


def main():
    out = []
    old = pd.read_csv(ROOT / 'csv_data/results/T11a/T11a.csv',
                      float_precision='round_trip')
    for task in st.build_tasks('T11a'):
        if 'rule=A' in task[1] and task[4] == 'Discus' and task[6] == 0:
            new = st.run_single(task, trace=False)
            ref = old[(old.label == task[1]) & (old.function == task[4])
                      & (old.seed == 0)].iloc[0]
            same = all(new[k] == ref[k] for k in (
                'iterations', 'f_best', 'mean_rank', 'final_sigma'))
            out.append(f'1. bitwise equal to stored run: {same}')
    R = np.array([st.study.FUNCTIONS['Turned Ellipsoid'](1000).turn(e)
                  for e in np.eye(1000)])
    out.append(f'   R orthogonal, max error {abs(R @ R.T - np.eye(1000)).max():.1e}')
    d = pd.read_csv(ROOT / 'csv_data/results/V0/V0.csv')
    d['ok'] = d.stop == 'FITNESS_BELOW_THRESH'
    med = d[d.ok].groupby('function').evals.median()
    out.append('2. median evaluations to 1e-10, n = 128')
    for f, p in PAPER.items():
        k = int(d[d.function == f].ok.sum())
        q = med.get(f, np.nan) / p
        ok = k >= 3 and 1 / 1.5 <= q <= 1.5
        out.append(f'   {f:20s} {k}/5  {med.get(f, np.nan):10.0f}  paper {p:9.0f}'
                   f'  ratio {q:.2f}  {"ok" if ok else "NOT OK"}')
    q = med['Turned Ellipsoid'] / med['Ellipsoid']
    out.append(f'3. turned / plain Ellipsoid: {q:.3f} '
               f'({"ok" if 1 / 1.25 <= q <= 1.25 else "NOT OK"})')
    tasks = st.build_tasks('V1')
    out.append(f'V1: {len(tasks)} tasks')
    for t in tasks:
        out.append(f'   {t[4]:26s} {t[2]["maximum_iterations"]:8d} gens  {t[1]}')
    text = '\n'.join(out)
    print(text)
    (ROOT / 'results/V0/V0_check.txt').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
