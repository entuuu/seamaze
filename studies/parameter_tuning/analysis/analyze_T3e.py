"""Stage T3e (PLAN.md, section 10): stability limit of the learning-rate
factor f of W on Rosenbrock, n = 100, lambda = 34, 68, 136.

Reads csv_data/results/T3e/T3e.csv; writes results/T3e/T3e_table.txt.
Prediction H1: runs fail once f c_mu exceeds a limit between 0.025 and
0.052, at every lambda.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CSV = HERE / 'csv_data' / 'results' / 'T3e' / 'T3e.csv'
OUT = HERE / 'results' / 'T3e'
N = 100


def c_mu(lam):
    """Rank-mu learning rate of the library (Hansen (58))."""
    mu = lam // 2
    w = np.log((lam + 1) / 2) - np.log(np.arange(1, mu + 1))
    m = w.sum() ** 2 / (w ** 2).sum()
    return 2 * (0.25 + m + 1 / m - 2) / ((N + 2) ** 2 + m)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    rows = []
    for (lam, f), g in df.groupby(['pop', 'f1u']):
        ok, bad = g[g.success == 1], g[g.success == 0]
        stops = bad.stop.str.split(':').str[0].value_counts()
        rows.append({
            'lambda': lam, 'f': f'{f:g}', 'f*c_mu': f'{f * c_mu(lam):.4f}',
            'k/N': f'{len(ok)}/{len(g)}',
            'Evals (Median)': f'{ok.evals.median():.0f}' if len(ok) else '-',
            'Rang': f'{g.mean_rank.mean():.1f}',
            'lokales Min.': int(bad.f_best.between(3.98, 3.99).sum()),
            'Abbruch der Fehlschläge':
                ', '.join(f'{k} {v}' for k, v in stops.items()) or '-',
            'f_best (Fehlschläge)':
                f'{bad.f_best.median():.3g}' if len(bad) else '-'})
    text = ('== T3e: W mit Lernratenfaktor f, Rosenbrock, n = 100, Budget '
            f'3e4 n, {len(df)} Läufe ==\n'
            + pd.DataFrame(rows).to_string(index=False) + '\n')
    (OUT / 'T3e_table.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
