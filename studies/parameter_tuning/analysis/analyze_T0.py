"""Stage T0 (PLAN.md, section 6): pilot table and run-time estimate.

Writes results/T0/T0_table.txt from csv_data/results/T0p/T0p.csv and
csv_data/results/T0h/T0h.csv.
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CSV = HERE / 'csv_data' / 'results'
OUT = HERE / 'results' / 'T0'

# Laptop (i5-10210U) / Ryzen 5 2600, from stage K1 of the parameter study
LAPTOP_FACTOR = 2.4


def _name(label):
    if label.startswith('DLR-tune'):
        return label.split(' | ')[-1]
    return label


def table(df):
    cols = ['function', 'success', 'f_best', 'evals', 'budget', 'mean_rank',
            'max_rank', 'mean_interval', 'wall_time', 'time_per_iter_ms',
            'stop']
    lines = []
    for label, g in df.groupby('label', sort=False):
        lines.append(_name(label))
        lines.append(g[cols].to_string(index=False, float_format='%.4g'))
        lines.append('')
    return '\n'.join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    p = pd.read_csv(CSV / 'T0p' / 'T0p.csv')
    parts.append('== T0p: pilot, seed 100, budget 1e4 n, laptop 4 workers ==')
    parts.append(table(p))
    mean_wall = p['wall_time'].mean()
    parts.append(f'mean wall time per run: {mean_wall:.1f} s (laptop, '
                 f'4 workers); Ryzen estimate {mean_wall / LAPTOP_FACTOR:.1f}'
                 ' s')
    parts.append('mean wall time per configuration (s):')
    parts.append(p.groupby('label', sort=False)['wall_time'].mean()
                 .rename(index=_name).to_string(float_format='%.1f'))
    parts.append('mean wall time per function (s):')
    parts.append(p.groupby('function', sort=False)['wall_time'].mean()
                 .to_string(float_format='%.1f'))
    h_path = CSV / 'T0h' / 'T0h.csv'
    if h_path.exists():
        h = pd.read_csv(h_path)
        parts.append('')
        parts.append('== T0h: hold-out functions, seed 0, full budget ==')
        parts.append(table(h))
    text = '\n'.join(parts) + '\n'
    (OUT / 'T0_table.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
