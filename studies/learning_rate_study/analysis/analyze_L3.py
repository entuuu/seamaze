"""Analysis of stage L3 (PLAN.md, section 5): DLR Standard with the
rank-dependent factor (n/r)^beta on c_1, c_mu, compared with the constant
factor (L1), fixed rank 1 (L1) and CMA-ES (L1, L1c).

Usage (from studies/learning_rate_study):
    python analysis/analyze_L3.py

Writes results/L3/L3_table.txt and results/L3/L3_evals.png.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'parameter_study' / 'analysis'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402  (Agg backend, palette)

CSV = HERE / 'csv_data' / 'results'
OUT = HERE / 'results' / 'L3'
STD = 'DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int=auto'
R1 = 'DLR | lam=17 | s0=0.3 | r=1 | int=auto'
CMA = 'CMA-ES korr. | lam=17 | s0=0.3 | int=1'

# (row name, label, family) in table and plot order
ROWS = [('Standard f = 1', f'{STD} | lr=1', 'std'),
        ('Standard f = 4', f'{STD} | lr=4', 'std'),
        ('Standard f = 16', f'{STD} | lr=16', 'std'),
        ('Standard beta = 0.5', f'{STD} | beta=0.5', 'beta'),
        ('Standard beta = 0.75', f'{STD} | beta=0.75', 'beta'),
        ('Standard beta = 1', f'{STD} | beta=1', 'beta'),
        ('r = 1, f = 16', f'{R1} | lr=16', 'r1'),
        ('CMA-ES f = 1', f'{CMA} | lr=1', 'cma'),
        ('CMA-ES f = 4', f'{CMA} | lr=4', 'cma'),
        ('CMA-ES Hansen f = 8', f'{CMA} | stop=rel | lr=8', 'cma'),
        ('CMA-ES Hansen f = 16', f'{CMA} | stop=rel | lr=16', 'cma')]
FAMILY_COLOR = {'std': C.BLUE, 'beta': C.MAGENTA, 'r1': C.ORANGE,
                'cma': C.CMA_GRAY}
FAMILY_NAME = {'std': 'DLR Standard, konstantes f (L1)',
               'beta': 'DLR Standard, (n/r)^beta (L3)',
               'r1': 'DLR r = 1 (L1)', 'cma': 'CMA-ES (L1, L1c)'}
TITLE = ('L3: $(n/r)^\\beta$ schlägt das konstante f = 16 nur auf dem Discus; '
         'beta = 1 scheitert auf Rosenbrock (0/10) und Rotated Ellipsoid '
         '(2/5),\nr = 1 mit f = 16 bleibt auf dem Ellipsoid am besten '
         '(großer Punkt = Median, × = mind. ein Lauf ohne Ziel)')


def load():
    parts = [pd.read_csv(CSV / s / f'{s}.csv', float_precision='round_trip')
             for s in ('L1', 'L1c', 'L3') if (CSV / s / f'{s}.csv').exists()]
    return pd.concat(parts, ignore_index=True)


def summary(d):
    rows = []
    for fn in [f for f in C.FUNC_ORDER if f in set(d.function)]:
        for name, label, fam in ROWS:
            g = d[(d.label == label) & (d.function == fn)]
            if g.empty:
                continue
            ok = g[g.success == 1]
            rows.append({
                'function': fn, 'name': name, 'family': fam,
                'k': int(g.success.sum()), 'N': len(g),
                'evals': ok.evals.median() if len(ok) else np.nan,
                'seed_evals': list(ok.evals),
                'mrank': g.mean_rank.mean(), 'maxrank': int(g.max_rank.max()),
                'time': g.wall_time.median(),
                'stops': ', '.join(f'{s} {c}' for s, c in
                                   g.stop.value_counts().items())})
    s = pd.DataFrame(rows)
    ref = s[s.name == 'Standard f = 1'].set_index('function').evals
    cma = s[s.name == 'CMA-ES f = 1'].set_index('function').evals
    s['r_std1'] = s.evals / s.function.map(ref)
    s['r_cma1'] = s.evals / s.function.map(cma)
    return s


def table(s):
    lines = ['Stufe L3: DLR Standard mit Faktor (n/r)^beta auf c_1, c_mu '
             '(n = 100, lambda = 17)',
             '(/Std1 = Verhältnis zu DLR Standard f = 1, /CMA1 = zu CMA-ES '
             'f = 1; Evals = Median erfolgreicher Läufe)', '']
    for fn, g in s.groupby('function', sort=False):
        lines.append(fn)
        lines.append(f'  {"Konfiguration":22s} {"k/N":>5s} {"Evals":>11s} '
                     f'{"/Std1":>6s} {"/CMA1":>6s} {"Rang":>6s} {"max":>4s} '
                     f'{"Zeit":>6s}  Abbruch')
        for r in g.itertuples():
            lines.append(
                f'  {r.name:22s} {r.k:>2d}/{r.N:<2d} {C.fmt_k(r.evals):>11s} '
                f'{r.r_std1:6.2f} {r.r_cma1:6.2f} {r.mrank:6.1f} '
                f'{r.maxrank:4d} {r.time:5.0f}s  {r.stops}')
        lines.append('')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'L3_table.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


def plot(s):
    """Dot plot per function: median (large marker) and single successful
    seeds (small), one column per configuration; x marks a configuration
    with at least one failed run."""
    funcs = list(dict.fromkeys(s.function))
    names = [r[0] for r in ROWS]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2), squeeze=False)
    for ax, fn in zip(axes.flat, funcs):
        g = s[s.function == fn]
        vals = [v for lst in g.seed_evals for v in lst]
        lo, hi = C.bounds(vals, pad=1.4)
        for r in g.itertuples():
            x = names.index(r.name)
            col = FAMILY_COLOR[r.family]
            ax.scatter([x] * len(r.seed_evals), r.seed_evals, s=10,
                       color=col, alpha=0.45, linewidths=0)
            if np.isfinite(r.evals):
                ax.scatter([x], [r.evals], s=46, color=col, zorder=3,
                           edgecolors='white', linewidths=1.0)
            if r.k < r.N:
                ax.scatter([x], [hi / 1.15], marker='x', s=30, color=col)
        C.log_axis(ax, 'y', lo, hi)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=60, ha='right', fontsize=7)
        ax.set_title(fn)
        ax.grid(axis='x', visible=False)
    axes[0, 0].set_ylabel('Evaluierungen bis $10^{-8}$')
    axes[1, 0].set_ylabel('Evaluierungen bis $10^{-8}$')
    for ax in list(axes.flat)[len(funcs):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=n)
               for f, (c, n) in {k: (FAMILY_COLOR[k], FAMILY_NAME[k])
                                 for k in FAMILY_COLOR}.items()]
    fig.legend(handles=handles, loc='lower center', ncol=4,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(TITLE or 'Stufe L3: DLR Standard mit (n/r)^beta im '
                 'Vergleich (großer Punkt = Median, × = mind. ein Lauf '
                 'ohne Ziel)')
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(OUT / 'L3_evals.png', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    C.style()
    s = summary(load())
    table(s)
    plot(s)
