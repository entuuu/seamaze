"""Analysis of stage L4 (PLAN.md, section 5): DLR Standard with separate
factors for the low-rank part and the target diagonal (L4a) and for c_1 and
c_mu (L4b), control K (weights of f = 16 only), against DLR Standard with
f = 1 and f = 16 from L1. All L4 rows use the weights of f = 16.

Usage (from studies/learning_rate_study):
    python analysis/analyze_L4.py

Writes results/L4/L4_table.txt and results/L4/L4_evals.png.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'parameter_study' / 'analysis'))
sys.path.insert(0, str(HERE))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402  (Agg backend, palette)

CSV = HERE / 'csv_data' / 'results'
OUT = HERE / 'results' / 'L4'
STD = 'DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int=auto'


def _split_label(name, row):
    ou, mu, od, md, w = row
    return (f'{STD} | {name} | lr1u={ou:g} lrmuu={mu:g} lr1d={od:g} '
            f'lrmud={md:g} | w={w:g}')


# (row name, label, family) in table and plot order
ROWS = [('f = 1 (L1)', f'{STD} | lr=1', 'ref'),
        ('K: Gewichte f = 16', _split_label('K', (1, 1, 1, 1, 16)), 'k'),
        ('L4a-d: Varianzen 16', _split_label('L4a-d', (1, 1, 16, 16, 16)),
         'a'),
        ('L4a-u: Struktur 16', _split_label('L4a-u', (16, 16, 1, 1, 16)),
         'a'),
        ('L4b-1: c_1 16', _split_label('L4b-1', (16, 1, 16, 1, 16)), 'b'),
        ('L4b-mu: c_mu 16', _split_label('L4b-mu', (1, 16, 1, 16, 16)), 'b'),
        ('f = 16 (L1)', f'{STD} | lr=16', 'ref')]
FAMILY_COLOR = {'ref': C.BLUE, 'k': C.CMA_GRAY, 'a': C.MAGENTA,
                'b': C.ORANGE}
FAMILY_NAME = {'ref': 'DLR Standard, L1 (f = 1, 16)',
               'k': 'Kontrolle K (nur Gewichte)',
               'a': 'L4a: Varianzen / Struktur',
               'b': 'L4b: c_1 / c_mu'}
TITLE = ('L4: Der Gewinn von f = 16 auf Discus und Ellipsoid kommt von den '
         'Varianzen und von $c_\\mu$; $c_1$ allein lässt den Rang wachsen und '
         'hilft nur dem Rotated Ellipsoid;\nnur Struktur schnell (L4a-u) '
         'stürzt auf dem Ellipsoid ab (5/5, Woodbury-Lösung) '
         '(großer Punkt = Median, × = mind. ein Lauf ohne Ziel)')


def load():
    parts = [pd.read_csv(CSV / s / f'{s}.csv', float_precision='round_trip')
             for s in ('L1', 'L4') if (CSV / s / f'{s}.csv').exists()]
    return pd.concat(parts, ignore_index=True)


def crashes():
    """Runs that raised an exception (no CSV row), from results/logs/L4.log:
    {(label, function): [error, ...]}."""
    out = {}
    log = HERE / 'results' / 'logs' / 'L4.log'
    for line in log.read_text(encoding='utf-8').splitlines():
        if line.startswith('FAILED '):
            key, err = line[7:].split(': ', 1)
            label, fn = key.split('|')[:-3], key.split('|')[-3]
            out.setdefault(('|'.join(label), fn), []).append(
                err.split('(')[0])
    return out


def summary(d):
    rows = []
    crashed = crashes()
    for fn in [f for f in C.FUNC_ORDER if f in set(d.function)]:
        for name, label, fam in ROWS:
            g = d[(d.label == label) & (d.function == fn)]
            errs = crashed.get((label, fn), [])
            if errs:
                assert g.empty, (label, fn)
                rows.append({
                    'function': fn, 'name': name, 'family': fam, 'k': 0,
                    'N': len(errs), 'evals': np.nan, 'seed_evals': [],
                    'mrank': np.nan, 'maxrank': 0, 'time': np.nan,
                    'stops': f'{errs[0]} {len(errs)} (Absturz)'})
                continue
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
    for col, ref in (('r1', 'f = 1 (L1)'), ('r16', 'f = 16 (L1)'),
                     ('rK', 'K: Gewichte f = 16')):
        m = s[s.name == ref].set_index('function').evals
        s[col] = s.evals / s.function.map(m)
    return s


def table(s):
    lines = ['Stufe L4: DLR Standard, getrennte Faktoren (n = 100, '
             'lambda = 17); alle L4-Zeilen mit den Gewichten von f = 16',
             '(/f1, /f16 = Verhältnis zu DLR Standard f = 1 bzw. 16 aus L1, '
             '/K = zur Kontrolle K; Evals = Median erfolgreicher Läufe)', '']
    for fn, g in s.groupby('function', sort=False):
        lines.append(fn)
        lines.append(f'  {"Zeile":22s} {"k/N":>5s} {"Evals":>11s} '
                     f'{"/f1":>6s} {"/f16":>6s} {"/K":>6s} {"Rang":>6s} '
                     f'{"max":>4s} {"Zeit":>6s}  Abbruch')
        for r in g.itertuples():
            lines.append(
                f'  {r.name:22s} {r.k:>2d}/{r.N:<2d} {C.fmt_k(r.evals):>11s} '
                f'{r.r1:6.2f} {r.r16:6.2f} {r.rK:6.2f} {r.mrank:6.1f} '
                f'{r.maxrank:4d} {r.time:5.0f}s  {r.stops}')
        lines.append('')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'L4_table.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


def plot(s):
    """Dot plot per function: median (large marker) and single successful
    seeds (small), one column per row; x marks at least one failed run."""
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
    for ax in axes[:, 0]:
        ax.set_ylabel('Evaluierungen bis $10^{-8}$')
    for ax in list(axes.flat)[len(funcs):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], marker='o', ls='', color=FAMILY_COLOR[k],
                          label=FAMILY_NAME[k]) for k in FAMILY_COLOR]
    fig.legend(handles=handles, loc='lower center', ncol=4,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(TITLE or 'Stufe L4: getrennte Faktoren für Varianzen, '
                 'Struktur, c_1 und c_mu (großer Punkt = Median, '
                 '× = mind. ein Lauf ohne Ziel)')
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(OUT / 'L4_evals.png', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    C.style()
    s = summary(load())
    table(s)
    plot(s)
