"""Analysis of stage L5 (PLAN.md, section 5): DLR Standard with an own
factor f_d on the variances only (target diagonal), low-rank part at 1,
compared with the factor f on all rates (L1, L2) and CMA-ES.

Sources: n = 100: L1 (f on all, CMA-ES), L4 (f_d = 16 is L4a-d), L5a;
n = 300: F2 of the parameter study (f = 1, seeds 0-2), L2 (f on all,
CMA-ES f = 4), L5b.

Usage (from studies/learning_rate_study):
    python analysis/analyze_L5.py

Writes results/L5/L5_table.txt and results/L5/L5_evals_n<n>.png.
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
F2_CSV = HERE.parent / 'parameter_study' / 'csv_data' / 'results' / 'F2' / \
    'F2.csv'
OUT = HERE / 'results' / 'L5'
FUNCS_300 = ['Sphere', 'Discus', 'Ellipsoid']


def _std(lam):
    return f'DLR | lam={lam} | s0=0.3 | adaptive | tol=0.01 | int=auto'


def _cma(lam):
    return f'CMA-ES korr. | lam={lam} | s0=0.3 | int=1'


def _diag(lam, fd):
    return (f'{_std(lam)} | L5-d{fd:g} | lr1u=1 lrmuu=1 lr1d={fd:g} '
            f'lrmud={fd:g} | w=rates')


# (n, series, factor) -> label; series 'diag' (only variances), 'all'
# (f on all rates), 'cma'
SPEC = {}
for f in (1, 4, 8, 16):
    SPEC[(100, 'all', f)] = f'{_std(17)} | lr={f}'
SPEC[(100, 'diag', 1)] = f'{_std(17)} | lr=1'
SPEC[(100, 'diag', 16)] = (f'{_std(17)} | L4a-d | lr1u=1 lrmuu=1 lr1d=16 '
                           f'lrmud=16 | w=16')
for f in (4, 64, 256):
    SPEC[(100, 'diag', f)] = _diag(17, f)
SPEC[(100, 'cma', 1)] = f'{_cma(17)} | lr=1'
SPEC[(100, 'cma', 4)] = f'{_cma(17)} | lr=4'
SPEC[(300, 'all', 1)] = _std(21)
for f in (4, 16, 32, 64, 128, 256):
    SPEC[(300, 'all', f)] = f'{_std(21)} | lr={f}'
SPEC[(300, 'diag', 1)] = _std(21)
for f in (16, 64, 256):
    SPEC[(300, 'diag', f)] = _diag(21, f)
SPEC[(300, 'cma', 1)] = _cma(21)
SPEC[(300, 'cma', 4)] = f'{_cma(21)} | lr=4'

SERIES = {'diag': ('nur Varianzen ($f_d$, L4a-d, L5)', C.MAGENTA, 'o'),
          'all': ('$f$ auf allen Raten (L1, L2)', C.BLUE, 's'),
          'cma': ('CMA-ES (L1, L2, F2)', C.CMA_GRAY, 'v')}
TITLES = {
    100: ('L5a (n = 100): nur Varianzen schneller spart auf den separablen '
          'Funktionen mehr als f auf allem (Ellipsoid f_d = 64: 0,06×),\n'
          'wird aber ab f_d = 64 auf Rosenbrock und Rotated Ellipsoid instabil '
          '(0/10, 0/5); f_d = 256 scheitert fast überall '
          '(× = mind. ein Lauf ohne Ziel)'),
    300: ('L5b (n = 300): nur Varianzen bleibt bis f_d = 256 stabil (bei '
          'n = 100 scheiterte der Ellipsoid dort) und ist auf dem Ellipsoid\n'
          'schneller als f auf allem (f_d = 256: 0,03×, 0,08× des besten '
          'CMA-ES); auf dem Discus gleich (× = mind. ein Lauf ohne Ziel)')}


def load():
    parts = [pd.read_csv(CSV / s / f'{s}.csv', float_precision='round_trip')
             for s in ('L1', 'L2', 'L4', 'L5a', 'L5b')
             if (CSV / s / f'{s}.csv').exists()]
    f2 = pd.read_csv(F2_CSV, float_precision='round_trip')
    f2 = f2[(f2.n == 300) & (f2.seed < 3) & f2.function.isin(FUNCS_300)]
    return pd.concat(parts + [f2], ignore_index=True)


def summary(d):
    rows = []
    for (n, series, f), label in SPEC.items():
        g = d[(d.label == label) & (d.n == n)]
        for fn, h in g.groupby('function'):
            ok = h[h.success == 1]
            rows.append({
                'n': n, 'series': series, 'f': f, 'function': fn,
                'k': int(h.success.sum()), 'N': len(h),
                'evals': ok.evals.median() if len(ok) else np.nan,
                'mrank': h.mean_rank.mean(), 'maxrank': int(h.max_rank.max()),
                'time': h.wall_time.median(),
                'stops': ', '.join(f'{s} {c}' for s, c in
                                   h.stop.value_counts().items())})
    s = pd.DataFrame(rows)
    key = ['n', 'function']
    base = s[(s.series == 'diag') & (s.f == 1)].set_index(key).evals
    allf = s[s.series == 'all'].set_index(key + ['f']).evals
    cma = s[s.series == 'cma'].groupby(key).evals.min()
    s['r1'] = [e / base.get((n, fn), np.nan)
               for e, n, fn in zip(s.evals, s.n, s.function)]
    s['rall'] = [e / allf.get((n, fn, f), np.nan) if ser == 'diag'
                 else np.nan
                 for e, n, fn, f, ser in zip(s.evals, s.n, s.function, s.f,
                                             s.series)]
    s['rcma'] = [e / cma.get((n, fn), np.nan)
                 for e, n, fn in zip(s.evals, s.n, s.function)]
    return s


def table(s):
    name = {'diag': 'nur Varianzen', 'all': 'f auf allem', 'cma': 'CMA-ES'}
    lines = ['Stufe L5: DLR Standard, eigener Faktor f_d nur auf die '
             'Varianzen (Low-Rank-Teil 1)',
             '(/f1 = Verhältnis zu DLR Standard f = 1, /alle = zu f auf allen '
             'Raten mit gleichem Wert, /CMA = zum besten CMA-ES (f = 1 oder '
             '4); Evals = Median erfolgreicher Läufe)', '']
    order = {'diag': 0, 'all': 1, 'cma': 2}
    keys = [(n, fn) for n in (100, 300) for fn in C.FUNC_ORDER]
    for n, fn in keys:
        g = s[(s.n == n) & (s.function == fn)]
        if not ((s.n == n) & (s.function == fn) & (s.series == 'diag')
                & (s.f > 1)).any():
            continue
        lines.append(f'{fn}, n = {n}')
        lines.append(f'  {"Reihe":15s} {"f":>4s} {"k/N":>5s} {"Evals":>11s} '
                     f'{"/f1":>6s} {"/alle":>6s} {"/CMA":>6s} {"Rang":>6s} '
                     f'{"max":>4s} {"Zeit":>6s}  Abbruch')
        g = g.assign(o=g.series.map(order)).sort_values(['o', 'f'])
        for r in g.itertuples():
            lines.append(
                f'  {name[r.series]:15s} {r.f:4d} {r.k:>2d}/{r.N:<2d} '
                f'{C.fmt_k(r.evals):>11s} {r.r1:6.2f} {r.rall:6.2f} '
                f'{r.rcma:6.2f} {r.mrank:6.1f} {r.maxrank:4d} '
                f'{r.time:5.0f}s  {r.stops}')
        lines.append('')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'L5_table.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


def plot(s, n):
    sn = s[s.n == n]
    if not ((sn.series == 'diag') & (sn.f > 1)).any():
        return
    funcs = [f for f in C.FUNC_ORDER if f in set(sn.function)]
    ncol = 3
    nrow = int(np.ceil(len(funcs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.0, 3.6 * nrow + 0.6),
                             squeeze=False)
    for ax, fn in zip(axes.flat, funcs):
        g = sn[sn.function == fn]
        vals = g.evals.dropna().tolist()
        lo, hi = C.bounds(vals, pad=1.5)
        for key, (label, col, mk) in SERIES.items():
            h = g[g.series == key].sort_values('f')
            ok = h[np.isfinite(h.evals)]
            ls = '-' if key != 'cma' else 'none'
            ax.plot(ok.f, ok.evals, marker=mk, ls=ls, color=col, label=label)
            bad = h[h.k < h.N]
            ax.scatter(bad.f, [hi / 1.15] * len(bad), marker='x', s=36,
                       color=col)
        ax.set_xscale('log', base=2)
        fs = sorted(set(g.f))
        ax.set_xticks(fs)
        ax.set_xticklabels([f'{f:g}' for f in fs])
        C.log_axis(ax, 'y', lo, hi)
        ax.set_title(fn)
        ax.set_xlabel('Faktor ($f_d$ bzw. $f$)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Evaluierungen bis $10^{-8}$')
    for ax in list(axes.flat)[len(funcs):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(TITLES[n] or f'Stufe L5, n = {n}: eigener Faktor auf die '
                 'Varianzen (× = mind. ein Lauf ohne Ziel)')
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / f'L5_evals_n{n}.png', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    C.style()
    s = summary(load())
    table(s)
    for n in (100, 300):
        plot(s, n)
