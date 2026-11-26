"""Stage D analysis (energy tolerance, PLAN.md stage D).

Combines stage D with the tol = 0.01 runs of stages A (lambda = 17) and B
(lambda = 68). Reference per function and lambda: the fixed rank r* of
stage A with adaptive interval (r_star.json), at the same lambda.

Outputs (results/D/, CSV in csv_data/results/D/):
    D_summary.csv   per (function, lambda, tol)
    D_table.txt     evaluations, successes, ratio to r*, mean rank and
                    interval, time; Rastrigin final f; when the final value
                    is reached (seed 0)
    plots/heatmap.png   ratio to r* per tol x lambda, mean rank and interval
                        in the cells

Usage (from studies/parameter_study): python analysis/analyze_D.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CSV, INK, MUTED, RESULTS, fmt_k, load, plt, style,
                    summarize)
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm

OUT = RESULTS / 'D'
PLOTS = OUT / 'plots'
TOLS = [0.001, 0.01, 0.05, 0.1, 0.3]
TOL_TXT = ['0,001', '0,01', '0,05', '0,1', '0,3']
LAMS = [17, 68]
FUNCS = ['Ellipsoid', 'Rotated Ellipsoid', 'Rosenbrock', 'Bent-Cigar']
# Diverging: blue = fewer evaluations than r*, orange = more, neutral at 1
CMAP = LinearSegmentedColormap.from_list(
    'div', ['#2a78d6', '#a9c9f0', '#f4f3f0', '#f5b89d', '#eb6834'])


def _clean(df):
    return df.loc[:, ~df.columns.duplicated()]


def combined():
    d = _clean(load('D'))
    ab = pd.concat([_clean(load('A')), _clean(load('B'))], ignore_index=True)
    r_star = json.loads((RESULTS / 'A' / 'r_star.json').read_text())
    base = ab[(ab['rank'] == 'adaptive') & (ab.interval == 'auto') &
              ab.lam.isin(LAMS) & ab.function.isin(d.function.unique())]
    df = pd.concat([d, base], ignore_index=True)
    n = df.groupby(['function', 'lam', 'tol']).size()
    want = [10 if f == 'Rosenbrock' else 5
            for f in n.index.get_level_values(0)]
    assert len(n) == 50 and (n.to_numpy() == want).all()
    is_ref = ab.apply(lambda r: r['rank'] == f"r={r_star.get(r.function)}",
                      axis=1)
    ref = ab[is_ref & (ab.interval == 'auto') & ab.lam.isin(LAMS)]
    return df, summarize(ref, ('function', 'lam')), r_star


def cell(s, f, lam, tol):
    return s[(s.function == f) & (s.lam == lam) & (s.tol == tol)].iloc[0]


def table(df, s, ref, r_star):
    lines = ['Stufe D, n = 100, s0 = 0.3, adaptiver Rang und adaptives '
             'Intervall. tol = 0.01 aus Stufe A (lambda 17) und B (68).',
             'Evaluierungen bis f < 1e-8 (Median erfolgreicher Laeufe), '
             '[k/N] wenn nicht alle erfolgreich. Bezug: fester Rang r* '
             '(Stufe A) beim selben lambda.', '']
    for f in FUNCS:
        lines.append(f'== {f} (r* = {r_star[f]}) ==')
        for lam in LAMS:
            r = ref[(ref.function == f) & (ref.lam == lam)].iloc[0]
            lines.append(f'lambda = {lam}: r* {fmt_k(r.evals)}'
                         + (f' [{r.k}/{r.N}]' if r.k < r.N else ''))
            lines.append('  tol | ' + ' | '.join(f'{t:g}' for t in TOLS))
            rows = [cell(s, f, lam, t) for t in TOLS]
            lines.append('  Evaluierungen | ' + ' | '.join(
                fmt_k(c.evals) + (f' [{c.k}/{c.N}]' if c.k < c.N else '')
                for c in rows))
            lines.append('  / r* | ' + ' | '.join(
                f'{c.evals / r.evals:.2f}' for c in rows))
            lines.append('  mittlerer Rang | ' + ' | '.join(
                f'{c.mrank:.1f}' for c in rows))
            lines.append('  mittleres Intervall | ' + ' | '.join(
                f'{c.mint:.2f}' for c in rows))
            lines.append('  Zeit [s] | ' + ' | '.join(
                f'{c.time:.0f}' for c in rows))
        lines.append('')

    g = df[df.function == 'Rastrigin']
    lines.append('== Rastrigin: f am Ende je Seed (Erfolge 0) ==')
    for lam in LAMS:
        p = g[g.lam == lam].pivot_table(index='tol', columns='seed',
                                        values='f_best')
        same = bool((p.nunique() == 1).all()) or bool(
            (p.max() - p.min()).max() < 1e-9)
        lines.append(f'lambda = {lam}: ' + ' | '.join(
            f'{v:.3f}' for v in p.iloc[0]) +
            f'  -> fuer alle tol gleich: {same}')
        lines.append('  mittlerer Rang | ' + ' | '.join(
            f'{cell(s, "Rastrigin", lam, t).mrank:.1f}' for t in TOLS))
    lines.append('')

    lines.append('== Seed 0, lambda = 17: Evaluierungen, bis der Endwert '
                 'erreicht ist / Laufende, Rang dann ==')
    for f in ('Rastrigin', 'Rosenbrock'):
        for tol in (0.001, 0.3):
            t = trace(f, tol)
            fin = t.f_best.iloc[-1]
            i = (t.f_best <= fin * (1 + 1e-9)).idxmax()
            lines.append(f'{f} tol={tol:g}: f={fin:.4g} bei {t.evals[i]} / '
                         f'{t.evals.iloc[-1]}, Rang dann {t["rank"][i]}, '
                         f'maximaler Rang {t["rank"].max()}')
    g = df[df.function == 'Rosenbrock']
    fails = g[g.success == 0].groupby(['lam', 'tol']).seed.apply(
        lambda x: sorted(x.tolist()))
    lines.append('Rosenbrock, Seeds ohne Erfolg: ' + '; '.join(
        f'lam {l}, tol {t:g}: {v}' for (l, t), v in fails.items()))
    return lines


def trace(func, tol):
    group = 'A' if tol == 0.01 else 'D'
    lab = f'DLR | lam=17 | s0=0.3 | adaptive | tol={tol:g} | int=auto'
    name = (lab.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))
    return pd.read_csv(CSV / 'traces' / group /
                       f"{func.replace(' ', '_')}__{name}__s0.csv")


def plot_heatmap(s, ref, r_star, title):
    fig, axes = plt.subplots(len(FUNCS), 1, figsize=(9, 8.6))
    norm = LogNorm(1 / 3, 3)
    for ax, f in zip(axes, FUNCS):
        q = np.zeros((len(LAMS), len(TOLS)))
        for i, lam in enumerate(LAMS):
            r = ref[(ref.function == f) & (ref.lam == lam)].iloc[0]
            for j, t in enumerate(TOLS):
                c = cell(s, f, lam, t)
                q[i, j] = c.evals / r.evals
                txt = (f'{q[i, j]:.2f}'.replace('.', ',') +
                       (f' [{c.k}/{c.N}]' if c.k < c.N else '') +
                       f'\nRang {c.mrank:.1f} · Int. {c.mint:.1f}'
                       .replace('.', ','))
                ax.text(j, i, txt, ha='center', va='center', fontsize=7.5,
                        color=INK)
        im = ax.imshow(q, cmap=CMAP, norm=norm, aspect='auto')
        ax.set_xticks(range(len(TOLS)), TOL_TXT)
        ax.set_yticks(range(len(LAMS)), [f'λ = {l}' for l in LAMS])
        ax.tick_params(length=0)
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f'{f} (Bezug r* = {r_star[f]})', loc='left',
                     fontsize=9.5)
    axes[-1].set_xlabel('Energietoleranz tol')
    fig.subplots_adjust(left=0.1, right=0.86, top=0.91, bottom=0.09,
                        hspace=0.55)
    cb = fig.colorbar(im, cax=fig.add_axes([0.89, 0.3, 0.018, 0.4]))
    cb.set_ticks([1 / 3, 0.5, 1, 2, 3], labels=['1/3', '1/2', '1', '2', '3'])
    cb.minorticks_off()
    cb.set_label('Evaluierungen / fester Rang r*')
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.text(0.01, 0.008, 'Median erfolgreicher Läufe (5 Seeds, Rosenbrock '
             '10), n = 100, σ₀ = 0,3, adaptives Intervall. [k/N]: nicht alle '
             'erfolgreich.\nRastrigin ohne Panel: f am Ende für alle tol '
             'gleich (siehe Tabelle).', fontsize=7.5, color=MUTED)
    fig.savefig(PLOTS / 'heatmap.png')
    plt.close(fig)


TITLES = {
    'heatmap': 'Stufe D: Keine Toleranz passt überall. Der Ellipsoid braucht '
               'tol ≥ 0,1, der Rotated Ellipsoid tol = 0,001',
    }


def main():
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    df, ref, r_star = combined()
    s = summarize(df, ('function', 'lam', 'tol'))
    s.to_csv(CSV / 'D' / 'D_summary.csv', index=False)
    lines = table(df, s, ref, r_star)
    (OUT / 'D_table.txt').write_text('\n'.join(lines) + '\n',
                                     encoding='utf-8')
    print('\n'.join(lines))
    plot_heatmap(s, ref, r_star, TITLES['heatmap'])


if __name__ == '__main__':
    main()
