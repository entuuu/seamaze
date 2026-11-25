"""Stage B analysis (population size, PLAN.md stage B).

Combines stage B with the lambda = 17 runs of stage A (CMA-ES interval 1;
DLR full rank, adaptive rank and r* with adaptive interval).

Outputs (results/B/, CSV in csv_data/results/B/):
    B_summary.csv   per (function, configuration, lambda)
    B_table.txt     evaluations, successes, ratio DLR / CMA-ES, time, mean
                    rank and interval; Rastrigin median f
    plots/ratio.png       DLR / CMA-ES over lambda, one panel per function
    plots/rastrigin.png   Rastrigin median f over lambda

Usage (from studies/parameter_study): python analysis/analyze_B.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (AQUA, BLUE, CMA_GRAY, CSV, INK, MUTED, ORANGE, RESULTS,
                    SMOOTH, fmt_k, load, log_axis, plt, style, summarize)
import numpy as np
import pandas as pd

OUT = RESULTS / 'B'
PLOTS = OUT / 'plots'
CFG_ORDER = ['cma', 'full', 'r*', 'adaptive']
CFG_NAME = {'cma': 'CMA-ES korr. (Intervall 1)', 'full': 'DLR voller Rang',
            'r*': 'DLR fester Rang r* (aus Stufe A)',
            'adaptive': 'DLR adaptiver Rang (Standard)'}
CFG_STYLE = {'cma': (CMA_GRAY, '-.', 'o'), 'full': (BLUE, '-', 's'),
             'r*': (AQUA, '-', 'D'), 'adaptive': (ORANGE, '-', '^')}


def combined():
    a, b = load('A'), load('B')
    r_star = json.loads((RESULTS / 'A' / 'r_star.json').read_text())
    is_rstar = a.apply(lambda r: r['rank'] == f"r={r_star.get(r.function)}",
                       axis=1)
    keep = (a['rank'] == 'cma') | ((a.interval == 'auto') & (
        a['rank'].isin(['full', 'adaptive']) | is_rstar))
    df = pd.concat([a[keep & (a.lam == 17)], b], ignore_index=True)
    df['cfg'] = df['rank'].where(~df['rank'].str.startswith('r='), 'r*')
    return df, r_star


def table(s, r_star):
    lines = ['Stufe B, n = 100, s0 = 0.3. lambda = 17 aus Stufe A. DLR mit '
             'adaptivem Intervall, CMA-ES korr. mit Intervall 1.',
             'Evaluierungen bis f < 1e-8 (Median erfolgreicher Laeufe), '
             '[k/N] wenn nicht alle erfolgreich.', '']
    for f in SMOOTH:
        g = s[s.function == f]
        lams = sorted(g.lam.unique())
        lines.append(f'== {f} (r* = {r_star.get(f)}) ==')
        lines.append('Konfiguration | ' + ' | '.join(f'lam={l}' for l in lams))
        for c in CFG_ORDER:
            cells = []
            for l in lams:
                row = g[(g.cfg == c) & (g.lam == l)].iloc[0]
                txt = fmt_k(row.evals)
                if row.k < row.N:
                    txt += f' [{row.k}/{row.N}]'
                cells.append(txt)
            lines.append(f'{CFG_NAME[c]} | ' + ' | '.join(cells))
        cma = g[g.cfg == 'cma'].set_index('lam')
        for c in CFG_ORDER[1:]:
            d = g[g.cfg == c].set_index('lam')
            q = (d.evals / cma.evals).reindex(lams)
            lines.append(f'  {c} / CMA-ES | ' +
                         ' | '.join(f'{v:.2f}' for v in q))
        for c in CFG_ORDER:
            d = g[g.cfg == c].set_index('lam').reindex(lams)
            lines.append(f'  Zeit {c} [s] | ' +
                         ' | '.join(f'{v:.0f}' for v in d.time))
        ad = g[g.cfg == 'adaptive'].set_index('lam').reindex(lams)
        lines.append('  adaptiv: mittlerer Rang | ' +
                     ' | '.join(f'{v:.1f}' for v in ad.mrank))
        lines.append('  adaptiv: mittleres Intervall | ' +
                     ' | '.join(f'{v:.1f}' for v in ad.mint))
        fu = g[g.cfg == 'full'].set_index('lam').reindex(lams)
        lines.append('  voller Rang: mittleres Intervall | ' +
                     ' | '.join(f'{v:.1f}' for v in fu.mint))
        lines.append('')

    g = s[s.function == 'Rastrigin']
    lams = sorted(g.lam.unique())
    lines.append('== Rastrigin: Median f (Erfolge alle 0/5) ==')
    lines.append('Konfiguration | ' + ' | '.join(f'lam={l}' for l in lams))
    for c in ('cma', 'full', 'adaptive'):
        d = g[g.cfg == c].set_index('lam').reindex(lams)
        lines.append(f'{CFG_NAME[c]} | ' +
                     ' | '.join(f'{v:.1f}' for v in d.f_med))
    ad = g[g.cfg == 'adaptive'].set_index('lam').reindex(lams)
    lines.append('  adaptiv: mittlerer Rang | ' +
                 ' | '.join(f'{v:.1f}' for v in ad.mrank))
    lines.append(f'  Erfolge gesamt: {int(g.k.sum())}')
    return lines


def plot_ratio(s, title):
    # Sphere: all ratios at 1.0 for every configuration, panel left out
    funcs = [f for f in SMOOTH if f != 'Sphere']
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    lams = [17, 34, 68, 136]
    offset = {'full': 7, 'r*': -13, 'adaptive': -13}
    for ax, f in zip(axes.flat, funcs):
        g = s[s.function == f]
        cma = g[g.cfg == 'cma'].set_index('lam').evals
        for c in CFG_ORDER[1:]:
            d = g[g.cfg == c].set_index('lam').reindex(lams)
            q = d.evals / cma.reindex(lams)
            col, ls, mk = CFG_STYLE[c]
            ax.plot(lams, q, color=col, ls=ls, marker=mk, ms=5,
                    label=CFG_NAME[c])
            for l, k, n in zip(lams, d.k, d.N):
                if k < n:
                    ax.annotate(f'{int(k)}/{int(n)}', (l, q[l]),
                                xytext=(0, offset[c]),
                                textcoords='offset points', ha='center',
                                fontsize=7, color=col)
        ax.axhline(1, color=CMA_GRAY, ls='-.', lw=1.2, label=CFG_NAME['cma'])
        log_axis(ax, 'y', 0.5, 11)
        ax.set_yticks([0.5, 1, 2, 4, 8], ['0,5', '1', '2', '4', '8'])
        ax.set_xscale('log')
        ax.set_xticks(lams, [str(l) for l in lams])
        ax.minorticks_off()
        ax.set_title(f, loc='left')
    for ax in axes.flat[:len(funcs)]:
        ax.set_xlabel('Populationsgröße λ')
    for ax in axes[:, 0]:
        ax.set_ylabel('Evaluierungen DLR / CMA-ES')
    h, l = axes[0, 0].get_legend_handles_labels()
    leg_ax = axes.flat[-1]
    leg_ax.axis('off')
    leg_ax.legend(h, l, loc='center left', fontsize=9)
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.text(0.01, 0.005, 'Verhältnis der Mediane erfolgreicher Läufe (5 '
             'Seeds, Rosenbrock 10); k/N: nicht alle Läufe erfolgreich (CMA-ES auf '
             'Rosenbrock: 8/10 bei λ=17, 9/10 bei λ=34).\nSphere ohne Panel: '
             'alle Verhältnisse 0,98-1,01. DLR mit adaptivem Intervall.',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(PLOTS / 'ratio.png')
    plt.close(fig)


def plot_rastrigin(s, title):
    g = s[s.function == 'Rastrigin']
    lams = sorted(g.lam.unique())
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for c in ('cma', 'full', 'adaptive'):
        d = g[g.cfg == c].set_index('lam').reindex(lams)
        col, ls, mk = CFG_STYLE[c]
        ax.plot(lams, d.f_med, color=col, ls=ls, marker=mk, ms=5,
                label=CFG_NAME[c])
    log_axis(ax, 'y', 3, 400)
    ax.set_xscale('log')
    ax.set_xticks(lams, [str(l) for l in lams])
    ax.minorticks_off()
    ax.set_xlabel('Populationsgröße λ')
    ax.set_ylabel('Median von f am Ende (5 Seeds)')
    ax.legend(fontsize=8)
    ax.set_title(title, loc='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOTS / 'rastrigin.png')
    plt.close(fig)


TITLES = {
    'ratio': ('Stufe B: DLR Standard folgt CMA-ES auf Bent-Cigar und Discus; '
              'auf dem Ellipsoid sinkt der Abstand mit λ, auf dem Rotated '
              'Ellipsoid wächst er'),
    'rastrigin': ('Größeres λ senkt f bei CMA-ES und DLR ähnlich; kein Erfolg'),
    }


def main():
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    df, r_star = combined()
    s = summarize(df, ('function', 'cfg', 'lam'))
    s.to_csv(CSV / 'B' / 'B_summary.csv', index=False)
    lines = table(s, r_star)
    (OUT / 'B_table.txt').write_text('\n'.join(lines) + '\n',
                                     encoding='utf-8')
    print('\n'.join(lines))
    plot_ratio(s, TITLES['ratio'])
    plot_rastrigin(s, TITLES['rastrigin'])


if __name__ == '__main__':
    main()
