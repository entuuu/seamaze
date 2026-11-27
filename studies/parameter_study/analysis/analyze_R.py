"""Stage R analysis: Rotated Ellipsoid, DLR with interval 1 over lambda
(addendum to stage B) and over s0 (addendum to stage C).

Question: In stages B and C the gap DLR / CMA-ES korr. on the Rotated
Ellipsoid grows with lambda and with s0. CMA-ES ran with interval 1 there,
DLR only with the adaptive interval. If the gap also grows with interval 1,
it lies in the representation (a); if it stays flat with interval 1, the
adaptive interval causes it (b).

Inputs: csv_data/results/{A,B,C,R}/ (Rotated Ellipsoid only).
Outputs (results/R/; summary CSV in csv_data/results/R/):
    R_summary.csv   per (configuration, lambda, s0, interval)
    R_table.txt     evaluations, successes, ratio to CMA-ES korr., mean rank
                    and mean interval
    plots/ratio.png ratio DLR / CMA-ES over lambda and over s0

Usage (from studies/parameter_study): python analysis/analyze_R.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BLUE, CMA_GRAY, CSV, INK, MUTED, ORANGE, RESULTS, YELLOW,
                    fmt_k, load, plt, style, summarize)
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

FUNC = 'Rotated Ellipsoid'
OUT = RESULTS / 'R'
PLOTS = OUT / 'plots'
LAMS = [17, 34, 68, 136]
S0S = [0.001, 0.3, 3.0]
CFGS = ['full', 'adaptive', 'r=50']
NAME = {'full': 'voller Rang', 'adaptive': 'adaptiver Rang (Standard)',
        'r=50': 'fester Rang r* = 50'}
COLOR = {'full': BLUE, 'adaptive': ORANGE, 'r=50': YELLOW}


def combined():
    frames = []
    for stage in 'ABCR':
        d = load(stage)
        d = d.loc[:, ~d.columns.duplicated()]
        frames.append(d[d.function == FUNC])
    df = pd.concat(frames, ignore_index=True)
    df['cfg'] = df['rank']
    return df


def summary(df):
    s = summarize(df, keys=('cfg', 'lam', 's0', 'interval'))
    cma = s[s.cfg == 'cma'].set_index(['lam', 's0']).evals
    s['cma_evals'] = [cma.get((l, x), np.nan) for l, x in zip(s.lam, s.s0)]
    s['ratio'] = s.evals / s.cma_evals
    return s.sort_values(['s0', 'lam', 'cfg', 'interval'])


def pick(s, cfg, interval, lam=None, s0=None):
    q = (s.cfg == cfg) & (s.interval == interval)
    q &= (s.lam == lam) if lam is not None else (s.lam == 17)
    q &= (s.s0 == s0) if s0 is not None else (s.s0 == 0.3)
    r = s[q]
    return r.iloc[0] if len(r) else None


def table(s):
    lines = [f'Stufe R: {FUNC}, DLR mit Intervall 1 (Nachtrag zu B und C)',
             'Median der Evaluierungen erfolgreicher Läufe; Faktor = DLR / '
             'CMA-ES korr. (Intervall 1) beim selben lambda und s0;',
             'Rang = mittlerer Rang, Int = mittleres Intervall.', '']
    for title, axis, values in (('Über lambda (s0 = 0,3)', 'lam', LAMS),
                                ('Über s0 (lambda = 17)', 's0', S0S)):
        lines.append(title)
        lines.append(f'  {"Konfiguration":28s} {"Int":>5s} ' + ' '.join(
            f'{("lam=" if axis == "lam" else "s0=") + f"{v:g}":>24s}'
            for v in values))
        cma_row = f'  {"CMA-ES korr.":28s} {"1":>5s} '
        for v in values:
            r = pick(s, 'cma', '1', **{axis: v})
            cma_row += f'{(fmt_k(r.evals) + f" {r.k}/{r.N}") if r is not None else "-":>24s} '
        lines.append(cma_row)
        for cfg in CFGS:
            for interval in ('auto', '1'):
                row = f'  {NAME[cfg]:28s} {interval:>5s} '
                for v in values:
                    r = pick(s, cfg, interval, **{axis: v})
                    if r is None:
                        cell = '-'
                    else:
                        cell = (f'{r.ratio:.2f}x {r.k}/{r.N} R{r.mrank:.0f}'
                                f' I{r.mint:.1f}')
                    row += f'{cell:>24s} '
                lines.append(row)
        lines.append('')
    text = '\n'.join(lines)
    (OUT / 'R_table.txt').write_text(text, encoding='utf-8')
    print(text)


def plot(s, title):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, axis, values, xl in ((axes[0], 'lam', LAMS, 'Populationsgröße λ'),
                                 (axes[1], 's0', S0S,
                                  'Startschrittweite σ₀ (× Bereichsbreite)')):
        for cfg in CFGS:
            for interval, ls, mk in (('1', '-', 'o'), ('auto', '--', 'o')):
                pts = [(v, pick(s, cfg, interval, **{axis: v}))
                       for v in values]
                pts = [(v, r.ratio) for v, r in pts
                       if r is not None and np.isfinite(r.ratio)]
                if len(pts) < 2:
                    continue
                x, y = zip(*pts)
                ax.plot(x, y, ls, color=COLOR[cfg], marker=mk,
                        markersize=6 if interval == '1' else 4,
                        markerfacecolor=COLOR[cfg] if interval == '1'
                        else 'white',
                        label=f'{NAME[cfg]}, Intervall '
                              f'{"1" if interval == "1" else "adaptiv"}')
        ax.axhline(1.0, color=CMA_GRAY, linewidth=1, linestyle='-.')
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(FixedLocator(values))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f'{v:g}'.replace('.', ',') for v in values])
        ax.set_xlabel(xl, color=MUTED)
        ax.set_title('über λ (σ₀ = 0,3)' if axis == 'lam'
                     else 'über σ₀ (λ = 17)', loc='left')
    axes[0].set_yscale('log')
    ticks = [1, 2, 4, 8, 16]
    axes[0].yaxis.set_major_locator(FixedLocator(ticks))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_yticklabels([str(t) for t in ticks])
    axes[0].set_ylim(0.8, 16)
    axes[0].set_ylabel('Evaluierungen DLR / CMA-ES korr.')
    axes[0].text(LAMS[0], 1.06, 'CMA-ES korr. (Intervall 1)', color=CMA_GRAY,
                 fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, 0.9))
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, color=INK)
    fig.text(0.01, 0.01, f'{FUNC}, n = 100, Median erfolgreicher Läufe '
             '(5 Seeds). Gefüllt/durchgezogen: Intervall 1 (Stufe A bzw. R); '
             'hohl/gestrichelt: adaptives Intervall (Stufe A, B, C).',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.76))
    fig.savefig(PLOTS / 'ratio.png')
    plt.close(fig)


if __name__ == '__main__':
    PLOTS.mkdir(parents=True, exist_ok=True)
    s = summary(combined())
    s.to_csv(CSV / 'R' / 'R_summary.csv', index=False)
    table(s)
    plot(s, sys.argv[1] if len(sys.argv) > 1 else
         'Rotated Ellipsoid: Abstand DLR / CMA-ES über λ und σ₀')
