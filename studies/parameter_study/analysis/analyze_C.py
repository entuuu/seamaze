"""Stage C analysis (initial step size, PLAN.md stage C).

Combines stage C with the s0 = 0.3 runs of stage A (CMA-ES interval 1; DLR
full rank and adaptive rank with adaptive interval).

Outputs (results/C/, CSV in csv_data/results/C/):
    C_summary.csv   per (function, configuration, s0)
    C_table.txt     evaluations, successes, ratio DLR / CMA-ES, spread over
                    s0, seed ranges, mean rank and interval, final rank;
                    Rastrigin median f; Rosenbrock final values of failures;
                    early rank (seed 0)
    plots/sigma0.png  evaluations over s0 (one panel per function),
                      Rosenbrock successes, Rastrigin median f
    plots/rank.png    rank over evaluations (seed 0) for three s0

Usage (from studies/parameter_study): python analysis/analyze_C.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BLUE, CMA_GRAY, CSV, INK, MUTED, ORANGE, RESULTS, SMOOTH,
                    fmt_k, load, log_axis, plt, style, summarize)
import numpy as np
import pandas as pd

OUT = RESULTS / 'C'
PLOTS = OUT / 'plots'
S0 = [0.001, 0.01, 0.1, 0.3, 1.0, 3.0]
S0_TXT = ['0,001', '0,01', '0,1', '0,3', '1', '3']
CFG = ['cma', 'full', 'adaptive']
NAME = {'cma': 'CMA-ES korr. (Intervall 1)', 'full': 'DLR voller Rang',
        'adaptive': 'DLR adaptiver Rang (Standard)'}
STYLE = {'cma': (CMA_GRAY, '-.', 'o'), 'full': (BLUE, '-', 's'),
         'adaptive': (ORANGE, '-', '^')}
TRACE_FUNCS = ('Ellipsoid', 'Rotated Ellipsoid')


def combined():
    a, c = load('A'), load('C')
    a = a.loc[:, ~a.columns.duplicated()]
    c = c.loc[:, ~c.columns.duplicated()]
    keep = ((a['rank'] == 'cma') & (a.interval == '1')) | (
        (a.interval == 'auto') & a['rank'].isin(['full', 'adaptive']))
    df = pd.concat([a[keep], c], ignore_index=True)
    df['cfg'] = df['rank']
    n = df.groupby(['function', 'cfg', 's0']).size()
    want = [10 if f == 'Rosenbrock' else 5
            for f in n.index.get_level_values(0)]
    assert len(n) == 126 and (n.to_numpy() == want).all()
    return df


def get(s, func, cfg):
    return s[(s.function == func) & (s.cfg == cfg)].set_index('s0').loc[S0]


def trace(func, s0):
    group = 'A' if s0 == 0.3 else 'C'
    lab = f'DLR | lam=17 | s0={s0:g} | adaptive | tol=0.01 | int=auto'
    name = (lab.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))
    return pd.read_csv(CSV / 'traces' / group /
                       f"{func.replace(' ', '_')}__{name}__s0.csv")


def table(df, s):
    lines = ['Stufe C, n = 100, lambda = 17. s0 = 0.3 aus Stufe A. DLR mit '
             'adaptivem Intervall, CMA-ES korr. mit Intervall 1.',
             'Evaluierungen bis f < 1e-8 (Median erfolgreicher Laeufe), '
             '[k/N] wenn nicht alle erfolgreich.',
             'Spanne = groesster / kleinster Median ueber s0. Zeiten nicht '
             'aufgefuehrt: s0 = 0.3 lief in einer anderen Stufe.', '']
    for f in SMOOTH:
        lines.append(f'== {f} ==')
        lines.append('Konfiguration | ' + ' | '.join(f's0={v:g}' for v in S0)
                     + ' | Spanne')
        for c in CFG:
            d = get(s, f, c)
            cells = [fmt_k(e) + (f' [{k}/{n}]' if k < n else '')
                     for e, k, n in zip(d.evals, d.k, d.N)]
            lines.append(f'{NAME[c]} | ' + ' | '.join(cells) +
                         f' | {d.evals.max() / d.evals.min():.2f}')
        cma = get(s, f, 'cma').evals
        for c in CFG[1:]:
            q = get(s, f, c).evals / cma
            lines.append(f'  {c} / CMA-ES | ' +
                         ' | '.join(f'{v:.2f}' for v in q))
        q = get(s, f, 'adaptive').evals / get(s, f, 'full').evals
        lines.append('  adaptive / full | ' +
                     ' | '.join(f'{v:.2f}' for v in q))
        d = get(s, f, 'adaptive')
        lines.append('  adaptiv: mittlerer Rang | ' +
                     ' | '.join(f'{v:.1f}' for v in d.mrank))
        lines.append('  adaptiv: mittleres Intervall | ' +
                     ' | '.join(f'{v:.1f}' for v in d.mint))
        fr = df[(df.function == f) & (df.cfg == 'adaptive')].groupby(
            's0').final_rank.median().loc[S0]
        lines.append('  adaptiv: Endrang (Median) | ' +
                     ' | '.join(f'{v:g}' for v in fr))
        lines.append('')

    g = df[df.function == 'Rotated Ellipsoid']
    lines.append('== Rotated Ellipsoid: kleinster-groesster Wert der '
                 'Evaluierungen ueber 5 Seeds ==')
    for c in CFG:
        h = g[g.cfg == c].groupby('s0').evals
        lines.append(f'{NAME[c]} | ' + ' | '.join(
            f'{fmt_k(lo)}-{fmt_k(hi)}' for lo, hi in
            zip(h.min().loc[S0], h.max().loc[S0])))
    lines.append('')

    g = df[(df.function == 'Rosenbrock') & (df.success == 0)]
    lines.append(f'== Rosenbrock: f_best der {len(g)} nicht erfolgreichen '
                 f'Laeufe: {g.f_best.min():.3f} bis {g.f_best.max():.3f} ==')
    g = df[df.function == 'Rosenbrock'].groupby('cfg').success
    lines.append('Erfolge ueber alle s0: ' + ', '.join(
        f'{c} {int(g.sum()[c])}/{g.size()[c]}' for c in CFG))
    lines.append('')

    lines.append('== Rastrigin: Median f (Minimum-Maximum) ==')
    g = df[df.function == 'Rastrigin']
    for c in CFG:
        h = g[g.cfg == c].groupby('s0').f_best.agg(
            ['min', 'median', 'max']).loc[S0]
        lines.append(f'{NAME[c]} | ' + ' | '.join(
            f'{m:.0f} ({a:.0f}-{b:.0f})' for a, m, b in h.to_numpy()))
    lines.append(f'  Erfolge gesamt: {int(g.success.sum())}/{len(g)}')
    lines.append('')

    lines.append('== DLR Standard, Seed 0: Rang in den ersten 10000 '
                 'Evaluierungen (Mittel / Maximum) ==')
    for f in TRACE_FUNCS:
        cells = []
        for v in S0:
            e = trace(f, v)
            e = e[e.evals <= 10000]['rank']
            cells.append(f'{e.mean():.2f} / {e.max()}')
        lines.append(f'{f} | ' + ' | '.join(cells))
    return lines


def x_axis(ax):
    ax.set_xscale('log')
    ax.set_xticks(S0, S0_TXT)
    ax.minorticks_off()
    ax.set_xlabel('σ₀ / Breite des Suchbereichs')


def plot_sigma0(s, title):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    span = 12                 # same log range everywhere: slopes comparable
    for ax, f in zip(axes.flat, SMOOTH):
        vals = np.concatenate([get(s, f, c).evals for c in CFG])
        mid = np.sqrt(np.nanmin(vals) * np.nanmax(vals))
        for c in CFG:
            col, ls, mk = STYLE[c]
            ax.plot(S0, get(s, f, c).evals, color=col, ls=ls, marker=mk,
                    ms=5, label=NAME[c])
        log_axis(ax, 'y', mid / span ** 0.5, mid * span ** 0.5)
        ax.set_title(f, loc='left')
        x_axis(ax)
    ax = axes.flat[6]
    for c in CFG:
        col, ls, mk = STYLE[c]
        ax.plot(S0, get(s, 'Rosenbrock', c).k, color=col, ls=ls, marker=mk,
                ms=5)
    ax.set_ylim(0, 10.5)
    ax.set_yticks(range(0, 11, 2))
    ax.set_title('Rosenbrock: Erfolge von 10', loc='left')
    x_axis(ax)
    ax = axes.flat[7]
    for c in CFG:
        col, ls, mk = STYLE[c]
        ax.plot(S0, get(s, 'Rastrigin', c).f_med, color=col, ls=ls,
                marker=mk, ms=5)
    ax.set_ylim(0, 1000)
    ax.set_title('Rastrigin: Median von f am Ende', loc='left')
    x_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel('Evaluierungen bis f < 1e-8')
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper left', bbox_to_anchor=(0.005, 0.96),
               ncol=3, fontsize=9)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, color=INK)
    fig.text(0.01, 0.008, 'Median erfolgreicher Läufe (5 Seeds, Rosenbrock '
             '10), λ = 17, n = 100, DLR mit adaptivem Intervall. In allen '
             'Evaluierungs-Panels umfasst die y-Achse denselben Faktor 12. '
             'σ₀ = 0,3 aus Stufe A.', fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.025, 1, 0.92))
    fig.savefig(PLOTS / 'sigma0.png')
    plt.close(fig)


def plot_rank(title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cols = {0.001: BLUE, 0.3: CMA_GRAY, 3.0: ORANGE}
    for ax, f in zip(axes, TRACE_FUNCS):
        for s0, col in cols.items():
            t = trace(f, s0)
            txt = f'{s0:g}'.replace('.', ',')
            ax.plot(t.evals, t['rank'], color=col, lw=1.5,
                    drawstyle='steps-post', label=f'σ₀ = {txt} × Breite')
        ax.set_title(f, loc='left')
        ax.set_xlabel('Evaluierungen')
        ax.set_ylim(0, None)
        ax.set_xlim(0, None)
        ax.xaxis.set_major_formatter(
            lambda v, _: f'{v / 1e3:g}k' if v else '0')
        ax.legend(fontsize=8, loc='upper left')
    axes[0].set_ylabel('Rang r (DLR Standard, Seed 0)')
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PLOTS / 'rank.png')
    plt.close(fig)


TITLES = {
    'sigma0': 'Stufe C: σ₀ ändert die Evaluierungen wenig, am meisten bei '
              'DLR auf dem Rotated Ellipsoid; auf Rastrigin enden zu kleine '
              'σ₀ bei viel größerem f',
    'rank': 'Stufe C: Auch ein extremes σ₀ löst am Anfang keinen Ranganstieg '
            'aus; der Rang wächst erst später',
    }


def main():
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    df = combined()
    s = summarize(df, ('function', 'cfg', 's0'))
    s.to_csv(CSV / 'C' / 'C_summary.csv', index=False)
    lines = table(df, s)
    (OUT / 'C_table.txt').write_text('\n'.join(lines) + '\n',
                                     encoding='utf-8')
    print('\n'.join(lines))
    plot_sigma0(s, TITLES['sigma0'])
    plot_rank(TITLES['rank'])


if __name__ == '__main__':
    main()
