"""Stage A analysis (rank ladder, PLAN.md stage A).

Outputs (results/A/, CSV in csv_data/results/A/):
    A_summary.csv     per (label, function): k/N, median evals, ERT, time,
                      mean rank, mean interval
    A_table.txt       ladder table, attribution factors, interval factors,
                      Rastrigin
    r_star.json       best fixed rank per function (adaptive interval),
                      read by study.py for stages B and E
    plots/ladder.png, plots/fixed_rank.png, plots/traces_default.png

Usage (from studies/parameter_study): python analysis/analyze_A.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CMA_GRAY, CSV, COLOR_AUTO, COLOR_INT1, FUNC_COLOR,
                    FUNC_ORDER, INK, MUTED, RESULTS, SMOOTH, bounds, fmt_k,
                    load, log_axis, plt, style, summarize)
import numpy as np
import pandas as pd

OUT = RESULTS / 'A'
PLOTS = OUT / 'plots'
FIXED = [1, 2, 5, 10, 25, 50]
N = 100
TIE = 1.03          # ranks within 3 % of the best count as a tie
EFFECT = 1.15       # PLAN.md, section 3


def pick(s, func, rank, interval):
    m = s[(s.function == func) & (s['rank'] == rank) &
          (s.interval == interval)]
    return m.iloc[0] if len(m) else None


def best_fixed(s, func, interval):
    """Best fixed rank: most successes, then fewest median evaluations;
    ties (within TIE) go to the smaller rank."""
    cand = [(r, pick(s, func, f'r={r}', interval)) for r in FIXED]
    cand = [(r, row) for r, row in cand if row is not None and row.k > 0]
    if not cand:
        return None, None
    kmax = max(row.k for _, row in cand)
    cand = [(r, row) for r, row in cand if row.k == kmax]
    best = min(row.evals for _, row in cand)
    for r, row in sorted(cand, key=lambda c: c[0]):
        if row.evals <= TIE * best:
            return r, row


def cell(row):
    if row is None:
        return '-'
    txt = fmt_k(row.evals)
    return txt if row.k == row.N else f'{txt} [{row.k}/{row.N}]'


def ratio(a, b):
    if a is None or b is None or not (np.isfinite(a.evals)
                                      and np.isfinite(b.evals)):
        return np.nan
    return a.evals / b.evals


def tables(s):
    lines = ['Stufe A, n = 100, lambda = 17, s0 = 0.3. Evaluierungen bis '
             'f < 1e-8 (Median erfolgreicher Laeufe), [k/N] wenn nicht alle '
             'erfolgreich.', '']
    r_star = {}
    for interval, name in (('auto', 'adaptives Intervall'),
                           ('1', 'Intervall 1')):
        lines.append(f'== DLR mit {name}; CMA-ES korr. immer Intervall 1 ==')
        lines.append('Funktion | CMA-ES | voller Rang | bester fester Rang '
                     '| adaptiver Rang (tol 0.01)')
        fac = []
        for f in SMOOTH:
            c = pick(s, f, 'cma', '1')
            full = pick(s, f, 'full', interval)
            r, best = best_fixed(s, f, interval)
            ad = pick(s, f, 'adaptive', interval)
            if interval == 'auto' and r is not None:
                r_star[f] = r
            lines.append(f'{f} | {cell(c)} | {cell(full)} | '
                         f'{cell(best)} (r={r}) | {cell(ad)}')
            fac.append(f'{f} | {ratio(full, c):.2f} | {ratio(best, full):.2f}'
                       f' | {ratio(ad, best):.2f}')
        lines += ['', 'Faktoren: voller Rang / CMA-ES | bester fester / voller '
                  'Rang | adaptiv / bester fester', *fac, '']

    lines.append('== Faktor adaptives Intervall / Intervall 1 (gleiche '
                 'Rangkonfiguration), in Klammern mittleres Intervall ==')
    ranks = ['full'] + [f'r={r}' for r in FIXED] + ['adaptive']
    lines.append('Funktion | ' + ' | '.join(ranks))
    for f in SMOOTH:
        row = []
        for rk in ranks:
            a, b = pick(s, f, rk, 'auto'), pick(s, f, rk, '1')
            q = ratio(a, b)
            row.append('-' if not np.isfinite(q)
                       else f'{q:.2f} ({a.mint:.1f})')
        lines.append(f'{f} | ' + ' | '.join(row))

    lines += ['', '== Mittlerer Rang des adaptiven Rangs (auto / Intervall 1) ==']
    for f in FUNC_ORDER:
        a, b = pick(s, f, 'adaptive', 'auto'), pick(s, f, 'adaptive', '1')
        txt = [f'{x.mrank:.1f}' if x is not None else '-' for x in (a, b)]
        lines.append(f'{f}: {txt[0]} / {txt[1]}')

    lines += ['', '== Rastrigin: Erfolge, Median f ==']
    for rk, iv, name in (('cma', '1', 'CMA-ES korr.'),
                         ('full', 'auto', 'DLR voller Rang, auto'),
                         ('full', '1', 'DLR voller Rang, Intervall 1'),
                         ('adaptive', 'auto', 'DLR Standard'),
                         ('adaptive', '1', 'DLR adaptiv, Intervall 1')):
        row = pick(s, 'Rastrigin', rk, iv)
        if row is not None:
            lines.append(f'{name}: {row.k}/{row.N}, f = {row.f_med:.1f}')

    lines += ['', '== Abbruchgruende ohne Erfolg ==']
    return lines, r_star


def plot_ladder(df, s, r_star, title):
    """One panel per function: CMA-ES, full, best fixed, adaptive; DLR with
    adaptive interval (blue) and interval 1 (orange); dots = seeds."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    cats = ['CMA-ES\nkorr.', 'voller\nRang', 'bester fester\nRang r={r}',
            'adaptiver\nRang']
    for ax, f in zip(axes.flat, SMOOTH):
        r = r_star.get(f)
        specs = [(0, 'cma', '1', CMA_GRAY, 0)]
        for x, rk in ((1, 'full'), (2, f'r={r}'), (3, 'adaptive')):
            specs += [(x, rk, 'auto', COLOR_AUTO, -0.15),
                      (x, rk, '1', COLOR_INT1, 0.15)]
        vals = []
        for x, rk, iv, col, dx in specs:
            g = df[(df.function == f) & (df['rank'] == rk) &
                   (df.interval == iv)]
            ok = g[g.success == 1]
            vals += list(ok.evals)
            ax.scatter(np.full(len(ok), x + dx), ok.evals, s=12, color=col,
                       alpha=0.45, linewidths=0, zorder=2)
            row = pick(s, f, rk, iv)
            if row is None or row.k == 0:
                continue
            ax.hlines(row.evals, x + dx - 0.12, x + dx + 0.12, color=col,
                      lw=2.5, zorder=3)
            if row.k < row.N:
                ax.annotate(f'{row.k}/{row.N}', (x + dx, row.evals),
                            xytext=(0, 6), textcoords='offset points',
                            ha='center', fontsize=7, color=MUTED)
        lo, hi = bounds(vals, 1.3)
        log_axis(ax, 'y', lo, hi)
        ax.set_xticks(range(4), [c.format(r=r) for c in cats], fontsize=7.5)
        ax.set_xlim(-0.5, 3.5)
        ax.grid(axis='x', visible=False)
        ax.set_title(f, loc='left')
    axes[0, 0].set_ylabel('Evaluierungen bis f < 1e-8')
    axes[1, 0].set_ylabel('Evaluierungen bis f < 1e-8')
    handles = [plt.Line2D([], [], color=CMA_GRAY, lw=2.5,
                          label='CMA-ES korr. (Intervall 1)'),
               plt.Line2D([], [], color=COLOR_AUTO, lw=2.5,
                          label='DLR, adaptives Intervall (Standard)'),
               plt.Line2D([], [], color=COLOR_INT1, lw=2.5,
                          label='DLR, Intervall 1')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.005, 0.95),
               ncol=3, fontsize=8.5)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.text(0.01, 0.005, 'Strich: Median erfolgreicher Läufe, Punkte: '
             'einzelne Seeds (5, Rosenbrock 10). k/N: nicht alle Läufe '
             'erfolgreich. Jedes Panel hat eine eigene y-Achse.',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.91))
    fig.savefig(PLOTS / 'ladder.png')
    plt.close(fig)


def plot_fixed_rank(s, funcs, title):
    """Evaluations over fixed rank, one panel per function; adaptive rank as
    horizontal line, CMA-ES as gray dotted line."""
    xs = FIXED + [N]
    fig, axes = plt.subplots(1, len(funcs), figsize=(3.3 * len(funcs), 3.6),
                             squeeze=False)
    for ax, f in zip(axes[0], funcs):
        vals = []
        for iv, col, ls, name in (('auto', COLOR_AUTO, '-', 'adaptives Int.'),
                                  ('1', COLOR_INT1, '--', 'Intervall 1')):
            ys = []
            for r in xs:
                row = pick(s, f, 'full' if r == N else f'r={r}', iv)
                ys.append(row.evals if row is not None and row.k else np.nan)
            vals += ys
            ax.plot(xs, ys, ls=ls, color=col, marker='o', ms=4.5,
                    label=f'fester Rang, {name}')
            ad = pick(s, f, 'adaptive', iv)
            if ad is not None and ad.k:
                vals.append(ad.evals)
                ax.axhline(ad.evals, color=col, lw=1.2, ls=':',
                           label=f'adaptiver Rang, {name}')
        c = pick(s, f, 'cma', '1')
        if c is not None and c.k:
            vals.append(c.evals)
            ax.axhline(c.evals, color=CMA_GRAY, lw=1.2, ls='-.',
                       label='CMA-ES korr.')
        log_axis(ax, 'x', 0.8, 130)
        ax.set_xticks(xs, [str(x) if x < N else 'n' for x in xs])
        lo, hi = bounds(vals, 1.3)
        log_axis(ax, 'y', lo, hi)
        ax.set_title(f, loc='left')
        ax.set_xlabel('fester Rang r')
    axes[0, 0].set_ylabel('Evaluierungen bis f < 1e-8')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, fontsize=8)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.92))
    fig.savefig(PLOTS / 'fixed_rank.png')
    plt.close(fig)


def plot_traces(title):
    """Rank and update interval of the default configuration (seed 0) over
    evaluations; one column per function, rank on top, interval below."""
    label = 'DLR__lam-17__s0-0p3__adaptive__tol-0p01__int-auto'
    # Sphere stays at rank 1 and interval 1 throughout: panel would be empty
    funcs = [f for f in FUNC_ORDER if f != 'Sphere'
             and (CSV / 'traces' / 'A' /
                 f'{f.replace(" ", "_")}__{label}__s0.csv').exists()]
    fig, axes = plt.subplots(2, len(funcs), figsize=(2.2 * len(funcs), 4.6),
                             sharex='col', squeeze=False)
    for j, f in enumerate(funcs):
        t = pd.read_csv(CSV / 'traces' / 'A' /
                        f'{f.replace(" ", "_")}__{label}__s0.csv')
        col = FUNC_COLOR[f]
        axes[0, j].plot(t.evals, t['rank'], color=col, lw=1.5)
        axes[1, j].step(t.evals, t.interval, color=col, lw=1.5, where='post')
        axes[0, j].set_title(f, loc='left', fontsize=9)
        axes[1, j].set_xlabel('Evaluierungen')
        hi = t.evals.max()
        axes[1, j].set_xticks([0, hi / 2, hi],
                              ['0', fmt_k(hi / 2), fmt_k(hi)], fontsize=7)
        axes[0, j].set_ylim(0, max(5, t['rank'].max() * 1.15))
        axes[1, j].set_ylim(0, max(3, t.interval.max() + 1))
    axes[0, 0].set_ylabel('Rang')
    axes[1, 0].set_ylabel('Update-Intervall')
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(PLOTS / 'traces_default.png')
    plt.close(fig)


# Plot titles state the finding; set after looking at the data
TITLES = {
    'ladder': ('Voller Rang mit Intervall 1 braucht 0,7-1,0x so viel wie '
               'CMA-ES (Rotated Ellipsoid 3,5x); das adaptive Intervall '
               'kostet bis Faktor 4,8'),
    'fixed_rank': ('Das adaptive Intervall macht hohe Ränge teuer; mit '
                   'Intervall 1 helfen hohe Ränge auf Rotated Ellipsoid und '
                   'Rosenbrock'),
    'traces': ('Der Rang wächst auf dem Ellipsoid bis 36 und bei Rosenbrock im '
               'lokalen Minimum bis 18 (Standardeinstellung, Seed 0)'),
    }
FIXED_RANK_FUNCS = ['Bent-Cigar', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid',
                    'Rosenbrock']


def main():
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    df = load('A')
    s = summarize(df).merge(
        df[['label', 'rank', 'interval']].drop_duplicates(), on='label')
    s.to_csv(CSV / 'A' / 'A_summary.csv', index=False)

    lines, r_star = tables(s)
    fails = df[df.success == 0].groupby(['function', 'stop']).size()
    lines += [f'{f}: {stop} x{k}' for (f, stop), k in fails.items()]
    (OUT / 'A_table.txt').write_text('\n'.join(lines) + '\n',
                                     encoding='utf-8')
    (OUT / 'r_star.json').write_text(json.dumps(r_star, indent=1),
                                     encoding='utf-8')
    print('\n'.join(lines))
    print('\nr* =', r_star)

    plot_ladder(df, s, r_star, TITLES['ladder'])
    plot_fixed_rank(s, FIXED_RANK_FUNCS, TITLES['fixed_rank'])
    plot_traces(TITLES['traces'])


if __name__ == '__main__':
    main()
