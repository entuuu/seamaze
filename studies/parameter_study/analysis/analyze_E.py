"""Stage E analysis (update interval, PLAN.md stage E).

Combines stage E (fixed intervals 2, 5, 10; CMA-ES with the library default
interval) with the lambda = 17 runs of stage A (interval 1 and adaptive).
Times only from the sequential timing stage E_timing (seed 0, 1 process).

Outputs (results/E/, CSV in csv_data/results/E/):
    E_summary.csv   per (function, configuration, interval)
    E_table.txt     evaluations, successes, factor interval k / interval 1,
                    mean rank and interval; Rastrigin median f
    plots/interval.png  evaluations over the interval, one panel per function
    plots/rank.png      rank over evaluations, DLR adaptive (seed 0),
                        interval 1, auto and 10
    plots/tradeoff.png  evaluations over wall time (E_timing), one point
                        per interval

Usage (from studies/parameter_study): python analysis/analyze_E.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (AQUA, BLUE, CMA_GRAY, CSV, INK, MUTED, ORANGE, RESULTS,
                    SMOOTH, fmt_k, load, log_axis, parse_label, plt, style,
                    summarize)
import numpy as np
import pandas as pd

OUT = RESULTS / 'E'
PLOTS = OUT / 'plots'
IVS = ['1', '2', '5', '10']
TIMING_FUNCS = ['Ellipsoid', 'Rotated Ellipsoid', 'Bent-Cigar']
CFG = ['cma', 'full', 'r*', 'adaptive']
NAME = {'cma': 'CMA-ES korr.', 'full': 'DLR voller Rang',
        'r*': 'DLR fester Rang r*', 'adaptive': 'DLR adaptiver Rang'}
STYLE = {'cma': (CMA_GRAY, '-.', 'o'), 'full': (BLUE, '-', 's'),
         'r*': (AQUA, '-', 'D'), 'adaptive': (ORANGE, '-', '^')}


def _clean(df):
    return df.loc[:, ~df.columns.duplicated()]


def combined():
    a, e = _clean(load('A')), _clean(load('E'))
    r_star = json.loads((RESULTS / 'A' / 'r_star.json').read_text())
    df = pd.concat([a[a.lam == 17], e], ignore_index=True)
    is_rstar = df.apply(
        lambda r: r['rank'] == f"r={r_star.get(r.function)}", axis=1)
    keep = (df['rank'].isin(['cma', 'full']) | is_rstar |
            ((df['rank'] == 'adaptive') & (df.tol == 0.01)))
    df = df[keep].copy()
    df['cfg'] = df['rank'].where(~is_rstar[keep], 'r*')
    n = df.groupby(['function', 'cfg', 'interval']).size()
    want = [10 if f == 'Rosenbrock' else 5
            for f in n.index.get_level_values(0)]
    assert (n.to_numpy() == want).all()
    return df, r_star


def get(s, f, c, iv):
    m = s[(s.function == f) & (s.cfg == c) & (s.interval == iv)]
    return m.iloc[0] if len(m) else None


def txt(row):
    if row is None:
        return '-'
    return fmt_k(row.evals) + (f' [{row.k}/{row.N}]' if row.k < row.N else '')


def table(s, r_star):
    lines = ['Stufe E, n = 100, lambda = 17, s0 = 0.3. Intervall 1 und auto '
             'aus Stufe A. auto: DLR rangabhaengig, CMA-ES korr. '
             'Bibliotheksstandard 6.',
             'Evaluierungen bis f < 1e-8 (Median erfolgreicher Laeufe), '
             '[k/N] wenn nicht alle erfolgreich. Faktor = Intervall k / '
             'Intervall 1.', '']
    for f in SMOOTH:
        lines.append(f'== {f} (r* = {r_star[f]}) ==')
        lines.append('Konfiguration | ' + ' | '.join(
            f'int={k}' for k in IVS + ['auto']))
        for c in CFG:
            lines.append(f'{NAME[c]} | ' + ' | '.join(
                txt(get(s, f, c, k)) for k in IVS + ['auto']))
        for c in CFG:
            base = get(s, f, c, '1').evals
            lines.append(f'  Faktor {c} | ' + ' | '.join(
                f'{get(s, f, c, k).evals / base:.2f}'
                for k in IVS[1:] + ['auto']))
        for c in ('adaptive', 'r*'):
            lines.append(f'  {c}: mittleres Intervall bei auto | '
                         f'{get(s, f, c, "auto").mint:.2f}')
        lines.append('  adaptiv: mittlerer Rang | ' + ' | '.join(
            f'{get(s, f, "adaptive", k).mrank:.1f}' for k in IVS + ['auto']))
        lines.append('')
    lines.append('== Rastrigin: Median f (Erfolge 0) ==')
    for c in ('cma', 'adaptive'):
        lines.append(f'{NAME[c]} | ' + ' | '.join(
            f'{get(s, "Rastrigin", c, k).f_med:.0f}'
            for k in IVS + ['auto']))
    lines.append('  adaptiv: mittlerer Rang | ' + ' | '.join(
        f'{get(s, "Rastrigin", "adaptive", k).mrank:.1f}'
        for k in IVS + ['auto']))
    return lines


def plot_interval(s, title):
    funcs = [f for f in SMOOTH if f != 'Sphere']
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    xs = [1, 2, 5, 10]
    for ax, f in zip(axes.flat, funcs):
        for c in CFG:
            col, ls, mk = STYLE[c]
            ev = [get(s, f, c, k).evals for k in IVS]
            ax.plot(xs, ev, color=col, ls=ls, marker=mk, ms=5,
                    label=NAME[c])
            a = get(s, f, c, 'auto')
            ax.plot([18], [a.evals], color=col, marker=mk, ms=7, ls='none',
                    mfc='white', mew=1.6)
        vals = [get(s, f, c, k).evals for c in CFG for k in IVS + ['auto']]
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        log_axis(ax, 'y', lo / 1.4, hi * 1.4)
        ax.set_xscale('log')
        ax.set_xticks([1, 2, 5, 10, 18], ['1', '2', '5', '10', 'auto'])
        ax.minorticks_off()
        ax.set_xlim(0.8, 24)
        ax.axvline(13.5, color=MUTED, lw=0.6, ls=':')
        ax.set_title(f, loc='left')
        ax.set_xlabel('Update-Intervall (Generationen)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Evaluierungen bis f < 1e-8')
    h, lab = axes[0, 0].get_legend_handles_labels()
    leg = axes.flat[-1]
    leg.axis('off')
    leg.legend(h, lab, loc='center left', fontsize=9)
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.text(0.01, 0.008, 'Median erfolgreicher Läufe (5 Seeds, Rosenbrock '
             '10), λ = 17, n = 100. Offene Marker: auto (DLR rangabhängig, '
             'CMA-ES korr. Bibliotheksstandard 6). Sphere ohne Panel: alle '
             'Werte 11,7k–12,3k.\nIn übersprungenen Generationen entfällt '
             'das Kovarianz-Update ganz, in CMA-ES korr. und DLR gleich.',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(PLOTS / 'interval.png')
    plt.close(fig)


def trace(func, iv):
    group = 'E' if iv in ('2', '5', '10') else 'A'
    lab = f'DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int={iv}'
    name = (lab.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))
    return pd.read_csv(CSV / 'traces' / group /
                       f"{func.replace(' ', '_')}__{name}__s0.csv")


def plot_rank(title):
    funcs = ['Ellipsoid', 'Rotated Ellipsoid', 'Rosenbrock']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    cols = {'1': BLUE, 'auto': CMA_GRAY, '10': ORANGE}
    for ax, f in zip(axes, funcs):
        for iv, col in cols.items():
            t = trace(f, iv)
            ax.plot(t.evals, t['rank'], color=col, lw=1.4,
                    drawstyle='steps-post', label=f'Intervall {iv}')
        ax.set_title(f, loc='left')
        ax.set_xlabel('Evaluierungen')
        ax.set_ylim(0, None)
        ax.set_xlim(0, None)
        ax.xaxis.set_major_formatter(
            lambda v, _: f'{v / 1e3:g}k' if v else '0')
        ax.legend(fontsize=8, loc='upper left')
    axes[0].set_ylabel('Rang r (DLR adaptiv, Seed 0)')
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(PLOTS / 'rank.png')
    plt.close(fig)


def timing(r_star):
    """Sequential timing runs (seed 0, 1 process), E_timing."""
    t = pd.read_csv(CSV / 'E_timing' / 'E_timing.csv')
    meta = pd.DataFrame([parse_label(lab) for lab in t.label])
    t = pd.concat([t.reset_index(drop=True), meta], axis=1)
    t = t.loc[:, ~t.columns.duplicated()]
    is_rstar = t.apply(
        lambda r: r['rank'] == f"r={r_star.get(r.function)}", axis=1)
    t['cfg'] = t['rank'].where(~is_rstar, 'r*')
    assert len(t) == 60 and t.success.all()
    return t


def timing_table(t):
    lines = ['', '== Zeitmessung E_timing: Seed 0, 1 Prozess, nacheinander. '
             'Wandzeit [s] / ms pro Iteration / Evaluierungen ==']
    for f in TIMING_FUNCS:
        lines.append(f'-- {f} --')
        lines.append('Konfiguration | ' + ' | '.join(
            f'int={k}' for k in IVS + ['auto']))
        for c in CFG:
            g = t[(t.function == f) & (t.cfg == c)].set_index('interval')
            lines.append(f'{NAME[c]} | ' + ' | '.join(
                f'{g.wall_time[k]:.1f} / {g.time_per_iter_ms[k]:.2f} / '
                f'{fmt_k(g.evals[k])}' for k in IVS + ['auto']))
    return lines


def plot_tradeoff(t, title):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    mk_iv = {'1': 'o', '2': 's', '5': 'D', '10': 'v', 'auto': '*'}
    for ax, f in zip(axes, TIMING_FUNCS):
        for c in CFG:
            col = STYLE[c][0]
            g = t[(t.function == f) & (t.cfg == c)].set_index(
                'interval').loc[IVS]
            ax.plot(g.wall_time, g.evals, color=col, lw=1.2,
                    ls=STYLE[c][1], label=NAME[c])
            for k in IVS + ['auto']:
                r = t[(t.function == f) & (t.cfg == c) &
                      (t.interval == k)].iloc[0]
                ax.plot(r.wall_time, r.evals, color=col, marker=mk_iv[k],
                        ms=9 if k == 'auto' else 5, ls='none',
                        mfc='white' if k == 'auto' else col, mew=1.4)
        g = t[t.function == f]
        log_axis(ax, 'x', g.wall_time.min() / 1.3, g.wall_time.max() * 1.3)
        log_axis(ax, 'y', g.evals.min() / 1.3, g.evals.max() * 1.3)
        ax.set_title(f, loc='left')
        ax.set_xlabel('Wandzeit [s] (1 Prozess, Seed 0)')
    axes[0].set_ylabel('Evaluierungen bis f < 1e-8')
    h, lab = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=MUTED, marker=mk_iv[k], ls='none',
                 ms=9 if k == 'auto' else 5,
                 mfc='white' if k == 'auto' else MUTED)
          for k in IVS + ['auto']]
    lab += [f'Intervall {k}' for k in IVS] + ['auto (CMA-ES: 6)']
    fig.legend(h, lab, loc='lower center', ncol=9, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(PLOTS / 'tradeoff.png')
    plt.close(fig)


TITLES = {
    'tradeoff': 'Stufe E: Auf dem Ellipsoid kostet der adaptive Rang die '
                'meiste Zeit; das automatische Intervall spart beim vollen '
                'Rang nur auf dem Rotated Ellipsoid deutlich Zeit',
    'interval': 'Stufe E: Seltene Updates kosten CMA-ES und DLR fast gleich '
                'viel; nur auf dem Rotated Ellipsoid ist DLR unempfindlicher',
    'rank': 'Stufe E: Mit größerem Intervall bleibt der adaptive Rang '
            'kleiner',
    }


def main():
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    df, r_star = combined()
    s = summarize(df, ('function', 'cfg', 'interval'))
    (CSV / 'E').mkdir(parents=True, exist_ok=True)
    s.to_csv(CSV / 'E' / 'E_summary.csv', index=False)
    lines = table(s, r_star)
    t = timing(r_star)
    lines += timing_table(t)
    (OUT / 'E_table.txt').write_text('\n'.join(lines) + '\n',
                                     encoding='utf-8')
    print('\n'.join(lines))
    plot_interval(s, TITLES['interval'])
    plot_rank(TITLES['rank'])
    plot_tradeoff(t, TITLES['tradeoff'])


if __name__ == '__main__':
    main()
