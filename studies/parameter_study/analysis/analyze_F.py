"""Stage F analysis: scaling over the dimension (PLAN_SKALIERUNG.md,
section 4).

Questions:
    F1  How does the cost per iteration grow with n and r? Break-even n
        between CMA-ES and DLR?
    F2  How much faster is DLR to the target at n = 300, and does the rank
        stay small?
    F3  How large is the advantage at n = 1000 (CMA-ES extrapolated)?

Inputs: csv_data/results/{F1,F2,F3}/, F1_drift.csv,
        csv_data/results/traces/F2/ (DLR Standard, Ellipsoid).
Outputs (results/F/; summary CSVs in csv_data/results/F/):
    F_table.txt             all tables below
    plots/iter_cost.png     F1: ms per iteration over n, log-log
    plots/time_n300.png     F2: wall time and evaluations per function
    plots/rank_n300.png     F2: rank and ms per iteration, DLR Standard,
                            Ellipsoid
    plots/total_cost.png    T(t_f) = E t_f + W, ratio DLR / CMA-ES over t_f

Cost per iteration in F1 is the MEAN over the measured iterations (after 30
warm-up iterations); the median misses the update iterations whenever the
update interval is > 1. Wall times in F2/F3 were measured with 5 parallel
processes; the ratios are comparable, absolute times only roughly.

Usage (from studies/parameter_study): python analysis/analyze_F.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CMA_GRAY, CSV, FUNC_COLOR, FUNC_MARKER, INK, MUTED,
                    ORANGE, RESULTS, fmt_k, load, plt, style)
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

OUT = RESULTS / 'F'
PLOTS = OUT / 'plots'
OUT_CSV = CSV / 'F'
DIMS = [100, 300, 1000, 3000]
F2_FUNCS = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid',
            'Rotated Ellipsoid']
F3_FUNCS = ['Sphere', 'Bent-Cigar', 'Discus']

# F1 configurations: key -> (name, color, line style)
# Fixed ranks: ordinal one-hue ramp (validated, steps 250/400/500/600/700)
F1_CFG = {
    'cma1': ('CMA-ES, Intervall 1', CMA_GRAY, '-'),
    'cmaauto': ('CMA-ES, Standardintervall', CMA_GRAY, '--'),
    'r=1': ('DLR r = 1', '#84b9f3', '-'),
    'r=5': ('DLR r = 5', '#338ced', '-'),
    'r=20': ('DLR r = 20', '#2370cd', '-'),
    'r=50': ('DLR r = 50', '#1757ac', '-'),
    'full': ('DLR voller Rang', '#0e3d7e', '-'),
    'adaptive': ('DLR Standard (adaptiv)', ORANGE, '-'),
    }
DLR_KEYS = ['r=1', 'r=5', 'r=20', 'r=50', 'full', 'adaptive']


def cfg_key(row):
    if row['solver'].startswith('CMA'):
        return 'cma1' if row['interval'] == '1' else 'cmaauto'
    return row['rank']


def _load(stage):
    d = load(stage)
    return d.loc[:, ~d.columns.duplicated()]


# %% F1: cost per iteration

def f1_summary():
    d = _load('F1')
    d['cfg'] = d.apply(cfg_key, axis=1)
    return d.pivot_table(index='cfg', columns='n', values='iter_ms_mean')


def slope(ms, key):
    """Exponent of a straight line through the points n >= 300 (log-log)."""
    s = ms.loc[key].dropna()
    s = s[s.index >= 300]
    if len(s) < 2:
        return np.nan
    return float(np.polyfit(np.log(s.index.values), np.log(s.values), 1)[0])


def break_even(ms, a, b):
    """Smallest n at which b becomes cheaper than a per iteration, by
    log-log interpolation between neighbouring measured n. Returns a text."""
    s = ms.loc[[a, b]].dropna(axis=1)
    ns = list(s.columns)
    diff = np.log(s.loc[a].values) - np.log(s.loc[b].values)   # > 0: b cheaper
    if diff[0] > 0:
        return f'< {ns[0]} (schon bei {ns[0]} billiger)'
    for i in range(1, len(ns)):
        if diff[i] > 0 >= diff[i - 1]:
            x0, x1 = np.log(ns[i - 1]), np.log(ns[i])
            t = -diff[i - 1] / (diff[i] - diff[i - 1])
            return f'~{np.exp(x0 + t * (x1 - x0)):.0f}'
    return f'> {ns[-1]} (nie billiger)'


def f1_table(ms, drift):
    lines = ['F1: Zeit pro Iteration (ms, Mittelwert nach 30 Aufwärm-'
             'Iterationen), Sphere, Seed 0, ein Prozess', '']
    head = f'  {"Konfiguration":28s}' + ''.join(f'{"n=" + str(n):>11s}'
                                                 for n in DIMS)
    lines.append(head + f'{"Steigung":>11s}')
    for key, (name, _, _) in F1_CFG.items():
        row = f'  {name:28s}'
        for n in DIMS:
            v = ms.loc[key].get(n, np.nan)
            row += f'{v:11.2f}' if np.isfinite(v) else f'{"-":>11s}'
        lines.append(row + f'{slope(ms, key):11.2f}')
    lines += ['', '  Steigung: Exponent einer Geraden durch die Punkte '
              'n >= 300 (log-log).', '',
              'Break-even: ab welchem n DLR pro Iteration billiger ist als '
              'CMA-ES (log-log interpoliert)',
              f'  {"DLR":28s}{"vs. Intervall 1":>34s}'
              f'{"vs. Standardintervall":>30s}']
    for key in DLR_KEYS:
        lines.append(f'  {F1_CFG[key][0]:28s}'
                     f'{break_even(ms, "cma1", key):>34s}'
                     f'{break_even(ms, "cmaauto", key):>30s}')
    first = ms.loc['cma1', 300]
    lines += ['', f'Drift: CMA-ES Intervall 1, n = 300: {first:.2f} ms am '
              f'Anfang, {drift:.2f} ms nach F2/F3 '
              f'({drift / first:.3f}x).', '']
    return lines


def plot_f1(ms, title):
    style()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for key, (name, color, ls) in F1_CFG.items():
        s = ms.loc[key].dropna()
        ax.plot(s.index, s.values, ls, color=color, marker='o',
                markersize=4, label=name)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(FixedLocator(DIMS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(n) for n in DIMS])
    yt = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f'{t:g}'.replace('.', ',') for t in yt])
    ax.set_ylim(0.4, 12000)
    ax.set_xlabel('Dimension n', color=MUTED)
    ax.set_ylabel('ms pro Iteration (Mittelwert)')
    ax.legend(loc='upper left', fontsize=8, ncol=2)
    ax.set_title(title, loc='left')
    fig.text(0.01, 0.01, 'Sphere, Seed 0, ein Prozess, 1 BLAS-Thread, '
             'Ryzen 5 2600; 300 gemessene Iterationen (CMA-ES bei n = 1000:\n'
             '100, bei n = 3000: 10; Standardintervall: ganze Intervalle).',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(PLOTS / 'iter_cost.png')
    plt.close(fig)


# %% F2: time to target at n = 300

F2_CFG = {'cma': ('CMA-ES, Intervall 1', CMA_GRAY, 'o'),
          'adaptive': ('DLR Standard', ORANGE, 's'),
          'r=1': ('DLR r = 1', '#338ced', 'D')}


def f2_data():
    d = _load('F2')
    d['cfg'] = d['rank']
    return d


def f2_summary(d):
    rows = []
    for (f, c), g in d.groupby(['function', 'cfg']):
        ok = g[g.success == 1]
        rows.append({'function': f, 'cfg': c, 'k': int(g.success.sum()),
                     'N': len(g), 'evals': ok.evals.median(),
                     'iters': ok.iterations.median(),
                     'time': ok.wall_time.median(),
                     'ms_iter': ok.time_per_iter_ms.median(),
                     'mrank': g.mean_rank.median(),
                     'maxrank': int(g.max_rank.max())})
    s = pd.DataFrame(rows)
    cma = s[s.cfg == 'cma'].set_index('function')
    s['evals_ratio'] = s.evals / s.function.map(cma.evals)
    s['speedup'] = s.function.map(cma.time) / s.time
    return s


def f2_table(s):
    lines = ['F2: Zeit bis zum Ziel bei n = 300 (lambda = 21, 3 Seeds, '
             '5 Prozesse parallel)',
             '  Median der erfolgreichen Läufe; Evals-Faktor = DLR / CMA-ES; '
             'schneller = Zeit CMA-ES / Zeit DLR', '',
             f'  {"Funktion":18s} {"Konfiguration":20s} {"k/N":>5s} '
             f'{"Evals":>11s} {"Faktor":>7s} {"Zeit":>8s} {"schneller":>9s} '
             f'{"ms/It":>7s} {"Rang":>6s} {"max":>4s}']
    for f in F2_FUNCS:
        for c in F2_CFG:
            r = s[(s.function == f) & (s.cfg == c)]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(
                f'  {f:18s} {F2_CFG[c][0]:20s} {r.k:>2d}/{r.N:<2d} '
                f'{fmt_k(r.evals):>11s} {r.evals_ratio:7.2f} '
                f'{r.time:7.0f}s {r.speedup:8.1f}x {r.ms_iter:7.2f} '
                f'{r.mrank:6.1f} {r.maxrank:4d}')
        lines.append('')
    return lines


def plot_f2(d, title):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    x = np.arange(len(F2_FUNCS))
    offs = {'cma': -0.2, 'adaptive': 0.0, 'r=1': 0.2}
    for ax, col, yl in ((axes[0], 'wall_time', 'Wandzeit bis zum Ziel (s)'),
                        (axes[1], 'evals', 'Evaluierungen bis zum Ziel')):
        for c, (name, color, mk) in F2_CFG.items():
            for i, f in enumerate(F2_FUNCS):
                g = d[(d.function == f) & (d.cfg == c) & (d.success == 1)]
                if g.empty:
                    continue
                xi = np.full(len(g), x[i] + offs[c])
                ax.scatter(xi, g[col], s=14, color=color, alpha=0.45,
                           marker=mk, linewidths=0)
                ax.scatter([x[i] + offs[c]], [g[col].median()], s=48,
                           color=color, marker=mk, edgecolors='white',
                           linewidths=1.2, label=name if i == 0 else None,
                           zorder=3)
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([f.replace(' ', '\n') for f in F2_FUNCS])
        ax.set_ylabel(yl)
        ax.grid(axis='x', visible=False)
    yt = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
    axes[0].yaxis.set_major_locator(FixedLocator(yt))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_yticklabels([str(t) for t in yt])
    axes[0].set_ylim(1, 3000)
    et = [2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6]
    axes[1].yaxis.set_major_locator(FixedLocator(et))
    axes[1].yaxis.set_minor_locator(NullLocator())
    axes[1].set_yticklabels(['20k', '50k', '100k', '200k', '500k', '1 Mio.',
                             '2 Mio.', '5 Mio.'])
    axes[1].set_ylim(2e4, 6e6)
    axes[0].legend(loc='upper left', fontsize=8)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, color=INK)
    fig.text(0.01, 0.01, 'n = 300, λ = 21, 3 Seeds (kleine Punkte), Median '
             '(große Punkte); alle 42 Läufe erfolgreich. 5 Prozesse parallel: '
             'Zeitverhältnisse vergleichbar, absolute Zeiten nur grob.',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(PLOTS / 'time_n300.png')
    plt.close(fig)


def rank_traces():
    folder = CSV / 'traces' / 'F2'
    out = {}
    for seed in range(3):
        p = sorted(folder.glob(f'Ellipsoid__DLR__lam-21__s0-0p3__adaptive'
                               f'*__n300__s{seed}.csv'))
        if p:
            out[seed] = pd.read_csv(p[0])
    return out


def plot_rank(traces, title):
    style()
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    seed_color = {0: '#84b9f3', 1: '#2370cd', 2: '#0e3d7e'}
    for seed, t in traces.items():
        ev = t.evals / 1e6
        axes[0].plot(ev, t['rank'], color=seed_color[seed], linewidth=1.5,
                     label=f'Seed {seed}')
        # ms per iteration, smoothed over 100 trace rows (1000 iterations)
        ms = 1e3 * t.wall.diff() / t.iteration.diff()
        axes[1].plot(ev, ms.rolling(100, min_periods=20).median(),
                     color=seed_color[seed], linewidth=1.5)
    axes[0].set_ylabel('Rang')
    axes[0].legend(loc='upper left', fontsize=8)
    axes[1].set_ylabel('ms pro Iteration')
    axes[1].set_xlabel('Evaluierungen (Mio.)', color=MUTED)
    axes[0].set_title(title, loc='left')
    fig.text(0.01, 0.01, 'DLR Standard, Ellipsoid, n = 300, λ = 21. '
             'ms pro Iteration: gleitender Median über 1000 Iterationen, '
             'unter Parallellast (5 Prozesse).', fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(PLOTS / 'rank_n300.png')
    plt.close(fig)


# %% Total cost T(t_f) = E t_f + W

TF = np.logspace(-7, -1, 200)          # seconds per evaluation


def t_cross(cma, dlr):
    """t_f at which DLR and CMA-ES cost the same, or None."""
    de, dw = dlr.evals - cma.evals, cma.time - dlr.time
    if de > 0 and dw > 0:
        return dw / de
    return None


def total_table(s):
    lines = ['Gesamtkosten T(t_f) = E t_f + W (W = gemessene Wandzeit, n = '
             '300, Median); t_f* = Kosten einer Auswertung, ab der DLR',
             '  langsamer als CMA-ES wäre', '',
             f'  {"Funktion":18s} {"Konfiguration":16s} {"t_f*":>14s}']
    for f in F2_FUNCS:
        cma = s[(s.function == f) & (s.cfg == 'cma')].iloc[0]
        for c in ('adaptive', 'r=1'):
            r = s[(s.function == f) & (s.cfg == c)]
            if r.empty:
                continue
            tc = t_cross(cma, r.iloc[0])
            txt = (f'{tc * 1e3:.3f} ms' if tc is not None
                   else 'keiner (DLR nie langsamer)')
            lines.append(f'  {f:18s} {F2_CFG[c][0]:16s} {txt:>14s}')
    lines += ['  "keiner": DLR braucht nicht mehr Evaluierungen; das '
              'Verhältnis geht für große t_f gegen E_DLR / E_CMA.', '']
    return lines


def plot_total(s, title):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, c in ((axes[0], 'adaptive'), (axes[1], 'r=1')):
        for f in F2_FUNCS:
            cma = s[(s.function == f) & (s.cfg == 'cma')].iloc[0]
            r = s[(s.function == f) & (s.cfg == c)]
            if r.empty:
                continue
            r = r.iloc[0]
            ratio = (r.evals * TF + r.time) / (cma.evals * TF + cma.time)
            ax.plot(TF, ratio, color=FUNC_COLOR[f], label=f)
            ax.plot(TF[-1], ratio[-1], marker=FUNC_MARKER[f],
                    color=FUNC_COLOR[f], markersize=6)
        ax.axhline(1.0, color=CMA_GRAY, linewidth=1, linestyle='-.')
        ax.set_xscale('log')
        ax.set_yscale('log')
        xt = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
        ax.xaxis.set_major_locator(FixedLocator(xt))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(['0,1 µs', '1 µs', '10 µs', '0,1 ms', '1 ms',
                            '10 ms', '0,1 s'])
        ax.set_xlabel('Kosten einer Auswertung t_f', color=MUTED)
        ax.set_title(F2_CFG[c][0] + ' / CMA-ES', loc='left')
    yt = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]
    axes[0].yaxis.set_major_locator(FixedLocator(yt))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_yticklabels([f'{t:g}'.replace('.', ',') for t in yt])
    axes[0].set_ylim(0.04, 7)
    axes[0].set_ylabel('Gesamtzeit DLR / CMA-ES')
    axes[0].text(1.3e-7, 1.08, 'gleich schnell', color=CMA_GRAY, fontsize=8)
    axes[0].legend(loc='lower right', fontsize=8)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, color=INK)
    fig.text(0.01, 0.01, 'T(t_f) = E·t_f + W mit E = Evaluierungen, W = '
             'gemessene Wandzeit (n = 300, Median über 3 Seeds, 5 Prozesse '
             'parallel). Unter 1: DLR schneller.', fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(PLOTS / 'total_cost.png')
    plt.close(fig)


# %% F3: n = 1000, CMA-ES extrapolated

def f3_table(ms_f1):
    d = _load('F3')
    lam = 24
    t_seq = ms_f1.loc['cma1', 1000] / 1e3              # F1, one process
    cma = d[d.label.str.startswith('CMA')].iloc[0]
    t_par = cma.wall_time / cma.iterations              # F3, under load
    lines = ['F3: n = 1000 (lambda = 24). DLR Standard gemessen (Seeds 0-1), '
             'CMA-ES (Intervall 1) hochgerechnet [conjecture]:',
             '  Zeit = Evaluierungen von DLR / lambda x Zeit pro Iteration von '
             'CMA-ES; Evaluierungen CMA-ES = DLR (F2: 0,99-1,00x auf',
             f'  diesen Funktionen). Zeit pro Iteration: {t_seq * 1e3:.0f} ms '
             f'(F1, ein Prozess) bzw. {t_par * 1e3:.0f} ms (F3, unter Last).',
             '',
             f'  {"Funktion":12s} {"k/N":>5s} {"Evals DLR":>11s} '
             f'{"Zeit DLR":>9s} {"Rang":>5s} {"max":>4s} '
             f'{"CMA-ES F1-Zeit":>15s} {"CMA-ES Last":>12s} '
             f'{"Faktor":>12s}']
    dlr = d[~d.label.str.startswith('CMA')]
    for f in F3_FUNCS:
        g = dlr[dlr.function == f]
        ok = g[g.success == 1]
        e, w = ok.evals.median(), ok.wall_time.median()
        c_seq, c_par = e / lam * t_seq, e / lam * t_par
        lines.append(
            f'  {f:12s} {int(g.success.sum()):>2d}/{len(g):<2d} '
            f'{fmt_k(e):>11s} {w:8.0f}s {g.mean_rank.median():5.1f} '
            f'{int(g.max_rank.max()):4d} {_hours(c_seq):>15s} '
            f'{_hours(c_par):>12s} {c_seq / w:5.0f}-{c_par / w:.0f}x')
    sph = dlr[(dlr.function == 'Sphere') & (dlr.success == 1)]
    pred_seq = sph.evals.median() / lam * t_seq
    lines += ['', f'  Kontrolle Sphere: CMA-ES gemessen {cma.wall_time:.0f} s '
              f'bei {fmt_k(cma.evals)} Evaluierungen ({cma.iterations} '
              f'Iterationen);',
              f'  Hochrechnung mit F1-Zeit {pred_seq:.0f} s '
              f'({pred_seq / cma.wall_time:.2f}x der Messung). Mit der Zeit '
              'unter Last trifft sie nach Konstruktion.', '']
    return lines


def _hours(sec):
    return f'{sec / 3600:.1f} h' if sec >= 3600 else f'{sec:.0f} s'


if __name__ == '__main__':
    PLOTS.mkdir(parents=True, exist_ok=True)
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    ms = f1_summary()
    ms.to_csv(OUT_CSV / 'F1_summary.csv')
    drift = pd.read_csv(CSV / 'F1' / 'F1_drift.csv').iter_ms_mean.iloc[0]
    d2 = f2_data()
    s2 = f2_summary(d2)
    s2.to_csv(OUT_CSV / 'F2_summary.csv', index=False)
    lines = (f1_table(ms, drift) + f2_table(s2) + total_table(s2)
             + f3_table(ms))
    text = '\n'.join(lines)
    (OUT / 'F_table.txt').write_text(text, encoding='utf-8')
    print(text)
    plot_f1(ms, 'Kosten pro Iteration über n')
    plot_f2(d2, 'n = 300: Zeit und Evaluierungen bis zum Ziel')
    plot_rank(rank_traces(), 'DLR Standard auf dem Ellipsoid, n = 300: '
              'Rang und Kosten pro Iteration')
    plot_total(s2, 'Ab welchen Auswertungskosten verliert DLR? (n = 300)')
