"""Stage K2 analysis (PLAN_KOVARIANZ.md, sections 4 and 6): stress tests.

Inputs: csv_data/results/K2/K2.csv and csv_data/results/K2/traces/.
Outputs (results/K2/):
    K2_table.txt        worst values per test x solver x function x n
    plots/lanczos.png   Lanczos estimate of lambda_min / exact, over the rank
    plots/dim.png       O1 and S1 over n (dimension test)
    plots/over.png      sigma, lambda_min, lambda_max beyond the target

Usage (from studies/parameter_study): python analysis/analyze_K2.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BLUE, CMA_GRAY, CSV, INK, MUTED, ORANGE, RESULTS, plt,
                    style)
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

OUT = RESULTS / 'K2'
PLOTS = OUT / 'plots'
DATA = CSV / 'K2'
TRACES = DATA / 'traces'
TESTS = ['over60k', 'random', 'highrank', 'bigpop', 'dim']
TEST_NAME = {'over60k': 'über das Ziel (60k It.)', 'random': 'Zufallsselektion',
             'highrank': 'hoher Rang (tol 1e-3)', 'bigpop': 'lambda = 136',
             'dim': 'Dimension (5000 It.)'}


def test_of(label):
    if 'over60k' in label:
        return 'over60k'
    if 'random' in label:
        return 'random'
    if 'it=5000' in label:
        return 'dim'
    if 'lam=136' in label:
        return 'bigpop'
    return 'highrank'


def safe(label):
    return (label.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))


def trace(row):
    return pd.read_csv(
        TRACES / f'{row.function.replace(" ", "_")}__n{row.n}__'
        f'{safe(row.label)}__s{row.seed}.csv')


def load_runs():
    df = pd.read_csv(DATA / 'K2.csv')
    df['test'] = df.label.map(test_of)
    df['solver'] = np.where(df.label.str.startswith('DLR'), 'DLR', 'CMA-ES')
    return df


def sci(v):
    return '-' if not np.isfinite(v) else f'{v:.1e}'


def table(df):
    lines = ['Stage K2: worst values over all checked updates and seeds '
             '0-2',
             'P1 lambda_min | P2 lambda_min/lambda_max | P3 Cholesky '
             'failures | P4 updates with psi_i = 0 | C1 max cond | O1 max | '
             'C2: Lanczos rel. error lambda_max (max) and lambda_min (max, '
             'median) | stop: MAX_COND criterion with Lanczos / exact '
             'values (updates)', '']
    hdr = (f'{"test":24s} {"solver":7s} {"function":18s} {"n":>4s} '
           f'{"k/N":>4s} {"rank":>9s} {"S1":>8s} {"P1":>8s} {"P2":>8s} '
           f'{"P3":>3s} {"P4":>6s} {"C1":>8s} {"O1":>8s} {"C2 max":>8s} '
           f'{"C2 min":>8s} {"(med)":>8s} {"stop":>7s}')
    lines += [hdr, '-' * len(hdr)]
    for t in TESTS:
        d = df[df.test == t]
        for (s, f, n), g in d.groupby(['solver', 'function', 'n']):
            dlr = s == 'DLR'
            rank = (f'{g.mean_rank.mean():4.1f}/{int(g.max_rank.max()):<3d}'
                    if dlr else '-')
            lines.append(
                f'{TEST_NAME[t]:24s} {s:7s} {f:18s} {n:4d} '
                f'{int(g.success.sum())}/{len(g)}  {rank:>9s} '
                f'{sci(g.max_S1.max()):>8s} {sci(g.min_P1.min()):>8s} '
                f'{sci(g.min_P2.min()):>8s} {int(g.n_P3_fail.sum()):>3d} '
                f'{(str(int(g.n_P4_pos.sum())) if dlr else "-"):>6s} '
                f'{sci(g.max_C1.max()):>8s} {sci(g.max_O1.max()):>8s} '
                f'{sci(g.max_C2_max.max()):>8s} '
                f'{sci(g.max_C2_min.max()):>8s} '
                f'{sci(g.med_C2_min.median()):>8s} '
                + (f'{int(g.n_stop_lz.sum())}/{int(g.n_stop_ex.sum())}'
                   if dlr else '-').rjust(7))
        lines.append('')
    lines.append(f'Checked updates: {int(df.n_checked.sum())}; '
                 f'P6 violated: {int(df.n_P6_fail.sum())}; stops: '
                 f'{df.stop.value_counts().to_dict()}')
    (OUT / 'K2_table.txt').write_text('\n'.join(lines) + '\n',
                                      encoding='utf-8')
    print('\n'.join(lines))


def lanczos_frame(df):
    parts = []
    for row in df[df.solver == 'DLR'].itertuples():
        t = trace(row)[['rank', 'lam_min', 'lz_min', 'lam_max', 'lz_max']]
        parts.append(t[np.isfinite(t.lz_min)])
    a = pd.concat(parts, ignore_index=True)
    a['r_min'] = a.lz_min / a.lam_min
    a['r_max'] = a.lam_max / a.lz_max
    return a


BINS = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 80)]


def plot_lanczos(a):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(BINS))
    q = {p: [] for p in (50, 90, 99)}
    qmax, counts = [], []
    for lo, hi in BINS:
        v = a.r_min[(a['rank'] >= lo) & (a['rank'] <= hi)]
        counts.append(len(v))
        for p in q:
            q[p].append(np.percentile(v, p))
        qmax.append(np.percentile(
            a.r_max[(a['rank'] >= lo) & (a['rank'] <= hi)], 99))
    ax.fill_between(x, 1, q[99], color=ORANGE, alpha=0.15, lw=0,
                    label='λmin: 99 % der Updates darunter')
    ax.plot(x, q[90], color=ORANGE, lw=1.2, ls='--', marker='o', ms=3,
            label='λmin: 90 %-Quantil')
    ax.plot(x, q[50], color=ORANGE, marker='o', label='λmin: Median')
    ax.plot(x, qmax, color=BLUE, marker='s', ms=4,
            label='λmax: 99 %-Quantil (exakt / Lanczos)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{lo}' if lo == hi else f'{lo}–{hi}'
                        for lo, hi in BINS])
    for xi, c in zip(x, counts):
        ax.text(xi, 1.15, f'{c / 1e3:.0f}k', ha='center', va='bottom',
                fontsize=7, color=MUTED)
    ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([str(t) for t in ticks])
    ax.set_ylim(0.9, 600)
    ax.set_xlabel('Rang r (Klassen; Zahl = geprüfte Updates)')
    ax.set_ylabel('Lanczos-Schätzung / exakter Wert')
    ax.legend(loc='upper left', fontsize=8)
    hi = a.r_min[a['rank'] >= 41]
    ax.set_title('Lanczos (20 Schritte) überschätzt λmin(C) ab Rang ~10 '
                 f'stark,\nbei Rang 41–80 im Median {hi.median():.0f}-fach '
                 f'(max. {hi.max():.0f}); λmax stimmt (DLR, alle K2-Läufe)',
                 loc='left', color=INK)
    print(f'Lanczos lambda_min ratio, rank >= 41: median {hi.median():.1f},'
          f' max {hi.max():.1f}; all: share overestimated '
          f'{(a.r_min > 1 + 1e-9).mean():.3f}, underestimated '
          f'{(a.r_min < 1 - 1e-9).mean():.2e}; lambda_max ratio max '
          f'{a.r_max.max():.4f}')
    for lo, hi_ in BINS:
        v = a.r_min[(a['rank'] >= lo) & (a['rank'] <= hi_)]
        print(f'  rank {lo}-{hi_}: n={len(v)} median {v.median():.3f} '
              f'p90 {v.quantile(.9):.3f} max {v.max():.2f}')
    fig.tight_layout()
    fig.savefig(PLOTS / 'lanczos.png')
    plt.close(fig)


def plot_dim(df):
    d = df[df.test == 'dim']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, f in zip(axes, ['Ellipsoid', 'Rotated Ellipsoid']):
        for s, color, mk in (('DLR', BLUE, 'o'), ('CMA-ES', CMA_GRAY, 's')):
            g = d[(d.function == f) & (d.solver == s)]
            m = g.groupby('n')
            ax.plot(m.max_O1.max().index, m.max_O1.max(), color=color,
                    marker=mk, label=f'O1 {s}')
            ax.plot(m.max_S1.max().index, m.max_S1.max(), color=color,
                    marker=mk, ls='--', lw=1.2, label=f'S1 {s}')
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(FixedLocator([30, 100, 300, 600]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(['30', '100', '300', '600'])
        ax.set_xlim(25, 700)
        ax.set_yscale('log')
        yt = [1e-18, 1e-17, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12]
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([f'1e{int(np.log10(v))}' for v in yt])
        ax.set_ylim(1e-18, 1e-12)
        ax.set_xlabel('Dimension n')
        ax.set_title(f, loc='left')
    axes[0].set_ylabel('Maximum über Updates und Seeds')
    axes[0].legend(fontsize=8, loc='upper left')
    fig.suptitle('O1 und S1 wachsen nicht mit n (30–600): beide bleiben '
                 '< 1e-14 (Grenze O1 „in Ordnung“: 1e-12)', x=0.01,
                 ha='left', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(PLOTS / 'dim.png')
    plt.close(fig)


def plot_over(df):
    funcs = ['Ellipsoid', 'Rotated Ellipsoid', 'Discus']
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, f in zip(axes, funcs):
        for s, color in (('DLR', BLUE), ('CMA-ES', CMA_GRAY)):
            row = df[(df.test == 'over60k') & (df.function == f)
                     & (df.solver == s) & (df.seed == 0)].iloc[0]
            t = trace(row)
            t = t.iloc[::max(1, len(t) // 3000)]
            ax.plot(t.iteration, t.lam_max, color=color, lw=1, alpha=0.5,
                    label=f'λmax {s}')
            ax.plot(t.iteration, t.lam_min, color=color,
                    label=f'λmin {s}')
            ax.plot(t.iteration, t.sigma, color=color, ls=':', lw=1.5,
                    label=f'σ {s}')
        ax.axhline(1e-15, color=MUTED, lw=0.8, ls='--')
        ax.set_yscale('log')
        yt = [10.0 ** e for e in range(-16, 5, 4)]
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([f'1e{e}' if e else '1'
                            for e in range(-16, 5, 4)])
        ax.set_ylim(1e-17, 1e4)
        ax.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f'{v / 1e3:g}k' if v else '0'))
        ax.set_xlabel('Iteration')
        ax.set_title(f, loc='left')
    axes[0].set_ylabel('Eigenwert von C bzw. σ')
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=6, fontsize=8)
    fig.suptitle('Über das Ziel hinaus: σ erreicht die Klemmung 1e-15 (CMA-ES '
                 'früher als DLR), C schrumpft weiter; λmin bleibt > 0 '
                 '(Seed 0)',
                 x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(PLOTS / 'over.png')
    plt.close(fig)


if __name__ == '__main__':
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    table(runs)
    plot_lanczos(lanczos_frame(runs))
    plot_dim(runs)
    plot_over(runs)
