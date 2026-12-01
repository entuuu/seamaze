"""Stage K1 analysis (PLAN_KOVARIANZ.md, section 6): properties of the
covariance matrix over real runs, n = 100.

Inputs: csv_data/results/K/K.csv (one row per run) and
csv_data/results/K/traces/ (one row per covariance update).
Outputs (results/K/):
    K_table.txt            worst values per function x configuration
    plots/eigen.png        lambda_min, lambda_max, min psi (seed 0)
    plots/orth.png         O1 over the evaluations with rank changes
    plots/cond.png         C1 and C3, DLR Standard vs CMA-ES (seed 0)

Usage (from studies/parameter_study): python analysis/analyze_K.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BLUE, CMA_GRAY, CSV, FUNC_ORDER, GREEN, INK, MUTED,
                    ORANGE, RESULTS, VIOLET, YELLOW, load, plt, style)
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

OUT = RESULTS / 'K'
PLOTS = OUT / 'plots'
TRACES = CSV / 'K' / 'traces'
FUNCS = FUNC_ORDER[:-1]

CFG_ORDER = ['DLR Standard', 'DLR adaptiv, int=1', 'DLR voll, int=1',
             'DLR r=10, int=1', 'CMA-ES korr.']
COLOR = dict(zip(CFG_ORDER, [BLUE, ORANGE, GREEN, YELLOW, CMA_GRAY]))


def cfg_name(row):
    if row['rank'] == 'cma':
        return 'CMA-ES korr.'
    if row['rank'] == 'adaptive':
        return ('DLR Standard' if row['interval'] == 'auto'
                else 'DLR adaptiv, int=1')
    return 'DLR voll, int=1' if row['rank'] == 'full' else 'DLR r=10, int=1'


def safe(label):
    return (label.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))


def trace_file(label, fname, seed, n=100):
    return (TRACES /
            f'{fname.replace(" ", "_")}__n{n}__{safe(label)}__s{seed}.csv')


def load_runs():
    df = load('K')
    df = df.loc[:, ~df.columns.duplicated()]
    df['cfg'] = df.apply(cfg_name, axis=1)
    # max O1 without the first update (see report: rank-10 start)
    o1_late = []
    for lab, f, s in zip(df.label, df.function, df.seed):
        t = pd.read_csv(trace_file(lab, f, s), usecols=['update', 'O1'])
        o1_late.append(t.O1[t['update'] > 1].max())
    df['max_O1_late'] = o1_late
    return df


def sci(v):
    if not np.isfinite(v):
        return '-'
    return f'{v:.1e}'


def table(df):
    lines = ['Stage K1: worst values over all checked updates and seeds '
             '(n = 100)',
             'S1 asymmetry | P1 lambda_min | P2 lambda_min/lambda_max | '
             'P3 Cholesky failures | P4 share of updates with psi_i = 0 '
             '(max count) | P5 share with S_j = 0 | C1 max cond | '
             'C3 cond rel. to Hessian at the end (median) | O1 max, '
             'O1 from update 2', '']
    hdr = (f'{"function":18s} {"configuration":20s} {"k/N":>5s} '
           f'{"S1":>8s} {"P1":>8s} {"P2":>8s} {"P3":>3s} '
           f'{"P4":>12s} {"P5":>6s} {"C1":>8s} {"C3":>8s} '
           f'{"O1":>8s} {"O1(u>1)":>8s}')
    lines += [hdr, '-' * len(hdr)]
    for f in FUNCS:
        for c in CFG_ORDER:
            g = df[(df.function == f) & (df.cfg == c)]
            if g.empty:
                continue
            upd = g.n_checked.sum()
            p4 = ('-' if c == 'CMA-ES korr.' else
                  f'{g.n_P4_pos.sum() / upd:5.1%} ({int(g.max_P4.max())})')
            p5 = f'{g.n_P5_pos.sum() / upd:5.1%}'
            lines.append(
                f'{f:18s} {c:20s} {int(g.success.sum()):>2d}/{len(g):<2d} '
                f'{sci(g.max_S1.max()):>8s} {sci(g.min_P1.min()):>8s} '
                f'{sci(g.min_P2.min()):>8s} {int(g.n_P3_fail.sum()):>3d} '
                f'{p4:>12s} {p5:>6s} {sci(g.max_C1.max()):>8s} '
                f'{sci(g.final_C3.median()):>8s} {sci(g.max_O1.max()):>8s} '
                f'{sci(g.max_O1_late.max()):>8s}')
        lines.append('')
    tot = df.groupby('cfg')
    lines.append('Updates checked per configuration: ' + ', '.join(
        f'{c} {int(tot.n_checked.sum()[c])}' for c in CFG_ORDER))
    lines.append('P6 (lambda_min >= min psi) violated: '
                 f'{int(df.n_P6_fail.sum())} updates')
    extra = (df.n_updates - df.n_updates_modulo).groupby(df.cfg).sum()
    lines.append('Updates found by identity but missed by the modulo test '
                 '(rank changes): ' + ', '.join(
                     f'{c} {int(extra[c])}' for c in CFG_ORDER))
    (OUT / 'K_table.txt').write_text('\n'.join(lines) + '\n',
                                     encoding='utf-8')
    print('\n'.join(lines))


def seed0(df, cfg, f):
    lab = df[(df.cfg == cfg) & (df.function == f)].label.iloc[0]
    t = pd.read_csv(trace_file(lab, f, 0))
    step = max(1, len(t) // 3000)       # thin out for plotting
    return t, t.iloc[::step]


def pow_axis(ax, lo_exp, hi_exp, step=2):
    ticks = [10.0 ** e for e in range(lo_exp, hi_exp + 1, step)]
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f'1e{e}' if e else '1'
                        for e in range(lo_exp, hi_exp + 1, step)])
    ax.set_ylim(10.0 ** lo_exp, 10.0 ** hi_exp)


def evals_axis(ax, fig_axes):
    ax.set_xlabel('Evaluierungen')
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: '0' if not v else (
            f'{v / 1e6:g} Mio.' if v >= 1e6 else f'{v / 1e3:g}k')))


def plot_eigen(df):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, f in zip(axes.flat, FUNCS):
        _, d = seed0(df, 'DLR Standard', f)
        _, c = seed0(df, 'CMA-ES korr.', f)
        _, v = seed0(df, 'DLR voll, int=1', f)
        ax.plot(d.evals, d.lam_min, color=BLUE, label='λmin DLR Standard')
        ax.plot(d.evals, d.psi_min, color=BLUE, ls=':', lw=1.5,
                label='min ψ DLR Standard')
        ax.plot(v.evals, v.lam_min, color=GREEN, lw=1.5,
                label='λmin DLR voll, int=1')
        ax.plot(v.evals, v.psi_min, color=GREEN, ls=':', lw=1.5,
                label='min ψ DLR voll, int=1')
        ax.plot(c.evals, c.lam_min, color=CMA_GRAY, label='λmin CMA-ES korr.')
        ax.plot(d.evals, d.lam_max, color=BLUE, lw=1, alpha=0.4,
                label='λmax DLR Standard')
        ax.plot(c.evals, c.lam_max, color=CMA_GRAY, lw=1, alpha=0.4,
                label='λmax CMA-ES korr.')
        ax.set_title(f, loc='left')
        pow_axis(ax, -12, 6)
        evals_axis(ax, axes)
    axes[0, 0].set_ylabel('Eigenwert von C')
    axes[1, 0].set_ylabel('Eigenwert von C')
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=4, fontsize=8)
    fig.suptitle('DLR Standard: λmin(C) = min ψ (Linien decken sich). '
                 'Voller Rang: ψ fällt auf 0, λmin bleibt > 0 (Seed 0)',
                 x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(PLOTS / 'eigen.png')
    plt.close(fig)


def plot_orth(df):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, f in zip(axes.flat, FUNCS):
        full, d = seed0(df, 'DLR Standard', f)
        _, r = seed0(df, 'DLR r=10, int=1', f)
        _, c = seed0(df, 'CMA-ES korr.', f)
        floor = 1e-17                    # O1 = 0 exactly: show at the floor
        ax.plot(c.evals, np.maximum(c.O1, floor), color=CMA_GRAY, lw=1,
                label='CMA-ES korr. (Eigenbasis)')
        ax.plot(r.evals, np.maximum(r.O1, floor), color=YELLOW, lw=1,
                label='DLR r=10, int=1')
        ax.plot(d.evals, np.maximum(d.O1, floor), color=BLUE, lw=1,
                label='DLR Standard')
        rc = full[full.O3 == 1]
        ax.scatter(rc.evals, np.maximum(rc.O1, floor), s=8, color=ORANGE,
                   zorder=3, label='DLR Standard, Update mit Rangwechsel')
        ax.axhline(1e-12, color=MUTED, ls='--', lw=0.8)
        ax.axhline(1e-8, color=MUTED, ls='--', lw=0.8)
        ax.set_title(f, loc='left')
        pow_axis(ax, -16, 0, step=4)
        ax.set_ylim(1e-17, 1)
        evals_axis(ax, axes)
    for a in axes[:, 0]:
        a.set_ylabel('O1 = max |UᵀU − I|')
    h, lab = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=4, fontsize=8)
    fig.suptitle('U bleibt auf Rundungsniveau orthonormal (O1 < 1e-14), '
                 'auch an Rangwechseln; Ausreißer nur im 1. Update bei '
                 'r = 10 (Seed 0)', x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(PLOTS / 'orth.png')
    plt.close(fig)


def plot_cond(df):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, f in zip(axes.flat, FUNCS):
        _, d = seed0(df, 'DLR Standard', f)
        _, c = seed0(df, 'CMA-ES korr.', f)
        ax.plot(d.evals, d.C1, color=BLUE, label='cond(C) DLR Standard')
        ax.plot(c.evals, c.C1, color=CMA_GRAY,
                label='cond(C) CMA-ES korr.')
        if np.isfinite(d.C3).any():
            ax.plot(d.evals, d.C3, color=BLUE, ls='--', lw=1.5,
                    label='cond(H½CH½) DLR Standard')
            ax.plot(c.evals, c.C3, color=CMA_GRAY, ls='--', lw=1.5,
                    label='cond(H½CH½) CMA-ES korr.')
        ax.set_title(f, loc='left')
        pow_axis(ax, 0, 8)
        evals_axis(ax, axes)
    for a in axes[:, 0]:
        a.set_ylabel('Konditionszahl')
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=4, fontsize=8)
    fig.suptitle('cond(C) bleibt unter 1e7, weit unter 1e14; relativ zur '
                 'Hesse bleibt DLR auf Rotated Ellipsoid bei ~1e4 (Seed 0)',
                 x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(PLOTS / 'cond.png')
    plt.close(fig)


if __name__ == '__main__':
    style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    table(runs)
    plot_eigen(runs)
    plot_orth(runs)
    plot_cond(runs)
