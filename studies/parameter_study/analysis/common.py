"""Shared helpers for the stage analyses: loading, label parsing, summary
statistics and plot style (PLAN.md, section 6)."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / 'results'
CSV = HERE / 'csv_data' / 'results'     # git-ignored raw data

FUNC_ORDER = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid',
              'Rotated Ellipsoid', 'Rosenbrock', 'Rastrigin']
SMOOTH = FUNC_ORDER[:-1]

# Categorical palette (dataviz reference order), fixed per role
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300',
    '#6250d6')
FUNC_COLOR = dict(zip(FUNC_ORDER, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA,
                                   GREEN, VIOLET]))
FUNC_MARKER = dict(zip(FUNC_ORDER, ['o', 's', 'D', '^', 'v', 'P', 'X']))
INK, MUTED, GRID, CMA_GRAY = '#1f1f1e', '#6b6a63', '#e4e3df', '#55544f'
COLOR_AUTO, COLOR_INT1 = BLUE, ORANGE      # DLR interval: adaptive / 1


def style():
    plt.rcParams.update({
        'figure.dpi': 150, 'savefig.dpi': 150, 'font.size': 9,
        'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
        'axes.titlesize': 10, 'axes.titlecolor': INK,
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'legend.frameon': False, 'lines.linewidth': 2,
        'figure.facecolor': 'white', 'axes.facecolor': 'white'})


def parse_label(label):
    """'DLR | lam=17 | s0=0.3 | r=5 | int=auto' -> dict of fields."""
    parts = label.split(' | ')
    out = {'solver': parts[0], 'rank': 'cma', 'tol': np.nan}
    for p in parts[1:]:
        if p.startswith('lam='):
            out['lam'] = int(p[4:])
        elif p.startswith('s0='):
            out['s0'] = float(p[3:])
        elif p.startswith('tol='):
            out['tol'] = float(p[4:])
        elif p.startswith('int='):
            out['interval'] = p[4:]
        elif p.startswith('it='):      # fixed iteration count (stage F)
            out['iters'] = int(p[3:])
        else:
            out['rank'] = p            # 'adaptive', 'full', 'r=5'
    return out


def load(stage):
    df = pd.read_csv(CSV / stage / f'{stage}.csv')
    meta = pd.DataFrame([parse_label(l) for l in df['label']])
    return pd.concat([df.reset_index(drop=True), meta], axis=1)


def summarize(df, keys=('label', 'function')):
    """Successes, median evals of successful runs, ERT, median time,
    mean rank and mean interval per group."""
    rows = []
    for key, g in df.groupby(list(keys), sort=False):
        ok = g[g.success == 1]
        k = int(g.success.sum())
        rows.append(dict(zip(keys, key)) | {
            'k': k, 'N': len(g),
            'evals': ok.evals.median() if k else np.nan,
            'ert': g.evals.sum() / k if k else np.inf,
            'time': ok.wall_time.median() if k else np.nan,
            'f_med': g.f_best.median(),
            'mrank': g.mean_rank.mean(), 'mint': g.mean_interval.mean()})
    return pd.DataFrame(rows)


def log_axis(ax, axis, lo, hi):
    """Log axis with plain fixed ticks (1/2/5 decades, e.g. 10k, 20k, 50k)."""
    ticks = [m * 10 ** e for e in range(0, 9) for m in (1, 2, 5)
             if lo <= m * 10 ** e <= hi]
    fmt = [_short(t) for t in ticks]
    if axis == 'y':
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(fmt)
        ax.set_ylim(lo, hi)
    else:
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(fmt)
        ax.set_xlim(lo, hi)


def _short(v):
    if v >= 1e6:
        return f'{v / 1e6:g} Mio.'
    if v >= 1e3:
        return f'{v / 1e3:g}k'
    return f'{v:g}'


def fmt_k(v):
    """Evaluation count as '12.1k' / '1.20 Mio.'; '-' for NaN."""
    if v is None or not np.isfinite(v):
        return '-'
    return f'{v / 1e6:.2f} Mio.' if v >= 1e6 else f'{v / 1e3:.1f}k'


def bounds(values, pad=1.25):
    v = np.asarray([x for x in values if np.isfinite(x) and x > 0])
    if v.size == 0:                       # no successful run (yet)
        return 1e3, 1e7
    return v.min() / pad, v.max() * pad
