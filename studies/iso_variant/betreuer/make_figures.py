"""Figures of ISO_UEBERBLICK.tex (German labels, vector PDF).

Usage (from studies/iso_variant): python betreuer/make_figures.py
benchmark.pdf     every run of CMA-ES, library and iso with adaptive rank,
                  data as in analysis/analyze_I5_I4n.py
kl_rank.pdf       KL distance of the best approximation to the ideal
                  covariance, computed from the spectra (check_theory.py)
consistency.pdf   one update against the projected flow (check_theory.py)
"""
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'analysis')]
from analyze_I5_I4n import load  # noqa: E402
from check_theory import (  # noqa: E402
    best_split, median_consistency, spectra)

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
# Latin Modern as in the document, if a TeX installation is available
try:
    _font = subprocess.run(['kpsewhich', 'lmroman10-regular.otf'],
                           capture_output=True, text=True).stdout.strip()
    font_manager.fontManager.addfont(_font)
    SERIF = font_manager.FontProperties(fname=_font).get_name()
except OSError:
    SERIF = 'DejaVu Serif'
plt.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'cm',
    'font.serif': [SERIF, 'DejaVu Serif'], 'font.size': 9,
    'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False,
    'axes.edgecolor': MUTED, 'axes.linewidth': 0.6, 'text.color': INK,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'pdf.fonttype': 42})


def save(fig, name):
    fig.savefig(HERE / 'figures' / f'{name}.pdf', bbox_inches='tight',
                pad_inches=0.03, metadata={'CreationDate': None})
    plt.close(fig)


def benchmark():
    d = load()
    rows = [('Bent-Cigar, gedreht', 'Bent-Cigar', 'rotated'),
            ('Discus, gedreht', 'Discus', 'rotated'),
            ('Ellipsoid, gedreht', 'Ellipsoid', 'rotated'),
            ('Rosenbrock, gedreht', 'Rosenbrock', 'rotated'),
            ('Rotated Ellipsoid', 'Rotated Ellipsoid', 'unrotated'),
            ('Discus, achsenparallel', 'Discus', 'unrotated'),
            ('Ellipsoid, achsenparallel', 'Ellipsoid', 'unrotated')]
    series = [('CMA-ES', 'CMA-ES', BLUE, 'o'),
              ('lib adapt', 'Bibliothek, adaptiver Rang', ORANGE, 's'),
              ('iso probe', 'Iso, adaptiver Rang', AQUA, 'D')]
    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    limit = 5.2e6
    for i, (_, fn, kind) in enumerate(rows):
        for j, (cfg, _, color, marker) in enumerate(series):
            g = d[(d.config == cfg) & (d.function == fn) & (d.kind == kind)]
            ok = g[g.success == 1]
            y = i + (j - 1) * 0.25
            if len(ok):
                ax.plot(ok.evals, np.full(len(ok), y), marker, color=color,
                        ms=3.2, alpha=0.35, mew=0)
                ax.plot(ok.evals.median(), y, marker, color=color, ms=6,
                        mec='white', mew=0.8)
            if len(ok) < len(g):
                ax.text(limit, y, f'{len(g) - len(ok)} von {len(g)}',
                        va='center', ha='left', fontsize=7.5)
                if not len(ok):
                    ax.plot([3e6], [y], 'x', color=color, ms=5, mew=1.4)
    ax.axvline(3e6, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    ax.text(3e6, -0.62, 'Budget', ha='center', va='bottom', fontsize=7.5,
            color=MUTED)
    ax.text(limit, -0.62, 'nicht gelöst', ha='left', va='bottom',
            fontsize=7.5, color=MUTED)
    ax.axhline(3.5, color=GRID, lw=0.8)
    ax.set_xscale('log')
    ax.set_xlim(2.8e4, 4.2e6)
    ax.set_ylim(len(rows) - 0.5, -0.55)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xticks([3e4, 1e5, 3e5, 1e6, 3e6],
                  ['30k', '100k', '300k', '1 Mio.', '3 Mio.'])
    ax.minorticks_off()
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(r'Evaluierungen bis $f<10^{-8}$')
    handles = [plt.Line2D([], [], marker=m, color=c, ls='', ms=6, label=t)
               for _, t, c, m in series]
    fig.legend(handles=handles, loc='lower center', ncol=3,
               bbox_to_anchor=(0.5, 0.91), handletextpad=0.2)
    save(fig, 'benchmark')


def kl_rank():
    sp = spectra()
    names = ['Discus', 'Rotated Ellipsoid', 'Ellipsoid']
    r = np.arange(1, 81)
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1))
    for ax, name in zip(axes, names):
        th = sp[name]
        both = [max(best_split(th, k)[0], 0) for k in r]
        top = [best_split(th, k, True)[0] for k in r]
        ax.plot(r, top, color=ORANGE, lw=2, ls=(0, (4, 1.5)))
        ax.plot(r, both, color=BLUE, lw=2)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel('Rang $r$')
        ax.set_xlim(0, 80)
        ax.set_ylim(0, 1.08 * max(top))
        ax.set_ylim(-0.02 * ax.get_ylim()[1])
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].text(40, 5.6, 'nur lange', ha='center', va='center')
    axes[0].text(40, 0.75, 'lange und kurze', ha='center', va='center')
    axes[1].text(50, 28.5, 'nur lange', ha='center', va='center')
    axes[1].text(21, 11, 'lange und kurze', ha='left', va='center',
                 fontsize=8.5)
    axes[2].text(34, 140, 'beide gleich', ha='left', va='center')
    axes[0].set_ylabel(r'$\mathrm{KL}(C^*\,\|\,C)$')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'kl_rank')


def consistency():
    hs = np.logspace(-6, -1.5, 10)
    res = median_consistency(hs)
    fig, ax = plt.subplots(figsize=(3.0, 2.2))
    ax.loglog(hs, res['A'], '-o', color=ORANGE, lw=2, ms=4.5, mec='white',
              mew=0.6)
    ax.loglog(hs, res['B'], '-o', color=BLUE, lw=2, ms=4.5, mec='white',
              mew=0.6)
    ax.text(1e-6, res['A'][0] * 1.7, 'Form A', va='bottom')
    ax.text(2.5e-5, 3e-6, 'Form B', va='center', ha='left')
    ax.set_ylim(5e-7, 3)
    ax.set_xticks([1e-6, 1e-4, 1e-2])
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
    ax.minorticks_off()
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel('Schrittweite $h$')
    ax.set_ylabel('relativer Fehler')
    save(fig, 'consistency')


if __name__ == '__main__':
    benchmark()
    kl_rank()
    consistency()
