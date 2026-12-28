"""Why the rank runs up under the rate rules (PLAN_RATENREGEL.md, section
9): evaluation of the existing T8 traces (one seed per configuration), no
new runs.

Loop gain: rule A lowers the rate roughly like 1 / (r + 1). If the rank
that settles at a constant rate c behaves like r ~ c^(-g), the loop
amplifies deviations for g > 1 and damps them for g < 1. g is estimated
per phase from the two constant factors: g = ln(r_slow / r_fast) /
ln(f_fast / f_slow). Phases are equal parts of log10(best value), so runs
of different length are compared at the same progress.
Writes results/T8/T8_rank_table.txt and results/T8/T8_rank.png.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_T3 import HERE, NEW  # noqa: E402
from analyze_T8 import rule_factor  # noqa: E402

OUT = HERE / 'results' / 'T8'
FUNCS = ['Ellipsoid', 'Rosenbrock', 'Rotated Ellipsoid']
CASES = {'T8a': (100, 16, 32), 'T8c': (300, 16, 64)}
N_PHASE = 4


def trace(stage, func, conf):
    key = f'rule-{conf}' if conf in 'AB' else f'f1u-{conf}_'
    hits = [p for p in (NEW / 'traces' / stage).glob(
        func.replace(' ', '_') + '__*') if key in p.name
        and 'rescale' in p.name and (conf in 'AB' or 'rule' not in p.name)]
    assert len(hits) == 1, hits
    return pd.read_csv(hits[0])


def phases(t):
    """Mean rank per phase; phase borders in log10(f_best) from 1e2 (the
    first generations are left out) to 1e-8."""
    y = np.log10(t.f_best.to_numpy())
    edges = np.linspace(2, -8, N_PHASE + 1)
    return [t['rank'][(y <= a) & (y > b)].mean()
            for a, b in zip(edges[:-1], edges[1:])]


def main():
    out = [__doc__.split('\n\n')[1], '']
    for stage, (n, slow, fast) in CASES.items():
        lam = 4 + int(3 * np.log(n))
        for func in FUNCS:
            r = {c: phases(trace(stage, func, c))
                 for c in ('A', 'B', str(slow), str(fast))}
            g = [np.log(a / b) / np.log(fast / slow)
                 for a, b in zip(r[str(slow)], r[str(fast)])]
            ta = trace(stage, func, 'A')
            rk = ta['rank'].to_numpy(float)
            out.append(f'n={n}, {func}: mittlerer Rang je Phase '
                       '(f_best 1e2 bis 1e-8, gleiche Teile in log10)')
            for c, v in r.items():
                lab = f'Regel {c}' if c in 'AB' else f'fest {c}'
                out.append(f'  {lab:8s} ' + ' '.join(f'{x:7.1f}' for x in v))
            out.append('  g        ' + ' '.join(f'{x:7.2f}' for x in g))
            out.append(f'  Regel A: max. Rang {rk.max():.0f}, kleinster '
                       f'Faktor {rule_factor("A", n, lam, rk).min():.1f}, '
                       f'Anteil der Generationen mit Faktor < {fast}: '
                       f'{(rule_factor("A", n, lam, rk) < fast).mean():.2f}, '
                       f'Rechenzeit bei Rang > 50: '
                       f'{share_time(ta, 50):.2f}')
            out.append('')
    # Threshold of one update against noise accumulated at rate c
    out.append('Verhältnis 1/sqrt(2c) (angesammeltes Rauschen zu einem '
               'Update), c = c_1 + c_mu, n = 300:')
    c_lib = 2.203e-05 + 1.010e-04
    for f in (1, 2.2, 8, 16, 64, 155):
        out.append(f'  Faktor {f:5g}: {1 / np.sqrt(2 * f * c_lib):6.1f}')
    text = '\n'.join(out) + '\n'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'T8_rank_table.txt').write_text(text, encoding='utf-8')
    print(text)
    plot()


def share_time(t, rank):
    dt = np.diff(t.wall.to_numpy(), prepend=0.0)
    return dt[t['rank'].to_numpy() > rank].sum() / dt.sum()


def plot():
    n, slow, fast = CASES['T8c']
    lam = 4 + int(3 * np.log(n))
    styles = {'A': ('Regel A', '#c0392b'), 'B': ('Regel B', '#e59866'),
              str(slow): (f'fest {slow} ($W$)', '#2471a3'),
              str(fast): (f'fest {fast}', '#7fb3d5')}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True,
                             sharey='row')
    for j, func in enumerate(FUNCS):
        for c, (lab, col) in styles.items():
            t = trace('T8c', func, c)
            x = np.arange(len(t)) / (len(t) - 1)
            r = t['rank'].to_numpy(float)
            f = (rule_factor(c, n, lam, r) if c in 'AB'
                 else np.full(len(r), float(c)))
            w = max(1, len(r) // 150)
            axes[0, j].plot(x, smooth(r, w), color=col, lw=1.6, label=lab)
            axes[1, j].plot(x, smooth(f, w), color=col, lw=1.6)
        axes[1, j].set_xlabel('Anteil des Laufs')
        axes[0, j].set_yscale('log')
        axes[1, j].set_yscale('log')
        axes[0, j].set_yticks([1, 3, 10, 30, 100, 300],
                              ['1', '3', '10', '30', '100', '300'])
        axes[1, j].set_yticks([2, 5, 16, 64, 150],
                              ['2', '5', '16', '64', '150'])
        for i in (0, 1):
            axes[i, j].minorticks_off()
            axes[i, j].grid(axis='y', color='0.9', lw=0.6)
    axes[0, 0].set_title('Ellipsoid: Rang läuft bis 222 hoch', fontsize=10)
    axes[0, 1].set_title('Rosenbrock: Rang steigt bis 50', fontsize=10)
    axes[0, 2].set_title('Rotated Ellipsoid: Rang bleibt klein',
                         fontsize=10)
    axes[0, 0].set_ylabel('Rang')
    axes[1, 0].set_ylabel('Faktor auf $c_1$')
    axes[0, 2].legend(fontsize=8, frameon=False, loc='upper left')
    fig.suptitle('$n = 300$, je ein Lauf', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'T8_rank.png', dpi=150)


def smooth(v, w):
    """Geometric running mean (both axes are logarithmic)."""
    pad = np.pad(np.log(v), (w // 2, w - 1 - w // 2), mode='edge')
    return np.exp(np.convolve(pad, np.ones(w) / w, mode='valid'))


if __name__ == '__main__':
    main()
