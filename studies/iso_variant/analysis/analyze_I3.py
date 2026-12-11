"""Table and ECDF for stage I3 (rotated functions, interval 1).

Usage (from studies/iso_variant): python analysis/analyze_I3.py
Rotated runs from csv_data/results/I3 (3 Haar rotations per function, the
runs of all rotations are pooled); unrotated runs from stage A of the
parameter study (CMA-ES, library) and I1 / I2 (iso), same seeds. Rotated
runs start at R^T x0, so both start at the same function value.
Output: results/I3/I3_table.txt, I3_ecdf.png.

H2 (invariance): rot/unrot = 1 expected for CMA-ES and iso.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PARAM = HERE.parent / 'parameter_study'
sys.path.insert(0, str(PARAM / 'analysis'))

import common as C  # noqa: E402
from common import fmt_k, parse_label, plt, summarize  # noqa: E402

BASE = ['Ellipsoid', 'Discus', 'Bent-Cigar', 'Rosenbrock']
RANKS = ['full', 'r=10', 'r=1']
SOLVERS = ['CMA-ES', 'library', 'iso']
NAME = {'CMA-ES korr.': 'CMA-ES', 'DLR': 'library', 'DLR-Iso': 'iso'}
COLOR = {'CMA-ES': C.INK, 'library': C.ORANGE, 'iso': C.BLUE}
BUDGET = 3e6


def read(path):
    d = pd.read_csv(path)
    meta = pd.DataFrame([parse_label(x) for x in d.label]).drop(columns='s0')
    return pd.concat([d, meta], axis=1)


def load():
    own = HERE / 'csv_data' / 'results'
    rot = read(own / 'I3' / 'I3.csv')
    parts = rot.function.str.extract(r'^(.*) R(\d)$')
    rot = rot.assign(function=parts[0], rotation=parts[1].astype(int))
    ref = pd.concat([read(PARAM / 'csv_data' / 'results' / 'A' / 'A.csv'),
                     read(own / 'I1' / 'I1.csv'), read(own / 'I2' / 'I2.csv')],
                    ignore_index=True)
    ref = ref[(ref.lam == 17) & (ref.interval == '1')
              & ref.function.isin(BASE) & ref.solver.isin(NAME)
              & ref['rank'].isin(RANKS + ['cma'])
              & (ref.seed < 5)].assign(rotation=0)   # seeds as in I3
    d = pd.concat([rot, ref], ignore_index=True)
    d['solver'] = d.solver.map(NAME)
    d['kind'] = np.where(d.rotation > 0, 'rot', 'unrot')
    return d


def configs():
    return [('CMA-ES', 'cma')] + [(s, r) for r in RANKS
                                  for s in ('library', 'iso')]


def cell(s, key):
    g = s[(s.solver == key[0]) & (s['rank'] == key[1])
          & (s.kind == key[2]) & (s.function == key[3])]
    return g.iloc[0] if len(g) else None


def text(row):
    if row is None:
        return 'n/a'
    t = fmt_k(row.evals) if row.k else '-'
    return t if row.k == row.N else f'{t} ({row.k:.0f}/{row.N:.0f})'


def ratio(a, b):
    if a is None or b is None or not b.k:
        return ''
    return f'{a.ert / b.ert:.2f}' if a.k else 'inf'


def tables(d):
    s = summarize(d, keys=('solver', 'rank', 'kind', 'function'))
    per = summarize(d[d.kind == 'rot'],
                    keys=('solver', 'rank', 'rotation', 'function'))
    lines = []
    for f in BASE:
        lines += [f'== {f}, interval 1: median evaluations to f < 1e-8 '
                  '(k/N if not all), ratios: ERT',
                  f'{"solver":<9}{"rank":<6}{"unrotated":>20}{"rotated":>20}'
                  f'{"rot/unrot":>11}{"rot/CMA rot":>13}'
                  f'{"med f rot":>11}   rotations 1-3 (k/N)']
        cma = cell(s, ('CMA-ES', 'cma', 'rot', f))
        for sol, r in configs():
            u = cell(s, (sol, r, 'unrot', f))
            v = cell(s, (sol, r, 'rot', f))
            p = per[(per.solver == sol) & (per['rank'] == r)
                    & (per.function == f)].sort_values('rotation')
            lines.append(f'{sol:<9}{r:<6}{text(u):>20}{text(v):>20}'
                         f'{ratio(v, u):>11}{ratio(v, cma):>13}'
                         f'{v.f_med if v is not None else np.nan:>11.1e}   '
                         + ', '.join(text(x) for x in p.itertuples()))
        lines.append('')
    rot = d[d.kind == 'rot']
    lines += [f'== {len(rot)} rotated runs, reasons for stopping',
              rot.stop.astype(str).str.split(':').str[0].value_counts()
              .to_string(), '',
              '== iso, rotated: counters (sum), largest condition number']
    iso = rot[rot.solver == 'iso']
    for (f, r), g in iso.groupby(['function', 'rank']):
        lines.append(f'{f:<12}{r:<6} nonpos {g.nonpos_eig.sum():.0f} '
                     f'clamped {g.psi_clamped.sum():.0f} '
                     f'reorth {g.reorth.sum():.0f} '
                     f'max cond {g.max_cond.max():.1e}')
    lines += ['', '== wall time per run in s, rotated (parallel, rough)',
              rot.pivot_table(index=['solver', 'rank'], columns='function',
                              values='wall_time').round(0).to_string(), '']
    return lines


def ecdf_plot(d, path):
    """Share of solved runs over evaluations, rotated (solid) against
    unrotated (dashed)."""
    C.style()
    fig, axes = plt.subplots(len(RANKS), len(BASE), figsize=(11, 7),
                             sharey=True, sharex='col')
    for j, f in enumerate(BASE):
        ok = d[(d.function == f) & (d.success == 1)].evals
        lo, hi = ok.min() / 1.4, BUDGET * 1.1
        for i, r in enumerate(RANKS):
            ax = axes[i, j]
            for sol in SOLVERS:
                rank = 'cma' if sol == 'CMA-ES' else r
                for kind, ls in (('unrot', '--'), ('rot', '-')):
                    g = d[(d.solver == sol) & (d['rank'] == rank)
                          & (d.kind == kind) & (d.function == f)]
                    if not len(g):
                        continue
                    x = np.sort(g[g.success == 1].evals.to_numpy())
                    y = np.arange(1, len(x) + 1) / len(g)
                    x = np.concatenate(([lo], x, [hi]))
                    y = np.concatenate(([0], y, [y[-1] if len(y) else 0]))
                    ax.step(x, y, where='post', color=COLOR[sol], ls=ls,
                            lw=2 if ls == '-' else 1.5, clip_on=False,
                            alpha=0.95)
            # both rotated curves lie on zero and hide each other
            g = d[(d['rank'] == r) & (d.kind == 'rot') & (d.function == f)]
            if len(g) and not g.success.any():
                ax.text(0.97, 0.10, 'rotiert: Iso und Bibliothek 0/15',
                        transform=ax.transAxes, ha='right', fontsize=7.5,
                        color=C.MUTED)
            C.log_axis(ax, 'x', lo, hi)
            ax.set_ylim(-0.03, 1.05)
            ax.tick_params(axis='x', labelsize=7)
            if i == 0:
                ax.set_title(f)
            if i == len(RANKS) - 1:
                ax.set_xlabel('Evaluierungen')
            if j == 0:
                rank_txt = 'voller Rang' if r == 'full' else r.replace(
                    '=', ' = ')
                ax.set_ylabel(f'{rank_txt}\ngelöste Läufe (Anteil)')
    handles = [plt.Line2D([], [], color=COLOR[s], lw=2) for s in SOLVERS]
    handles += [plt.Line2D([], [], color=C.MUTED, lw=2, ls=ls)
                for ls in ('-', '--')]
    fig.legend(handles, ['CMA-ES', 'Bibliotheks-DLR', 'Iso', 'rotiert',
                         'unrotiert'], loc='lower center', ncol=5)
    fig.suptitle(TITLE, x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    fig.savefig(path)
    plt.close(fig)


TITLE = ('I3: Bei vollem Rang ist Iso rotiert so gut wie unrotiert (wie '
         'CMA-ES), die Bibliotheks-DLR nicht.\nBei Rang 10 und 1 lösen '
         'rotiert weder Iso noch Bibliothek Ellipsoid und Discus.')


def main():
    out = HERE / 'results' / 'I3'
    out.mkdir(parents=True, exist_ok=True)
    d = load()
    lines = tables(d)
    (out / 'I3_table.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    ecdf_plot(d, out / 'I3_ecdf.png')


if __name__ == '__main__':
    main()
