"""Analysis of stage D (PLAN.md, section 5): exact condition of C at large
learning-rate factors (diagnostics/cond_check.py).

Usage (from studies/learning_rate_study):
    python analysis/analyze_D.py

Writes results/D/D_table.txt and results/D/D_cond.png. Checks that the
checked runs equal the unchecked L1/L2 runs bitwise (iterations, f_best),
i.e. that the read-only callback did not change them.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'parameter_study' / 'analysis'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402  (Agg backend, palette)

CSV = HERE / 'csv_data' / 'results'
OUT = HERE / 'results' / 'D'
INV_EPS = 1.0 / np.finfo(np.float64).eps

CONFIG_NAME = {'adaptive': 'DLR Standard', 'r=1': 'DLR r = 1',
               'full': 'DLR voller Rang, Int. 1', 'cma': 'CMA-ES, Int. 1'}
CONFIG_COLOR = {'adaptive': C.BLUE, 'r=1': C.ORANGE, 'full': C.AQUA,
                'cma': C.CMA_GRAY}
ORDER = ['adaptive', 'r=1', 'full', 'cma']
TITLE = ('D (Seed 0): DLR r = 1 und Standard bleiben weit unter der '
         'Abbruchgrenze 1/eps (gestrichelt); CMA-ES bricht schon bei '
         'Kondition ≤ 1e7 ab,\nweil sein Test zusätzlich absolut '
         'lambda_min < 1e-14 prüft (Skala von C sinkt, sigma steigt); '
         'gepunktet: Lanczos-Schätzung')


def _config(label):
    return 'cma' if label.startswith('CMA') else label.split(' | ')[3]


def _safe(label):
    return (label.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))


def trace(row):
    path = (CSV / 'D' / 'traces' /
            f'{row.function.replace(" ", "_")}__n{row.n}__'
            f'{_safe(row.label)}__s{row.seed}.csv')
    return pd.read_csv(path) if path.exists() else None


def load():
    d = pd.read_csv(CSV / 'D' / 'D.csv', float_precision='round_trip')
    d['config'] = d.label.map(_config)
    ref = pd.concat([pd.read_csv(CSV / s / f'{s}.csv',
                                 float_precision='round_trip')
                     for s in ('L1', 'L2')], ignore_index=True)
    m = d.merge(ref[['label', 'function', 'n', 'seed', 'iterations',
                     'f_best']], on=['label', 'function', 'n', 'seed'],
                how='left', suffixes=('', '_ref'))
    d['same'] = ((m.iterations == m.iterations_ref)
                 & (m.f_best == m.f_best_ref)).to_numpy()
    d['has_ref'] = m.iterations_ref.notna().to_numpy()
    # first iteration at which the exact criterion would have stopped
    first = []
    for row in d.itertuples():
        t = trace(row)
        hit = t[t.stop_ex == 1] if t is not None else None
        first.append(int(hit.iteration.iloc[0]) if hit is not None
                     and len(hit) else -1)
    d['first_stop_ex'] = first
    return d


def table(d):
    lines = ['Stufe D: exakte Kondition von C bei großem Faktor f',
             '(max_C1 = max. exakte Kondition über alle geprüften Updates; '
             'stop_ex / stop_lz = Updates, in denen das Abbruchkriterium der '
             'Bibliothek mit exakten / Lanczos-Eigenwerten auslöst; '
             'C2_min = rel. Fehler der Lanczos-Schätzung von lambda_min, '
             'Median; C3 = Kondition relativ zur Hesse-Matrix am Ende)',
             '']
    nref = int(d.has_ref.sum())
    lines.append(f'Bitprüfung gegen L1/L2 (Iterationen, f_best): '
                 f'{int(d[d.has_ref].same.sum())} von {nref} gleich')
    lines.append('')
    for (grp, n), g0 in d.groupby(['group', 'n'], sort=True):
        lines.append(f'{grp} (n = {n})')
        lines.append(f'  {"Konfiguration":24s} {"f":>4s} {"Funktion":18s} '
                     f'{"k/N":>4s} {"max_C1":>9s} {"stop_ex":>8s} '
                     f'{"erstes":>7s} {"stop_lz":>8s} {"C2_min":>8s} '
                     f'{"C3":>9s}  Abbruch')
        for cfg in ORDER:
            for (fn, f), g in g0[g0.config == cfg].groupby(
                    ['function', 'lr_factor'], sort=False):
                fs = g.first_stop_ex[g.first_stop_ex >= 0]
                stops = ', '.join(f'{s} {c}' for s, c in
                                  g.stop.value_counts().items())
                # CMA-ES: no Lanczos replica, its own stop test is exact
                lz = (g.n_stop_ex >= 0).all()
                sx = str(int(g.n_stop_ex.sum())) if lz else '-'
                sl = str(int(g.n_stop_lz.sum())) if lz else '-'
                lines.append(
                    f'  {CONFIG_NAME[cfg]:24s} {f:4g} {fn:18s} '
                    f'{int(g.success.sum())}/{len(g)} '
                    f'{g.max_C1.max():9.2e} {sx:>8s} '
                    f'{(str(int(fs.min())) if len(fs) else "-"):>7s} '
                    f'{sl:>8s} '
                    f'{g.med_C2_min.median():8.2f} '
                    f'{g.final_C3.median():9.2e}  {stops}')
        lines.append('')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'D_table.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


def plot(d):
    """Exact condition (solid) and Lanczos-based condition (thin dashed)
    over the evaluations, seed 0, one panel per group and function."""
    panels = [('D1', 'Ellipsoid'), ('D1', 'Rotated Ellipsoid'),
              ('D1', 'Rosenbrock'), ('D2', 'Ellipsoid')]
    fig, axes = plt.subplots(1, len(panels), figsize=(14.5, 3.6),
                             sharey=True)
    for ax, (grp, fn) in zip(axes, panels):
        g = d[(d.group == grp) & (d.function == fn) & (d.seed == 0)]
        for row in g.itertuples():
            t = trace(row)
            if t is None or t.empty:
                continue
            col = CONFIG_COLOR[row.config]
            name = f'{CONFIG_NAME[row.config]}, f = {row.lr_factor:g}'
            ls = '-' if row.lr_factor in (16, 64, 8) else '-.'
            ax.plot(t.evals, t.C1, color=col, lw=1.6, ls=ls, label=name)
            if np.isfinite(t.lz_max).any():
                ax.plot(t.evals, t.lz_max / t.lz_min, color=col, lw=0.8,
                        ls=':')
        ax.axhline(INV_EPS, color=C.MUTED, lw=0.8, ls='--')
        ax.set_yscale('log')
        ax.set_xscale('log')
        ax.set_xlabel('Evaluierungen')
        ax.set_title(f'{fn}, n = {g.n.iloc[0] if len(g) else ""}')
    axes[0].set_ylabel('Kondition von C (exakt; gepunktet: Lanczos)')
    # one shared legend below the panels (labels unique over all panels)
    handles = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    order = sorted(handles, key=lambda s: (s.split(',')[0], len(s), s))
    fig.legend([handles[k] for k in order], order, loc='lower center',
               ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(TITLE or 'Stufe D: exakte Kondition von C, Seed 0 '
                 '(gestrichelt waagerecht: Abbruchgrenze 1/eps)')
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / 'D_cond.png', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    C.style()
    d = load()
    table(d)
    plot(d)
