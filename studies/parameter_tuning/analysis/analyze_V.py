"""Evaluate the comparison DLR vs. LM-MA-ES at n = 1000 (stages V1, V2).

Applies the rules fixed in PLAN_VERGLEICH.md, sections 4, 8 and 9, and writes
results/V/V_table.txt, V_evals.png and V_curves.png. With a single seed
(V1 only) the tables are written without any verdict.

Usage: analyze_V.py V1 | analyze_V.py V1 V2
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'parameter_study' / 'analysis'))
from common import AQUA, BLUE, GRID, INK, MUTED, ORANGE, fmt_k, style  # noqa: E402

CSV = ROOT / 'csv_data' / 'results'
GROUPS = {
    'G1 achsenparallel': ['Sphere', 'Ellipsoid', 'Discus', 'Bent-Cigar',
                          'Sum of Diff Powers'],
    'G2 gedreht': ['Turned Ellipsoid', 'Turned Discus', 'Turned Bent-Cigar',
                   'Turned Sum of Diff Powers'],
    'G3 abhaengige Koordinaten': ['Rosenbrock', 'Rotated Ellipsoid'],
    'G4 multimodal': ['Rastrigin', 'Ackley', 'Griewank']}
UNTUNED = GROUPS['G2 gedreht'] + ['Rastrigin', 'Griewank']
# LM-MA-ES in the paper, n = 1024, target 1e-10, read off Fig. 3 of
# arXiv:1705.06693 (about 10 %); rotation does not matter for LM-MA-ES
PAPER = {'Sphere': 0.08e6, 'Ellipsoid': 16e6, 'Discus': 5e6,
         'Bent-Cigar': 2e6, 'Sum of Diff Powers': 2e6, 'Rosenbrock': 14e6}
PAPER |= {f'Turned {k}': v for k, v in PAPER.items()
          if k not in ('Sphere', 'Rosenbrock')}
FACTOR, F_FACTOR, F_FACTOR_MULTI = 1.25, 10.0, 1.25
NAMES = {'A': 'DLR, Regel A', 'S': 'DLR Standard', 'L': 'LM-MA-ES'}
STOP = {'MAX_ITER_REACHED': 'Budget', 'MAX_COND_NUM_EXCEEDED': 'Kondition',
        'SIGMA_BELOW_THRESH': 'Sigma zu klein'}
COLOR = {'A': BLUE, 'S': ORANGE, 'L': AQUA}
MARKER = {'A': 'o', 'S': 's', 'L': 'D'}


def show(function):
    return {'Rotated Ellipsoid': 'Doppelsumme'}.get(
        function, function.replace('Turned ', '') + ' (gedreht)'
        if function.startswith('Turned') else function)


def method(label):
    if label.startswith('LM-MA-ES'):
        return 'L'
    return 'A' if 'rule=A' in label else 'S'


def load(stages):
    df = pd.concat([pd.read_csv(CSV / s / f'{s}.csv') for s in stages],
                   ignore_index=True)
    df['method'] = df.label.map(method)
    assert not df.duplicated(['method', 'function', 'seed']).any()
    return df


def stats(df):
    out = {}
    for (f, m), g in df.groupby(['function', 'method']):
        k = int(g.success.sum())
        out[f, m] = {
            'k': k, 'N': len(g), 'f': g.f_best.median(),
            'ert': g.evals.sum() / k if k else np.inf,
            'time': g.wall_time.sum() / k if k else np.inf,
            'wall': g.wall_time.median(), 'rank': g.mean_rank.mean(),
            'stops': ', '.join(
                f'{n}x {STOP.get(k, k[:40])}' for k, n in
                g[g.success == 0].stop.value_counts().items())}
    return out


def compare(st, f, a, b):
    """Winner of a against b on f ('-' = draw) and the reason."""
    x, y = st[f, a], st[f, b]
    if x['k'] and y['k']:
        q = y['ert'] / x['ert']
        win = a if q >= FACTOR else b if q <= 1 / FACTOR else '-'
        why = f'ERT {b}/{a} = {q:.2f}'
    elif x['k'] or y['k']:
        who, z = (a, x) if x['k'] else (b, y)
        win = who if z['k'] >= 2 else '-'
        why = f'nur {who} loest ({z["k"]}/{z["N"]})'
    else:
        need = F_FACTOR_MULTI if f in GROUPS['G4 multimodal'] else F_FACTOR
        q = y['f'] / x['f']
        win = a if q >= need else b if q <= 1 / need else '-'
        why = f'keiner loest, f {b}/{a} = {q:.3g}'
    if win == a and b == 'L' and f in PAPER:
        lead = PAPER[f] / x['ert']
        why += f', Paper/{a} = {lead:.2f}'
        if lead < FACTOR:
            win, why = '-', why + ' -> kein Sieg (Paper)'
    return win, why


def verdict(st, a, b):
    lines, groups = [f'== {NAMES[a]} ({a}) gegen {NAMES[b]} ({b}) =='], []
    results = {}
    for name, functions in GROUPS.items():
        for f in functions:
            results[f] = compare(st, f, a, b)
        wins = [results[f][0] for f in functions]
        na, nb = wins.count(a), wins.count(b)
        g = a if na > nb else b if nb > na else '-'
        groups.append(g)
        lines.append(f'{name}: {a} {na}, {b} {nb}, unentschieden '
                     f'{wins.count("-")}  => {g}')
        lines += [f'    {show(f):30s} {results[f][0]}   {results[f][1]}'
                  for f in functions]
    total = (a if groups.count(a) >= 3 else b if groups.count(b) >= 3
             else 'haengt vom Funktionstyp ab')
    lines.append(f'Gesamt: {a} {groups.count(a)} Gruppen, {b} '
                 f'{groups.count(b)} Gruppen  => {total}')
    wins = [results[f][0] for f in UNTUNED]
    lines.append(f'Nicht beim Einstellen benutzt (G2, Rastrigin, Griewank): '
                 f'{a} {wins.count(a)}, {b} {wins.count(b)}, unentschieden '
                 f'{wins.count("-")}')
    lost = [g for g, fs in GROUPS.items() for f in fs if results[f][0] == b]
    lines.append(f'{a} verliert {len(lost)} Funktionen aus '
                 f'{len(set(lost))} Gruppen')
    return lines + ['']


def table(st):
    lines = [f'{"Funktion":30s} V  geloest  ERT         Zeit/Loesung  '
             'Median f   Rang   nicht geloest wegen']
    for functions in GROUPS.values():
        for f in functions:
            for m in 'ASL':
                s = st[f, m]
                t = f'{s["time"] / 60:8.1f} min' if s['k'] else '       -    '
                rank = '    -' if m == 'L' else f'{s["rank"]:5.1f}'
                lines.append(
                    f'{show(f) if m == "A" else "":30s} {m}  '
                    f'{s["k"]}/{s["N"]}      {fmt_k(s["ert"]):10s} {t}  '
                    f'{s["f"]:9.2e} {rank}   {s["stops"]}')
            if f in PAPER:
                lines.append(f'{"":30s} Paper        {fmt_k(PAPER[f])}')
    return lines + ['']


def plot_evals(st, seeds):
    order = [f for fs in GROUPS.values() for f in fs]
    y, pos, ticks = 0, {}, []
    for fs in GROUPS.values():
        for f in fs:
            pos[f] = y
            y += 1
        y += 0.6
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    fail = 3e8
    for f in order:
        for m, dy in zip('ASL', (-0.22, 0, 0.22)):
            s = st[f, m]
            x = s['ert'] if s['k'] else fail
            ax.plot(x, pos[f] + dy, MARKER[m], ms=7, color=COLOR[m],
                    mfc=COLOR[m] if s['k'] else 'white', mew=1.6, zorder=3)
            if 0 < s['k'] < s['N']:
                ax.annotate(f'{s["k"]}/{s["N"]}', (x, pos[f] + dy),
                            xytext=(7, -3), textcoords='offset points',
                            fontsize=7, color=MUTED)
        if f in PAPER:
            ax.plot([PAPER[f]] * 2, [pos[f] - 0.38, pos[f] + 0.38],
                    color=INK, lw=1.4, zorder=2)
    ax.set_xscale('log')
    ax.set_xlim(5e4, 5e8)
    ax.set_xticks([1e5, 1e6, 1e7, 1e8, fail],
                  ['100 Tsd.', '1 Mio.', '10 Mio.', '100 Mio.', 'nicht\ngelöst'])
    ax.minorticks_off()
    ax.axvline(1.7e8, color=MUTED, lw=0.8, ls=':')
    ax.set_yticks([pos[f] for f in order], [show(f) for f in order])
    ax.invert_yaxis()
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Auswertungen je gelöstem Lauf (ERT) bis $10^{-8}$')
    handles = [plt.Line2D([], [], ls='', marker=MARKER[m], color=COLOR[m],
                          ms=7, label=NAMES[m]) for m in 'ASL']
    handles.append(plt.Line2D([], [], color=INK, lw=1.4,
                              label='LM-MA-ES im Paper ($10^{-10}$)'))
    ax.legend(handles=handles, loc='lower center', ncol=4,
              bbox_to_anchor=(0.42, 1.0), fontsize=8)
    fig.suptitle(f'Aufwand bei $n=1000$, Seeds {seeds}', fontsize=10,
                 color=INK)
    fig.tight_layout()
    return fig


def plot_curves(stages, df):
    order = [f for fs in GROUPS.values() for f in fs]
    fig, axes = plt.subplots(4, 4, figsize=(11, 9))
    for ax, f in zip(axes.flat, order):
        for stage in stages:
            folder = CSV / 'traces' / stage
            for p in folder.glob(f'{f.replace(" ", "_")}__*.csv'):
                m = ('L' if 'LM-MA-ES' in p.name else
                     'A' if 'rule-A' in p.name else 'S')
                t = pd.read_csv(p, usecols=['evals', 'f_best'])
                idx = np.unique(np.geomspace(1, len(t), 400).astype(int)) - 1
                ax.plot(t.evals.iloc[idx], t.f_best.iloc[idx].clip(1e-8),
                        color=COLOR[m], lw=1.3)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(show(f), fontsize=9)
    for ax in axes.flat[len(order):]:
        ax.axis('off')
    axes.flat[len(order)].legend(
        handles=[plt.Line2D([], [], color=COLOR[m], label=NAMES[m])
                 for m in 'ASL'], loc='center', fontsize=10)
    fig.supxlabel('Auswertungen', fontsize=9)
    fig.supylabel('bester Funktionswert', fontsize=9)
    fig.tight_layout()
    return fig


def main():
    stages = sys.argv[1:] or ['V1', 'V2']
    df = load(stages)
    st = stats(df)
    seeds = sorted(df.seed.unique())
    lines = [f'Vergleich bei n = 1000, Stufen {" ".join(stages)}, Seeds '
             + ', '.join(map(str, seeds)),
             'A = DLR mit Regel A, S = DLR Standard, L = LM-MA-ES', '']
    lines += table(st)
    if len(seeds) == 3 and len(df) == 126:
        lines += verdict(st, 'A', 'L') + verdict(st, 'A', 'S')
        # added after V2 was finished, same rules (PLAN_VERGLEICH.md, 11)
        lines += verdict(st, 'S', 'L')
    else:
        lines.append('Keine Wertung: nicht alle 126 Laeufe vorhanden.')
    out = ROOT / 'results' / ('V' if len(stages) > 1 else stages[0])
    out.mkdir(parents=True, exist_ok=True)
    text = '\n'.join(lines)
    print(text)
    (out / 'V_table.txt').write_text(text + '\n', encoding='utf-8')
    style()
    plot_evals(st, ', '.join(map(str, seeds))).savefig(out / 'V_evals.png')
    plot_curves(stages, df).savefig(out / 'V_curves.png')


if __name__ == '__main__':
    main()
