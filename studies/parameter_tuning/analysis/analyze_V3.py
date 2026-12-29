"""Three-way comparison at n = 300: CMA-ES (C), DLR Standard (S), LM-MA-ES (L).

Applies the rules fixed in PLAN_DREIERVERGLEICH.md, section 6. C and S on the
unrotated functions come from stage F2 of the parameter study, the rest from
V3; Rosenbrock (V4) is reported without a verdict. Writes
results/V3/V3_table.txt, V3_cost.png and V3_curves.png.

Usage: analyze_V3.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_V import show, stats  # noqa: E402  (adds the path of common)
from common import AQUA, CMA_GRAY, INK, MUTED, ORANGE, fmt_k, style  # noqa: E402

CSV = ROOT / 'csv_data' / 'results'
F2 = ROOT.parent / 'parameter_study' / 'csv_data' / 'results'
PLAIN = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid']
TURNED = ['Turned Bent-Cigar', 'Turned Discus', 'Turned Ellipsoid']
ORDER = PLAIN + TURNED + ['Rosenbrock']
FACTOR_E, FACTOR_T = 1.25, 1.5
NAMES = {'C': 'CMA-ES', 'S': 'DLR Standard', 'L': 'LM-MA-ES'}
COLOR = {'C': CMA_GRAY, 'S': ORANGE, 'L': AQUA}
MARKER = {'C': '^', 'S': 's', 'L': 'D'}
PAIRS = [('S', 'C'), ('S', 'L'), ('L', 'C')]


def method(label):
    if label.startswith('LM-MA-ES'):
        return 'L'
    if label.startswith('CMA-ES korr.'):
        return 'C'
    return 'S' if '| adaptive |' in label else None


def load():
    frames = [pd.read_csv(F2 / 'F2' / 'F2.csv')]
    frames += [pd.read_csv(p) for p in (CSV / 'V3' / 'V3.csv',
                                        CSV / 'V4' / 'V4.csv') if p.exists()]
    df = pd.concat(frames, ignore_index=True)
    df['method'] = df.label.map(method)
    df = df[df.method.notna()]
    assert set(df.n) == {300}
    assert not df.duplicated(['method', 'function', 'seed']).any()
    return df


def compare(x, y, a, b, key, factor):
    """Better of a and b for ERT ('ert') or time ('time'): a, b, '=' (within
    the factor), '?' (open) or '-' (nobody solves)."""
    if x['k'] and y['k']:
        q = x[key] / y[key]
        return (a if q <= 1 / factor else b if q >= factor else '='), q
    if x['k'] or y['k']:
        who, z = (a, x) if x['k'] else (b, y)
        return (who if z['k'] >= 2 else '?'), np.nan
    return '-', np.nan


def table(st):
    lines = [f'{"Funktion":24s} V  geloest  ERT         Zeit/Loesung  '
             'Median f   Rang   nicht geloest wegen']
    for f in ORDER:
        for i, m in enumerate('CSL'):
            name = show(f) if i == 0 else ''
            s = st.get((f, m))
            if s is None:
                lines.append(f'{name:24s} {m}  fehlt')
                continue
            t = f'{s["time"] / 60:8.1f} min' if s['k'] else '       -    '
            rank = f'{s["rank"]:5.1f}' if m == 'S' else '    -'
            lines.append(f'{name:24s} {m}  {s["k"]}/{s["N"]}      '
                         f'{fmt_k(s["ert"]):10s} {t}  {s["f"]:9.2e} {rank}   '
                         f'{s["stops"]}')
    return lines + ['']


def verdicts(st):
    lines = ['Vergleich je Paar: besseres Verfahren (Verhaeltnis erstes / '
             'zweites); "=" gleichauf, "?" offen, "-" keiner loest',
             f'{"":24s} ' + ''.join(f'{f"{a} gegen {b}":^28s}'
                                    for a, b in PAIRS),
             f'{"Funktion":24s} ' + f'{"Evaluierungen":>14s}{"Zeit":>14s}' * 3]
    for name, functions in (('achsenparallel und Doppelsumme', PLAIN),
                            ('gedreht', TURNED)):
        lines.append(f'-- {name} --')
        for f in functions:
            row = f'{show(f):24s} '
            for a, b in PAIRS:
                for key, factor in (('ert', FACTOR_E), ('time', FACTOR_T)):
                    if (f, a) not in st or (f, b) not in st:
                        row += f'{"fehlt":>14s}'
                        continue
                    win, q = compare(st[f, a], st[f, b], a, b, key, factor)
                    cell = win if np.isnan(q) else f'{win} ({q:.2f})'
                    row += f'{cell:>14s}'
            lines.append(row)
    return lines + ['']


def rotation(st):
    lines = ['Wirkung der Drehung: ERT gedreht / ungedreht '
             f'(deutlich ab Faktor {FACTOR_E})']
    for t in TURNED:
        f = t.replace('Turned ', '')
        for m in 'CSL':
            if (f, m) not in st or (t, m) not in st:
                continue
            x, y = st[f, m], st[t, m]
            if x['k'] and y['k']:
                q = y['ert'] / x['ert']
                big = q >= FACTOR_E or q <= 1 / FACTOR_E
                txt = f'{q:.2f}{"  deutlich" if big else ""}'
            elif x['k'] or y['k']:
                txt = ('nur ' + ('ungedreht' if x['k'] else 'gedreht')
                       + ' geloest  deutlich')
            else:
                txt = 'in keiner Fassung geloest'
            lines.append(f'  {f:12s} {NAMES[m]:13s} {txt}')
    return lines + ['']


def plot_cost(st):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, key, scale, label in (
            (axes[0], 'ert', 1, 'Evaluierungen je gelöstem Lauf'),
            (axes[1], 'time', 60, 'Rechenzeit je gelöstem Lauf (min)')):
        vals = [s[key] / scale for s in st.values() if s['k']]
        fail = max(vals) * 4
        for i, f in enumerate(ORDER):
            for m, dy in zip('CSL', (-0.22, 0, 0.22)):
                s = st.get((f, m))
                if s is None:
                    continue
                x = s[key] / scale if s['k'] else fail
                ax.plot(x, i + dy, MARKER[m], ms=7, color=COLOR[m], mew=1.6,
                        mfc=COLOR[m] if s['k'] else 'white', zorder=3)
                if 0 < s['k'] < s['N']:
                    ax.annotate(f'{s["k"]}/{s["N"]}', (x, i + dy),
                                xytext=(7, -3), textcoords='offset points',
                                fontsize=7, color=MUTED)
        ax.set_xscale('log')
        ax.axvline(fail / 2, color=MUTED, lw=0.8, ls=':')
        ax.text(fail, -0.62, 'nicht\ngelöst', ha='center', va='bottom',
                fontsize=8, color=MUTED)
        ax.set_xlim(min(vals) / 1.6, fail * 1.8)
        ax.set_xlabel(label)
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(len(ORDER)), [show(f) for f in ORDER])
    axes[0].set_ylim(len(ORDER) - 0.5, -0.6)
    fig.legend(handles=[plt.Line2D([], [], ls='', marker=MARKER[m], ms=7,
                                   color=COLOR[m], label=NAMES[m])
                        for m in 'CSL'], loc='upper center', ncol=3,
               fontsize=9)
    fig.suptitle('Aufwand bis $10^{-8}$ bei $n=300$', x=0.02, y=0.985,
                 ha='left', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_curves():
    fig, axes = plt.subplots(3, 3, figsize=(10, 8))
    folders = [F2 / 'traces' / 'F2', CSV / 'traces' / 'V3',
               CSV / 'traces' / 'V4']
    for ax, f in zip(axes.flat, ORDER):
        for folder in folders:
            for p in folder.glob(f'{f.replace(" ", "_")}__*.csv'):
                m = ('L' if 'LM-MA-ES' in p.name else
                     'C' if 'CMA-ES_korrp' in p.name else
                     'S' if '__adaptive__' in p.name else None)
                if m is None:
                    continue
                t = pd.read_csv(p, usecols=['evals', 'f_best'])
                if t.empty:
                    continue
                idx = np.unique(np.geomspace(1, len(t), 400).astype(int)) - 1
                ax.plot(t.evals.iloc[idx], t.f_best.iloc[idx].clip(1e-8),
                        color=COLOR[m], lw=1.2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(show(f), fontsize=9)
    fig.legend(handles=[plt.Line2D([], [], color=COLOR[m], label=NAMES[m])
                        for m in 'CSL'], loc='upper center', ncol=3)
    fig.supxlabel('Evaluierungen', fontsize=9)
    fig.supylabel('bester Funktionswert', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def main():
    df = load()
    st = stats(df)
    lines = ['Dreiervergleich bei n = 300 (Stufen V3, V4; C und S ungedreht '
             'aus F2)', 'C = CMA-ES, S = DLR Standard, L = LM-MA-ES', '']
    lines += table(st) + verdicts(st) + rotation(st)
    counts = df.groupby(['function', 'method']).size()
    missing = [(f, m) for f in ORDER for m in 'CSL'
               if counts.get((f, m), 0) != (5 if f == 'Rosenbrock' else 3)]
    if missing:
        lines.append(f'UNVOLLSTAENDIG, vorlaeufig: {missing}')
    text = '\n'.join(lines)
    print(text)
    out = ROOT / 'results' / 'V3'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'V3_table.txt').write_text(text + '\n', encoding='utf-8')
    style()
    plot_cost(st).savefig(out / 'V3_cost.png')
    plot_curves().savefig(out / 'V3_curves.png')


if __name__ == '__main__':
    main()
