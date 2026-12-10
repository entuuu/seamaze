"""Stage T3 (PLAN.md, sections 0.3, 5 and 6): evaluation of the T2 choice W.

New runs: csv_data/results/T3a ... T3d. Reused runs: stages A, B, F2 of the
parameter study (CSV) and L1, L2 of the learning-rate study. The L CSVs are
git-ignored, so their runs are read from the tracked run logs (evals,
success, mean rank per seed). Parts without new runs are skipped.

Writes results/T3/T3_table.txt, T3_q.png and T3_pareto.png.

Rules (fixed before the runs)
- ERT = evaluations of all runs / successes; no success: 2 N budget. Runs
  stopped by the wall-time cap are undecided: left out and counted.
- q = ERT / ERT CMA-ES (f = 1); geometric mean of q capped at 10. Second
  comparison against CMA-ES f = 4 (both methods tuned).
- Constraint against DLR Standard: ERT at most 1.15 x (Rosenbrock 1.3 x),
  success rate not lower.
- Model time = ERT / lambda x time per iteration, interpolated in log(rank)
  from stage F1 (n = 100, lambda = 17 and n = 300, lambda = 21; not for
  lambda = 68). F1 used the automatic interval, W updates every generation:
  for W it is a lower bound at rank > 1.
- Rastrigin is never solved: median final value only.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PS = HERE.parent / 'parameter_study'
LR = HERE.parent / 'learning_rate_study'
sys.path.insert(0, str(PS / 'analysis'))

import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (backend set in common)

NEW = HERE / 'csv_data' / 'results'     # new runs
OUT = HERE / 'results' / 'T3'
BUDGET_FACTOR = 3e4
CAP = 10.0
LIMIT = {'Rosenbrock': 1.3}          # all other functions 1.15
CONF = ['W', 'DLR Standard', 'DLR f=16', 'CMA-ES f=1', 'CMA-ES f=4']
COLOR = dict(zip(CONF, [C.BLUE, C.ORANGE, C.AQUA, C.INK, C.MAGENTA]))
MARKER = dict(zip(CONF, ['o', 's', '^', 'D', 'v']))

ADAPT = 'adaptive | tol=0.01 | int=auto'
HOLDOUT = ['Sum of Diff Powers', 'Ackley']
# part: (title, n, lambda, functions)
PARTS = {
    'T3a': ('n = 100, lambda = 17', 100, 17, C.SMOOTH),
    'T3b': ('n = 100, lambda = 68', 100, 68, C.SMOOTH),
    'T3c': ('n = 300, lambda = 21', 300, 21,
            ['Sphere', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid']),
    'T3d': ('Hold-out, n = 100, lambda = 17', 100, 17, HOLDOUT)}


def n_expected(part, f):
    return 3 if part == 'T3c' else 10 if f == 'Rosenbrock' else 5


def conf_of(label, lam):
    """Configuration name of a label, None for other configurations."""
    head = f'lam={lam} | s0=0.3 | '
    return {f'DLR-tune | {head}B=full | f1u=16 fmuu=16 g1=1 gmu=1 tol=0.01 '
            'q=0.95 bs=32 pu=5 pd=2 k=0 D=0': 'W',
            f'DLR | {head}{ADAPT}': 'DLR Standard',
            f'DLR | {head}{ADAPT} | lr=16': 'DLR f=16',
            f'CMA-ES korr. | {head}int=1': 'CMA-ES f=1',
            f'CMA-ES korr. | {head}int=1 | lr=4': 'CMA-ES f=4'}.get(label)


LOG_ROW = re.compile(
    r'^\[\d+/\d+ +\d+s\] (?P<label>.+? \| lr=\S+) +(?P<function>\S.*?) +'
    r's=(?P<seed>\d+) ok=(?P<success>\d) f=(?P<f_best>\S+) '
    r'evals= *(?P<evals>\d+) r= *(?P<mean_rank>\S+) k= *\S+ '
    r't= *(?P<wall_time>\S+)s (?P<stop>.+)$')


def read_log(stage):
    """Runs of an L stage from its log, the last line of a run wins."""
    rows = [m.groupdict() for line in
            (LR / 'results' / 'logs' / f'{stage}.log').read_text(
                encoding='utf-8', errors='replace').splitlines()
            if (m := LOG_ROW.match(line))]
    d = pd.DataFrame(rows)
    for c in ('seed', 'success', 'evals'):
        d[c] = d[c].astype(int)
    for c in ('f_best', 'mean_rank', 'wall_time'):
        d[c] = d[c].astype(float)
    return d.drop_duplicates(['label', 'function', 'seed'], keep='last')


def load_part(part):
    """New and reused runs of a part; None if the new runs are missing."""
    _, _, lam, funcs = PARTS[part]
    new = NEW / part / f'{part}.csv'
    if not new.exists():
        return None
    ps = {'T3a': 'A', 'T3b': 'B', 'T3c': 'F2'}.get(part)
    lrs = {'T3a': 'L1', 'T3c': 'L2'}.get(part)
    frames = [pd.read_csv(new)]
    if ps:
        frames.append(pd.read_csv(PS / 'csv_data' / 'results' / ps
                                  / f'{ps}.csv'))
    if lrs:
        frames.append(read_log(lrs))
    d = pd.concat(frames, ignore_index=True)
    d['conf'] = [conf_of(x, lam) for x in d.label]
    d = d[d.conf.notna()]
    if part == 'T3b':                     # Rastrigin not part of T3b
        d = d[d.function.isin(funcs)]
    dup = d.duplicated(['conf', 'function', 'seed'])
    if dup.any():
        raise ValueError(f'{part}: {int(dup.sum())} doppelte Läufe')
    return d


def stats(d, part):
    """One row per (configuration, function)."""
    _, n, lam, funcs = PARTS[part]
    rows = []
    for c in CONF:
        for f in funcs:
            g = d[(d.conf == c) & (d.function == f)]
            capped = g.stop.astype(str).str.contains('WALL_TIME')
            g = g[~capped]
            k, N = int(g.success.sum()), len(g)
            ert = (g.evals.sum() / k if k else
                   2 * N * BUDGET_FACTOR * n if N else np.nan)
            rows.append({
                'conf': c, 'function': f, 'k': k, 'N': N,
                'fehlt': n_expected(part, f) - N - int(capped.sum()),
                'capped': int(capped.sum()), 'ert': ert,
                'rank': g.mean_rank.mean() if N else np.nan,
                'model': ert / lam * ms_per_iter(n, lam, c, g.mean_rank.mean())
                / 1e3 if N else np.nan,
                'crash': int(g.stop.astype(str).str.startswith(
                    'EXCEPTION').sum())})
    s = pd.DataFrame(rows)
    ref = {c: s[s.conf == c].set_index('function').ert
           for c in ('CMA-ES f=1', 'CMA-ES f=4')}
    s['q'] = s.ert / s.function.map(ref['CMA-ES f=1'])
    s['q4'] = s.ert / s.function.map(ref['CMA-ES f=4'])
    return s


_F1 = None


def ms_per_iter(n, lam, conf, rank):
    """Time per iteration (ms) from F1, NaN where F1 has no data."""
    global _F1
    if _F1 is None:
        _F1 = pd.read_csv(PS / 'csv_data' / 'results' / 'F1' / 'F1.csv')
    if (n, lam) not in ((100, 17), (300, 21)):
        return np.nan
    d = _F1[_F1.n == n].set_index('label').iter_ms_mean
    if conf.startswith('CMA'):
        return float(d[d.index.str.contains('CMA')
                       & d.index.str.contains('int=1 ', regex=False)].iloc[0])
    pts = [(r, float(d[d.index.str.contains(f'| r={r} |', regex=False)]
                     .iloc[0])) for r in (1, 5, 20, 50)]
    return float(np.interp(np.log(rank), np.log([p[0] for p in pts]),
                           [p[1] for p in pts]))


def geo(q):
    return float(np.exp(np.log(q.clip(upper=CAP)).mean()))


def constraint(s, conf):
    """(holds, list of violations) against DLR Standard."""
    a = s[s.conf == conf].set_index('function')
    b = s[s.conf == 'DLR Standard'].set_index('function')
    bad = []
    for f in a.index:
        if not a.N[f] or not b.N[f]:
            bad.append(f'{f} (Daten fehlen)')
        elif a.ert[f] > LIMIT.get(f, 1.15) * b.ert[f]:
            bad.append(f'{f} (ERT {a.ert[f] / b.ert[f]:.2f}x)')
        elif a.k[f] / a.N[f] < b.k[f] / b.N[f]:
            bad.append(f'{f} ({a.k[f]}/{a.N[f]} gegen {b.k[f]}/{b.N[f]})')
    return not bad, bad


def report(part, d, s, add):
    title, _, _, funcs = PARTS[part]
    add(f'== {part}: {title}, Budget 3e4 n ==')
    miss = s[s.fehlt != 0]
    for r in miss.itertuples():
        add(f'ACHTUNG: {r.conf}, {r.function}: {r.fehlt} Läufe fehlen')
    if s.capped.sum():
        add(f'Läufe an der Wandzeitgrenze (nicht gewertet): {s.capped.sum()}')
    if s.crash.sum():
        add(f'Abstürze (als Fehlschlag gewertet): {s.crash.sum()}')

    def tab(col, fmt):
        t = s.pivot(index='conf', columns='function', values=col)
        return t.loc[CONF, funcs].map(
            lambda v: '-' if pd.isna(v) else fmt.format(v))
    add('-- q = ERT / ERT CMA-ES f=1 --')
    t = tab('q', '{:.2f}')
    g = s.groupby('conf')
    t['geom. Mittel'] = [f'{geo(g.get_group(c).q):.2f}' for c in CONF]
    t['gegen CMA f=4'] = [f'{geo(g.get_group(c).q4):.2f}' for c in CONF]
    add(t.to_string())
    s['kN'] = s.k.astype(str) + '/' + s.N.astype(str)
    for col, fmt, head in (
            ('ert', '{:.4g}', 'ERT'), ('kN', '{}', 'k/N'),
            ('rank', '{:.1f}', 'mittlerer Rang'),
            ('model', '{:.3g}', 'Modellzeit bis zum Ziel in s (ERT / lambda '
             'x F1-Zeit je Iteration; W: untere Grenze)')):
        if s[col].isna().all():
            continue
        add(f'-- {head} --')
        add(tab(col, fmt).to_string())
    for c in ('W', 'DLR f=16'):
        ok, bad = constraint(s, c)
        add(f'Nebenbedingung gegen DLR Standard, {c}: '
            + ('erfüllt' if ok else 'verletzt: ' + ', '.join(bad)))
    if part == 'T3a':
        r = d[d.function == 'Rastrigin']
        add('-- Rastrigin: Median des Endwerts (k/N) --')
        for c in CONF:
            x = r[r.conf == c]
            if len(x):
                add(f'  {c:14s} {x.f_best.median():.4g}  '
                    f'({int(x.success.sum())}/{len(x)})')
    add('')


def log_axis(ax, axis, lo, hi):
    """C.log_axis with ticks below 1; few ticks on wide ranges."""
    steps = (1, 2, 5) if hi / lo < 100 else (1,)
    ticks = [m * 10.0 ** e for e in range(-3, 9) for m in steps
             if lo <= m * 10.0 ** e <= hi]
    getattr(ax, f'set_{axis}scale')('log')
    getattr(ax, f'set_{axis}ticks')(ticks, [C._short(t) for t in ticks])
    getattr(ax, f'set_{axis}ticks')([], minor=True)
    getattr(ax, f'set_{axis}lim')(lo, hi)


def plot_q(res, path):
    """q per function, one panel per part."""
    C.style()
    parts = list(res)
    fig, axes = plt.subplots(1, len(parts), figsize=(3.1 * len(parts) + 1, 4),
                             squeeze=False)
    for ax, part in zip(axes[0], parts):
        s, funcs = res[part], PARTS[part][3]
        ys = np.arange(len(funcs))[::-1]
        for i, c in enumerate(CONF):
            if c == 'CMA-ES f=1':
                continue
            q = s[s.conf == c].set_index('function').q[funcs]
            ax.scatter(q, ys + 0.12 * (2 - i), s=42, color=COLOR[c],
                       marker=MARKER[c], ec='white', lw=1, zorder=3)
        none = s[(s.k == 0) & (s.conf == 'W')]
        for r in none.itertuples():
            ax.annotate(f'W, f=16: 0/{r.N} gelöst', (r.q, ys[funcs.index(
                r.function)]), xytext=(0, -14), textcoords='offset points',
                ha='right', fontsize=7.5, color=C.MUTED)
        ax.axvline(1, color=COLOR['CMA-ES f=1'], lw=1, ls='--', zorder=1)
        ax.set_yticks(ys, funcs)
        ax.set_ylim(-0.6, len(funcs) - 0.4)
        vals = s.q.dropna()
        log_axis(ax, 'x', *C.bounds(vals))
        ax.set_title(f'{part}: {PARTS[part][0]}'.replace('lambda', 'λ'),
                     fontsize=8.5)
        ax.set_xlabel('ERT / ERT CMA-ES', fontsize=8)
    hs = [plt.Line2D([], [], ls='--' if c == 'CMA-ES f=1' else '', lw=1,
                     color=COLOR[c], ms=6,
                     marker='' if c == 'CMA-ES f=1' else MARKER[c], label=c)
          for c in CONF]
    fig.legend(handles=hs, loc='lower center', ncol=5, fontsize=8)
    fig.suptitle('T3: W hält auf neuen Seeds, bei n = 300 und auf neuen '
                 'Funktionen, scheitert aber bei λ = 68 auf Rosenbrock',
                 x=0.01, ha='left', fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_pareto(res, path):
    """ERT against model time, one panel per function (T3a, else T3c)."""
    C.style()
    part = 'T3a' if 'T3a' in res else 'T3c'
    s, funcs = res[part], PARTS[part][3]
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.6), squeeze=False)
    for ax in axes.flat[len(funcs):]:
        ax.axis('off')
    for ax, f in zip(axes.flat, funcs):
        g = s[s.function == f].set_index('conf')
        for c in CONF:
            ax.scatter(g.ert[c], g.model[c], s=50, color=COLOR[c],
                       marker=MARKER[c], ec='white', lw=1, zorder=3, label=c)
        log_axis(ax, 'x', *C.bounds(g.ert.dropna(), 1.5))
        log_axis(ax, 'y', *C.bounds(g.model.dropna(), 1.5))
        ax.set_title(f, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel('ERT (Evaluierungen)', fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel('Modellzeit (s)', fontsize=8)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=5, fontsize=8)
    fig.suptitle(f'{part}: W ist überall außer auf dem Rotated Ellipsoid '
                 'am besten oder gleichauf (links unten ist besser)', x=0.01,
                 ha='left', fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines, res = [], {}
    for part in PARTS:
        d = load_part(part)
        if d is None:
            lines.append(f'{part}: noch keine Läufe\n')
            continue
        s = stats(d, part)
        res[part] = s
        report(part, d, s, lines.append)
    text = '\n'.join(lines) + '\n'
    print(text)
    if not res:
        return
    (OUT / 'T3_table.txt').write_text(text, encoding='utf-8')
    plot_q(res, OUT / 'T3_q.png')
    if {'T3a', 'T3c'} & set(res):
        plot_pareto(res, OUT / 'T3_pareto.png')


if __name__ == '__main__':
    main()
