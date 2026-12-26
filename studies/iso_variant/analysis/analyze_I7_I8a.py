"""Tables for stage I7 (iso with adaptive rank at n = 100, 200, 300 and the
waiting time of the probe rule) and stage I8a (existing automatic update
interval).

Usage (from studies/iso_variant): python analysis/analyze_I7_I8a.py
Own runs: csv_data/results/I7, I8a. References (seeds 0-2 only):
    iso, wait 1000, n = 100   I4n; random function: I6 (factor 5, wait 1000)
    CMA-ES, library n = 100   ../parameter_study stage A (interval 1)
    CMA-ES, library n = 300   ../parameter_study stage F2 (the library has
                              the automatic interval there)
Output: results/I7/I7_table.txt and results/I8a/I8a_table.txt.

The verdicts use the criteria fixed in PLAN.md (stage I7) before the runs.
Evaluations: median over the successful runs, (k/N) if not all succeeded.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
OWN = HERE / 'csv_data' / 'results'
PARAM = HERE.parent / 'parameter_study' / 'csv_data' / 'results'
DIMS = (100, 200, 300)
KAPPAS = {100: {29: 0.02, 73: 0.05, 147: 0.10},
          200: {100: 0.02, 250: 0.05, 501: 0.10, 3506: 0.7},
          300: {198: 0.02, 495: 0.05, 1000: 0.10, 6929: 0.7}}
HORIZON = {100: 1469, 200: 5008, 300: 9899}         # 1 / c_mu
FUNCS = ['Bent-Cigar', 'Discus', 'Rotated Ellipsoid', 'Ellipsoid']
MAX_LOSS, MAX_RANDOM_RANK, MAX_CMA = 1.20, 6, 1.10
PROBE = 'sel=logdev | K=B | rule=probe | aug=worst | r0=10'


def read(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=['label', 'function', 'n', 'seed', 'success'])


def load_iso():
    d = read(OWN / 'I7' / 'I7.csv')
    d = d[d.label.str.startswith('DLR-Iso')]
    d = d.assign(wait=d.label.str.extract(r'wait=(\d+)')[0].astype(int))
    r = read(OWN / 'I4n' / 'I4n.csv')
    r = r[r.label.str.endswith(PROBE) & r.function.isin(FUNCS)]
    x = read(OWN / 'I6' / 'I6.csv')
    x = x[x.label.str.contains(r'fac=5 \| wait=1000') &
          (x.function == 'Random')]
    d = pd.concat([d, r.assign(wait=1000), x.assign(wait=1000)],
                  ignore_index=True)
    d = d[d.seed < 3]
    assert not d.duplicated(['n', 'function', 'wait', 'seed']).any()
    return d


def load_references():
    parts = []
    for path, n in ((PARAM / 'A' / 'A.csv', 100), (OWN / 'I7' / 'I7.csv', 200),
                    (PARAM / 'F2' / 'F2.csv', 300)):
        d = read(path)
        d = d[(d.n == n) & (d.seed < 3)]
        cma = d[d.label.str.match(r'CMA-ES korr\. \| lam=\d+ \| s0=0\.3 \| '
                                  r'int=1$')]
        lib = d[d.label.str.match(r'DLR \| lam=\d+ \| s0=0\.3 \| adaptive \| '
                                  r'tol=0\.01 \| int='
                                  + ('auto$' if n == 300 else '1$'))]
        parts += [cma.assign(solver='CMA-ES'), lib.assign(solver='library')]
    return pd.concat(parts, ignore_index=True)


def med(g):
    ok = g[g.success == 1]
    return ok.evals.median() if len(ok) else np.nan


def evals(g):
    if not len(g):
        return 'n/a'
    m = med(g)
    t = '-' if np.isnan(m) else (f'{m / 1e6:.2f}M' if m >= 1e6
                                 else f'{m / 1e3:.1f}k')
    k = int((g.success == 1).sum())
    return t if k == len(g) else f'{t} ({k}/{len(g)})'


def when(g, col):
    """Median of the runs in which the event happened, with their number."""
    if col not in g:
        return '-'
    v = pd.to_numeric(g[col], errors='coerce').dropna()
    if not len(v):
        return '-'
    return f'{v.median():.0f}' + ('' if len(v) == len(g)
                                  else f' [{len(v)}/{len(g)}]')


def verdict(d, n, wait):
    """Criterion 2: equivalent to the fixed wait 1000 at this n."""
    bad = []
    for fn in FUNCS:
        g = d[(d.n == n) & (d.function == fn) & (d.wait == wait)]
        ref = d[(d.n == n) & (d.function == fn) & (d.wait == 1000)]
        if not len(g) and (fn == 'Ellipsoid' and n > 100):
            continue
        if len(g) < 3 or len(ref) < 3:
            return 'incomplete'
        if (g.success != 1).any():
            bad.append(f'{fn} not solved')
        elif med(g) > MAX_LOSS * med(ref):     # False if ref solved no run
            bad.append(f'{fn} {med(g) / med(ref):.2f}x')
    g = d[(d.n == n) & (d.function == 'Random') & (d.wait == wait)]
    if len(g) < 3:
        return 'incomplete'
    if g.final_rank.median() > MAX_RANDOM_RANK:
        bad.append(f'Random rank {g.final_rank.median():.0f}')
    return 'ok' if not bad else 'fails: ' + ', '.join(bad)


def waiting_time(d):
    lines = ['I7, part 1: waiting time of the probe rule (kappa = wait * c_mu;'
             ' 3 seeds, interval 1)',
             'confirmed / rank 2: median iteration of the first confirmed '
             'direction and of reaching rank <= 2', '']
    for n in DIMS:
        for fn in FUNCS + ['Random']:
            s = d[(d.n == n) & (d.function == fn)]
            if not len(s):
                continue
            lines.append(f'== n = {n}, {fn}')
            lines.append(f'{"wait":>6}{"kappa":>8}{"evals":>15}'
                         f'{"mean rank":>11}{"final":>7}{"ms/it":>8}'
                         f'{"confirmed":>14}{"* c_mu":>8}{"rank 2":>14}')
            for w, g in s.groupby('wait'):
                c = when(g, 'first_confirmed')
                ratio = ('-' if c == '-' else
                         f'{float(c.split()[0]) / HORIZON[n]:.2f}')
                lines.append(
                    f'{w:>6}{w / HORIZON[n]:>8.2f}'
                    f'{"-" if fn == "Random" else evals(g):>15}'
                    f'{g.mean_rank.mean():>11.1f}{g.final_rank.median():>7.0f}'
                    f'{g.time_per_iter_ms.median():>8.2f}{c:>14}{ratio:>8}'
                    f'{when(g, "first_rank2"):>14}')
            lines.append('')
    table = {}
    lines.append('== verdict against the fixed wait 1000 (PLAN.md, I7, '
                 'criterion 2)')
    for n in DIMS:
        for w, kappa in KAPPAS[n].items():
            if kappa > 0.1:
                continue
            table[n, kappa] = verdict(d, n, w)
            lines.append(f'n = {n}, kappa {kappa:.2f} (wait {w}): '
                         f'{table[n, kappa]}')
    good = [k for k in (0.02, 0.05, 0.10)
            if table[100, k] == 'ok' and table[200, k] == 'ok']
    if 'incomplete' in table.values():
        lines.append('choice (criterion 3): incomplete')
    elif not good:
        lines.append('choice (criterion 3): no kappa is equivalent at n = 100 '
                     'and 200')
    else:
        lines.append(f'choice (criterion 3): kappa = {good[0]:.2f}; at n = 300:'
                     f' {table[300, good[0]]}')
    if 'incomplete' not in table.values():
        lines.append('H11 (too short a wait hurts): ' + (
            'refuted' if all(table[n, 0.02] == 'ok' for n in DIMS)
            else 'not refuted'))
    return lines + ['']


def dimension(d, ref):
    lines = ['I7, part 2: iso against CMA-ES and the library (adaptive rank), '
             'median evaluations, ratio to CMA-ES', '']
    passed = {}
    for n in DIMS:
        lines.append(f'== n = {n}')
        waits = sorted(d[(d.n == n) & (d.function != 'Random')].wait.unique())
        rows = [('CMA-ES', ref[ref.solver == 'CMA-ES']),
                ('library', ref[ref.solver == 'library'])]
        rows += [(f'iso wait {w}', d[d.wait == w]) for w in waits]
        lines.append(f'{"":<15}' + ''.join(f'{f:>26}' for f in FUNCS))
        base = {f: med(ref[(ref.solver == 'CMA-ES') & (ref.n == n)
                           & (ref.function == f)]) for f in FUNCS}
        for name, src in rows:
            cells, fine = [], name.startswith('iso')
            for f in FUNCS:
                g = src[(src.n == n) & (src.function == f)]
                q = med(g) / base[f]
                cells.append(evals(g) + ('' if np.isnan(q)
                                         else f'  {q:.2f}x'))
                if f in FUNCS[:3]:
                    fine &= len(g) == 3 and (g.success == 1).all()
                if f in FUNCS[:2]:
                    fine &= q <= MAX_CMA
            passed[n] = passed.get(n, False) or bool(fine)
            lines.append(f'{name:<15}' + ''.join(f'{c:>26}' for c in cells))
        lines.append('')
    g = read(OWN / 'I7' / 'I7.csv')
    g = g[g.function == 'Discus R1']
    if len(g):
        lines += [f'library, rotated Discus, n = 200: {evals(g)}, median best f'
                  f' {g.f_best.median():.1e}', '']
    lines.append('criterion 1 (all solved with one wait, at most 10 % above '
                 'CMA-ES on Bent-Cigar and Discus): '
                 + ', '.join(f'n = {n} {"passed" if passed[n] else "failed"}'
                             for n in DIMS))
    return lines


def interval(d):
    lines = ['I8a: existing automatic update interval against interval 1 (iso,'
             ' wait 1000 updates, 3 seeds)',
             'time: median wall time per run; only comparable if both stages '
             'ran on the same machine with the same number of processes', '',
             f'{"n":<5}{"function":<19}{"interval 1":>14}{"automatic":>14}'
             f'{"evals":>8}{"mean int":>10}{"rank 1/auto":>14}'
             f'{"time 1/auto [s]":>18}']
    a = read(OWN / 'I8a' / 'I8a.csv')
    for n in (100, 200):
        for fn in FUNCS:
            g = a[(a.n == n) & (a.function == fn)] if len(a) else a
            if not len(g):
                continue
            r = d[(d.n == n) & (d.function == fn) & (d.wait == 1000)]
            lines.append(
                f'{n:<5}{fn:<19}{evals(r):>14}{evals(g):>14}'
                f'{med(g) / med(r):>7.2f}x{g.mean_interval.mean():>10.2f}'
                f'{f"{r.mean_rank.mean():.1f}/{g.mean_rank.mean():.1f}":>14}'
                f'{f"{r.wall_time.median():.0f}/{g.wall_time.median():.0f}":>18}')
    return lines


def write(stage, lines):
    out = HERE / 'results' / stage
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{stage}_table.txt').write_text('\n'.join(lines) + '\n',
                                            encoding='utf-8')
    print('\n'.join(lines) + '\n')


def counters():
    lines = []
    for stage in ('I7', 'I8a'):
        d = read(OWN / stage / f'{stage}.csv')
        if len(d):
            i = d[d.label.str.startswith('DLR-Iso')]
            lines.append(
                f'{stage}: {len(d)} runs; iso nonpos_eig '
                f'{i.nonpos_eig.astype(float).sum():.0f}, psi_clamped '
                f'{i.psi_clamped.astype(float).sum():.0f}; stop '
                + ', '.join(f'{k} {v}' for k, v in
                            d.stop.value_counts().items()))
    return lines


if __name__ == '__main__':
    iso = load_iso()
    write('I7', waiting_time(iso) + dimension(iso, load_references())
          + [''] + counters())
    write('I8a', interval(iso))
