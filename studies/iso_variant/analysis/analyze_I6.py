"""Tables for stage I6: sensitivity of the probe rule (adaptive rank of the
iso variant) to its threshold factor and its waiting time.

Usage (from studies/iso_variant): python analysis/analyze_I6.py
Runs from csv_data/results/I6; the reference pair (factor 5, wait 1000) on
the functions with a target from csv_data/results/I4n, seeds 0-4.
Output: results/I6/I6_table.txt.

Per function a grid factor x wait: median evaluations of the successful
runs, (k/N) if not all succeeded, and the mean rank (cost). Verdict per
pair by the criteria fixed in PLAN.md, stage I6, before the runs:
    solved   every run on Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid
             reached the target
    evals    on each of these and Rosenbrock the median is at most 20 %
             above the reference
    random   median final rank on the random function at most 6, the rank
             the library reaches there (stage D2)
Rosenbrock counts only with its median: failed runs end in the local
minimum f = 3.99, which does not depend on the rank rule.
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CSV = HERE / 'csv_data' / 'results'
OUT = HERE / 'results' / 'I6'
FACTORS, WAITS = (3, 5, 8, 12), (500, 1000, 2000)
MUST_SOLVE = ['Bent-Cigar', 'Discus', 'Ellipsoid', 'Rotated Ellipsoid']
TARGET = MUST_SOLVE + ['Rosenbrock']
REF = (5, 1000)
MAX_LOSS, MAX_RANDOM_RANK = 1.20, 6


def load():
    d = pd.read_csv(CSV / 'I6' / 'I6.csv')
    pars = d.label.str.extract(r'fac=(\d+) \| wait=(\d+)').astype(int)
    d = d.assign(factor=pars[0], wait=pars[1])
    r = pd.read_csv(CSV / 'I4n' / 'I4n.csv')
    r = r[r.label.str.startswith('DLR-Iso') & r.function.isin(TARGET)
          & (r.seed < 5)].assign(factor=REF[0], wait=REF[1])
    d = pd.concat([d, r], ignore_index=True)
    assert not d.duplicated(['factor', 'wait', 'function', 'seed']).any()
    return d


def summarize(d):
    out = {}
    for key, g in d.groupby(['function', 'factor', 'wait']):
        ok = g[g.success == 1]
        out[key] = dict(N=len(g), k=len(ok), med=ok.evals.median(),
                        rank=g.mean_rank.mean(),
                        final=g.final_rank.median())
    return out


def text(c):
    if c is None:
        return 'n/a'
    t = f'{c["med"] / 1e3:.1f}k' if c['k'] else '-'
    if c['k'] < c['N']:
        t += f' ({c["k"]}/{c["N"]})'
    return f'{t} r={c["rank"]:.1f}'


def grid(title, cell):
    lines = [title, f'{"factor":<8}' + ''.join(
        f'{"wait " + str(w):>26}' for w in WAITS)]
    for f in FACTORS:
        lines.append(f'{f:<8}' + ''.join(
            f'{cell(f, w):>26}' for w in WAITS))
    return lines + ['']


def verdict(s, f, w):
    cells = {fn: s.get((fn, f, w)) for fn in TARGET + ['Random']}
    if any(c is None for c in cells.values()):
        return 'incomplete'
    bad = []
    if any(cells[fn]['k'] < cells[fn]['N'] for fn in MUST_SOLVE):
        bad.append('solved')
    if any(not cells[fn]['med'] <= MAX_LOSS * s[(fn, *REF)]['med']
           for fn in TARGET):
        bad.append('evals')
    if cells['Random']['final'] > MAX_RANDOM_RANK:
        bad.append('random')
    return 'ok' if not bad else 'fails: ' + '+'.join(bad)


def main():
    s = summarize(load())
    lines = ['I6: probe rule, threshold factor x waiting time (n = 100, 5 '
             'seeds); median evaluations, r = mean rank', '']
    for fn in TARGET:
        lines += grid(f'== {fn}', lambda f, w: text(s.get((fn, f, w))))
    lines += grid('== Random (20 000 iterations): median final rank / mean '
                  'rank', lambda f, w: 'n/a'
                  if ('Random', f, w) not in s else
                  f'{s["Random", f, w]["final"]:.0f} / '
                  f'{s["Random", f, w]["rank"]:.1f}')
    lines += grid('== verdict (criteria: PLAN.md, stage I6)',
                  lambda f, w: verdict(s, f, w))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'I6_table.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
