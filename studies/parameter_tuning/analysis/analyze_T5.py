"""Stage T5 (PLAN.md, section 10): population size and learning-rate factor.

W with rescaling for lambda = 8-34 and f = 8, 16, 32; q = ERT / ERT of
CMA-ES at lambda = 17 (fixed reference, also for other lambda). Rule (set
before the runs): another lambda pays off if its best f beats the best f
at lambda = 17 by more than 1.15 in the geometric mean of q, with and
without Rosenbrock, and the constraint against DLR Standard holds.
Writes results/T5/T5_table.txt.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_T3 import HERE, LIMIT, NEW, C, geo  # noqa: E402

OUT = HERE / 'results' / 'T5'
BUDGET = 3e4 * 100
REST = [f for f in C.SMOOTH if f != 'Rosenbrock']


def name(label):
    if label.startswith('CMA'):
        return 'CMA-ES'
    if 'rescale=20' in label:
        lam = label.split('lam=')[1].split()[0]
        f = label.split('f1u=')[1].split()[0]
        return f'lam={int(lam):2d} f={int(f):2d}'
    return 'DLR Standard'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(NEW / 'T5' / 'T5.csv')
    d['conf'] = d.label.map(name)
    rows = []
    for (c, f), g in d.groupby(['conf', 'function']):
        k, n = int(g.success.sum()), len(g)
        ok = g[g.success == 1]
        rows.append({'conf': c, 'function': f, 'k': k, 'N': n,
                     'ert': g.evals.sum() / k if k else 2 * n * BUDGET,
                     'med': ok.evals.median(), 'gen': ok.iterations.median(),
                     'rank': g.mean_rank.mean(), 'wall': g.wall_time.mean()})
    s = pd.DataFrame(rows)

    def piv(v):
        return s.pivot(index='conf', columns='function', values=v)[C.SMOOTH]

    ert, k, n = piv('ert'), piv('k'), piv('N')
    q = ert / ert.loc['CMA-ES']
    tab = q.round(2)
    tab['geom'] = [geo(q.loc[c]) for c in q.index]
    tab['ohne Ros.'] = [geo(q.loc[c, REST]) for c in q.index]
    qm = piv('med') / piv('med').loc['CMA-ES']
    tab['geom Median'] = [geo(qm.loc[c]) for c in q.index]
    std = 'DLR Standard'
    bad = {c: [f'{f} (ERT {ert.at[c, f] / ert.at[std, f]:.2f}x, '
               f'{k.at[c, f]}/{n.at[c, f]})' for f in C.SMOOTH
               if ert.at[c, f] > LIMIT.get(f, 1.15) * ert.at[std, f]
               or k.at[c, f] < k.at[std, f]] for c in q.index}
    tab['NB'] = ['ok' if not bad[c] else '; '.join(bad[c]) for c in q.index]
    out = [f'== T5: n = 100, {len(d)} Läufe; q = ERT / ERT CMA-ES (lam = 17) '
           '==', tab.round(3).to_string(), '-- k/N --',
           (k.astype(str) + '/' + n.astype(str)).to_string(),
           '-- Generationen bis zum Ziel (Median gelöster Läufe) --',
           piv('gen').round(0).to_string(),
           '-- mittlerer Rang --', piv('rank').round(1).to_string(),
           '-- Wandzeit je Lauf in s (parallel, grob) --',
           piv('wall').round(1).to_string(), '', '-- Regel --']
    best = {}
    for lam in (8, 12, 17, 24, 34):
        cs = [c for c in q.index if c.startswith(f'lam={lam:2d}')]
        best[lam] = min(cs, key=lambda c: tab.at[c, 'geom'])
    b17 = best[17]
    b17r = min((c for c in q.index if c.startswith('lam=17')),
               key=lambda c: tab.at[c, 'ohne Ros.'])
    for lam, c in best.items():
        g1 = tab.at[b17, 'geom'] / tab.at[c, 'geom']
        cr = min((x for x in q.index if x.startswith(f'lam={lam:2d}')),
                 key=lambda x: tab.at[x, 'ohne Ros.'])
        g2 = tab.at[b17r, 'ohne Ros.'] / tab.at[cr, 'ohne Ros.']
        yes = g1 > 1.15 and g2 > 1.15 and not bad[c]
        out.append(f'lambda = {lam:2d}: bestes f: {c}, Gewinn gegen '
                   f'lambda = 17 {g1:.2f}, ohne Rosenbrock {g2:.2f} ({cr}), '
                   f'Nebenbedingung {tab.at[c, "NB"]} -> '
                   f'{"lohnt sich" if yes else "nein"}')
    fail = d[d.success == 0]
    out += ['', '-- Fehlschläge --']
    for (c, f), g in fail.groupby(['conf', 'function']):
        out.append(f'{c}, {f}: ' + ', '.join(
            f'seed {r.seed} {str(r.stop).split(":")[0]} f={r.f_best:.2g}'
            for r in g.itertuples()))
    text = '\n'.join(out) + '\n'
    (OUT / 'T5_table.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
