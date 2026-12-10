"""Stage T6 (PLAN.md, section 10): faster variances (g), separate c_1 and
c_mu, and c_c around W, all with rescaling.

q = ERT / ERT of CMA-ES. Rule (set before the runs): a change pays off if
its geometric mean of q beats W by more than 1.15, with and without
Rosenbrock, and the constraint against DLR Standard holds. Writes
results/T6/T6_table.txt.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_T3 import HERE, LIMIT, NEW, C, geo  # noqa: E402

OUT = HERE / 'results' / 'T6'
BUDGET = 3e4 * 100
REST = [f for f in C.SMOOTH if f != 'Rosenbrock']
STD = 'DLR Standard'


def name(label):
    if label.startswith('CMA'):
        return 'CMA-ES'
    if 'rescale=20' not in label:
        return STD
    v = {k: float(label.split(f' {k}=')[1].split()[0])
         for k in ('f1u', 'fmuu', 'g1')}
    if ' cc=' in label:
        return f'cc x{float(label.split(" cc=")[1]):g}'
    if v['g1'] != 1:
        return f'g={v["g1"]:g} (f_u={v["f1u"]:g})'
    if v['f1u'] != v['fmuu']:
        return f'f1={v["f1u"]:g} fmu={v["fmuu"]:g}'
    return 'W'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(NEW / 'T6' / 'T6.csv')
    d['conf'] = d.label.map(name)
    rows = []
    for (c, f), g in d.groupby(['conf', 'function']):
        k, n = int(g.success.sum()), len(g)
        rows.append({'conf': c, 'function': f, 'k': k, 'N': n,
                     'ert': g.evals.sum() / k if k else 2 * n * BUDGET,
                     'rank': g.mean_rank.mean()})
    s = pd.DataFrame(rows)

    def piv(v):
        return s.pivot(index='conf', columns='function', values=v)[C.SMOOTH]

    ert, k, n = piv('ert'), piv('k'), piv('N')
    q = ert / ert.loc['CMA-ES']
    tab = q.round(2)
    tab['geom'] = [geo(q.loc[c]) for c in q.index]
    tab['Gewinn'] = tab.at['W', 'geom'] / tab['geom']
    rest = pd.Series({c: geo(q.loc[c, REST]) for c in q.index})
    tab['ohne Ros.'] = rest['W'] / rest
    bad = {c: [f'{f} (ERT {ert.at[c, f] / ert.at[STD, f]:.2f}x, '
               f'{k.at[c, f]}/{n.at[c, f]})' for f in C.SMOOTH
               if ert.at[c, f] > LIMIT.get(f, 1.15) * ert.at[STD, f]
               or k.at[c, f] < k.at[STD, f]] for c in q.index}
    tab['lohnt'] = ['ja' if tab.at[c, 'Gewinn'] > 1.15
                    and tab.at[c, 'ohne Ros.'] > 1.15 and not bad[c]
                    else '-' for c in q.index]
    order = ['W'] + sorted((c for c in q.index if c != 'W'))
    out = [f'== T6: n = 100, lambda = 17, {len(d)} Läufe; q gegen CMA-ES; '
           'Gewinn gegen W (> 1: besser) ==',
           tab.loc[order].round(3).to_string(), '-- k/N --',
           (k.astype(str) + '/' + n.astype(str)).loc[order].to_string(),
           '-- mittlerer Rang --', piv('rank').loc[order].round(1)
           .to_string(), '', '-- Nebenbedingung verletzt --']
    out += [f'{c}: ' + ', '.join(bad[c]) for c in order if bad[c]]
    out += ['', '-- Fehlschläge --']
    for (c, f), g in d[d.success == 0].groupby(['conf', 'function']):
        out.append(f'{c}, {f}: ' + ', '.join(
            f'seed {r.seed} {str(r.stop).split(":")[0]} f={r.f_best:.2g}'
            for r in g.itertuples()))
    text = '\n'.join(out) + '\n'
    (OUT / 'T6_table.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
