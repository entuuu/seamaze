"""Stage T7 (PLAN.md, section 10): run time against the energy tolerance.

Run time to the target = mean time per iteration (without the first 50)
x iterations, one process. Ratios against tolerance 0.01 are paired per
seed (geometric mean) over seeds solved with both tolerances; failed runs
are listed. Writes results/T7/T7_table.txt.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_T3 import HERE, NEW, C  # noqa: E402

OUT = HERE / 'results' / 'T7'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for stage in ('T7a', 'T7b'):
        d = pd.read_csv(NEW / stage / f'{stage}.csv')
        d['tol'] = d.label.str.extract(r'tol=([\d.]+)')[0].astype(float)
        d['conf'] = np.where(d.label.str.contains('f1u=16 '), 'W',
                             'Standard')
        d['sec'] = d.iter_ms_mean * d.iterations / 1e3
        out.append(f'== {stage}: n = {d.n.iloc[0]}, ein Prozess, '
                   f'{len(d)} Läufe ==')
        rows = []
        for (c, f), g in d.groupby(['conf', 'function']):
            base = g[(g.tol == 0.01) & (g.success == 1)].set_index('seed')
            for t, h in g.groupby('tol'):
                ok = h[h.success == 1].set_index('seed')
                both = ok.index.intersection(base.index)

                def ratio(col):
                    if not len(both):
                        return np.nan
                    return np.exp(np.log(ok.loc[both, col]
                                         / base.loc[both, col]).mean())
                rows.append({'conf': c, 'function': f, 'tol': t,
                             'k/N': f'{len(ok)}/{len(h)}',
                             'Rang': ok.mean_rank.mean(),
                             'Zeit s': ok.sec.mean(),
                             'ms/It': ok.iter_ms_mean.mean(),
                             'Evals': ok.evals.mean(),
                             'x Evals': ratio('evals'),
                             'x ms/It': ratio('iter_ms_mean'),
                             'schneller': 1 / ratio('sec')})
        t = pd.DataFrame(rows)
        t['function'] = pd.Categorical(t.function, C.SMOOTH)
        t = t.sort_values(['conf', 'function', 'tol'])
        out += [t.round(2).to_string(index=False), '']
        for c, g in t[t.tol != 0.01].groupby('conf'):
            for tol, h in g.groupby('tol'):
                out.append(f'{c}, tol {tol:g}: im Mittel (geom., Funktionen)'
                           f' {np.exp(np.log(h.schneller).mean()):.2f}x '
                           'schneller')
        out.append('')
    text = '\n'.join(out) + '\n'
    (OUT / 'T7_table.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
