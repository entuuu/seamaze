"""Stage T11b (PLAN_N1000.md): Rotated Ellipsoid at n = 1000, rule A against
the constant factor 512, seeds 0 and 1. No run reached the target, so the
comparison is descriptive: best value after equal numbers of evaluations.
The spread of the diagonal, psi_max / psi_min, was added after seeing that
the runs end by the condition number; the n = 300 runs (T8c, T8r) are shown
for comparison. A run that raises an exception has no trace.
Writes results/T11b/T11b_table.txt and results/T11b/T11b.png.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_T11 import CSV, HERE, conf  # noqa: E402

OUT = HERE / 'results' / 'T11b'
COLOR = {'A': '#D55E00', '512': '#222222'}
NAME = {'A': 'Regel A', '512': 'Faktor 512'}
SPREAD = (1e4, 1e6, 1e10)


def trace(stage, key, seed):
    p = list((CSV / 'traces' / stage).glob(
        f'Rotated_Ellipsoid*{key}*__s{seed}.csv'))
    assert len(p) <= 1, p
    return pd.read_csv(p[0]) if p else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(CSV / 'T11b' / 'T11b.csv')
    d['conf'] = d.label.map(conf)
    d = d.sort_values(['conf', 'seed'])
    out = ['T11b: Rotated Ellipsoid, n = 1000, Rang hoechstens 20; '
           f'geloest {int(d.success.sum())} von {len(d)}', '']
    tr = {}
    for r in d.itertuples():
        t = trace('T11b', 'rule-A' if r.conf == 'A' else 'fd-512', r.seed)
        out.append(f'{NAME[r.conf]:11s} Seed {r.seed}: {r.iterations} Gen., '
                   f'{r.evals / 1e6:.2f} Mio. Evaluierungen, f = '
                   f'{r.f_best:.0f}, mittlerer Rang {r.mean_rank:.1f}, '
                   f'{r.wall_time / 60:.0f} min, {r.stop}')
        if t is None:
            continue
        tr[r.conf, r.seed] = t
        q = t.psi_max / t.psi_min
        out.append('            psi_max / psi_min ueber ' + ', '.join(
            f'{x:.0e} ab Gen. {t.iteration[q > x].iloc[0]} '
            f'(f = {t.f_best[q > x].iloc[0]:.0f})' for x in SPREAD
            if (q > x).any()) + f'; Ende {q.iloc[-1]:.0e}')
    small = {'Regel A, n = 300': trace('T8c', 'rule-A', 0),
             'Faktor 128, n = 300': trace('T8r', 'fd-128', 0)}
    out += ['', 'Zum Vergleich n = 300, Seed 0 (geloest): groesstes '
            'psi_max / psi_min ' + ', '.join(
                f'{k}: {(t.psi_max / t.psi_min).max():.0e}'
                for k, t in small.items())]
    end = min(t.evals.iloc[-1] for t in tr.values())
    out += ['', 'Bester Wert nach gleich vielen Evaluierungen (Laeufe mit '
            'Trace)']
    for x in (0.25 * end, 0.5 * end, end):
        out.append(f'  {x / 1e6:4.2f} Mio.: ' + ', '.join(
            f'{NAME[c]} Seed {s}: {t.f_best[t.evals <= x].iloc[-1]:.0f}'
            for (c, s), t in tr.items()))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4),
                                 layout='constrained')
    for (c, s), t in tr.items():
        kw = {'color': COLOR[c], 'lw': 1.3, 'ls': '-' if s == 0 else '--',
              'label': f'{NAME[c]}, Seed {s}'}
        ax.semilogy(t.iteration / 1e3, t.f_best, **kw)
        bx.semilogy(t.iteration / 1e3, t.psi_max / t.psi_min, **kw)
    for (k, t), col in zip(small.items(), ('#E69F00', '0.6')):
        bx.semilogy(t.iteration / 1e3, t.psi_max / t.psi_min, color=col,
                    lw=1, label=k)
    ax.set_ylabel('bester Funktionswert')
    bx.set_ylabel('$\\psi_{\\max}/\\psi_{\\min}$')
    for x in (ax, bx):
        x.set_xlabel('Generationen (Tausend)')
        x.legend(fontsize=8)
    fig.suptitle('Rotated Ellipsoid, $n = 1000$: Die Diagonale entgleist, '
                 'kein Lauf erreicht das Ziel (T11b)')
    fig.savefig(OUT / 'T11b.png', dpi=130)
    (OUT / 'T11b_table.txt').write_text('\n'.join(out) + '\n',
                                        encoding='utf-8')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
