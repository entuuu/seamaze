"""Evaluation of stage T11a (rate rule A at n = 1000) by the rules fixed in
PLAN_N1000.md, section 4, before the runs.

The factors 256 and 512 come from stage T11r: in T11a their diagonal rates
were capped at 64 by space.to_kwargs. Those capped runs are only listed
("256*", "512*"), they do not enter the decision.

G = geometric mean of ERT ratios over Discus and Ellipsoid, clipped to
[0.1, 10] per function; 95 % interval from a paired bootstrap over the
seeds (orientation only, 3 seeds). f* = constant factor with the smallest
geometric mean ERT over the two functions among those that solve all runs.
Writes results/T11a/T11a_table.txt and results/T11a/T11a.png.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'analysis'))
from check_threshold import rates  # noqa: E402

CSV = HERE / 'csv_data' / 'results'
OUT = HERE / 'results' / 'T11a'
N, RMAX, LIMIT = 1000, 20, 1.15
FUNCS = ['Sphere', 'Bent-Cigar', 'Discus', 'Ellipsoid']
MAIN = ['Discus', 'Ellipsoid']
FIXED = ['64', '256', '512']
CONFS = ['A'] + FIXED
CAPPED = ['256*', '512*']      # T11a, diagonal rates at 64


def conf(label):
    if 'rule=A' in label:
        return 'A'
    f = label.split(' f1u=')[1].split()[0]
    return f if float(f) <= 64 or ' fd=' in label else f + '*'


def ert(d, func, c, seeds=None):
    g = d[(d.function == func) & (d.conf == c)].set_index('seed')
    g = g if seeds is None else g.loc[list(seeds)]
    return g.evals.sum() / g.success.sum() if g.success.sum() else np.inf


def ratio(d, a, b, funcs, seeds=None):
    q = [ert(d, f, a, seeds) / ert(d, f, b, seeds) for f in funcs]
    return float(np.exp(np.mean(np.log(np.clip(q, 0.1, 10)))))


def interval(d, a, b, funcs, count=4000):
    rng, q = np.random.default_rng(0), []
    idx = rng.integers(0, 3, (count, 3))
    for f in funcs:
        x, y = (d[(d.function == f) & (d.conf == c)].sort_values('seed')
                for c in (a, b))
        with np.errstate(divide='ignore', invalid='ignore'):
            e = [g.evals.to_numpy()[idx].sum(1)
                 / g.success.to_numpy()[idx].sum(1) for g in (x, y)]
        q.append(np.log(np.clip(e[0] / e[1], 0.1, 10)))
    x = np.exp(np.mean(q, axis=0))
    return np.quantile(x, [0.025, 0.975])


def traces():
    """Per run: share of generations at the cap, mean factor of rule A."""
    base, rows, cache = rates(N, None, 1, 1.0)[0][1], [], {}
    paths = [p for s in ('T11a', 'T11r')
             for p in sorted((CSV / 'traces' / s).glob('*.csv'))]
    for p in paths:
        t, name = pd.read_csv(p), p.stem
        c = 'A' if 'rule-A' in name else name.split('f1u-')[1].split('_')[0]
        if c != 'A' and float(c) > 64 and '__fd-' not in name:
            c += '*'
        row = {'function': name.split('__')[0].replace('_', ' '), 'conf': c,
               'seed': int(name.rsplit('__s', 1)[1]),
               'cap': (t['rank'] >= RMAX).mean()}
        if c == 'A':
            for r in set(t['rank']) - set(cache):
                cache[r] = rates(N, 'A', int(r))[0][1] / base
            row['factor'] = t['rank'].map(cache).mean()
        else:
            row['factor'] = float(c.rstrip('*'))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.concat([pd.read_csv(CSV / s / f'{s}.csv')
                   for s in ('T11a', 'T11r')], ignore_index=True)
    d['conf'] = d.label.map(conf)
    d = d.merge(traces(), on=['function', 'conf', 'seed'], how='left')
    out = [f'T11a: Regel A gegen feste Faktoren, n = {N}, Rang hoechstens '
           f'{RMAX}, {len(d)} Laeufe; * = Diagonalrate bei 64 gedeckelt '
           '(T11a, zaehlt nicht)', '',
           f'{"Funktion":11s}{"Konf.":>6s}{"geloest":>8s}{"ERT/1e3":>9s}'
           f'{"A/Konf.":>8s}{"Rang":>6s}{"max":>5s}{"Grenze":>8s}'
           f'{"Faktor":>8s}{"Zeit s":>8s}{"ms/Gen.":>8s}']
    for f in FUNCS:
        for c in CONFS + CAPPED:
            g = d[(d.function == f) & (d.conf == c)]
            out.append(
                f'{f:11s}{c:>6s}{int(g.success.sum()):>6d}/{len(g)}'
                f'{ert(d, f, c) / 1e3:9.1f}'
                f'{ert(d, f, "A") / ert(d, f, c):8.2f}'
                f'{g.mean_rank.median():6.1f}{g.max_rank.max():5.0f}'
                f'{g.cap.median():8.0%}{g.factor.median():8.0f}'
                f'{g.wall_time.median():8.0f}'
                f'{g.time_per_iter_ms.median():8.1f}')
    bad = d[d.success == 0]
    out += [''] + [f'nicht geloest: {r.function}, {r.conf}, Seed {r.seed}: '
                   f'{r.stop}, f = {r.f_best:.1e}, {r.iterations} Gen.'
                   for r in bad.itertuples()]

    full = [c for c in FIXED if d[d.conf == c].success.all()]
    if not full:
        full = FIXED
        out.append('Kein fester Faktor loest alle Laeufe.')
    geo = {c: np.exp(np.mean([np.log(ert(d, f, c)) for f in MAIN]))
           for c in full}
    best = min(geo, key=geo.get)
    a = d[d.conf == 'A']
    m1 = bool(a.success.all()) and len(a) == 12
    g64, gbest = (ratio(d, 'A', c, MAIN) for c in ('64', best))
    side = {f: ert(d, f, 'A') / ert(d, f, best)
            for f in ('Sphere', 'Bent-Cigar')}
    m2 = g64 <= 1 / LIMIT
    m3 = gbest <= LIMIT and max(side.values()) <= LIMIT
    ci64, cib = (interval(d, 'A', c, MAIN) for c in ('64', best))
    out += ['', f'f* = {best} (unter {", ".join(full)})',
            f'M1 (A loest alles): {m1}',
            f'M2 G(A/64) = {g64:.2f} [{ci64[0]:.2f}, {ci64[1]:.2f}] '
            f'<= {1 / LIMIT:.2f}: {m2}',
            f'M3 G(A/{best}) = {gbest:.2f} [{cib[0]:.2f}, {cib[1]:.2f}] <= '
            f'{LIMIT}; ' + ', '.join(f'{f} {v:.2f}' for f, v in side.items())
            + f': {m3}']
    verdict = ('Regel A fuer grosse n verworfen' if not m1 else
               {(True, True): 'Regel A uebertraegt sich',
                (False, True): 'Regel gut, aber Faktor 64 reicht auch',
                (True, False): 'richtige Richtung, falsche Staerke',
                (False, False): 'Regel A uebertraegt sich nicht'}[m2, m3])
    out.append(f'Entscheidung: {verdict}')
    s = pd.read_csv(HERE.parent / 'parameter_study' / 'csv_data' / 'results'
                    / 'F3' / 'F3.csv')
    s = s[s.label.str.startswith('DLR')]
    out += ['', 'Zur Einordnung, DLR Standard aus F3 (Seeds 0, 1), ERT/1e3: '
            + ', '.join(f'{f} {g.evals.sum() / g.success.sum() / 1e3:.0f}'
                        for f, g in s.groupby('function'))]
    (OUT / 'T11a_table.txt').write_text('\n'.join(out) + '\n',
                                        encoding='utf-8')
    print('\n'.join(out))
    plot(d)


def plot(d):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout='constrained')
    for ax, f in zip(axes, FUNCS):
        x = [float(c) for c in FIXED]
        ax.plot(x, [ert(d, f, c) / 1e3 for c in FIXED], 'o-', color='#222222',
                label='fester Faktor')
        g = d[(d.function == f) & d.conf.isin(FIXED)]
        ax.plot(g.conf.astype(float), g.evals.where(g.success == 1) / 1e3,
                '.', color='0.6', ms=5)
        g = d[(d.function == f) & (d.conf == 'A')]
        ax.plot([g.factor.median()], [ert(d, f, 'A') / 1e3], 'D',
                color='#D55E00', ms=8, label='Regel A (mittlerer Faktor)')
        x = [256.0, 512.0]
        ax.plot(x, [ert(d, f, c) / 1e3 for c in CAPPED], 'x--',
                color='#0072B2', lw=1, label='Diagonale nur 64')
        ax.set_xscale('log', base=2)
        ax.set_xticks([64, 128, 256, 512], ['64', '128', '256', '512'])
        ax.set_ylim(0, None)
        ax.set_title(f)
        ax.set_xlabel('Faktor auf $c_1$, $c_\\mu$')
    axes[0].set_ylabel('ERT (Tausend Evaluierungen)')
    axes[0].legend(fontsize=8, loc='lower left')
    fig.suptitle(f'T11a: Regel A gegen feste Faktoren, $n = {N}$')
    fig.savefig(OUT / 'T11a.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()
