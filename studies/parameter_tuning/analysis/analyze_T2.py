"""Stage T2 (PLAN.md, section 6, T2): result of the race.

Reads csv_data/results/T2/T2.csv and results/T2/T2_race.json; writes
results/T2/T2_table.txt and T2_survivors.png.

- Survivors on all rounds (seeds 110-119): geometric mean of the capped q
  (PLAN.md, section 5), worst q, k/N, crashes, constraint against the
  library default on the same seeds. The choice among the survivors is
  the geometric mean under the constraint (PLAN.md, section 6, T2).
- Price of robustness: on the seeds every candidate ran (rounds 1-3),
  ERT of the chosen setting / ERT of the best candidate per function.
"""

import json
import sys
from math import log10
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'parameter_study' / 'analysis'))

import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (backend set in common)

CSV = HERE / 'csv_data' / 'results' / 'T2' / 'T2.csv'
RACE = HERE / 'results' / 'T2' / 'T2_race.json'
OUT = HERE / 'results' / 'T2'
FUNCS = C.SMOOTH
LOG_CAP = 1.0
LIMIT = {f: 1.15 for f in FUNCS} | {'Rosenbrock': 1.3}
COMMON_SEEDS = [110, 111, 112]            # rounds 1-3: all candidates


def short(label):
    """'f_u=16 g=2.52 k=1 q=0.99' (L5 and default named)."""
    if label.startswith('CMA'):
        return 'CMA-ES'
    d = dict(x.split('=') for x in label.split(' | ')[4].split())
    if d['f1u'] != d['fmuu'] or d['g1'] != d['gmu']:
        raise ValueError(label)
    s = f"f_u={d['f1u']} g={d['g1']} k={d['k']} q={d['q']}"
    if s == 'f_u=1 g=1 k=1 q=0.95':
        return s + ' [Standard]'
    if s == 'f_u=1 g=64 k=1 q=0.95':
        return s + ' [L5]'
    return s


def ert(df):
    """DataFrame (label x function) of ERT and of k/N, crashes per label."""
    rows = []
    for (lab, f), g in df.groupby(['label', 'function']):
        k, n = int(g.success.sum()), len(g)
        b = float(g.budget.iloc[0])
        rows.append({'label': lab, 'function': f, 'k': k, 'N': n,
                     'ert': g.evals.sum() / k if k else 2 * n * b,
                     'crash': int(g.stop.str.startswith('EXCEPTION').sum())})
    t = pd.DataFrame(rows)
    return (t.pivot(index='label', columns='function', values='ert')[FUNCS],
            t.pivot(index='label', columns='function', values='k')[FUNCS],
            t.pivot(index='label', columns='function', values='N')[FUNCS],
            t.groupby('label').crash.sum())


def score(e, k, n, ref, cma):
    """Per label: q per function, capped geometric mean, worst q,
    constraint against `ref`."""
    q = e.div(e.loc[cma], axis=1)
    gm = 10 ** np.minimum(np.log10(q), LOG_CAP).mean(axis=1)
    s = k / n
    ok = pd.Series({lab: all(e.at[lab, f] <= LIMIT[f] * e.at[ref, f]
                             and s.at[lab, f] >= s.at[ref, f]
                             for f in FUNCS) for lab in e.index})
    return q, gm, q.max(axis=1), ok


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    race = json.loads(RACE.read_text(encoding='utf-8'))
    ref, cma, surv = race['reference'], race['cma'], race['survivors']
    lines = []
    add = lines.append

    add('== T2: Racing, n = 100, lambda = 17, Budget 1e4 n, Seeds 110-119 ==')
    add(f'Läufe: {len(df)}; Stop-Gründe:')
    add(df.stop.str.split(':').str[0].value_counts().to_string())
    add('')
    add('-- Runden --')
    for r in race['rounds']:
        if 'p' in r:
            add(f"Runde {r['round']:2d}: {r['candidates']:2d} Kandidaten, "
                f"Friedman {r['friedman']:6.1f}, p = {r['p']:.2g}, "
                f"KD = {r['cd']:.0f}, heraus {len(r['eliminated']):2d}, "
                f"geschützt {len(r['protected'])}, "
                f"Standard wäre heraus: {r['ref_would_go']}")
        else:
            add(f"Runde {r['round']:2d}: {r['candidates']:2d} Kandidaten, "
                'kein Test')
    elim = {lab: r['round'] for r in race['rounds']
            for lab in r.get('eliminated', [])}
    add('')

    # Survivors on all ten rounds
    d = df[df.label.isin(surv + [cma])]
    e, k, n, crash = ert(d)
    q, gm, worst, ok = score(e, k, n, ref, cma)
    tab = pd.DataFrame({'geomq': gm, 'max_q': worst, 'ok_std': ok,
                        'k/N': (k.sum(axis=1).astype(int).astype(str) + '/'
                                + n.sum(axis=1).astype(int).astype(str)),
                        'crash': crash})
    tab = tab.join(q.add_prefix('q_')).drop(index=cma)
    tab = tab.sort_values('geomq')
    tab.index = [short(l) for l in tab.index]
    add('-- Überlebende, alle 10 Runden (60 Läufe je Kandidat) --')
    add('geomq: geometrisches Mittel von q (gekappt bei 10); ok_std: '
        'Nebenbedingung gegen den Standard')
    add(tab.to_string(float_format=lambda v: f'{v:.2f}'))
    add('')
    add('-- k/N je Funktion (Überlebende) --')
    kn = (k.astype(int).astype(str) + '/' + n.astype(int).astype(str))
    kn.index = [short(l) for l in kn.index]
    add(kn.loc[tab.index].to_string())
    add('')
    cand = tab[tab.ok_std & (tab.index != short(ref))]
    chosen = cand.index[0] if len(cand) else tab.index[0]
    chosen_label = next(l for l in surv if short(l) == chosen)
    add(f'Wahl nach Abschnitt 5 (bestes geom. Mittel unter Nebenbedingung): '
        f'{chosen}' + ('' if len(cand) else '  (KEIN Überlebender erfüllt '
                       'die Nebenbedingung; bestes geom. Mittel)'))
    add(f'Überlebende mit Nebenbedingung: {len(cand)} von {len(surv) - 1}')
    add('')

    # Price of robustness on the common seeds
    d3 = df[df.seed.isin(COMMON_SEEDS)]
    e3, k3, n3, _ = ert(d3)
    tune = e3.drop(index=cma)
    best = tune.idxmin()
    price = pd.DataFrame({
        'bester Kandidat': [short(best[f]) for f in FUNCS],
        'ERT bester': [tune.at[best[f], f] for f in FUNCS],
        'ERT Wahl': [e3.at[chosen_label, f] for f in FUNCS],
        'ERT Standard': [e3.at[ref, f] for f in FUNCS],
        'ERT CMA-ES': [e3.at[cma, f] for f in FUNCS]}, index=FUNCS)
    price['Preis'] = price['ERT Wahl'] / price['ERT bester']
    price['bester ausgeschieden in Runde'] = [elim.get(best[f], '-')
                                              for f in FUNCS]
    add('-- Preis der Robustheit (Seeds 110-112, alle 56 Kandidaten) --')
    add(price.to_string(float_format=lambda v: f'{v:.3g}'))
    big = price.index[price.Preis > 1.5].tolist()
    add('Preis > 1,5 ("keine gemeinsame Einstellung"): '
        + (', '.join(big) if big else 'keine Funktion'))
    add('')
    add('-- Ausgeschieden (Runde) --')
    for lab, r in sorted(elim.items(), key=lambda x: (x[1], short(x[0]))):
        add(f'  R{r:2d}  {short(lab)}')

    text = '\n'.join(lines) + '\n'
    (OUT / 'T2_table.txt').write_text(text, encoding='utf-8')
    print(text)
    plot(q.drop(index=cma), gm, chosen_label, ref, OUT / 'T2_survivors.png')


def plot(q, gm, chosen, ref, path):
    """q per function for all survivors; chosen and default highlighted."""
    C.style()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ys = np.arange(len(FUNCS))[::-1]
    others = [l for l in q.index if l not in (chosen, ref)]
    for i, lab in enumerate(others):
        ax.scatter(q.loc[lab, FUNCS], ys, s=22, color=C.MUTED, alpha=0.45,
                   lw=0, label='übrige Überlebende' if i == 0 else None,
                   zorder=2)
    ax.scatter(q.loc[ref, FUNCS], ys, s=60, color=C.ORANGE, ec='white',
               lw=1.5, zorder=3,
               label=f'Standard (geom. Mittel {gm[ref]:.2f})')
    ax.scatter(q.loc[chosen, FUNCS], ys, s=60, color=C.BLUE, ec='white',
               lw=1.5, zorder=4,
               label=f'Wahl: {short(chosen)} (geom. Mittel {gm[chosen]:.2f})')
    ax.axvline(1, color=C.INK, lw=1, ls='--', zorder=1)
    ax.text(1.03, ys[0] + 0.45, 'CMA-ES', color=C.MUTED, fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels(FUNCS)
    lo = min(q.values.min(), 0.1) / 1.3
    hi = max(q.values.max(), 10) * 1.6
    ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200)
             if lo <= t <= hi]
    ax.set_xscale('log')
    ax.set_xticks(ticks)
    ax.set_xticks([], minor=True)
    ax.set_xticklabels([f'{t:g}' for t in ticks])
    ax.set_xlim(lo, hi)
    pen = q.values.max()
    if pen > 100:                            # 2 N budget / ERT CMA: 0/N
        ax.annotate('kein Lauf gelöst', (pen, ys[FUNCS.index(
            'Rotated Ellipsoid')]), xytext=(0, 9), textcoords='offset points',
            ha='center', fontsize=7.5, color=C.MUTED)
    ax.set_xlabel(r'$q$ = ERT / ERT CMA-ES (Seeds 110–119, log)')
    ax.set_ylim(-0.6, len(FUNCS) - 0.4)
    ax.set_title('T2: Gewinn auf Discus, Ellipsoid, Rosenbrock; '
                 'Rotated Ellipsoid bleibt der Engpass', loc='left')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2,
              fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
