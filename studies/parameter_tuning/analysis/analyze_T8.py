"""Stage T8 (PLAN_RATENREGEL.md, section 6): learning rates from n and the
rank (rules A, B) against constant factors.

Usage: python analysis/analyze_T8.py [T8a] [T8b] [T8c]   (default: all)

T8c (n = 300) takes DLR Standard and CMA-ES from stage F2 and CMA-ES f = 4
from L2 / T3c (same seeds 0-2, no Rosenbrock), so q and E4 have no
Rosenbrock there. Its runs with f = 128 had the diagonal rates capped at 64
(space.to_kwargs) and are replaced by stage T8r (same seeds, uncapped).

G(X/Y) = geometric mean over the functions of ERT_X / ERT_Y, clipped to
[0.1, 10] per function, with and without Rosenbrock; paired bootstrap over
the seeds (95 %, for orientation only). Criteria E1 to E4 as fixed before
the runs. Writes results/<stage>/<stage>_table.txt and, for all stages
together, results/T8/T8_factor.png.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_T3 import HERE, NEW, C  # noqa: E402

STAGES = {'T8b': 30, 'T8a': 100, 'T8c': 300}
FUNCS = C.SMOOTH
REST = [f for f in FUNCS if f != 'Rosenbrock']
STD, CMA, CMA4 = 'DLR Standard', 'CMA-ES', 'CMA-ES f=4'
LIMIT = 1.15
TITLES = {'T8b': '$n = 30$: Faktor 16 ist trotz kleinem $n$ nicht zu schnell',
          'T8a': '$n = 100$: Regel A gleichauf mit Faktor 32',
          'T8c': '$n = 300$: Faktor 128 am besten,\n'
                 'Regel A 15 % dahinter'}
N_BOOT = 4000


def name(label):
    if label.startswith('CMA'):
        return CMA4 if '| lr=4' in label else CMA
    if 'rule=' in label:
        return f'Regel {label.split("rule=")[1][0]}'
    if 'rescale=20' not in label:
        return STD
    return f'f={float(label.split(" f1u=")[1].split()[0]):g}'


def load(stage):
    d = pd.read_csv(NEW / stage / f'{stage}.csv')
    d['conf'] = d.label.map(name)
    if stage == 'T8c':
        r = pd.read_csv(NEW / 'T8r' / 'T8r.csv')
        assert len(r) == 20 and r.label.str.contains('fd=128').all()
        d = pd.concat([d[d.conf != 'f=128'], r.assign(conf='f=128'),
                       references()], ignore_index=True)
    return d


def references():
    """Finished runs at n = 300 with the seeds of T8c."""
    study = HERE.parent
    std = 'DLR | lam=21 | s0=0.3 | adaptive | tol=0.01 | int=auto'
    cma = 'CMA-ES korr. | lam=21 | s0=0.3 | int=1'
    parts = []
    for path, label, conf in (
            (study / 'parameter_study/csv_data/results/F2/F2.csv', std, STD),
            (study / 'parameter_study/csv_data/results/F2/F2.csv', cma, CMA),
            (study / 'learning_rate_study/csv_data/results/L2/L2.csv',
             cma + ' | lr=4', CMA4),
            (NEW / 'T3c' / 'T3c.csv', cma + ' | lr=4', CMA4)):
        r = pd.read_csv(path)
        r = r[(r.n == 300) & (r.label == label) & r.function.isin(FUNCS)]
        assert len(r) and set(r.seed) == {0, 1, 2}, (path, label)
        parts.append(r.assign(conf=conf))
    return pd.concat(parts)


def arrays(d):
    """conf -> function -> (evals, success), both sorted by seed."""
    out = {}
    for (c, f), g in d.groupby(['conf', 'function']):
        g = g.sort_values('seed')
        out.setdefault(c, {})[f] = (g.evals.to_numpy(float),
                                    g.success.to_numpy(int))
    return out


def ert(ev, ok, budget):
    k = ok.sum(-1)
    return np.where(k > 0, ev.sum(-1) / np.maximum(k, 1),
                    2 * ev.shape[-1] * budget)


def ratio(a, x, y, funcs, budget, idx=None):
    """G(x/y); idx: function -> bootstrap index array (paired)."""
    logs = []
    for f in funcs:
        i = slice(None) if idx is None else idx[f]
        r = (ert(a[x][f][0][i], a[x][f][1][i], budget)
             / ert(a[y][f][0][i], a[y][f][1][i], budget))
        logs.append(np.log(np.clip(r, 0.1, 10)))
    return np.exp(np.mean(logs, axis=0))


def boot_index(a, rng):
    any_conf = a['f=16']
    return {f: rng.integers(0, len(any_conf[f][0]),
                            (N_BOOT, len(any_conf[f][0]))) for f in FUNCS}


def constraint(a, x, budget):
    """E4: violations against DLR Standard."""
    bad = []
    for f in a[STD]:
        r = float(ert(*a[x][f], budget) / ert(*a[STD][f], budget))
        kx, ks, n = a[x][f][1].sum(), a[STD][f][1].sum(), len(a[x][f][1])
        ros = f == 'Rosenbrock'
        if r > (1.3 if ros else 1.15):
            bad.append(f'{f}: ERT {r:.2f}x')
        if (kx < ks - 4) if ros else (ks == n and kx < n):
            bad.append(f'{f}: {kx}/{n} gegen {ks}/{n}')
    return bad


def analyse(stage):
    n = STAGES[stage]
    budget = 3e4 * n
    d = load(stage)
    a = arrays(d)
    idx = boot_index(a, np.random.default_rng(0))
    fixed = sorted((c for c in a if c.startswith('f=')),
                   key=lambda c: float(c[2:]))
    order = ['Regel A', 'Regel B'] + fixed + [STD, CMA]
    order += [CMA4] if CMA4 in a else []

    def table(fun, fmt, ref='f=16'):
        t = pd.DataFrame({f: [fmt(fun(c, f)) if f in a[c] and f in a[ref]
                              else '-' for c in order] for f in FUNCS},
                         index=order)
        return t.to_string()

    mean_rank = d.groupby(['conf', 'function']).mean_rank.mean()
    # Reference of the means: CMA-ES, without CMA-ES on Rosenbrock f = 16
    ref = CMA if 'Rosenbrock' in a[CMA] else 'f=16'
    nan = float('nan')
    q = {c: tuple(float(ratio(a, c, ref, fs, budget))
                  if set(fs) <= set(a[c]) else nan for fs in (FUNCS, REST))
         for c in order}
    out = [f'== {stage}: n = {n}, {int((d.group == stage).sum())} Läufe, '
           f'{int(d.stop.astype(str).str.contains("EXCEPTION").sum())} '
           'Abstürze ==',
           'Regel A: Rate aus Freiheitsgraden des Niedrigrangteils; '
           'Regel B: Diagonale mitgezählt;',
           'f=...: fester Faktor auf c_1, c_mu (f=16 ist W); alle mit '
           'Update in jeder Generation und Reskalierung', '',
           '-- q = ERT / ERT(CMA-ES) --',
           table(lambda c, f: float(ert(*a[c][f], budget)
                                    / ert(*a[CMA][f], budget)),
                 '{:.2f}'.format, CMA),
           f'-- geometrisches Mittel von ERT / ERT({ref}): '
           'alle / ohne Rosenbrock --']
    out += [f'{c:14s} {q[c][0]:.3f} / {q[c][1]:.3f}' for c in order]
    out += ['', '-- ERT --',
            table(lambda c, f: float(ert(*a[c][f], budget)), '{:.0f}'.format),
            '-- Erfolge k/N --',
            table(lambda c, f: f'{a[c][f][1].sum()}/{len(a[c][f][1])}', str),
            '-- mittlerer Rang --',
            table(lambda c, f: mean_rank[c, f], '{:.1f}'.format), '']

    def line(x, y):
        res, txt = [], f'G({x} / {y})'
        for lab, fs in (('alle', FUNCS), ('ohne Rosenbrock', REST)):
            g = float(ratio(a, x, y, fs, budget))
            lo, hi = np.quantile(ratio(a, x, y, fs, budget, idx),
                                 [0.025, 0.975])
            res.append(g)
            txt += f'  {lab} {g:.3f} [{lo:.3f}, {hi:.3f}]'
        return res, txt

    best = min(fixed, key=lambda c: q[c][0])
    best_rest = min(fixed, key=lambda c: q[c][1])
    out.append(f'-- Bester fester Faktor: {best} (alle), {best_rest} '
               '(ohne Rosenbrock) --')
    verdict = {}
    for rule in ('Regel A', 'Regel B'):
        lines = {c: line(rule, c) for c in fixed}
        out += [t for _, t in lines.values()]
        w = lines['f=16'][0]
        e3 = (lines[best][0][0], lines[best_rest][0][1])
        bad = constraint(a, rule, budget)
        verdict[rule] = {'E1': max(w) <= LIMIT, 'E2': max(w) <= 1 / LIMIT,
                         'E3': max(e3) <= LIMIT, 'E4': not bad}
        v = verdict[rule]
        out += [f'{rule}: E1 (nicht schlechter als f=16) {v["E1"]}, '
                f'E2 (besser als f=16 um 1,15) {v["E2"]}, '
                f'E3 (nah am besten festen Faktor) {v["E3"]}, '
                f'E4 (Nebenbedingung gegen DLR Standard) {v["E4"]} '
                + '; '.join(bad), '']
    out.append('-- Nebenbedingung der festen Faktoren --')
    out += [f'{c}: ' + ('; '.join(constraint(a, c, budget)) or 'ok')
            for c in fixed]
    out += ['', '-- Fehlschläge je Konfiguration und Funktion --']
    for (c, f), g in d[d.success == 0].groupby(['conf', 'function']):
        kinds = (g.stop.astype(str).str.split(':').str[0] + ' f='
                 + g.f_best.map('{:.2g}'.format)).value_counts()
        out.append(f'{c}, {f}: ' + ', '.join(f'{m}x {s}'
                                             for s, m in kinds.items()))
    out += ['', '-- Mittlerer Faktor auf c_1 (Traces, Seeds 0 und 210) --']
    for rule in ('A', 'B'):
        out.append(f'Regel {rule}: ' + ', '.join(
            f'{f} {mean_factor(stage, rule, f, n):.1f}' for f in FUNCS))
    text = '\n'.join(out) + '\n'
    folder = HERE / 'results' / stage
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{stage}_table.txt').write_text(text, encoding='utf-8')
    print(text)
    return a, fixed, budget


def rule_factor(rule, n, lam, r):
    """c_1(m) / c_1 of the library (Eq. (36))."""
    w = np.log((lam + 1) / 2) - np.log(np.arange(1, lam + 1))
    w = w[w > 0]
    mu = w.sum() ** 2 / (w ** 2).sum()
    m = n * r - r * (r - 1) / 2
    if rule == 'B':
        m = np.minimum(m + n, n * (n + 1) / 2)
    return (((n + 1.3) ** 2 + mu) / 2
            / (2 * (m / n + 1) * (n + 1) ** 0.75 + mu / 2))


def mean_factor(stage, rule, func, n):
    hits = [p for p in (NEW / 'traces' / stage).glob(
        f'{func.replace(" ", "_")}__*rule-{rule}__s*.csv')
        if p.stem.endswith(('__s0', '__s210'))]
    if not hits:                       # crashed runs have no trace
        return float('nan')
    assert len(hits) == 1, hits
    r = pd.read_csv(hits[0])['rank'].to_numpy(float)
    return rule_factor(rule, n, 4 + int(3 * np.log(n)), r).mean()


def plot(data):
    fig, axes = plt.subplots(1, len(data), figsize=(4.6 * len(data), 4.2),
                             squeeze=False, sharey=True)
    colors = dict(zip(FUNCS, plt.get_cmap('tab10').colors))
    for ax, (stage, (a, fixed, budget)) in zip(axes[0], data.items()):
        x = [float(c[2:]) for c in fixed]
        for f in FUNCS:
            ref = float(ert(*a['f=16'][f], budget))
            y = [float(ert(*a[c][f], budget)) / ref for c in fixed]
            solved = [a[c][f][1].any() for c in fixed]
            ax.plot(x, [v if k else np.nan for v, k in zip(y, solved)],
                    '-o', ms=4, lw=1.2, color=colors[f], label=f)
            for v, k in zip(x, solved):
                if not k:              # never solved: no finite ERT
                    ax.plot(v * (0.94 if f == 'Ellipsoid' else 1.06), 2.9,
                            'x', ms=7, mew=2, color=colors[f])
            for k, rule in enumerate(('Regel A', 'Regel B')):
                ax.plot(max(x) * 2 ** (0.7 + 0.5 * k),
                        float(ert(*a[rule][f], budget)) / ref,
                        'D' if k == 0 else 's', ms=6, color=colors[f])
        ax.axhline(1, color='0.7', lw=0.8, zorder=0)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(0.3, 3.2)
        ticks = x + [max(x) * 2 ** 0.7, max(x) * 2 ** 1.2]
        ax.set_xticks(ticks, [f'{v:g}' for v in x] + ['A', 'B'])
        ax.set_yticks([0.35, 0.5, 0.7, 1, 1.4, 2],
                      ['0,35', '0,5', '0,7', '1', '1,4', '2'])
        ax.minorticks_off()
        ax.set_xlabel('fester Faktor auf $c_1$, $c_\\mu$; '
                      'rechts Regel A und B')
        ax.set_title(TITLES[stage], fontsize=10)
    axes[0][0].set_ylabel('ERT relativ zu Faktor 16')
    axes[0][-1].legend(fontsize=8, loc='center left',
                       bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    folder = HERE / 'results' / 'T8'
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / 'T8_factor.png', dpi=160)


if __name__ == '__main__':
    todo = sys.argv[1:] or [s for s in STAGES
                            if (NEW / s / f'{s}.csv').exists()]
    res = {s: analyse(s) for s in todo}
    if len(res) == len(STAGES):
        plot(res)
