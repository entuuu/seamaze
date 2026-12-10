"""Stage T2b (PLAN.md, section 10): one parameter at a time around the T2
choice W (f_u = 16, g = 1, quantile 0.95, kappa = 0).

Reads csv_data/results/T2b/T2b.csv; writes results/T2b/T2b_table.txt and
T2b_variants.png.

- q = ERT / ERT CMA-ES with the same sigma_0 and lambda; geometric mean of
  the capped q (PLAN.md, section 5).
- Constraint against DLR Standard with the same sigma_0 and lambda.
- Decision rule (PLAN.md, T2b): a parameter is changed if a level improves
  the geometric mean of W by more than 1.15 and keeps the constraint.
- Rank and time: mean rank, mean rank x iterations (model time, F1) and
  wall time (5 parallel processes, rough).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'parameter_study' / 'analysis'))

import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (backend set in common)

CSV = HERE / 'csv_data' / 'results' / 'T2b' / 'T2b.csv'
OUT = HERE / 'results' / 'T2b'
FUNCS = C.SMOOTH
LOG_CAP = 1.0
LIMIT = {f: 1.15 for f in FUNCS} | {'Rosenbrock': 1.3}
GAIN = 1.15
STD_LEVEL = {'tol': '0.01', 'pdown': '2', 'rank': 'adaptiv'}
RANK_ORDER = {'1': 0, 'adaptiv': 1, 'full': 2}

W = {'f1u': 16, 'g1': 1, 'tol': 0.01, 'quant': 0.95, 'pdown': 2,
     'kappa': 0}
STD = {'f1u': 1, 'g1': 1, 'tol': 0.01, 'quant': 0.95, 'pdown': 2,
       'kappa': 1}


def kind(row):
    """'CMA', 'Std', 'W' or 'var' plus the varied parameter."""
    if row.label.startswith('CMA'):
        return 'CMA', ''
    rank = row.label.split(' | r=')[1] if ' | r=' in row.label else ''
    p = {k: row[k] for k in W}
    if p == STD and not rank:
        return 'Std', ''
    diff = [k for k in W if not np.isclose(p[k], W[k])]
    if rank:
        diff.append('rank')
    if not diff:
        return 'W', ''
    if len(diff) != 1:
        raise ValueError(row.label)
    return 'var', diff[0]


def level(row, par):
    if par == 'rank':
        return 'r=' + row.label.split(' | r=')[1]
    return f'{row[par]:g}'


def ert(g):
    k, n = int(g.success.sum()), len(g)
    b = float(g.budget.iloc[0])
    return pd.Series({'ert': g.evals.sum() / k if k else 2 * n * b,
                      'k': k, 'N': n,
                      'crash': int(g.stop.str.startswith('EXCEPTION').sum()),
                      'rank': g.mean_rank.mean(),
                      'model': (g.mean_rank * g.iterations).mean(),
                      'wall': g.wall_time.mean()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    kp = df.apply(kind, axis=1, result_type='expand')
    df['kind'], df['par'] = kp[0], kp[1]
    df['lev'] = df.apply(
        lambda r: level(r, r.par) if r.kind == 'var' else '', axis=1)
    df['setting'] = list(zip(df['pop'], df['s0']))
    lines = []
    add = lines.append
    add('== T2b: ein Parameter nach dem anderen um W '
        '(f_u = 16, g = 1, q = 0.95, kappa = 0) ==')
    add('n = 100, Budget 1e4 n, Seeds 120-122 (Rosenbrock 120-125)')
    add(f'Läufe: {len(df)}; Stop-Gründe:')
    add(df.stop.str.split(':').str[0].value_counts().to_string())
    add('')

    stats = (df.groupby(['setting', 'kind', 'par', 'lev', 'function'])
             .apply(ert, include_groups=False).reset_index())
    rows = []
    for (setting, kd, par, lev), g in stats.groupby(
            ['setting', 'kind', 'par', 'lev']):
        if kd == 'CMA':
            continue
        st = g.set_index('function').loc[FUNCS]
        ref = stats[(stats.setting == setting) & (stats.kind == 'CMA')]
        ref = ref.set_index('function').loc[FUNCS]
        std = stats[(stats.setting == setting) & (stats.kind == 'Std')]
        std = std.set_index('function').loc[FUNCS]
        q = st.ert / ref.ert
        ok = all((st.ert[f] <= LIMIT[f] * std.ert[f])
                 and (st.k[f] / st.N[f] >= std.k[f] / std.N[f])
                 for f in FUNCS)
        lam, s0 = setting
        name = {'W': 'W', 'Std': 'Standard'}.get(kd, f'W, {par}={lev}')
        rows.append({'Einstellung': name, 'lam': lam, 's0': s0,
                     'par': par if kd == 'var' else kd,
                     'geomq': 10 ** np.minimum(np.log10(q), LOG_CAP).mean(),
                     'max_q': q.max(), 'ok_std': ok,
                     'k/N': f'{int(st.k.sum())}/{int(st.N.sum())}',
                     'k_Ros': f"{int(st.k['Rosenbrock'])}/{int(st.N['Rosenbrock'])}",
                     'crash': int(st.crash.sum()),
                     'rank_Ell': st.loc['Ellipsoid', 'rank'],
                     'rank_mean': st['rank'].mean(),
                     'model_Ell': st.loc['Ellipsoid', 'model'],
                     'wall_sum': st.wall.sum(),
                     **{f'q_{f}': q[f] for f in FUNCS}})
    tab = pd.DataFrame(rows)
    gw = tab[(tab.par == 'W') & (tab.lam == 17)
             & np.isclose(tab.s0, 0.3)].geomq.iloc[0]
    tab['Gewinn'] = np.nan
    base = {(r.lam, r.s0): r.geomq for r in tab[tab.par == 'W'].itertuples()}
    for i, r in tab.iterrows():
        if r.par not in ('W', 'Std'):
            tab.at[i, 'Gewinn'] = gw / r.geomq
    order = {'W': 0, 'Std': 1, 'tol': 2, 'pdown': 3, 'rank': 4}
    tab = tab.sort_values(['lam', 's0', 'par'], key=lambda s: s.map(
        lambda v: order.get(v, v) if isinstance(v, str) else v))
    fmt = {'geomq': '{:.2f}', 'max_q': '{:.2f}', 'Gewinn': '{:.2f}',
           'rank_Ell': '{:.1f}', 'rank_mean': '{:.1f}',
           'model_Ell': '{:.3g}', 'wall_sum': '{:.0f}'}
    fmt |= {f'q_{f}': '{:.2f}' for f in FUNCS}
    show = tab.drop(columns=['par']).copy()
    for c, f in fmt.items():
        show[c] = show[c].map(lambda v, f=f: '' if pd.isna(v) else f.format(v))
    add('-- Ergebnisse (q gegen CMA-ES mit gleichem lambda, sigma_0; '
        'ok_std gegen Standard mit gleichem lambda, sigma_0) --')
    add('Gewinn = geomq(W) / geomq(Variante), nur für Varianten bei '
        'lambda = 17, s0 = 0.3; rank_Ell: mittlerer Rang auf dem Ellipsoid; '
        'model_Ell: Rang x Iterationen; wall_sum: Summe der mittleren '
        'Wandzeiten über die Funktionen in s (5 Prozesse parallel, grob)')
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        add(show.to_string(index=False))
    add('')

    # Decision rule
    add(f'-- Entscheidungsregel: Gewinn > {GAIN} und Nebenbedingung --')
    var = tab[tab.par.isin(['tol', 'pdown', 'rank'])]
    hit = var[(var.Gewinn > GAIN) & var.ok_std]
    add('Ändern: ' + (', '.join(hit.Einstellung) if len(hit) else
                      'nichts (W bleibt)'))
    add('')
    add('-- W gegen Standard bei anderem sigma_0 / lambda --')
    for (lam, s0), g in tab[tab.par.isin(['W', 'Std'])].groupby(['lam', 's0']):
        w = g[g.par == 'W'].iloc[0]
        s = g[g.par == 'Std'].iloc[0]
        add(f'lam={lam} s0={s0:g}: geomq W {w.geomq:.2f}, Standard '
            f'{s.geomq:.2f}, Faktor {s.geomq / w.geomq:.2f}; '
            f'W ok_std {w.ok_std}; k/N W {w["k/N"]}, Standard {s["k/N"]}')
    text = '\n'.join(lines) + '\n'
    (OUT / 'T2b_table.txt').write_text(text, encoding='utf-8')
    print(text)
    plot(tab, base, OUT / 'T2b_variants.png')


def plot(tab, base, path):
    """Geometric mean of q per setting, grouped by the varied parameter;
    W and Standard as reference lines in each group."""
    C.style()
    groups = [('tol', 'Toleranz'), ('pdown', 'Hysterese ab'),
              ('rank', 'Rang'), ('s0', r'$\sigma_0$'), ('lam', r'$\lambda$')]
    fig, axes = plt.subplots(1, len(groups), figsize=(9.6, 3.6),
                             sharey=True)
    w0 = base[(17, 0.3)]
    std0 = tab[(tab.par == 'Std') & (tab.lam == 17)
               & np.isclose(tab.s0, 0.3)].geomq.iloc[0]
    for ax, (key, title) in zip(axes, groups):
        if key in ('tol', 'pdown', 'rank'):
            sub = tab[tab.par == key]
            pts = [(e.split('=', 2)[-1], r.geomq, r.ok_std)
                   for e, r in zip(sub.Einstellung, sub.itertuples())]
            pts.append((STD_LEVEL[key], w0, True))       # W itself
            pts.sort(key=lambda p: RANK_ORDER.get(p[0], 0)
                     if key == 'rank' else float(p[0]))
            xs = [p[0] for p in pts]
            ax.scatter(range(len(xs)), [p[1] for p in pts], s=50,
                       color=C.BLUE, ec='white', lw=1.5, zorder=3,
                       label='W mit geänderter Stufe' if key == 'tol' else None)
            for i, (x, y, ok) in enumerate(pts):
                if x == STD_LEVEL[key]:
                    ax.annotate('W', (i, y), xytext=(0, -13),
                                textcoords='offset points', ha='center',
                                fontsize=7, color=C.MUTED)
                if not ok:
                    ax.annotate('NB verletzt', (i, y), xytext=(0, 7),
                                textcoords='offset points', ha='center',
                                fontsize=7, color=C.MUTED)
            ax.axhline(w0, color=C.BLUE, lw=1, ls='--', zorder=1,
                       label='W' if key == 'tol' else None)
            ax.axhline(std0, color=C.ORANGE, lw=1, ls=':', zorder=1,
                       label='Standard' if key == 'tol' else None)
        else:
            sub = tab[tab.par.isin(['W', 'Std'])]
            col = 'lam' if key == 'lam' else 's0'
            other = 's0' if key == 'lam' else 'lam'
            fix = 0.3 if key == 'lam' else 17
            sub = sub[np.isclose(sub[other], fix)].sort_values(col)
            vals = sorted(sub[col].unique())
            xs = [f'{v:g}' for v in vals]
            for kd, color, mk in (('W', C.BLUE, 'o'), ('Std', C.ORANGE, 's')):
                s = sub[sub.par == kd].set_index(col).loc[vals]
                ax.plot(range(len(xs)), s.geomq.values, color=color, lw=1.5,
                        marker=mk, ms=6, mec='white', zorder=3)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(xs)
        ax.set_xlim(-0.5, len(xs) - 0.5)
        ax.set_title(title, fontsize=9)
    axes[0].set_yscale('log')
    axes[0].set_ylabel(r'geom. Mittel von $q$ (log)')
    ticks = [0.2, 0.3, 0.5, 1, 2, 3, 5]
    lo, hi = tab.geomq.min() / 1.3, tab.geomq.max() * 1.3
    axes[0].set_yticks([t for t in ticks if lo <= t <= hi])
    axes[0].set_yticks([], minor=True)
    axes[0].set_yticklabels([f'{t:g}' for t in ticks if lo <= t <= hi])
    axes[0].set_ylim(lo, hi)
    fig.legend(loc='lower left', ncol=3, fontsize=7.5,
               bbox_to_anchor=(0.06, -0.02))
    fig.suptitle('T2b: keine Stufe verbessert W um mehr als 1,15; '
                 r'bei jedem $\sigma_0$ und $\lambda$ liegt W etwa 2,3× unter '
                 'dem Standard', x=0.01, ha='left', fontsize=10)
    fig.text(0.99, 0.01, 'NB: Nebenbedingung gegen den Standard '
             '(meist durch weniger Erfolge auf Rosenbrock, 6 Seeds)', ha='right',
             fontsize=7, color=C.MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
