"""Stage T1 (PLAN.md, section 6, T1): Morris screening.

Reads csv_data/results/T1/T1.csv (points with dummy D = 0, references),
csv_data/results/T1b/T1b.csv (points with D != 0, dummy offsets the solver
RNG seeds) and results/T1/T1_trajectories.json; writes
results/T1/T1_table.txt, T1_morris.png, T1_functions.png.

Response per configuration (PLAN.md, section 5):
- per function: ERT = sum of evaluations / successes (no success:
  2 N budget), q = ERT / ERT of CMA-ES on the same seeds,
  y_f = min(log10 q, 1) (capped at q = 10);
- main response: mean of y_f over the six functions (log10 of the
  geometric mean of the capped q);
- success rate k/N (pooled over all runs) and mean rank (mean over
  functions of the mean over runs).

Elementary effects are per Morris step (+2 level indices, i.e. from level
0 to 2 or 1 to 3), sign oriented upwards. A run stopped by the wall-time
safety net makes y_f of its configuration undefined; effects touching it
are dropped and counted.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'parameter_study' / 'analysis'))

import space  # noqa: E402
import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (backend set in common)

CSV = HERE / 'csv_data' / 'results' / 'T1' / 'T1.csv'
CSV_B = HERE / 'csv_data' / 'results' / 'T1b' / 'T1b.csv'
RNG_OFFSET = 1000                    # study_tune.RNG_OFFSET
DESIGN = HERE / 'results' / 'T1' / 'T1_trajectories.json'
OUT = HERE / 'results' / 'T1'

FUNCS = C.SMOOTH                     # six training functions
NAMES = space.NAMES                  # ten parameters + dummy
LOG_CAP = 1.0                        # log10 q capped at log10 10
N_BOOT = 5000
RNG_SEED = 20261209
LIMIT = {f: 1.15 for f in FUNCS} | {'Rosenbrock': 1.3}   # PLAN.md, 5

DEFAULT_LABEL = ('DLR-tune | lam=17 | s0=0.3 | B=10000n | '
                 + space.short(space.default_point()))
CMA_LABEL = 'CMA-ES korr. | lam=17 | s0=0.3 | int=1 | B=10000n'
TEX = {'f1u': 'f_{1u}', 'fmuu': 'f_{\\mu u}', 'g1': 'g_1',
       'gmu': 'g_\\mu', 'tol': 'tol', 'quant': 'Quantil',
       'bsize': 'Bootstrap', 'pup': 'Hyst. auf', 'pdown': 'Hyst. ab',
       'kappa': '\\kappa', 'dummy': 'Dummy'}


def tex(name):
    t = TEX[name]
    return f'${t}$' if '_' in t or '\\' in t else t


# %% Responses per configuration

def per_function(df):
    """ERT, k, N, mean rank, wall-cap flag per (label, function)."""
    rows = []
    for (label, f), g in df.groupby(['label', 'function'], sort=False):
        k, n = int(g.success.sum()), len(g)
        budget = float(g.budget.iloc[0])
        rows.append({
            'label': label, 'function': f, 'k': k, 'N': n,
            'ert': g.evals.sum() / k if k else 2 * n * budget,
            'mrank': g.mean_rank.mean(),
            'wallcap': bool(g.stop.str.startswith('MAX_WALL_TIME').any()),
            'crash': int(g.stop.str.startswith('EXCEPTION').sum())})
    return pd.DataFrame(rows)


def responses(pf):
    """Wide table: one row per label with y_<f>, main, succ, rank, ..."""
    cma = pf[pf.label == CMA_LABEL].set_index('function').ert
    pf = pf.assign(q=pf.ert / pf.function.map(cma))
    pf = pf.assign(y=np.minimum(np.log10(pf.q), LOG_CAP))
    pf.loc[pf.wallcap, 'y'] = np.nan
    out = {}
    for label, g in pf.groupby('label', sort=False):
        g = g.set_index('function').loc[FUNCS]
        r = {'main': g.y.mean() if g.y.notna().all() else np.nan,
             'succ': g.k.sum() / g.N.sum(),
             'rank': g.mrank.mean(), 'crash': g.crash.sum()}
        for f in FUNCS:
            r[f'y_{f}'] = g.y[f]
            r[f'q_{f}'] = g.q[f]
            r[f'ert_{f}'] = g.ert[f]
            r[f'k_{f}'] = g.k[f]
            r[f'N_{f}'] = g.N[f]
            r[f's_{f}'] = g.k[f] / g.N[f]
            r[f'r_{f}'] = g.mrank[f]
        out[label] = r
    return pd.DataFrame.from_dict(out, orient='index')


# %% Morris

def label_of(idx):
    """Label of a design point; D != 0 from stage T1b (dummy offsets the
    solver RNG seeds, PLAN.md, section 10)."""
    label = ('DLR-tune | lam=17 | s0=0.3 | B=10000n | '
             + space.short(space.point_from_index(idx)))
    if idx[-1]:
        label += f' | rng+{RNG_OFFSET * int(idx[-1])}'
    return label


def effects(design, resp, col):
    """Elementary effects, array (r, k): EE[t, j] of parameter j on
    trajectory t, per +2 level indices; NaN if a response is undefined."""
    trs = design['trajectories']
    ee = np.full((len(trs), len(NAMES)), np.nan)
    for t, tr in enumerate(trs):
        ys = [resp.at[label_of(p), col] for p in tr['points']]
        for i, (j, d) in enumerate(tr['steps']):
            ee[t, j] = (ys[i + 1] - ys[i]) * d
    return ee


def morris_stats(ee, rng):
    """mu, mu*, sigma, bootstrap CI of mu* (over trajectories), dropped."""
    r = ee.shape[0]
    boot = np.empty((N_BOOT, ee.shape[1]))
    for b in range(N_BOOT):
        boot[b] = np.nanmean(np.abs(ee[rng.integers(0, r, r)]), axis=0)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        'mu': np.nanmean(ee, axis=0), 'mustar': np.nanmean(np.abs(ee), 0),
        'sigma': np.nanstd(ee, axis=0, ddof=1), 'lo': lo, 'hi': hi,
        'dropped': np.isnan(ee).sum(axis=0)}, index=NAMES)


def classify(st):
    """'wirksam': CI of mu* above the CI of the dummy; 'grenzwertig':
    mu* above the dummy's upper bound, but the intervals overlap."""
    dhi = st.at['dummy', 'hi']
    lab = np.where(st.lo > dhi, 'wirksam',
                   np.where(st.mustar > dhi, 'grenzwertig', '-'))
    lab = pd.Series(lab, index=st.index)
    lab['dummy'] = 'Dummy'
    return lab


def regression(design, resp, col='main'):
    """Main effects of the level indices on `col` over the design points
    (least squares, intercept). Coefficients per +2 levels (one step)."""
    pts = {tuple(p) for tr in design['trajectories'] for p in tr['points']}
    pts = sorted(pts)
    X = np.array(pts, float)
    y = np.array([resp.at[label_of(p), col] for p in pts])
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    dof = len(y) - A.shape[1]
    s2 = res @ res / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    r2 = 1 - res @ res / ((y - y.mean()) @ (y - y.mean()))
    return pd.DataFrame({'coef': 2 * coef[1:], 'se': 2 * se[1:],
                         't': coef[1:] / se[1:]}, index=NAMES), r2, len(y)


# %% Tables

def fmt_table(st, cls, digits=3):
    t = st.copy()
    t['Einstufung'] = cls
    return t.to_string(float_format=lambda v: f'{v:.{digits}f}')


def crash_by_level(df):
    """Share of EXCEPTION runs per level of every parameter (grid points)."""
    t = df[df.label.str.startswith('DLR-tune') & (df.label != DEFAULT_LABEL)]
    crash = t.stop.str.startswith('EXCEPTION')
    rows = {}
    for k in NAMES:
        rows[k] = crash.groupby(t[k]).mean().values
    return pd.DataFrame(rows, index=['Stufe 0', 'Stufe 1', 'Stufe 2',
                                     'Stufe 3']).T


def effective_quantile():
    """Index floor(q (b - 1)) of the bootstrap threshold and the effective
    quantile (PLAN.md, section 6, T1)."""
    qs, bs = space.PARAMS['quant'][0], space.PARAMS['bsize'][0]
    rows = {}
    for b in bs:
        rows[f'b={b}'] = [f'{int(np.floor(q * (b - 1)))} '
                          f'({np.floor(q * (b - 1)) / (b - 1):.2f})'
                          for q in qs]
    return pd.DataFrame(rows, index=[f'q={q:g}' for q in qs]).T


def constraint(resp, label):
    """No worse than DLR Standard on any function (ERT within the effect
    threshold, k/N not smaller)."""
    std = resp.loc[DEFAULT_LABEL]
    r = resp.loc[label]
    return all(r[f'ert_{f}'] <= LIMIT[f] * std[f'ert_{f}']
               and r[f's_{f}'] >= std[f's_{f}'] for f in FUNCS)


# %% Plots

def plot_morris(st, cls, path):
    C.style()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    dhi = st.at['dummy', 'hi']
    ax.axvspan(0, dhi, color=C.GRID, alpha=0.6, lw=0,
               label='bis obere KI-Grenze des Dummys')
    colors = {'wirksam': C.BLUE, 'grenzwertig': C.AQUA, '-': C.MUTED,
              'Dummy': C.ORANGE}
    names = {'wirksam': 'KI über Dummy-KI',
             'grenzwertig': r'$\mu^\ast$ über Dummy-KI, KI überlappt',
             '-': 'nicht über Dummy', 'Dummy': 'Dummy (Rauschboden)'}
    for c in ['wirksam', 'grenzwertig', '-', 'Dummy']:
        s = st[cls == c]
        if s.empty:
            continue
        ax.errorbar(s.mustar, s.sigma,
                    xerr=[s.mustar - s.lo, s.hi - s.mustar], fmt='o',
                    ms=7, color=colors[c], ecolor=colors[c], elinewidth=1.2,
                    capsize=0, mec='white', mew=1.5, label=names[c],
                    zorder=3)
    for k in st.index:
        ax.annotate(tex(k), (st.at[k, 'mustar'], st.at[k, 'sigma']),
                    xytext=(5, -11 if k == 'kappa' else 4),
                    textcoords='offset points', fontsize=8, color=C.INK)
    lim = max(st.hi.max(), st.sigma.max()) * 1.1
    ax.plot([0, lim], [0, lim], color=C.MUTED, lw=0.8, ls='--', zorder=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, None)
    ax.set_xlabel(r'$\mu^\ast$ (mittlere Wirkung je Schritt, '
                  r'$\Delta\log_{10} q$), Balken: 95-%-KI')
    ax.set_ylabel(r'$\sigma$ (Streuung der Effekte)')
    eff = [tex(k) for k in st.index if cls[k] == 'wirksam']
    ax.set_title('T1: über dem Rauschboden wirken '
                 + (', '.join(eff) if eff else 'keine Parameter'),
                 loc='left')
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_functions(mq, ms, path):
    """mu* per parameter and function: log q (left) and k/N (right)."""
    C.style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, m, ttl, fmt in [
            (axes[0], mq, r'$\mu^\ast$ auf $\log_{10} q$', '{:.2f}'),
            (axes[1], ms, r'$\mu^\ast$ auf die Erfolgsquote $k/N$',
             '{:.2f}')]:
        im = ax.imshow(m.values, cmap='Blues', aspect='auto', vmin=0)
        ax.grid(False)
        ax.set_xticks(range(m.shape[1]))
        ax.set_xticklabels(m.columns, rotation=30, ha='right')
        ax.set_yticks(range(m.shape[0]))
        ax.set_yticklabels([tex(k) for k in m.index])
        vmax = np.nanmax(m.values)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                ax.text(j, i, fmt.format(v), ha='center', va='center',
                        fontsize=7,
                        color='white' if v > 0.6 * vmax else C.INK)
        ax.set_title(ttl, loc='left')
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    top = mq.drop(index='dummy').idxmax()
    lead = ', '.join(f'{f}: {tex(top[f])}' for f in mq.columns)
    fig.suptitle('Stärkster Parameter je Funktion: ' + lead, x=0.01,
                 ha='left', fontsize=9, color=C.INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# %% Main

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df1 = pd.read_csv(CSV)
    # T1 rows with D != 0 are superseded by T1b (dummy without effect)
    df = pd.concat([df1[df1.dummy.fillna(0) == 0], pd.read_csv(CSV_B)],
                   ignore_index=True)
    design = json.loads(DESIGN.read_text())
    assert design['names'] == NAMES
    pf = per_function(df)
    resp = responses(pf)
    rng = np.random.default_rng(RNG_SEED)
    lines = []
    add = lines.append

    add('== T1: Morris-Screening, n = 100, lambda = 17, Budget 1e4 n ==')
    add('Punkte mit D = 0 und Referenzen aus T1, Punkte mit D != 0 aus T1b '
        '(Dummy versetzt die RNG-Seeds des Lösers um 1000 D)')
    add(f'Läufe: {len(df)}, Konfigurationen: {df.label.nunique()} '
        f'(Design-Punkte: {resp.index.str.startswith("DLR-tune").sum() - 1}'
        f' + DLR Standard + CMA-ES)')
    add('Stop-Gründe:')
    add(df.stop.str.split(':').str[0].value_counts().to_string())
    add(f'Läufe am Sicherheitsnetz WALL_CAP: {int(pf.wallcap.sum())} '
        '(Konfiguration, Funktion)')
    add('')

    add('-- Referenzen (dieselben Seeds, Budget 1e4 n) --')
    ref = pd.DataFrame({
        'ERT CMA-ES': [resp.at[CMA_LABEL, f'ert_{f}'] for f in FUNCS],
        'ERT DLR Std': [resp.at[DEFAULT_LABEL, f'ert_{f}'] for f in FUNCS],
        'q DLR Std': [resp.at[DEFAULT_LABEL, f'q_{f}'] for f in FUNCS],
        'k/N DLR Std': [f'{resp.at[DEFAULT_LABEL, f"k_{f}"]}/'
                        f'{resp.at[DEFAULT_LABEL, f"N_{f}"]}'
                        for f in FUNCS]}, index=FUNCS)
    add(ref.to_string(float_format=lambda v: f'{v:.4g}'))
    add(f'DLR Standard: geom. Mittel q = '
        f'{10 ** resp.at[DEFAULT_LABEL, "main"]:.3f} (gekappt), '
        f'Erfolgsquote {resp.at[DEFAULT_LABEL, "succ"]:.2f}')
    add('')

    st_main = morris_stats(effects(design, resp, 'main'), rng)
    cls = classify(st_main)
    add('-- Hauptgröße: mean_f min(log10 q_f, 1), Effekt je Schritt '
        '(+2 Stufen) --')
    add('mu: vorzeichenbehaftet (> 0: höherer Wert macht schlechter); '
        'lo/hi: 95-%-Bootstrap-KI von mu* über die 8 Pfade')
    add(fmt_table(st_main.sort_values('mustar', ascending=False),
                  cls))
    add('')

    reg, r2, npts = regression(design, resp)
    add(f'-- Gegenprobe Regression (Haupteffekte, {npts} Punkte, '
        f'R^2 = {r2:.2f}), Koeffizient je +2 Stufen --')
    reg['mu*'] = st_main.mustar
    reg['mu'] = st_main.mu
    add(reg.sort_values('coef', key=np.abs, ascending=False).to_string(
        float_format=lambda v: f'{v:.3f}'))
    p = [k for k in NAMES if k != 'dummy']
    rho, pval = spearmanr(st_main.loc[p, 'mustar'], reg.loc[p, 'coef'].abs())
    add(f'Spearman (mu*, |coef|) über die 10 Parameter: rho = {rho:.2f} '
        f'(p = {pval:.3f})')
    add('Reihenfolge mu*:   ' + ' > '.join(
        st_main.loc[p].mustar.sort_values(ascending=False).index))
    add('Reihenfolge |coef|: ' + ' > '.join(
        reg.loc[p].coef.abs().sort_values(ascending=False).index))
    add('')

    st_s = morris_stats(effects(design, resp, 'succ'), rng)
    add('-- Erfolgsquote k/N (alle 14 Läufe je Konfiguration) --')
    add('mu < 0: höherer Wert senkt die Erfolgsquote')
    add(fmt_table(st_s.sort_values('mustar', ascending=False),
                  classify(st_s)))
    add('')

    st_r = morris_stats(effects(design, resp, 'rank'), rng)
    add('-- Mittlerer Rang (Mittel über Funktionen) --')
    add(fmt_table(st_r.sort_values('mustar', ascending=False),
                  classify(st_r), digits=2))
    add('')

    mq, ms, mu_q, cls_f = {}, {}, {}, {}
    for f in FUNCS:
        s = morris_stats(effects(design, resp, f'y_{f}'), rng)
        mq[f], mu_q[f] = s.mustar, s.mu
        cls_f[f] = classify(s)
        ms[f] = morris_stats(effects(design, resp, f's_{f}'), rng).mustar
    mq, ms, mu_q = pd.DataFrame(mq), pd.DataFrame(ms), pd.DataFrame(mu_q)
    add('-- mu* je Funktion auf log10 q (* = KI über Dummy-KI) --')
    star = pd.DataFrame(cls_f).eq('wirksam')
    add(mq.round(3).astype(str).where(~star, mq.round(3).astype(str) + '*')
        .to_string())
    add('-- mu je Funktion auf log10 q (Vorzeichen) --')
    add(mu_q.to_string(float_format=lambda v: f'{v:+.3f}'))
    add('-- mu* je Funktion auf k/N --')
    add(ms.to_string(float_format=lambda v: f'{v:.3f}'))
    add('')

    add('-- Anteil EXCEPTION-Läufe je Stufe (Design-Punkte) --')
    add(crash_by_level(df).to_string(float_format=lambda v: f'{v:.3f}'))
    add('')
    add('-- Effektiver Bootstrap-Index floor(q (b-1)) (effektives Quantil) --')
    add(effective_quantile().to_string())
    add('')

    pts = resp[resp.index.str.startswith('DLR-tune')].copy()
    pts['gm_q'] = 10 ** pts['main']
    pts['ok_std'] = [constraint(resp, l) for l in pts.index]
    best = pts.sort_values('main').head(10)
    add('-- Beste Design-Punkte nach Hauptgröße (nur Hinweis: 2 Seeds, '
        'Rosenbrock 4) --')
    add('ok_std: Nebenbedingung gegen DLR Standard auf denselben Seeds')
    cols = ['gm_q', 'succ', 'rank', 'ok_std'] + [f'q_{f}' for f in FUNCS]
    b = best[cols].copy()
    b.index = [('[Standard] ' if l == DEFAULT_LABEL else '')
               + l.split(' | ')[4] for l in b.index]
    add(b.to_string(float_format=lambda v: f'{v:.2f}'))
    add(f'Design-Punkte, die die Nebenbedingung erfüllen: '
        f'{int(pts.ok_std.sum())} von {len(pts)}')

    text = '\n'.join(lines) + '\n'
    (OUT / 'T1_table.txt').write_text(text, encoding='utf-8')
    print(text)
    plot_morris(st_main, cls, OUT / 'T1_morris.png')
    plot_functions(mq, ms, OUT / 'T1_functions.png')


if __name__ == '__main__':
    main()
