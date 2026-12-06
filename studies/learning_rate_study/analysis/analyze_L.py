"""Analysis of the learning-rate study, stages L0 and L1 (PLAN.md, sec. 6).

Usage (from studies/learning_rate_study):
    python analysis/analyze_L.py [L0|L1]

Writes results/<stage>/<stage>_table.txt, <stage>_evals.png,
<stage>_rank.png. Checks that the runs with lr_factor = 1 equal the stage A
runs of the parameter study bitwise (same configuration, function, seed).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'parameter_study' / 'analysis'))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402  (parameter study helpers, Agg backend)

CSV = HERE / 'csv_data' / 'results'
_PCSV = HERE.parent / 'parameter_study' / 'csv_data' / 'results'
A_CSV = _PCSV / 'A' / 'A.csv'
# Reference per stage: parameter-study stage, its CSV, CMA-ES label, n, lam.
# L0/L1 rerun f = 1 and check it bitwise against stage A; L2 takes f = 1
# from stage F2 (not rerun, PLAN.md section 5).
REF = {'L0': ('A', A_CSV, 'CMA-ES korr. | lam=17 | s0=0.3 | int=1', 100, 17),
       'L1': ('A', A_CSV, 'CMA-ES korr. | lam=17 | s0=0.3 | int=1', 100, 17),
       'L2': ('F2', _PCSV / 'F2' / 'F2.csv',
              'CMA-ES korr. | lam=21 | s0=0.3 | int=1', 300, 21)}

CONFIGS = ['adaptive', 'r=1', 'full', 'cma', 'cma_rel']
CONFIG_NAME = {'adaptive': 'DLR Standard', 'r=1': 'DLR r = 1',
               'full': 'DLR voller Rang, Int. 1',
               'cma': 'CMA-ES, Int. 1 (gleiches f)',
               'cma_rel': 'CMA-ES, Hansen-Abbruch (LC)'}
CONFIG_COLOR = {'adaptive': C.BLUE, 'r=1': C.ORANGE, 'full': C.AQUA,
                'cma': C.CMA_GRAY, 'cma_rel': C.YELLOW}
CONFIG_MARKER = {'adaptive': 'o', 'r=1': 's', 'full': 'D', 'cma': 'v',
                 'cma_rel': '^'}

# Plot titles state the finding; filled in after looking at the data
TITLES = {
    'L0': ('L0 (Seed 0): größere $c_1$, $c_\\mu$ sparen auf Discus und '
           'Ellipsoid bis zu 85–90 % der Evaluierungen, auch bei vollem '
           'Rang;\nRotated Ellipsoid kaum; f = 32 scheitert dort '
           '(Konditionsgrenze), voller Rang wird ab f = 16 schlechter'),
    'L1': ('L1: DLR r = 1 wird bis f = 16 schneller (Discus, Ellipsoid, '
           'Rosenbrock −70 bis −85 %); CMA-ES mit Hansens Abbruch (LC) '
           'erreicht das Ziel auch bei f = 8, 16,\n'
           'wird aber ab f > 4 langsamer (Ellipsoid f = 16: 6,6× '
           'Evaluierungen) (× = mind. ein Lauf ohne Ziel)'),
    'L2': ('L2 (n = 300): DLR bleibt bis f = 256 stabil und spart auf dem '
           'Ellipsoid 95 % (Gewinn flacht ab f = 128 ab);\nCMA-ES mit Hansens '
           'Abbruch (LC, nur Ellipsoid f = 16) erreicht das Ziel, braucht '
           'aber 2,3× die Evaluierungen von f = 1; Referenz f = 1 aus F2'),
    }
RANK_TITLES = {
    'L0': ('L0 (Seed 0): mit größerem f bleibt der adaptive Rang auf dem '
           'Ellipsoid kleiner (Mittel 21 → 3,5)'),
    'L1': ('L1: mit größerem f bleibt der adaptive Rang auf dem Ellipsoid '
           'kleiner (Mittel 19 → 6,5)'),
    'L2': ('L2 (n = 300): mit größerem f bleibt der adaptive Rang auf '
           'dem Ellipsoid kleiner (Mittel 28 → 6,9)'),
    }


def load(stage):
    df = pd.read_csv(CSV / stage / f'{stage}.csv',
                     float_precision='round_trip')
    lc = CSV / f'{stage}c' / f'{stage}c.csv'     # stage LC (L1c, L2c)
    if lc.exists():
        df = pd.concat([df, pd.read_csv(lc, float_precision='round_trip')],
                       ignore_index=True)
    df['base_label'] = df.label.str.replace(r' \| lr=[0-9.]+$', '',
                                            regex=True)
    if stage == 'L2':
        # f = 1 from stage F2: same labels without 'lr', same seeds
        ref = pd.read_csv(REF[stage][1], float_precision='round_trip')
        ref = ref[ref.label.isin(set(df.base_label))
                  & ref.function.isin(set(df.function))
                  & ref.seed.isin(set(df.seed))].copy()
        ref['base_label'] = ref.label
        ref['label'] = ref.label + ' | lr=1'
        ref['lr_factor'] = 1.0
        df = pd.concat([df, ref[[c for c in df.columns if c in ref]]],
                       ignore_index=True)
    df['config'] = np.where(
        df.label.str.startswith('CMA-ES'),
        np.where(df.label.str.contains('stop=rel', regex=False), 'cma_rel',
                 'cma'),
        df.label.str.split(' | ', regex=False).str[3])
    return df


def check_rel(df):
    """Stage LC: runs with the relative stop must equal cma_lr runs
    bitwise wherever cma_lr was not stopped by the condition test."""
    a = df[(df.config == 'cma') & (df.stop != 'MAX_COND_NUM_EXCEEDED')]
    b = df[df.config == 'cma_rel']
    m = a.merge(b, on=['function', 'seed', 'lr_factor'], suffixes=('', '_r'))
    if m.empty:
        return None
    same = (m.iterations == m.iterations_r) & (m.f_best == m.f_best_r)
    return len(m), int(same.sum())


def check_against_A(stage, df):
    """Runs with factor 1 must equal stage A bitwise (L0, L1)."""
    if REF[stage][0] != 'A':
        return None
    a = pd.read_csv(A_CSV, float_precision='round_trip')
    one = df[df.lr_factor == 1.0]
    m = one.merge(a, left_on=['base_label', 'function', 'seed'],
                  right_on=['label', 'function', 'seed'], suffixes=('', '_A'))
    keys = ['iterations', 'f_best', 'final_rank', 'mean_rank']
    same = np.all([(m[k] == m[f'{k}_A']).to_numpy() for k in keys], axis=0)
    return len(one), len(m), int(same.sum()), m.loc[~same, ['label',
                                                            'function',
                                                            'seed']]


def cma_reference(stage):
    _, path, label, _, _ = REF[stage]
    a = pd.read_csv(path)
    a = a[(a.label == label) & (a.success == 1)]
    return a.groupby('function').evals.median()


def summary(df):
    rows = []
    for (fn, cfg, f), g in df.groupby(['function', 'config', 'lr_factor']):
        ok = g[g.success == 1]
        rows.append({
            'function': fn, 'config': cfg, 'factor': f,
            'k': int(g.success.sum()), 'N': len(g),
            'evals': ok.evals.median() if len(ok) else np.nan,
            'mrank': g.mean_rank.mean(), 'maxrank': g.max_rank.max(),
            'time': g.wall_time.median(),
            'stops': ', '.join(f'{s} {c}' for s, c in
                               g.stop.value_counts().items())})
    s = pd.DataFrame(rows)
    base = s[s.factor == 1.0].set_index(['function', 'config']).evals
    # cma_rel has no f = 1 run: at f = 1 it equals cma (idcheck)
    s['ratio'] = [e / base.get((fn, 'cma' if c == 'cma_rel' else c), np.nan)
                  for e, fn, c in zip(s.evals, s.function, s.config)]
    # Ratio to the CMA-ES control with the same factor; the relative stop
    # (LC) where it was run, else cma_lr
    cma_f = pd.concat([
        s[s.config == 'cma_rel'],
        s[s.config == 'cma']]).drop_duplicates(
            ['function', 'factor']).set_index(['function', 'factor']).evals
    s['ratio_cma_f'] = [e / cma_f.get((fn, f), np.nan)
                        for e, fn, f in zip(s.evals, s.function, s.factor)]
    return s


def write_table(stage, s, cma, check, rel=None):
    ref, _, _, n, lam = REF[stage]
    lines = [f'Stufe {stage}: Lernratenfaktor f auf c_1 und c_mu '
             f'(n = {n}, lambda = {lam})', '']
    if rel is not None:
        lines.append(f'LC: Hansen-Abbruch gleich cma_lr, wo cma_lr nicht am '
                     f'Konditionstest abbrach: {rel[1]} von {rel[0]} Läufen')
    if check is None:
        lines.append(f'f = 1 aus Stufe {ref} der Parameterstudie '
                     '(nicht neu gerechnet)')
    else:
        n1, nm, nsame, bad = check
        lines.append(f'Bitprüfung f = 1 gegen Stufe A: {nsame} von {nm} '
                     f'gleich ({n1} Läufe mit f = 1)')
        if len(bad):
            lines.append('  abweichend: ' + bad.to_string(index=False))
    lines.append('')
    funcs = [f for f in C.FUNC_ORDER if f in set(s.function)]
    for fn in funcs:
        lines.append(f'{fn}  (CMA-ES Stufe {ref}: {C.fmt_k(cma.get(fn))})')
        lines.append(f'  {"Konfiguration":30s} {"f":>3s} {"k/N":>5s} '
                     f'{"Evals":>11s} {"/f=1":>6s} {"/CMA":>6s} '
                     f'{"/CMA(f)":>7s} '
                     f'{"Rang":>6s} {"max":>4s} {"Zeit":>7s}  Abbruch')
        for cfg in CONFIGS:
            for _, r in s[(s.function == fn) & (s.config == cfg)] \
                    .sort_values('factor').iterrows():
                lines.append(
                    f'  {CONFIG_NAME[cfg]:30s} {r.factor:3g} '
                    f'{r.k:>2d}/{r.N:<2d} {C.fmt_k(r.evals):>11s} '
                    f'{r.ratio:6.2f} {r.evals / cma.get(fn, np.nan):6.2f} '
                    f'{r.ratio_cma_f:7.2f} '
                    f'{r.mrank:6.1f} {r.maxrank:4d} {r.time:6.0f}s  '
                    f'{r.stops}')
        lines.append('')
    (HERE / 'results' / stage / f'{stage}_table.txt').write_text(
        '\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


def _factor_axis(ax, factors):
    ax.set_xscale('log', base=2)
    ax.set_xticks(factors)
    ax.set_xticklabels([f'{f:g}' for f in factors])
    ax.minorticks_off()
    ax.set_xlabel('Faktor f auf $c_1$, $c_\\mu$')


def plot_evals(stage, df, s, cma):
    funcs = [f for f in C.FUNC_ORDER if f in set(s.function)]
    factors = sorted(s.factor.unique())
    budget = df.budget.max()
    ncol = min(3, len(funcs))
    nrow = int(np.ceil(len(funcs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow),
                             squeeze=False)
    for ax, fn in zip(axes.flat, funcs):
        vals = list(s[s.function == fn].evals) + [cma.get(fn, np.nan)]
        lo, hi = C.bounds(vals + [budget], pad=1.3)
        for cfg in CONFIGS:
            g = s[(s.function == fn) & (s.config == cfg)].sort_values(
                'factor')
            if g.empty:
                continue
            ax.plot(g.factor, g.evals, color=CONFIG_COLOR[cfg],
                    marker=CONFIG_MARKER[cfg], ms=5, label=CONFIG_NAME[cfg])
            fail = g[g.k < g.N]
            ax.scatter(fail.factor, np.full(len(fail), budget), marker='x',
                       color=CONFIG_COLOR[cfg], s=40, zorder=3)
        if fn in cma and 'cma' not in set(s.config):
            ax.axhline(cma[fn], color=C.CMA_GRAY, ls='--', lw=1.2,
                       label=f'CMA-ES (Stufe {REF[stage][0]})')
        ax.axhline(budget, color=C.MUTED, lw=0.8, ls=':')
        C.log_axis(ax, 'y', lo, hi)
        _factor_axis(ax, factors)
        ax.set_title(fn)
        ax.set_ylabel('Evaluierungen bis $10^{-8}$')
    for ax in list(axes.flat)[len(funcs):]:
        ax.set_visible(False)
    # collect entries from all panels (LC at n = 300 only on the Ellipsoid)
    entries = {}
    for ax in axes.flat[:len(funcs)]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(lab, h)
    handles, labels = list(entries.values()), list(entries)
    fig.legend(handles, labels, loc='lower center', ncol=4,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(TITLES.get(stage) or
                 f'Stufe {stage}: Evaluierungen über dem Lernratenfaktor '
                 '(× = mindestens ein Lauf ohne Ziel, Budget gepunktet)')
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(HERE / 'results' / stage / f'{stage}_evals.png',
                bbox_inches='tight')
    plt.close(fig)


def plot_rank(stage, s):
    """Mean and max rank of DLR Standard over the factor, one line per
    function (function colours of the parameter study)."""
    g = s[s.config == 'adaptive']
    factors = sorted(s.factor.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), sharey=True)
    for ax, col, name in zip(axes, ('mrank', 'maxrank'),
                             ('mittlerer Rang', 'maximaler Rang')):
        for fn in C.FUNC_ORDER:
            h = g[g.function == fn].sort_values('factor')
            if h.empty:
                continue
            ax.plot(h.factor, h[col], color=C.FUNC_COLOR[fn],
                    marker=C.FUNC_MARKER[fn], ms=5, label=fn)
        _factor_axis(ax, factors)
        ax.set_yscale('log')
        ax.set_title(f'DLR Standard: {name}')
    axes[0].set_ylabel('Rang')
    axes[1].legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
    if RANK_TITLES.get(stage):
        fig.suptitle(RANK_TITLES[stage])
    fig.tight_layout()
    fig.savefig(HERE / 'results' / stage / f'{stage}_rank.png',
                bbox_inches='tight')
    plt.close(fig)


def main(stage):
    C.style()
    (HERE / 'results' / stage).mkdir(parents=True, exist_ok=True)
    df = load(stage)
    s = summary(df)
    cma = cma_reference(stage)
    write_table(stage, s, cma, check_against_A(stage, df), check_rel(df))
    plot_evals(stage, df, s, cma)
    plot_rank(stage, s)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'L0')
