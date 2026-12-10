"""Tables for stages I1 (full rank) and I2 (fixed rank).

Usage (from studies/iso_variant): python analysis/analyze_I12.py [pilot]
Iso runs from csv_data/results/I1, I2; references (CMA-ES, library DLR)
from ../parameter_study/csv_data/results/A and E, same functions and seeds.
'pilot' uses the capped pilot Ip (one seed) instead of I1 and I2.
Output: results/I12/I12_table.txt, I12_summary.csv (pilot: Ip_*).

Evaluation counts are medians over the successful runs, with k/N if not
all runs reached the target; 'ratio' compares ERT (all evaluations divided
by the number of successes), which counts failed runs, too.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PARAM = HERE.parent / 'parameter_study'
sys.path.insert(0, str(PARAM / 'analysis'))

from common import SMOOTH, fmt_k, parse_label, summarize  # noqa: E402

RANKS = ['full', 'r=50', 'r=10', 'r=1']
INTERVALS = ['1', 'auto']
COUNTERS = ['nonpos_eig', 'psi_clamped', 'reorth']


def read(path):
    df = pd.read_csv(path)
    df['label'] = df.label.str.replace(r' \| max_it=\d+', '', regex=True)
    meta = pd.DataFrame([parse_label(x) for x in df.label]).drop(columns='s0')
    return pd.concat([df, meta], axis=1)


def load(pilot):
    own = ['Ip'] if pilot else ['I1', 'I2']
    iso = pd.concat([read(HERE / 'csv_data' / 'results' / s / f'{s}.csv')
                     for s in own], ignore_index=True)
    ref = pd.concat([read(PARAM / 'csv_data' / 'results' / s / f'{s}.csv')
                     for s in 'AE'], ignore_index=True)
    ref = ref[(ref.lam == 17) & (ref.s0 == 0.3) & ref.function.isin(SMOOTH)]
    return iso, ref


def with_r1_default(s):
    """r = 1: the default interval is 1, the runs of interval 1 stand for
    both (study_iso.stageI2_configs)."""
    extra = s[(s.solver == 'DLR-Iso') & (s['rank'] == 'r=1')
              & (s.interval == '1')].assign(interval='auto')
    return pd.concat([s, extra], ignore_index=True)


def pick(s, solver, rank, interval, function):
    g = s[(s.solver == solver) & (s['rank'] == rank)
          & (s.interval == interval) & (s.function == function)]
    assert len(g) <= 1, (solver, rank, interval, function)
    return g.iloc[0] if len(g) else None


def cell(row):
    if row is None:
        return 'n/a'
    text = fmt_k(row.evals) if row.k else '-'
    return text if row.k == row.N else f'{text} ({row.k:.0f}/{row.N:.0f})'


def ratio(a, b):
    if a is None or b is None or not b.k:
        return ''
    return f'{a.ert / b.ert:.2f}' if a.k else 'inf'


def tables(s):
    lines = []
    for k in INTERVALS:
        name = 'interval 1' if k == '1' else 'default interval'
        for rank in RANKS:
            lines += [
                f'== {rank}, {name}: evaluations to f < 1e-8 '
                '(ratio: ERT)',
                f'{"function":<19}{"CMA-ES":>20}{"library":>20}{"iso":>20}'
                f'{"iso/lib":>9}{"iso/CMA":>9}']
            for f in SMOOTH:
                c = pick(s, 'CMA-ES korr.', 'cma', k, f)
                lib = pick(s, 'DLR', rank, k, f)
                iso = pick(s, 'DLR-Iso', rank, k, f)
                lines.append(f'{f:<19}{cell(c):>20}{cell(lib):>20}'
                             f'{cell(iso):>20}{ratio(iso, lib):>9}'
                             f'{ratio(iso, c):>9}')
            lines.append('')
    return lines


def diagnostics(iso):
    lines = ['== iso: condition number of C (median over runs of the '
             'largest value), counters (sum), best f (median)',
             f'{"function":<19}{"rank":<7}{"int":<6}{"max cond":>10}'
             f'{"f median":>11}{"nonpos":>8}{"clamped":>8}{"reorth":>8}'
             f'{"tr_dev max":>12}']
    order = pd.Categorical(iso.function, SMOOTH, ordered=True)
    for (f, rank, k), g in iso.assign(function=order).groupby(
            ['function', 'rank', 'interval'], observed=True):
        c = [int(g[x].sum()) for x in COUNTERS]
        lines.append(f'{f:<19}{rank:<7}{k:<6}{g.max_cond.median():>10.1e}'
                     f'{g.f_best.median():>11.1e}{c[0]:>8}{c[1]:>8}{c[2]:>8}'
                     f'{g.trace_dev_max.max():>12.1e}')
    lines += ['', '== iso: reasons for stopping',
              iso.stop.value_counts().to_string(), '']
    return lines


def paired_starts(iso, ref):
    """Iso full rank against CMA-ES: spread over the seeds (interval 1)."""
    lines = ['== iso full rank vs CMA-ES, interval 1: evaluations, successful '
             'runs, min / median / max']
    for f in SMOOTH:
        for name, d in (('CMA-ES', ref[ref.solver == 'CMA-ES korr.']),
                        ('iso', iso[iso['rank'] == 'full'])):
            e = d[(d.function == f) & (d.interval == '1')
                  & (d.success == 1)].evals
            if len(e):
                lines.append(f'{f:<19}{name:<8}{fmt_k(e.min()):>11}'
                             f'{fmt_k(e.median()):>11}{fmt_k(e.max()):>11}'
                             f'   N={len(e)}')
    return lines + ['']


def timing():
    """Time per iteration, one process (stage It_ryzen, else It)."""
    for stage in ('It_ryzen', 'It'):
        path = HERE / 'csv_data' / 'results' / stage / f'{stage}.csv'
        if path.exists():
            d = read(path)
            p = d.pivot_table(index=['rank', 'interval'], columns='solver',
                              values='iter_ms_mean')
            return [f'== ms per iteration, mean, Ellipsoid, one process '
                    f'({stage})', p.round(2).to_string(), '']
    return []


def main(pilot):
    iso, ref = load(pilot)
    s = summarize(pd.concat([iso, ref], ignore_index=True),
                  keys=('solver', 'rank', 'interval', 'function'))
    s = with_r1_default(s)
    out = HERE / 'results' / 'I12'
    out.mkdir(parents=True, exist_ok=True)
    stem = 'Ip' if pilot else 'I12'
    lines = tables(s) + paired_starts(iso, ref) + diagnostics(iso) + timing()
    (out / f'{stem}_table.txt').write_text('\n'.join(lines),
                                           encoding='utf-8')
    s.replace(np.inf, np.nan).to_csv(out / f'{stem}_summary.csv',
                                     index=False)
    print('\n'.join(lines))


if __name__ == '__main__':
    main('pilot' in sys.argv[1:])
