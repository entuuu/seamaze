"""Table of the diagnosis D1 (PLAN.md, section 4): iso variant with fixed
rank 1, 10 (Ellipsoid also 50) on Discus, Ellipsoid, Bent-Cigar and
Rotated Ellipsoid, for every pair (eigenpair selection, K-step form);
seed 0, interval 1, at most 20 000 iterations.

Usage (from studies/iso_variant): python analysis/analyze_D1.py
Runs from csv_data/results/D1; the default pair (largest, A) outside Discus
from the pilot csv_data/results/Ip (same label and code, test U8). Traces
(every 10 iterations) from csv_data/results/traces/D1 and traces/Ip; they
are local files, so run this on the machine that ran D1.
Output: results/D1/D1_table.txt.

Columns: reached = evaluations to f < 1e-8, else '-'; f_end = best f at
the end; f@6000 = best f after 6000 iterations (comparison with the rank
statistics prototype); from the last trace row: psi, lam_min / psi,
lam_max / psi, n_short = kept eigenvalues lam < psi (short directions);
overlap = ||U^T e_1|| with the short direction of Discus (last value and
median over the second half of the run; only Discus).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CSV = HERE / 'csv_data' / 'results'
OUT = HERE / 'results' / 'D1'

# Ranks per function as study_iso.D1_RANKS (not imported: that would load
# the solver modules)
RANKS = {'Discus': ('r=1', 'r=10'), 'Ellipsoid': ('r=1', 'r=10', 'r=50'),
         'Bent-Cigar': ('r=1', 'r=10'), 'Rotated Ellipsoid': ('r=1', 'r=10')}
FUNCTIONS = list(RANKS)
PAIRS = [(s, k) for s in ('largest', 'deviation', 'kl') for k in 'AB']


def trace_path(group, label, fname, seed=0):
    """As run_iso.trace_path (without importing the solver modules)."""
    safe = (label.replace(' | ', '__').replace(' ', '_').replace('=', '-')
            .replace('.', 'p'))
    return (CSV / 'traces' / group /
            f'{fname.replace(" ", "_")}__{safe}__s{seed}.csv')


def parse(label):
    rank = re.search(r'\| (r=\d+|full|adaptive) \|', label).group(1)
    sel = re.search(r'\| sel=(\w+)', label)
    k = re.search(r'\| K=(\w+)', label)
    return rank, sel.group(1) if sel else 'largest', k.group(1) if k else 'A'


def load():
    d1 = pd.read_csv(CSV / 'D1' / 'D1.csv')
    ip = pd.read_csv(CSV / 'Ip' / 'Ip.csv')
    ip = ip[ip.label.str.contains(r'\| int=1 \|') & ip.function.isin(
        FUNCTIONS) & (ip.function != 'Discus')
        & ip.label.str.contains(r'\| r=\d+ \|')]
    df = pd.concat([d1, ip], ignore_index=True)
    df[['rank', 'selection', 'k_step']] = [parse(x) for x in df.label]
    keep = [r['rank'] in RANKS[r.function] for _, r in df.iterrows()]
    return df[keep].reset_index(drop=True)


def trace_summary(row):
    path = trace_path(row.group, row.label, row.function)
    out = dict.fromkeys(('f6000', 'psi', 'lam_min_rel', 'lam_max_rel',
                         'n_short', 'overlap_end', 'overlap_med'), np.nan)
    if not path.exists():
        return out
    t = pd.read_csv(path)
    at = t[t.iteration <= 6000]
    out['f6000'] = at.f_best.iloc[-1] if len(at) else np.nan
    last = t.iloc[-1]
    out.update(psi=last.psi, lam_min_rel=last.lam_min / last.psi,
               lam_max_rel=last.lam_max / last.psi)
    if 'n_short' in t:
        out['n_short'] = last.n_short
    if 'overlap_e1' in t and row.function == 'Discus':
        out['overlap_end'] = last.overlap_e1
        out['overlap_med'] = t.overlap_e1.iloc[len(t) // 2:].median()
    return out


def fmt(x, spec='.1e'):
    return '-' if x != x else format(x, spec)


def main():
    df = load()
    df = pd.concat([df, pd.DataFrame([trace_summary(r) for r in
                                      df.itertuples()])], axis=1)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ['D1: iso variant, fixed rank, seed 0, interval 1, at most '
             '20 000 iterations (340 000 evaluations)',
             'selection: which eigenpairs are kept (largest: largest '
             'eigenvalues; deviation: largest |mu/psi_0 - 1|; kl: KL-optimal '
             'k largest + r-k smallest)',
             'K: form of the K-step (A: C+ U; B: (C+ - psi_0 I) U)', '']
    head = (f'{"function":<18}{"rank":>5} {"selection":<10}{"K":<3}'
            f'{"reached":>9}{"f_end":>9}{"f@6000":>9}{"psi":>9}'
            f'{"lmin/psi":>9}{"lmax/psi":>9}{"short":>6}{"ovl end":>8}'
            f'{"ovl med":>8}  stop')
    lines.append(head)
    for fname in FUNCTIONS:
        for rank in RANKS[fname]:
            for sel, k in PAIRS:
                g = df[(df.function == fname) & (df['rank'] == rank)
                       & (df.selection == sel) & (df.k_step == k)]
                if g.empty:
                    lines.append(f'{fname:<18}{rank:>5} {sel:<10}{k:<3}'
                                 '  (missing)')
                    continue
                r = g.iloc[0]
                reached = (f'{r.evals / 1e3:.1f}k' if r.success == 1
                           else '-')
                lines.append(
                    f'{fname:<18}{rank:>5} {sel:<10}{k:<3}{reached:>9}'
                    f'{fmt(r.f_best):>9}{fmt(r.f6000):>9}{fmt(r.psi):>9}'
                    f'{fmt(r.lam_min_rel):>9}{fmt(r.lam_max_rel):>9}'
                    f'{fmt(r.n_short, ".0f"):>6}{fmt(r.overlap_end, ".2f"):>8}'
                    f'{fmt(r.overlap_med, ".2f"):>8}  {r.stop}')
            lines.append('')
    counters = df[['nonpos_eig', 'psi_clamped', 'reorth']].sum()
    lines.append('counters over all runs: ' + ', '.join(
        f'{k} {int(v)}' for k, v in counters.items()))
    text = '\n'.join(lines) + '\n'
    (OUT / 'D1_table.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
