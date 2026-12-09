"""Stage T2 (PLAN.md, section 6, T2): racing (F-Race, Birattari et al.
2002) over the candidates of study_tune.stageT2_configs().

Usage (from studies/parameter_tuning):
    python race.py T2 [workers]      run or resume the race
    python race.py T2 --replay       recompute the decisions from the CSV

Round i (from 1) runs every surviving candidate and the CMA-ES reference
on all six functions with seed T2_SEED0 + i - 1. From round 3 on:
- Blocks are (function, seed); value per run: log10(evals) on success,
  log10(budget) + 1 on failure (all failures tie, behind every success).
- Friedman test over the surviving candidates (scipy). If p < ALPHA,
  candidates whose rank sum exceeds the best one's by more than the
  Conover critical difference (the F-Race post-hoc test) are eliminated,
  except
  * the library default (reference for the constraint, always runs),
  * protected candidates: they satisfy the constraint "no worse than the
    library default" (PLAN.md, section 5) on the rounds so far and are
    among the three best of those by the geometric mean of q.
- Stop when at most MAX_SURVIVORS candidates (without the library
  default) are left, or after MAX_ROUNDS rounds.

All decisions follow from the CSV alone, so an interrupted race resumes
with the same command. The log of decisions goes to results/T2/T2_race.json.
"""

import json
import sys
from math import log10
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, t as student_t

import run_tune as R                       # sets the thread variables first
import study_tune as S
from study import NDIM, SMOOTH

HERE = Path(__file__).resolve().parent
ALPHA = 0.01
FIRST_TEST = 3
MAX_ROUNDS = 10
MAX_SURVIVORS = 5
N_PROTECT = 3
LOG_CAP = 1.0                              # log10 q capped at 1 (q = 10)
LIMIT = {f: 1.15 for f in SMOOTH} | {'Rosenbrock': 1.3}


# %% Statistics

def run_values(df):
    """Racing value per run (lower is better)."""
    fail = np.log10(df.budget.astype(float)) + 1.0
    return np.where(df.success == 1, np.log10(df.evals.astype(float)), fail)


def block_matrix(df, labels):
    """Matrix (blocks x candidates) of run values; blocks (function, seed)
    in which every candidate has a run."""
    d = df[df.label.isin(labels)].assign(v=run_values(
        df[df.label.isin(labels)]))
    m = d.pivot_table(index=['function', 'seed'], columns='label',
                      values='v', aggfunc='first')
    return m[labels].dropna()


def conover(mat):
    """Friedman test and Conover critical difference of rank sums.
    Returns (statistic, p, rank sums (Series), critical difference)."""
    m, k = mat.shape
    ranks = np.apply_along_axis(rankdata, 1, mat.values)
    rsum = ranks.sum(axis=0)
    stat, p = friedmanchisquare(*mat.values.T)
    a = (ranks ** 2).sum()
    denom = (m - 1) * (k - 1)
    var = max(2.0 * (m * a - (rsum ** 2).sum()) / denom, 0.0)
    cd = student_t.ppf(1 - ALPHA / 2, denom) * np.sqrt(var)
    return float(stat), float(p), pd.Series(rsum, index=mat.columns), cd


def ert_table(df, labels):
    """ERT and k/N per (label, function) over the rounds so far."""
    rows = {}
    for (lab, f), g in df[df.label.isin(labels)].groupby(['label',
                                                          'function']):
        k, n = int(g.success.sum()), len(g)
        b = float(g.budget.iloc[0])
        rows[(lab, f)] = (g.evals.sum() / k if k else 2 * n * b, k / n)
    return rows


def geo_q(ert, label, cma_label):
    """Geometric mean of the capped q over the six functions."""
    ys = [min(log10(ert[(label, f)][0] / ert[(cma_label, f)][0]), LOG_CAP)
          for f in SMOOTH]
    return 10 ** float(np.mean(ys))


def satisfies(ert, label, ref):
    return all(ert[(label, f)][0] <= LIMIT[f] * ert[(ref, f)][0]
               and ert[(label, f)][1] >= ert[(ref, f)][1] for f in SMOOTH)


# %% Race

def decide(df, alive, ref, cma_label, rnd):
    """Elimination after round `rnd` (data of rounds 1..rnd)."""
    seeds = [S.T2_SEED0 + i for i in range(rnd)]
    d = df[df.seed.isin(seeds)]
    mat = block_matrix(d, alive)
    stat, p, rsum, cd = conover(mat)
    ert = ert_table(d, alive + [cma_label])
    gq = {lab: geo_q(ert, lab, cma_label) for lab in alive}
    ok = [lab for lab in alive if lab != ref and satisfies(ert, lab, ref)]
    protected = sorted(ok, key=gq.get)[:N_PROTECT]
    best = rsum.idxmin()
    out = []
    if p < ALPHA:
        out = [lab for lab in alive
               if rsum[lab] - rsum[best] > cd and lab != ref
               and lab not in protected]
    return {'round': rnd, 'blocks': int(mat.shape[0]),
            'candidates': len(alive), 'friedman': stat, 'p': p,
            'cd': float(cd), 'best': best, 'protected': protected,
            'eliminated': out,
            'ref_would_go': bool(p < ALPHA and rsum[ref] - rsum[best] > cd),
            'rank_sum': {k: float(v) for k, v in rsum.items()},
            'geo_q': gq, 'constraint_ok': ok}


def race(stage, workers, replay=False):
    cfgs, cma_cfg = S.stageT2_configs()
    by_label = {c[1]: c for c in cfgs}
    labels = [c[1] for c in cfgs]
    ref, cma_label = labels[0], cma_cfg[1]
    folder = R.RESULTS / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = R.CSV / stage / f'{stage}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    log = {'alpha': ALPHA, 'first_test': FIRST_TEST,
           'max_rounds': MAX_ROUNDS, 'max_survivors': MAX_SURVIVORS,
           'reference': ref, 'cma': cma_label, 'start': labels,
           'rounds': []}
    alive = list(labels)
    t0 = perf_counter()
    print(f'{stage}: {len(labels)} candidates, {workers} workers',
          flush=True)
    if not replay:
        R.keep_awake(True)
    try:
        for rnd in range(1, MAX_ROUNDS + 1):
            seed = S.T2_SEED0 + rnd - 1
            run_cfgs = [by_label[lab] for lab in alive] + [cma_cfg]
            tasks = [(g, lab, kw, s0, f, NDIM, seed)
                     for g, lab, kw, s0, fs in run_cfgs for f in fs]
            done = R.load_done(path)
            todo = sorted((t for t in tasks if S.task_key(t) not in done),
                          key=R._order)
            if todo and replay:
                print(f'round {rnd}: {len(todo)} runs missing, replay stops',
                      flush=True)
                break
            print(f'== round {rnd}, seed {seed}: {len(alive)} candidates, '
                  f'{len(todo)} runs to do ({len(tasks) - len(todo)} done)',
                  flush=True)
            if todo:
                R._run_pool(todo, workers, path, t0)
            if rnd < FIRST_TEST:
                log['rounds'].append({'round': rnd, 'candidates': len(alive),
                                      'eliminated': []})
                continue
            df = pd.read_csv(path)
            res = decide(df, alive, ref, cma_label, rnd)
            log['rounds'].append(res)
            alive = [lab for lab in alive if lab not in res['eliminated']]
            print(f'round {rnd}: Friedman {res["friedman"]:.1f}, '
                  f'p = {res["p"]:.2g}, CD = {res["cd"]:.1f}, '
                  f'eliminated {len(res["eliminated"])}, '
                  f'{len(alive)} left, protected {len(res["protected"])}, '
                  f'library default would go: {res["ref_would_go"]}',
                  flush=True)
            (folder / f'{stage}_race.json').write_text(
                json.dumps(log, indent=1), encoding='utf-8')
            if len([lab for lab in alive if lab != ref]) <= MAX_SURVIVORS:
                break
    finally:
        if not replay:
            R.keep_awake(False)
    log['survivors'] = alive
    (folder / f'{stage}_race.json').write_text(json.dumps(log, indent=1),
                                               encoding='utf-8')
    print('survivors:', flush=True)
    for lab in alive:
        print('  ' + lab, flush=True)
    print(f'done in {perf_counter() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'T2'
    replay = '--replay' in sys.argv
    args = [a for a in sys.argv[2:] if not a.startswith('--')]
    race(stage, int(args[0]) if args else 5, replay)
