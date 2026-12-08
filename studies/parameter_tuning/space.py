"""Parameter space of stage T (PLAN.md, section 3).

Every parameter has exactly four levels (Morris grid). A point is a dict
{name: value}; to_kwargs() turns it into constructor arguments of
variants/dlr_variant_tune.py, short() into a readable label part.
"""

# Factors of the learning rates: 1 ... 16 on a log grid (16^(k/3))
_F = (1.0, 2.52, 6.35, 16.0)

# name: (levels, library default, short name for labels)
PARAMS = {
    'f1u': (_F, 1.0, 'f1u'),             # c_1, low-rank part
    'fmuu': (_F, 1.0, 'fmuu'),           # c_mu, low-rank part
    'g1': (_F, 1.0, 'g1'),               # extra factor c_1, variances
    'gmu': (_F, 1.0, 'gmu'),             # extra factor c_mu, variances
    'tol': ((1e-3, 6.69e-3, 4.48e-2, 0.3), 1e-2, 'tol'),
    'quant': ((0.5, 0.75, 0.9, 0.99), 0.95, 'q'),
    'bsize': ((8, 16, 32, 64), 32, 'bs'),   # after T0 (PLAN.md, 10)
    'pup': ((1, 4, 7, 10), 5, 'pu'),
    'pdown': ((1, 4, 7, 10), 2, 'pd'),
    'kappa': ((0.0, 0.5, 1.0, 2.0), 1.0, 'k'),
    'dummy': ((0, 1, 2, 3), 0, 'D'),     # not passed to the solver
    }

NAMES = list(PARAMS)
F_DIAG_MAX = 64.0          # cap of the variance factors (PLAN.md, 3)


def default_point():
    return {k: v[1] for k, v in PARAMS.items()}


def corner(index):
    """All parameters at level `index` (0 = lower, 3 = upper end)."""
    return {k: v[0][index] for k, v in PARAMS.items()}


def to_kwargs(p):
    """Constructor arguments of dlr_variant_tune (weights from the largest
    rates, lr_w = None, as in L5)."""
    return {
        'lr_one_u': float(p['f1u']),
        'lr_mu_u': float(p['fmuu']),
        'lr_one_d': float(min(p['g1'] * p['f1u'], F_DIAG_MAX)),
        'lr_mu_d': float(min(p['gmu'] * p['fmuu'], F_DIAG_MAX)),
        'lr_w': None,
        'low_rank_energy_tolerance': float(p['tol']),
        'low_rank_bootstrap_quantile': float(p['quant']),
        'low_rank_bootstrap_size': int(p['bsize']),
        'persist_up': int(p['pup']),
        'persist_down': int(p['pdown']),
        'interval_kappa': float(p['kappa']),
        }


def short(p):
    """Readable, unique label part, e.g. 'f1u=1 fmuu=1 ... k=1 D=0'."""
    return ' '.join(f'{PARAMS[k][2]}={p[k]:g}' for k in NAMES)


# %% Morris trajectories (PLAN.md, section 6, T1)

N_LEVELS = 4
STEP = 2                   # levels per step (standard for 4 levels)


def point_from_index(idx):
    """Parameter point from level indices (one per name in NAMES)."""
    return {k: PARAMS[k][0][int(i)] for k, i in zip(NAMES, idx)}


def random_trajectory(rng):
    """One Morris trajectory in level indices: k + 1 points; every
    parameter changes once by +-STEP, in random order. Start levels are
    chosen so the step stays on the grid (0, 1 step up; 2, 3 step down).
    Returns (points, steps), steps = [(parameter index, direction)]."""
    k = len(NAMES)
    x = rng.integers(0, N_LEVELS, size=k)
    order = rng.permutation(k)
    points, steps = [x.copy()], []
    for j in order:
        d = STEP if x[j] < N_LEVELS - STEP else -STEP
        x = x.copy()
        x[j] += d
        points.append(x)
        steps.append((int(j), int(d // STEP)))
    return [p.tolist() for p in points], steps


def _distances(points):
    """Campolongo et al. (2007): distance of two trajectories = sum of the
    Euclidean distances between all their points (unit scale). points:
    array (pool, k + 1, k) of level indices; returns (pool, pool)."""
    import numpy as np
    x = np.asarray(points, float) / (N_LEVELS - 1)
    m = len(x)
    d = np.zeros((m, m))
    for i in range(m):
        diff = x[i][None, :, None, :] - x[:, None, :, :]
        d[i] = np.sqrt((diff ** 2).sum(axis=3)).sum(axis=(1, 2))
    return d


def _min_level_share(points):
    """Smallest share of any level of any parameter over all points."""
    import numpy as np
    p = np.concatenate(points)
    counts = np.stack([np.bincount(p[:, j], minlength=N_LEVELS)
                       for j in range(p.shape[1])])
    return counts.min() / len(p)


def select_trajectories(r=8, pool=500, sets=20000, min_share=0.125,
                        seed=20261208):
    """r trajectories with large spread and balanced levels.

    Plain maximal spread (Campolongo) pushes the design to the outer levels
    (in a test: tolerance level 1 in 6 of 96 points). So: draw `sets`
    random sets of r trajectories from a pool, keep those in which every
    level of every parameter has a share >= min_share (uniform: 0.25),
    and take the one with the largest summed pairwise distance."""
    import numpy as np
    rng = np.random.default_rng(seed)
    cand = [random_trajectory(rng) for _ in range(pool)]
    pts = np.array([c[0] for c in cand])
    dist = _distances(pts)
    best, best_d, n_ok = None, -1.0, 0
    for _ in range(sets):
        s = rng.choice(pool, size=r, replace=False)
        if _min_level_share(pts[s]) < min_share:
            continue
        n_ok += 1
        dsum = dist[np.ix_(s, s)].sum() / 2
        if dsum > best_d:
            best, best_d = s, dsum
    if best is None:
        raise RuntimeError('no balanced set found; lower min_share')
    chosen = [int(c) for c in best]
    return {'seed': seed, 'pool_size': pool, 'sets_drawn': sets,
            'sets_balanced': n_ok, 'min_share': min_share, 'r': r,
            'spread': float(best_d),
            'min_level_share': float(_min_level_share(pts[best])),
            'names': NAMES,
            'levels': {k: list(PARAMS[k][0]) for k in NAMES},
            'chosen': chosen,
            'trajectories': [{'pool_index': c, 'points': cand[c][0],
                              'steps': cand[c][1]} for c in chosen]}
