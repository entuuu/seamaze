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
    'bsize': ((16, 32, 64, 128), 32, 'bs'),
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
