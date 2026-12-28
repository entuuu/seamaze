"""Isolated check before stage T10 (PLAN_RANGREGEL.md, section 3): can a new
direction pass a threshold for accumulated noise at all? No solver runs.

The low-rank plus diagonal update of _adaptive_bug_step (numpy) is fed with steps y ~ N(0, C*) for a known
C*, positive weights only, so the exact update tends to C*. The rank rule
sees either no structure (C* diagonal) or three blocks of coordinates with
correlation 0.9 (three directions, eigenvalue of the correlations about
0.9 n / 3). Variances equal, or spread over 1 to 10^6.
Rules: 'code' (threshold from one update, diagonal removed in the basis),
b = 0, 1, 2: significant directions by the formula threshold in the
coordinates plus b directions on trial, rank = max(1, r_sig + b).
Rank steps as in the library: +1 after 5, -1 after 2 net pressures.
Writes results/T10/T10_rank_rule.txt.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_threshold import HERE, rates, threshold  # noqa: E402

OUT = HERE / 'results' / 'T10' / 'T10_rank_rule.txt'


def off(m):
    return m - np.diag(np.diag(m))


def eig_abs(m):
    return np.sort(np.abs(np.linalg.eigvalsh(0.5 * (m + m.T))))[::-1]


def n_energy(x, tol=0.01):
    x = x ** 2
    return 0 if x.sum() <= 1e-15 else int(
        np.argmax(np.cumsum(x) >= (1 - tol) * x.sum())) + 1


def run(n, f, blocks, spread, rule, seed, horizons=12.0):
    (cc, c1, cmu), w, _ = rates(n, None, 1, f)
    w = np.maximum(w, 0.0)
    w, mu_eff = w[w > 0], 1.0 / (w ** 2).sum()
    tau, c = threshold(n, cc, c1, cmu, w), c1 + cmu
    rng = np.random.default_rng(seed)
    sd = 10.0 ** (0.5 * spread * rng.permutation(n) / (n - 1))
    group = rng.permutation(n) % max(blocks, 1)
    rho = 0.9 if blocks else 0.0
    r, streak = 1, 0
    u = np.linalg.qr(rng.standard_normal((n, 1)))[0]
    s, psi, p, ranks = np.zeros(1), sd ** 2, np.zeros(n), []
    for gen in range(int(horizons / c)):
        z = (np.sqrt(1 - rho) * rng.standard_normal((len(w), n))
             + np.sqrt(rho) * rng.standard_normal((len(w), n))[:, group])
        y = z * sd
        p = (1 - cc) * p + np.sqrt(cc * (2 - cc) * mu_eff) * (w @ y)
        k = (c1 * np.outer(p, p @ u) + cmu * y.T @ (w[:, None] * (y @ u))
             + (1 - c) * u * s)
        q = np.linalg.qr(k)[0]
        aug = np.vstack([p[None], y])[:min(r, n - r)]
        if len(aug) < min(r, n - r):
            aug = np.vstack([aug, rng.standard_normal(
                (min(r, n - r) - len(aug), n))])
        aug = aug.T
        for _ in range(3):
            aug = aug - q @ (q.T @ aug)
        uh = np.hstack([q, np.linalg.qr(aug)[0]])
        pa, ya, pr = uh.T @ p, y @ uh, uh.T @ u
        sh = (c1 * np.outer(pa, pa) + cmu * ya.T @ (w[:, None] * ya)
              + (1 - c) * (pr * s) @ pr.T)
        delta = (c1 * p ** 2 + cmu * w @ y ** 2
                 + (1 - c) * ((u ** 2 * s).sum(1) + psi))
        if rule == 'code':
            ev, vec = np.linalg.eigh((uh.T * delta) @ uh)
            b = (vec / np.sqrt(ev)) @ vec.T
            yb = ya @ b
            flips = np.sort([eig_abs(off(cmu * (yb.T * (e * w)) @ yb))[0]
                             for e in rng.integers(0, 2, (32, len(w)))
                             * 2.0 - 1.0])
            goal = max(1, n_energy(np.maximum(
                eig_abs(off(b @ sh @ b)) - flips[int(.95 * 31)], 0.0)))
        else:
            d = 1.0 / np.sqrt(delta)
            ud = uh * d[:, None]
            o, tri = np.linalg.qr(ud)
            m = tri @ sh @ tri.T
            v = ((ud @ sh) * ud).sum(1)
            spec = eig_abs(m - (o.T * v) @ o)
            goal = max(1, n_energy(np.maximum(spec - tau, 0.0)) + rule)
        press = np.sign(goal - r)
        if press:
            streak = (max(1, streak + 1) if press > 0
                      else min(-1, streak - 1))
        else:
            streak -= np.sign(streak)
        r_new = r
        if streak >= 5:
            r_new, streak = min(r + 1, n), 0
        elif streak <= -2:
            r_new, streak = max(r - 1, 1), 0
        r = min(r_new, uh.shape[1])
        ev, vec = np.linalg.eigh(0.5 * (sh + sh.T))
        s, u = np.maximum(ev[::-1][:r], 0.0), uh @ vec[:, ::-1][:, :r]
        diag = (u ** 2 * s).sum(1)
        a = min(1.0, (delta / (diag + 1e-15)).min())
        s, psi = a * s, np.maximum(delta - a * diag, 0.0)
        ranks.append(r)
    d = 1.0 / np.sqrt((u ** 2 * s).sum(1) + psi)
    corr = eig_abs(off(((u * s) @ u.T) * np.outer(d, d)))[:4]
    return ranks, corr, tau


def main():
    out = ['Rangregel im isolierten Modell mit bekannter Struktur',
           'Rang: Mittel der letzten Haelfte (Maximum), 2 Seeds; '
           '"gelernt": groesste Eigenwerte der Korrelationen am Ende', '']
    for n, f in ((100, 16), (100, 64), (300, 64)):
        for blocks in (0, 3):
            for spread in (0, 6):
                for rule in ('code', 0, 1, 2):
                    res = [run(n, f, blocks, spread, rule, s)
                           for s in (1, 2)]
                    half = [x[0][len(x[0]) // 2:] for x in res]
                    out.append(
                        f'n={n} Faktor {f:2d} tau={res[0][2]:5.1f} | '
                        f'Struktur {blocks} Varianzen 10^{spread} | Regel '
                        f'{"Code" if rule == "code" else f"b={rule}":5s} | '
                        'Rang ' + ', '.join(
                            f'{np.mean(h):5.1f} ({max(h)})' for h in half)
                        + ' | gelernt ' + ' '.join(
                            f'{x:.1f}' for x in res[0][1]))
                    print(out[-1], flush=True)
    OUT.write_text('\n'.join(out) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
