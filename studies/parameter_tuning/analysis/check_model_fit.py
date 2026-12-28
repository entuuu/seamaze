"""Which covariance model can represent the inverse Hessian of
f(x) = sum_i (sum_{j<=i} x_j)^2 ?  KL-optimal fits:
min_C tr(HC) - logdet C  (minimum at C = H^-1)."""
import numpy as np
from scipy.optimize import minimize
def fit(H, r, signed):
    n = len(H); w, Q = np.linalg.eigh(H); rng = np.random.default_rng(0)
    # signed: C^-1 = diag(a) + V V^T ; positive: C = diag(a) + V V^T
    P = H if signed else np.linalg.inv(H)
    def obj(z):
        la, V = z[:n], z[n:].reshape(n, r)
        M = np.diag(np.exp(la)) + V @ V.T
        Mi = np.linalg.inv(M); ld = np.linalg.slogdet(M)[1]
        if signed:               # C = M^-1: tr(H M^-1) + logdet M
            G = Mi - Mi @ H @ Mi; val = np.sum(H * Mi) + ld
        else:                    # C = M:    tr(H M) - logdet M
            G = H - Mi; val = np.sum(H * M) - ld
        return val, np.concatenate([np.exp(la)*np.diag(G), (2*G@V).ravel()])
    best = None
    ew, eQ = np.linalg.eigh(P)
    for start in (0, 1):
        V0 = (eQ[:, -r:]*np.sqrt(ew[-r:])*.7 if start == 0 and r
              else .01*rng.standard_normal((n, r))*np.sqrt(np.diag(P))[:, None])
        a0 = np.log(1/np.diag(H)) if (not signed) else np.log(np.maximum(np.diag(P)-np.sum(V0**2,1), .05*np.diag(P)))
        s = minimize(obj, np.concatenate([a0, V0.ravel()]), jac=True, method='L-BFGS-B',
                     options=dict(maxiter=4000, maxfun=6000, maxcor=20))
        if best is None or s.fun < best.fun: best = s
    la, V = best.x[:n], best.x[n:].reshape(n, r)
    M = np.diag(np.exp(la)) + V@V.T
    return (np.linalg.inv(M) if signed else M)
def rep(name, H, C):
    L = np.linalg.cholesky(C); e = np.linalg.eigvalsh(L.T@H@L); n = len(H)
    kl = .5*(e.sum() - n - np.log(e).sum()) if name!='I' else np.nan
    print(f'  {name:34s} cond(HC)={e[-1]/e[0]:9.3g}  tr/(n*lmin)={e.sum()/n/e[0]:9.3g}  KL={kl:8.3g}  diag ratio={np.diag(C).max()/np.diag(C).min():.3g}')


def rotated(n):
    """Hessian of the seamaze function Rotated Ellipsoid."""
    L = np.tril(np.ones((n, n)))
    return 2*L.T@L


def rosenbrock(n):
    """Hessian of sum 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2 at x = 1."""
    H = np.zeros((n, n))
    i = np.arange(n - 1)
    H[i, i] += 802
    H[i + 1, i + 1] += 200
    H[i, i + 1] -= 400
    H[i + 1, i] -= 400
    return H


if __name__ == '__main__':
    for label, make, n, ranks in (
            ('Rotated Ellipsoid', rotated, 100, (5, 20, 50)),
            ('Rotated Ellipsoid', rotated, 300, (5, 20)),
            ('Rosenbrock at the optimum', rosenbrock, 100, (1, 5, 20))):
        H = make(n)
        Ci = np.linalg.inv(H)
        print(f'{label}, n = {n}: eigenvalues of H '
              f'{np.linalg.eigvalsh(H)[0]:.3g} .. {np.linalg.eigvalsh(H)[-1]:.3g}, '
              f'H^-1 tridiagonal: {np.allclose(Ci, np.triu(np.tril(Ci, 1), -1), atol=1e-9)}')
        rep('diagonal only', H, np.diag(1/np.diag(H)))
        for r in ranks:
            rep(f'diag + rank {r} (current model)', H, fit(H, r, False))
            rep(f'(diag + rank {r})^-1 (inverse)', H, fit(H, r, True))
