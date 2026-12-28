"""LM-MA-ES written directly from Algorithm 1 of arXiv:1705.06693 (n = 128),
once with its step-size rule (line 19) and once with the rule of the seamaze
library. Used to decide whether a difference between stage V0 and the figures
of the paper comes from the library (PLAN_VERGLEICH.md, section 8).
Output: evaluations and best value per seed (target 1e-10)."""
import numpy as np
from math import log, sqrt, exp, floor
n=128
def ref(f, seed, maxev, sig='paper', cd_scale=1.0, target=1e-10):
    rng=np.random.default_rng(seed); lam=4+floor(3*log(n)); mu=lam//2
    w=log(mu+.5)-np.log(np.arange(1,mu+1)); w/=w.sum(); mw=1/(w**2).sum()
    m=4+floor(3*log(n)); cs=2*lam/n; i=np.arange(m); cd=1/(1.5**i*n)*cd_scale; cc=lam/(4.0**i*n)
    y=np.random.default_rng(10000+seed).uniform(-5,5,n); s=3.; ps=np.zeros(n); M=np.zeros((m,n)); t=0; ev=0; best=1e300
    chi=sqrt(n)*(1-1/(4*n)+1/(21*n*n)); a1=np.sqrt(mw*cc*(2-cc))[:,None]; a0=(1-cc)[:,None]
    while ev<maxev:
        z=rng.standard_normal((lam,n)); d=z.copy()
        for j in range(min(t,m)): d=(1-cd[j])*d+cd[j]*np.outer(d@M[j],M[j])
        X=y+s*d; fx=f(X); ev+=lam; o=np.argsort(fx)[:mu]; best=min(best,fx[o[0]])
        if best<target: return ev,best
        y=y+s*(w@d[o]); zw=w@z[o]; ps=(1-cs)*ps+sqrt(mw*cs*(2-cs))*zw; M=a0*M+a1*zw
        if sig=='paper': s*=exp(cs/2*(ps@ps/n-1))
        else: s*=exp(cs/(1+cs)*(sqrt(ps@ps)/chi-1))
        t+=1
    return ev,best
e=np.arange(n)/(n-1)
F=dict(Sphere=lambda X:(X**2).sum(1), SDP=lambda X:(np.abs(X)**(2+4*e)).sum(1),
       Cigar=lambda X:X[:,0]**2+1e6*(X[:,1:]**2).sum(1), Discus=lambda X:1e6*X[:,0]**2+(X[:,1:]**2).sum(1))
for k,me in (('Sphere',1e5),('SDP',1e6),('Cigar',1e6),('Discus',3e6)):
    for sig in ('paper','library'):
        print(k,sig,[ '%d %.1e'%ref(F[k],s,me,sig) for s in ((10,11,12) if k!='Discus' else (10,))],flush=True)
