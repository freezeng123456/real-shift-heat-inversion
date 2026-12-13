import numpy as np
from scipy.optimize import brentq,minimize
def compute(z,der=False):
    n=len(z)
    U=(z[:,None]-z[None,:])/4
    np.fill_diagonal(U,1.)
    M=-np.log(abs(np.tanh(U)))
    np.fill_diagonal(M,0)
    a=np.log(2.)+M.sum(axis=1)
    p=(-1.)**np.arange(n-1,-1,-1)*np.exp(a)
    x=np.exp(z)
    f=np.exp(-x)
    g=(-1.)**n+f@p
    tv=2+sum(abs(p))
    if not der:return g,tv,p
    C=-.5/np.sinh(2*U)
    np.fill_diagonal(C,0)
    C[np.diag_indices(n)]=-C.sum(axis=1)
    D=-p[:,None]*C
    return g,tv,D.T@f-x*f*p,np.sign(p)@D
def exact_grid(n,delta):
    z=np.arange(n)-(n-1)/2.
    t=brentq(lambda h:np.log(delta*compute(z*h)[1]),.05,25.)
    return z*t
def optimize(n,delta,refine=True):
    z=exact_grid(n,delta)
    h=z[1]-z[0]
    b=np.log(-np.log(delta)/np.pi)
    best=0
    for c in np.arange(-1,1.001,.05)*h+b:
        g,t,p=compute(z+c)
        if abs(g)>best:
            best=abs(g)
            center=c
            sig=np.sign(g)
    z+=center
    counts=dict(starts=1,coarse_steps=41,success=False)
    if refine:
        def obj(z):
            g,t,dg,dt=compute(z,True)
            return -sig*g/best,-sig*dg/best
        def constr(z):
            g,t,dg,dt=compute(z,True)
            return np.log(delta*t),dt/t
        r=minimize(obj,z,jac=True,method='SLSQP',constraints=[dict(type='eq',fun=lambda z:constr(z)[0],jac=lambda z:constr(z)[1]),
            dict(type='ineq',fun=lambda z:np.diff(z)-.05,jac=lambda z:np.diff(np.eye(n),axis=0))],
            options=dict(maxiter=100,ftol=1e-10))
        counts.update(sqp_steps=r.nit,optimizer_evals=r.nfev,gradient_evals=r.njev,success=bool(r.success))
        if r.fun<-1 and abs(constr(r.x)[0])<1e-4:z=r.x
    g,t,p=compute(z)
    return np.abs(g)/max(1/delta,t),z,p,counts
def shifts(z):
    fun=lambda x:np.sum(np.arctan(np.exp((z-x)/2)))*2/np.pi
    return np.exp([brentq(lambda x:fun(x)-i,min(z)-30,max(z)+30) for i in range(len(z)-1,0,-1)])
