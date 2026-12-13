"""Linear approximation on a finite set of rates and search for new extrema."""
import numpy as np
from scipy.optimize import linprog,brentq
import time

def solve(x,s,delta):
    K=s/(s+x[:,None])
    f=np.exp(-x)
    A=np.column_stack([np.ones(x.size),K,-K])
    M=np.vstack((A,-A))
    M=np.column_stack([M,-np.ones(len(M))])
    c=np.r_[0,np.full(2*len(s),delta),1.]
    sc=delta**-.5
    res=linprog(c*sc,A_ub=M,b_ub=np.r_[f,-f],bounds=[(None,None)]+[(0,None)]*(1+2*len(s)),
                method='highs-ds',options=dict(dual_feasibility_tolerance=1e-10,primal_feasibility_tolerance=1e-10))
    if not res.success:raise ArithmeticError(res.message)
    a=res.x[0]
    w=np.subtract(*np.split(res.x[1:-1],2))
    p=np.subtract(*np.split(res.ineqlin.marginals,2))/sc
    return a,w,p,res.x[-1],res.fun/sc,res.nit

def stationary(at,mass,isdata):
    # Log derivative of h(s) or f(x)-sum w*K(s,x).
    def fun(l):
        t=np.exp(np.atleast_1d(l))
        # For variable on the denominator or numerator.
        z=t[:,None]/(t[:,None]+at)
        out=(z*(1-z))@mass
        if not isdata: out-=t*np.exp(-t)
        return out
    pos=at[(at>0)&np.isfinite(at)]
    v=np.arange(min(-15,np.log(pos.min())-12),max(15,np.log(pos.max())+12),.045)
    b=fun(v)
    roots=[np.exp(brentq(lambda t:fun(t)[0],v[i],v[i+1])) for i in np.flatnonzero(b[:-1]*b[1:]<0)]
    return np.array(roots)

def coalesce(v,u,gap=2e-7):
    a=np.unique(np.r_[v,u])
    q=np.isfinite(a)&(a>0)
    z=a[q]
    return np.sort(np.r_[a[~q],z[np.r_[True,np.diff(np.log(z))>gap]]])

