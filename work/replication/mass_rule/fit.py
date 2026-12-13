import numpy as np
from game import solve,stationary,coalesce
from witness import optimize,shifts
import math,time
def fixed(s,delta,iters=15,rtol=1e-5):
    x=np.unique(np.r_[0,np.exp(np.arange(-10,8,.15)),s,np.inf])
    best=np.inf
    events=[]
    for i in range(iters):
        try:
            a,w,p,r,obj,nit=solve(x,s,delta)
        except ArithmeticError as err:
            if not events: raise
            events.append(dict(fail=str(err)));break
        I=w!=0
        ss,ww=s[I],w[I]
        xc=stationary(ss,ww,False)
        xx=np.unique(np.r_[xc,x])
        e=abs(np.exp(-xx)-a-(ss/(ss+xx[:,None]))@ww)
        cost=delta*sum(abs(ww))
        hi=max(e)+cost
        events.append(dict(i=i,lenx=len(x),nit=nit,objective=obj,upper=hi,active=int(sum(I))))
        if hi<best:
            best=hi
            ans=dict(a=a,s=ss,w=ww,cost=cost,residual=max(e),upper=hi)
        if hi<obj*(1+rtol):break
        x2=coalesce(x,xx[e>r*(1+rtol/10)])
        if len(x)==len(x2): break
        x=x2
    return dict(**ans,events=events)
