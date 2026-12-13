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
def one(d,n,verb=True):
    st=time.perf_counter()
    lo,z,p=optimize(n,d)
    ss=shifts(z)
    mid=time.perf_counter()
    try:
        ans=fixed(ss,d)
    except Exception as e:
        print('failed',d,n,str(e),flush=True);return
    if verb:print(d,n,len(ans['s']),len(ans['events']), '%.7g %.7g %.5g %.3g %.3g'%(ans['upper'],lo,ans['upper']/lo-1,mid-st,time.perf_counter()-mid),ans['events'][-1].get('fail',''),flush=True)
    return dict(d=d,n=n,z=z,ss=ss,lower=lo,**ans)
if __name__=='__main__':
    import json
    L=[]
    for i in [3,5,8]:
        d=10.**-i
        for n in (int(np.ceil(1.6*np.log(1/d))),int(np.ceil(2*np.log(1/d)))):
            L.append(one(d,n))
            json.dump(L,open('fitdev.json','w'),default=lambda v:v.tolist())
