"""Joint exchange of spectral and shift sites. Witnesses checked separately."""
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

def law(s,w,x,p,a):
    a1=(s/(s+x[:,None]))@w+a
    h=p@(s/(s+x[:,None]))
    return abs(np.exp(-x)-a1),abs(h)

def coalesce(v,u,gap=2e-7):
    a=np.unique(np.r_[v,u])
    q=np.isfinite(a)&(a>0)
    z=a[q]
    return np.sort(np.r_[a[~q],z[np.r_[True,np.diff(np.log(z))>gap]]])

def design(delta,steps=18,rtol=1e-4,log=False):
    x=np.r_[0,np.exp(np.arange(-8.,5.5,.28)),np.inf]
    s=np.exp(np.arange(-6.,7.,.28))
    besthi,bestlo=np.inf,-np.inf
    events=[]
    for step in range(steps):
        try:
            a,w,p,r,obj,nit=solve(x,s,delta)
        except ArithmeticError as exc:
            if not events:raise
            events.append(dict(fail=str(exc)))
            break
        I,J=w!=0,p!=0
        ss,ww,xx,pp=s[I],w[I],x[J],p[J]
        xc=stationary(ss,ww,False)
        sc=stationary(xx,pp,True)
        xxall=np.unique(np.r_[xc,x,0,np.inf])
        ssall=np.unique(np.r_[sc,s])
        e=abs(np.exp(-xxall)-a-(ss/(ss+xxall[:,None]))@ww)
        d=abs(pp@(ssall/(ssall+xx[:,None])))
        hi=e.max()+delta*sum(abs(ww))
        bound=max(d.max(),abs(sum(pp[xx==0])),abs(sum(pp[np.isfinite(xx)])))
        lo=(np.exp(-xx)@pp)/max(sum(abs(pp)),1.,bound/delta)
        if hi<besthi:
            besthi=hi
            sol=dict(a=a,s=ss,w=ww,upper=hi,fit=r,iteration=step)
        if lo>bestlo:
            bestlo=lo
            wit=dict(x=xx,p=pp,lower=lo,wit_iteration=step)
        events.append(dict(step=step,hi=hi,lo=lo,obj=obj,obs=len(ss),atoms=len(pp),rows=len(x),cols=len(s),nit=nit))
        if log:print(step,len(s),len(x),len(ss),len(pp),'%.8g %.8g %.8g %.5g'%(hi,obj,lo,besthi/bestlo-1),flush=True)
        if besthi<=bestlo*(1+rtol):break
        x=coalesce(x,xxall[e>r*(1+1e-8)])
        s=coalesce(s,ssall[d>delta*(1+1e-8)])
        if len(s)==len(w) and len(x)==len(p):break
    return dict(delta=delta,**sol,**wit,events=events)

if __name__=='__main__':
    import sys,json
    delta=float(sys.argv[1])
    st=time.perf_counter()
    sol=design(delta,log=True)
    print(time.perf_counter()-st)
    json.dump(sol,open(sys.argv[2],'w'),default=lambda x:x.tolist())
