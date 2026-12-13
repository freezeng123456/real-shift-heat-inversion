from pathlib import Path
import sys,time,math,resource,json,tracemalloc
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/k) for k in ('mass_compare','mass_rule','mass_unseen','order_impl'+'/vendor')]
def emit(**kwargs):
    print(json.dumps(kwargs,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v),allow_nan=False),flush=True)
wall,cpu=time.perf_counter,time.process_time
def measure(f,*args):
    t,c=wall(),cpu()
    v=f(*args)
    return v,dict(wall=wall()-t,cpu=cpu()-c)
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
arm=sys.argv[1]
delta=float(sys.argv[2])
n=int(sys.argv[3])
t,c=wall(),cpu()
import numpy as np
from verify import verify,witness
if arm=='product':from design import design
elif arm=='independent':from rule import design
elif arm=='classical':from classical import design
else:raise ValueError(arm)
emit(stage='imports',wall=wall()-t,cpu=cpu()-c,rss=rss())
for i in range(6):
    r,clock=measure(design,delta,n)
    s,w=np.asarray(r['s'],float),np.asarray(r['w'],float)
    assert len(s)==len(w)<=n and min(s)>0 and np.isfinite(s).all() and np.isfinite(w).all()
    q=dict(a=float(r['a']),s=s,w=w)
    report,chk=measure(verify,q,delta)
    if i==0:rule=q;first_report=report
    emit(stage='setup',i=i,design=clock,check=chk,rss=rss(),rule=q,report=report,
         counts=r.get('counts'),events=r.get('events'),extra={k:v for k,v in r.items() if k in ('locate_s','fit_s','z')})
    if arm=='product' and i==0:
        from flint import ctx
        ctx.prec=184
        lower,lc=measure(witness,r['z'],delta)
        ctx.prec=53
        emit(stage='lower',data=lower,clock=lc)
tracemalloc.start()
r=design(delta,n)
verified=verify({k:r[k] for k in ('a','s','w')},delta)
peak=tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
emit(stage='memory',python_peak=peak,rss=rss())
# Read only the input list after committing to the first complete design.
from cases import noise
from flint import ctx,arb
from design import predict
ctx.prec=180
payload=json.load(sys.stdin)
s=rule['s']
def data(case):
    x,v=[list(map(lambda z:arb(float(z)),case[y])) for y in ('rates','masses')]
    assert len(x)==len(v)>0 and all(a>=0 for a in x+v) and sum(v)>0
    v=normalized(v)
    t,c=wall(),cpu()
    truth=[sum(p*z/(z+q) for p,q in zip(v,x)) for z in map(lambda t:arb(float(t)),s)]
    prep=dict(wall=wall()-t,cpu=cpu()-c)
    rand=noise(case['name'],s.copy(),payload['seed'])
    assert np.shape(rand)==np.shape(s) and np.max(abs(rand))<=1
    y=[float(z+(arb(delta)-arb(2.)**-50)*arb(float(e))) for z,e in zip(truth,rand)]
    err=[abs(arb(z)-v) for z,v in zip(y,truth)]
    assert all(e<=arb(delta) for e in err)
    value=sum(p*(-q).exp() for p,q in zip(v,x))
    oracle=dict(readings=len(s),terms=len(s)*len(x),generation=prep,noise=rand,
                values=y,eps=max(math.nextafter(float(e.upper()),math.inf) for e in err))
    out=predict(rule,y)
    exact=arb(rule['a'])+sum(arb(z)*arb(float(w)) for z,w in zip(y,rule['w']))
    def batch():
        for j in range(1000):predict(rule,y)
    timing=[measure(batch)[1] for j in range(5)]
    error=abs(exact-value)
    assert error<=arb(first_report['risk_hi'])
    return dict(name=case['name'],oracle=oracle,truth=str(value),exact=str(exact),out=out,dot_error=float(abs(exact-arb(out))),
                error=math.nextafter(float(error.upper()),math.inf),times1000=timing,rss=rss())
def normalized(v):
    z=sum(v)
    return [p/z for p in v]
for case in payload['cases']:
    emit(stage='prediction',**data(case))
