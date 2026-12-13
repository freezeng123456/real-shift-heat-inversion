"""Continuum comparisons. Arb is used only in precomputation."""
from pathlib import Path
import math,sys
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'order_impl'/'vendor'),str(base/'mass_cert')]
from flint import arb,ctx
from cert import certify
def down(a):return math.nextafter(float(a.lower()),-math.inf)
def up(a):return math.nextafter(float(a.upper()),math.inf)
def witness(z,delta):
    # Endpoints at zero and (in the closure) infinity complete the signed measure.
    r=[(arb(float(v))/2).exp() for v in z]
    if not all(v>0 for v in r) or not all(b>a for a,b in zip(r,r[1:])):raise ValueError
    p=[]
    for j,a in enumerate(r):
        v=arb(2)
        for i,b in enumerate(r):
            if i!=j:v*=(a+b)/(a-b)
        p.append(v)
    t=2+sum(map(abs,p))
    num=abs(sum(w*(-a*a).exp() for w,a in zip(p,r))+(-1)**len(p))
    assert (sum(p)+(-1)**len(p)-1).contains(0)
    lb=min(down(num*arb(float(delta))),down(num/t))
    return dict(lower=lb,tv=str(t),num=str(num),lower_noise=down(num*arb(float(delta))),lower_mass=down(num/t))
def verify(rule,delta,tol=1.e-10):
    c=certify(rule['a'],rule['s'],rule['w'],tol)
    old=ctx.prec
    try:
        ctx.prec=184
        noise=arb(float(delta))*sum(abs(arb(float(w))) for w in rule['w'])
        d=dict(bias=c,price=up(noise),risk_hi=up(noise+arb(c['upper'])),
               risk_lo=down(noise+arb(c['lower'])))
        if 'z' in rule:d.update(witness(rule['z'],delta))
        return d
    finally:ctx.prec=old
