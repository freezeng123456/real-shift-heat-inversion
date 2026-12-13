"""Public interface around the frozen prototype and the independent certificate.

Every input coefficient and observation is interpreted as an exact finite float.
Evaluate with integer products of dyadic rationals and round once. Repeated
shifts are merged in the noise price for a single fixed record per shift.
"""
from fractions import Fraction
from pathlib import Path
import math
import sys

from design import design
from verify import certify,witness,ctx

def _finite(a):
    v=float(a)
    if not math.isfinite(v): raise ValueError("expected finite binary64 value")
    return v
def _up(v):
    f=float(v)
    return math.nextafter(f,math.inf) if f<v else f
def _down(v):return -_up(-v)
def rule(a,s,w):
    s,w=tuple(map(_finite,s)),tuple(map(_finite,w))
    if len(s)!=len(w) or any(z<=0 for z in s):raise ValueError("expected aligned positive shifts")
    return dict(a=_finite(a),s=s,w=w)

def enclose(a,s,w,delta,tol=1e-10):
    q=rule(a,s,w)
    d=_finite(delta)
    if not 0<=d<1:raise ValueError("expected 0 <= delta < 1")
    groups={}
    for z,u in zip(q['s'],q['w']):
        groups[z]=groups.get(z,Fraction(0))+Fraction(u)
    cost=Fraction(d)*sum(map(abs,groups.values()))
    c=certify(**q,tol=tol)
    return dict(lo=_down(Fraction(c['lower'])+cost),hi=_up(Fraction(c['upper'])+cost),
                noise=_up(cost),bias=c,unique=len(groups))
def lower_bound(z,delta):
    z=tuple(map(_finite,z))
    d=_finite(delta)
    if not (0<d<1 and z and all(a<b for a,b in zip(z,z[1:]))):
        raise ValueError("strictly increasing finite log rates and a positive noise budget below 1 required")
    bits=192+math.ceil(-math.log2(d))
    old=ctx.prec
    try:
        for b in (bits,2*bits,4*bits):
            ctx.prec=b
            v=witness(z,d)['lower']
            if math.isfinite(v) and 0<v<=0.5:return v
    finally:ctx.prec=old
    raise ArithmeticError("a strictly positive lower bound could not be verified")
def prepare(delta,n=None,tol=1e-10):
    d=_finite(delta)
    if not (1e-8<=d<=1e-3):raise ValueError("development range is [1e-8, 1e-3]")
    r=design(d,n)
    q=rule(r['a'],r['s'],r['w'])
    return dict(rule=q,delta=d,certificate=enclose(**q,delta=d,tol=tol),
                lower=lower_bound(r['z'],d),counts=r['counts'])
def predict(prepared,y):
    q=prepared['rule']
    values=tuple(map(_finite,y))
    if len(values)!=len(q['s']):raise ValueError("wrong number of readings")
    seen={}
    for z,u in zip(q['s'],values):
        if seen.setdefault(z,u)!=u:raise ValueError("inconsistent repeated reading")
    v=Fraction(q['a'])+sum(Fraction(w)*Fraction(yj) for w,yj in zip(q['w'],values))
    center=_finite(v)
    rad=Fraction(prepared['certificate']['hi'])
    return dict(value=center,lo=max(0.,_down(v-rad)),hi=min(1.,_up(v+rad)),
                error=_up(rad+abs(Fraction(center)-v)))
