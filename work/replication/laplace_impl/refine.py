"""High precision guard for the order and null polynomial.
No step of this routine is advertised as a posteriori interval certification.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'order_impl'/'vendor'))
from flint import arb,arb_mat,arb_poly,ctx
import numpy as np

def _dyn(z,h):
    n=len(z)
    return [[(h[i]*z[j]+h[j]*z[i])/(z[i]+z[j]) for j in range(i+1)] for i in range(n)]

def positive(A):
    n=len(A); rows=[]
    for i in range(n):
        row=A[i]
        for j in range(i):
            row[j]=(row[j]-sum(row[k]*rows[j][k] for k in range(j)))/rows[j][j]
        row[i]-=sum(x*x for x in row[:i])
        if row[i]<=0:return False
        if not row[i]>0:raise ArithmeticError('indeterminate precision')
        row[i]=row[i].sqrt()
        rows.append(row)
    return True

def _one(s,y,counts):
    log=[arb(float(u)).log()/2 for u in s]
    h=[arb(float(u)) for u in y]
    n=len(s)
    lo=arb(0);hi=arb(1)
    for j in range(94):
        a=(lo+hi)/2
        z=[(a*v).exp() for v in log]
        counts['mp_ldl']+=1
        if positive(_dyn(z,h)):hi=a
        else:lo=a
    z=[(hi*v).exp() for v in log]
    L=_dyn(z,h)
    T=arb_mat([[L[max(i,j)][min(i,j)] for j in range(n-1)] for i in range(n-1)])
    d=list(T.solve(arb_mat([[L[-1][i]] for i in range(n-1)])).entries())+[arb(-1)]
    counts['mp_solve']+=1
    first=arb_poly([]);second=arb_poly([])
    for i in range(n):
        term=arb_poly([d[i]])
        for j in range(n):
            if j!=i:term*=arb_poly([z[j],1])
        first-=term*h[i]
        second+=term*z[i]
    den=max(abs(float(second[i])) for i in range(n))
    if not (0<den<np.inf): raise ArithmeticError('invalid null polynomial')
    coefs=tuple(np.array([float(poly[i]/den) for i in range(n)]) for poly in (first,second))
    if not all(np.isfinite(p).all() for p in coefs):raise ArithmeticError
    return float(hi),coefs

def order_polynomial(s,y,counts):
    old=ctx.prec
    try:
        for bits in [224,448]:
            ctx.prec=bits
            counts['mp']+=1
            try:
                return _one(s,y,counts)
            except (ArithmeticError,ValueError,ZeroDivisionError):
                if bits==448:raise
    finally:ctx.prec=old
