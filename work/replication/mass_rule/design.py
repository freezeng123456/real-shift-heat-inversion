"""A real resolvent rule. All inputs and coefficients are interpreted as binary64.
Setup depends only on the noise budget. For f(t), query each shift divided by t.
"""
import math
from time import perf_counter
import numpy as np
from fit import fixed
from witness import optimize,shifts

def budget(delta):
    L=math.log(1/delta)
    return math.ceil((2/math.pi**2)*L*(2*math.log(L)+4))-1

def design(delta,n=None):
    if n is None:n=budget(delta)
    before=perf_counter()
    lo,z,p,counts=optimize(n+1,delta)
    s=shifts(z)
    mid=perf_counter()
    result=fixed(s,delta)
    counts.update(shift_roots=n,grid_search=1,lp_attempts=len(result['events']),
                  simplex_iterations=sum(e.get('nit',0) for e in result['events']))
    return dict(delta=delta,n=n,z=z,available_grid=s,lower_estimate=lo,counts=counts,
                locate_s=mid-before,fit_s=perf_counter()-mid,**result)

def predict(rule,y):
    if len(rule['w'])!=len(y):raise ValueError
    return math.fsum([float(rule['a'])]+[float(w)*float(v) for w,v in zip(rule['w'],y)])
