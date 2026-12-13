"""Classical Gaver-Stehfest convention for H(s)=s times the Laplace transform."""
from math import factorial as fac,log
from fractions import Fraction
import numpy as np
from verify import verify

def fixed_order(m):
    def weight(k):
        return float(sum(Fraction(((-1)**(k+m))*j**m*fac(2*j),
            k*fac(m-j)*fac(j)*fac(j-1)*fac(k-j)*fac(2*j-k))
            for j in range((k+1)//2, min(k,m)+1)))
    w=np.array([weight(k) for k in range(1,2*m+1)])
    return dict(a=0.,s=log(2)*np.arange(1,2*m+1),w=w)
def design(delta,n):
    pool=[fixed_order(m) for m in range(1,min(n//2,7)+1)]
    screen=[verify(r,delta) for r in pool]
    return dict(**pool[min(range(len(pool)),key=lambda i:screen[i]['risk_hi'])],
                counts=dict(screened=len(pool),screen=[v['risk_hi'] for v in screen]))
