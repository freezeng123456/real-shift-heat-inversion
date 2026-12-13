"""One-point orientation check for (D),(F), separate from the asymptotic proof."""
from mpmath import mp
import json
mp.dps=85
p=mp.pi
t=mp.mpf("27.125")
x=mp.mpf(".4")
v=mp.mpf("-.23")
R=mp.mpf(".7")
delta=mp.exp(-p*t)
m=1j*p/2
def outer(z):
    def integrand(w):
        u=w-1j*p/4
        return (1/(1-mp.exp(z-u))-1/(1+mp.exp(-2*u)))*mp.log(4/mp.cosh(u))
    a=mp.quad(integrand,[-230,-30,-10,-2,0,2,10,30,230])
    return mp.exp(a/(p*1j))/(4*p)
def phi(z):
    return (mp.exp(z)-1j)/(mp.exp(z)+1j)
qx,qm=outer(x),outer(m)
b=mp.log(t)
B=mp.gamma(1j*t)
eta=mp.exp(-1j*t*b)*B/abs(B)
beta=mp.arg(eta*abs(qm)/qm.conjugate()*qx.conjugate()/phi(x+1j*p))
def K0(z):
    return mp.exp(-R**2*z**2+1-mp.cosh(z/16))
norm=mp.quad(K0,[-25,-5,0,5,25])
def K(z):
    return K0(z)/norm
def h(y):
    return (1+3/(1+mp.exp(v-y)))/4
P=mp.mpf(".75")*K(x-v+1j*p)*mp.exp(-1j*t*v)
target=mp.re(mp.exp(1j*beta)*(-2j*p)*P)
comb=mp.mpf(0)
unsigned=mp.mpf(0)
for j in range(-301,302):
    y=(beta+j*p)/t
    w=p/(2*t)*K(x-y)
    comb+=(-1)**j*w*h(y)/delta
    unsigned+=w
def dec(a):
    return mp.nstr(a,25)
results=dict(t=dec(t),R=dec(R),v=dec(v),x=dec(x),delta=dec(delta),
             phase=dec(beta),center_modulus_error=dec(abs(abs(qm)-1/(2*mp.sqrt(2)*p))),
             edge_modulus_error=dec(abs(abs(qx)-1/(p*mp.cosh(x)))),
             predicted=dec(target),comb=dec(comb),abs_difference=dec(abs(comb-target)),
             unsigned_diff_from_half=dec(abs(unsigned-mp.mpf(".5"))))
print(json.dumps(results,indent=2))
assert abs(abs(qm)-1/(2*mp.sqrt(2)*p))<mp.mpf("1e-60")
assert abs(abs(qx)-1/(p*mp.cosh(x)))<mp.mpf("1e-60")
assert abs(comb-target)<mp.mpf("1e-25")
assert abs(unsigned-mp.mpf(".5"))<mp.mpf("1e-60")
