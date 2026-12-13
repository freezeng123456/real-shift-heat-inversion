"""Independent finite certificates and checks for the cosine-product bound.

Run from the project root with work/venv/bin/python work/replication/product_audit.py.
The output JSON lines contain the complete dyadic root descriptions. No fit,
holdout file or timing record is read. The choice of poles is heuristic at
machine precision. The bounds for those poles use integer products and Arb.
"""
from fractions import Fraction
from pathlib import Path
import json
import math
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ellipk, loggamma

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root/'order_impl'/'vendor'), str(root/'mass_cert'), str(root/'mass_rule')]
from flint import arb, ctx
from cert import _float_bound, _decimal_bound, certify
from witness import compute
from verify import witness

PI = math.pi
ROOT_BITS = 48
EXCESS_BITS = 80


def quantiles(L):
    """Return proposed roots rounded onto a common dyadic lattice."""
    t = L / PI
    M = math.log(L) + math.log(math.log(L))
    normal = 2 * PI * ellipk(math.exp(-2*M))
    phase = (loggamma(1j*t).imag - t*math.log(t)) / PI % 1
    def scaled(u):
        return u/(-math.expm1(-u)) if u else 1.
    def transformed(theta):
        x = M*math.sin(theta)
        c = (M - x*math.tanh(x) + .5*PI/math.cosh(x))/PI**2
        return (L+math.log(8)-M)/normal * math.sqrt(scaled(M-x)*scaled(M+x)) + c*M*math.cos(theta)
    def cumulative(theta):
        return quad(transformed, 0., theta, epsabs=2e-12, epsrel=2e-13)[0]
    side = cumulative(PI/2)
    indices = range(math.ceil(-side + .5 - phase), math.floor(side - .5 - phase)+1)
    xs = [M*math.sin(brentq(lambda th: cumulative(th)-(j+phase), -PI/2, PI/2,
                           xtol=2e-15, rtol=2e-15)) for j in indices]
    roots = [round(math.sqrt(t)*math.exp(x/2)*2**ROOT_BITS) for x in xs]
    assert roots and roots[0] > 0 and all(a < b for a,b in zip(roots, roots[1:]))
    return roots


def integers(values):
    """Exact signed residues as numerator-denominator pairs before reduction."""
    for a in values:
        yield 2*math.prod(a+b for b in values if a != b), math.prod(a-b for b in values if a != b)


def finite(roots, delta):
    """delta is the exact binary64 input. The last atom is at R=2**exponent."""
    assert 0. < delta < 1 and roots and roots[0] > 0
    assert all(a < b for a,b in zip(roots, roots[1:]))
    exponent = max(0, (2*sum(roots)**2).bit_length() + EXCESS_BITS-2*ROOT_BITS)
    assert 2*sum(roots)**2 * 2**EXCESS_BITS < 2**(exponent+2*ROOT_BITS)
    precision = 192 + math.ceil(-math.log2(delta))
    old = ctx.prec
    try:
        ctx.prec = precision
        d = arb(delta)
        g = arb((-1)**len(roots)) - arb(-2**exponent).exp()
        total = arb(2)
        mass = arb((-1)**len(roots) - 1)
        for a, (p,q) in zip(roots, integers(roots)):
            weight = arb(p)/arb(q)
            total += abs(weight)
            g += weight * arb((-a*a,-2*ROOT_BITS)).exp()
            mass += weight
        assert mass.contains(0) and total > 2 and abs(g) > 0
        noise = d/(1 + arb((1,-EXCESS_BITS)))
        bound = min((noise*abs(g)).lower(), (abs(g)/total).lower())
        ratio = (bound*((-d.log())/d).sqrt()).lower()
        assert ratio.is_finite() and ratio > 0
        return dict(delta=delta, denominator_bits=ROOT_BITS, roots=roots,
                    excess_bits=EXCESS_BITS, final_rate_exponent=exponent,
                    interior_atoms=len(roots), precision=precision, scaled_tv=float(total*d),
                    radius_lo=_decimal_bound(bound, False, 36), normalized_lo=_float_bound(ratio, False))
    finally:
        ctx.prec = old


def attained(z, delta, requested):
    """Exhibit an entirely finite pair at the verifier's strict rounded lower.

    Use the original binary64 logs and budget as exact numbers. The weights
    and scale in the returned construction are specified mathematically, not
    rounded to binary64. Raise if the requested target cannot be verified.
    """
    z = tuple(map(float,z))
    delta, requested = float(delta), float(requested)
    if not (z and all(map(math.isfinite,z)) and all(a < b for a,b in zip(z,z[1:]))
            and 0 < delta < 1 and 0 < requested <= .5):
        raise ValueError("invalid poles, noise or requested lower bound")
    old = ctx.prec
    try:
        for extra in (80, 160, 320, 640, 1280):
            ctx.prec = 128 + extra + math.ceil(-math.log2(delta))
            r = [(arb(x)/2).exp() for x in z]
            if not all(a < b for a,b in zip(r,r[1:])):
                continue
            upper = (2*sum(r)**2).upper()
            exponent = max(extra, extra + int(upper.man_exp()[1])
                           + int(upper.man_exp()[0]).bit_length())
            if not upper < arb((1,exponent-extra)):
                raise ArithmeticError("endpoint too small")
            # Evaluate residues via hyperbolic cotangents of log differences.
            g = arb((-1)**len(z)) - (-arb((1,exponent))).exp()
            total = arb(2)
            for j,a in enumerate(z):
                w = arb(2)
                for b in z:
                    if a != b:
                        w /= ((arb(a)-arb(b))/4).tanh()
                total += abs(w)
                g += w*(-arb(a).exp()).exp()
            noise = arb(delta)/(1+arb((1,-extra)))
            if not (g.is_finite() and total.is_finite() and total > 0):
                continue
            bound = min((abs(g)*noise).lower(),(abs(g)/total).lower())
            if bound >= arb(requested):
                return dict(precision=ctx.prec,final_rate_exponent=exponent,
                            excess_bits=extra,requested=requested,
                            radius_lo=_decimal_bound(bound,False,36))
    finally:
        ctx.prec = old
    raise ArithmeticError("finite lower did not reach the requested bound")


def exact_tests():
    """Independent rational checks of the cosine and partial fractions."""
    for m in range(1,10):
        roots = [k*k+k+1 for k in range(1,1+m)]
        p = [Fraction(a,b) for a,b in integers(roots)]
        assert sum(p) + (-1)**m == 1
        for s in [Fraction(k,9) for k in range(1,21)] + [Fraction(37**2)]:
            # Products in the algebra Q[y]/(y²+s), y=i*sqrt(s).
            re, im = 1, 0
            for a in roots:
                c,h = (s-a*a)/(s+a*a), 2*a/(s+a*a)
                re,im = re*c - s*im*h, re*h+im*c
            assert re**2 + s*im**2 == 1
            assert re == (-1)**m + sum(w*s/(s+a*a) for w,a in zip(p,roots))
    z = np.array([-3., -1., -.5, .25, .97, 2.1])
    g,v,dg,dv = compute(z,True)
    h = 0.00001
    for unit in np.eye(len(z)):
        gp,vp,_ = compute(z+h*unit)
        gm,vm,_ = compute(z-h*unit)
        assert abs((gp-gm)/(2*h)-dg@unit)<2e-6
        assert abs((vp-vm)/(2*h)-dv@unit)<2e-5
    lb = witness(z, 1.e-5)['lower']
    assert 0 < lb <= 1
    assert attained(z, 1.e-5, lb)['requested'] == lb
    # The constant estimator 1/2 has exact sup error 1/2 on the closed half-axis.
    c = certify(.5, [2.**-13, 2.**-13], [128., -128.], 1.e-12)
    assert c['lower'] <= .5 <= c['upper'] and c['tolerance_met']


if __name__ == '__main__':
    ctx.prec = 184
    exact_tests()
    for L in (12,24,48,96,192,384):
        roots = quantiles(L)
        d = math.exp(-L)
        record = finite(roots,d)
        # Adjacent but distinct pole set, since a log is rounded before exp.
        z = [2*math.log(r / 2**ROOT_BITS) for r in roots]
        record.update(L=L, standard_precision_log_pole_bound=witness(z,d)['lower'])
        print(json.dumps(record,allow_nan=False), flush=True)
