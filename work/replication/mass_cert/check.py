"""Independent analytic and high precision checks, no application data."""
from fractions import Fraction
import json
import math
import random
import time

import mpmath as mp
from cert import certify, ctx

mp.mp.dps = 80


def run(name, a, s, w, reference=None, tol=1e-11, grid=False):
    # Verify restoration even when the caller requests low precision.
    previous = ctx.prec
    ctx.prec = 64
    start = time.perf_counter()
    result = certify(a, s, w, tol)
    elapsed = time.perf_counter() - start
    assert ctx.prec == 64
    ctx.prec = previous
    lower, upper = map(Fraction, (result["lower_decimal"], result["upper_decimal"]))
    assert 0 <= upper-lower <= Fraction(tol)
    binary_lo, binary_hi = map(Fraction, (result["lower"], result["upper"]))
    assert result["tolerance_met"] == (binary_hi-binary_lo <= Fraction(tol))
    assert result["leaves"] == result["blocks"] + result["subdivisions"]
    assert result["nodes"] == result["blocks"] + 2*result["subdivisions"]
    assert result["remainder_upper"] < tol/8
    if reference is not None:
        # Reference intervals bracket exact answers. A few have tiny known
        # endpoint corrections remote from the requested certificate width.
        rlo, rhi = map(Fraction, reference)
        assert lower <= rhi and rlo <= upper, name
        assert binary_lo <= rhi and rlo <= binary_hi, name
    if grid:
        # Independent point evaluations only. No claim of grid completeness.
        sw = [(mp.mpf(v), mp.mpf(v)*mp.mpf(u)) for v, u in zip(s, w)]
        def value(x):
            if x is None:
                return abs(mp.mpf(a))
            x = mp.mpf(x)
            return abs(mp.exp(-x)-mp.mpf(a)-mp.fsum(b/(x+v) for v, b in sw))
        points = [0, None] + [2**(k/8.) for k in range(-580,581)] + list(s)
        probe = max(map(value, points))
        witness = value(result["witness_x"])
        assert max(probe, witness) <= mp.mpf(result["upper_decimal"])
        assert witness >= mp.mpf(result["lower_decimal"]) - mp.mpf(tol)/1e5
    print(json.dumps(dict(name=name, seconds=elapsed, **result), allow_nan=False))
    return result


# Monotone endpoints, repeated poles and near cancellation.
run("zero_endpoint", .125, [], [], ("0.875",)*2)
run("infinity_endpoint", .75, [1.], [0.], ("0.75",)*2)
run("cancel", 0., [2.**(k-12) for k in range(25)]*2,
    [1e4]*25 + [-1e4]*25, ("1",)*2, grid=True)
# By exp(x) >= 1+x the signed residual is nonpositive. The unique
# positive critical point solves x=2*log(1+x), and is the maximum in modulus.
root = mp.findroot(lambda x: x - 2*mp.log1p(x), (2,3))
peak = 1/(1+root) - mp.exp(-root)
def bracket(y):
    return str(y-mp.mpf("1e-60")), str(y+mp.mpf("1e-60"))
run("interior", 0., [1.], [1.], bracket(peak), grid=True)
spacing = run("float_spacing", 1e5, [1.], [1.], bracket(peak + 100000))
assert not spacing["tolerance_met"]
# Let y=x/s. R(y)=2/(2+y)-b/(1+y) reaches its maximum at
# y=(2*sqrt(b/2)-1)/(1-sqrt(b/2)), by differentiating.
# b=25/32 gives y=2/3 and R=9/32. Here 1-x <= exp(-x) <= 1.
tiny = 2.**-66
early = run("first_block", 0., [2*tiny, tiny], [-1., 25./32],
            (Fraction(41,32)-Fraction(tiny), Fraction(41,32)), grid=True)
assert 0 < early["witness_x"] < tiny
# b=49/32 gives y=6 and R=1/32. 2+R-exp(-x) is positive for
# all x, and exp(-6*s) < 1e-60. The peak lies in the inverse block.
huge = 2.**62
late = run("inverse_block", 2., [2*huge, huge], [1., -49./32],
           (Fraction(65,32)-Fraction("1e-60"), Fraction(65,32)), grid=True)
assert late["witness_x"] > late["tail_start"]

# A 50-term adversarial case with almost coincident poles over 40 decades.
shifts = [10.**(-20 + k*40./24) for k in range(25)]
signs = [(-1.)**k * 1e4 for k in range(25)]
run("near_cancel", .5, shifts + [math.nextafter(x, 0.) for x in shifts],
    signs + [-v for v in signs], grid=True)

# A mixed-sign problem with a large range of transition scales.
gen = random.Random(154567)
ss = [10.**gen.uniform(-20,20) for _ in range(50)]
weights = [gen.uniform(-1e4,1e4) for _ in range(50)]
run("broad", .025, ss, weights, tol=1e-9, grid=True)
for bad in [(0, [1], [], 1e-11), (math.nan, [], [], 1e-11),
            (0., [0], [1], 1e-5), (0., [], [], 0.), (0., [], [], -1.)]:
    try:
        certify(*bad)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid input accepted")
