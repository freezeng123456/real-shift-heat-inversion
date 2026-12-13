"""Verified uniform error of a shifted-resolvent approximation to exp(-x).

Inputs are interpreted as exact binary64 numbers. Requires python-flint/Arb.
The working precision context in python-flint is shared. Call serially or use
separate processes. There are no optimizer, root search or grid assumptions.

Proof. On a covered interval write x=c-r*u for -1 <= u <= 1. For c=3r the
coefficients of exp(-x) are exp(-c)*r**k/k! <= 3**(-k) because
exp(c) >= c**k/k!. The first interval [0,h] uses c=r=h/2 <= 1/4,
so the same bound holds directly. Each term -w*s/(s+x) has coefficients
-w*s/(s+c) * (r/(s+c))**k, with r/(s+c) <= 1/3 by h <= min(s).
Above H >= max(s), set t=H/x=(1-u)/2. Each rational contribution becomes
-w + w*H/(H+s*t), with geometric ratio s/(2H+s) <= 1/3. The exponential
is omitted only above a cutoff K <= H, costing at most exp(-K).

Thus, on every block the degree n Taylor polynomial P has uniform remainder
at most (1+sum(abs(w)))/(2*3**n) + exp(-K). The sum of the absolute values
of the coefficients bounds |P| on [-1,1]. Samples supply lower bounds after
deducting the remainder. Subdivision by polynomial composition reuses the same
uniform remainder. The largest upper bound on the current covering partition
and the best lower witness enclose the sup, including the limit at infinity.
Arb balls cover all operations, including the composed coefficients. No
inference about signs, extrema or convergence is made from binary64 arithmetic.
"""
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from heapq import heappop, heappush
import math
import sys
from pathlib import Path

try:
    from flint import arb, arb_poly, ctx
except ModuleNotFoundError as exc:
    if exc.name != "flint":
        raise
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "order_impl" / "vendor"))
    from flint import arb, arb_poly, ctx


def _float_bound(x, up):
    """Outward binary64 conversion of a nonnegative exact dyadic."""
    if not x.is_exact() or not x.is_finite() or x < 0:
        raise ArithmeticError("invalid dyadic bound")
    f = float(x)
    direction = math.inf if up else -math.inf
    for _ in range(4):
        if (arb(f) >= x if up else arb(f) <= x):
            return f
        f = math.nextafter(f, direction)
    raise ArithmeticError("outward conversion failed")


def _decimal_bound(x, up, digits):
    """Outward decimal conversion using the exact mantissa and exponent."""
    m, e = map(int, x.man_exp())
    with localcontext() as context:
        context.prec = digits
        context.rounding = ROUND_CEILING if up else ROUND_FLOOR
        return str(Decimal(m << max(0, e)) / Decimal(1 << max(0, -e)))


def certify(a, s, w, tol):
    """Return bounds on sup |exp(-x) - a - sum(w*s/(s+x))| for x >= 0.

    The arguments a, tol and the elements of s and w are converted to float
    first. tol is a positive absolute tolerance. The output is JSON-compatible
    for the stated input range. If binary64 spacing prevents the requested
    width, 'tolerance_met' is False and the directed strings 'lower_decimal'
    and 'upper_decimal' provide the tighter bounds. 'witness_x' is only an
    approximate location. None means the limiting witness at infinity.
    """
    a, tol = float(a), float(tol)
    s, w = tuple(map(float, s)), tuple(map(float, w))
    if len(s) != len(w):
        raise ValueError("s and w must have equal lengths")
    if not all(map(math.isfinite, (a, tol, *s, *w))):
        raise ValueError("all binary64 inputs must be finite")
    if tol <= 0 or any(v <= 0 for v in s):
        raise ValueError("tol and shifts must be positive")

    # Choose generous guard bits to absorb cancellation, including a large a.
    scale_bits = max(1, math.frexp(abs(a))[1],
                     math.frexp(max(map(abs, w), default=0.0))[1] + len(w).bit_length())
    gap_bits = max(0, scale_bits - math.frexp(tol)[1] + 1)
    old_prec = ctx.prec
    try:
        ctx.prec = max(160, gap_bits + 96)
        return _bound(a, s, w, tol, gap_bits)
    finally:
        ctx.prec = old_prec


def _bound(af, sf, wf, tf, gap_bits):
    a, tol = arb(af), arb(tf)
    zero, one = arb(0), arb(1)
    pairs = [(arb(v), arb(u)) for v, u in zip(sf, wf) if u != 0]
    weight_sum = sum((u for _, u in pairs), zero)
    magnitude = (one + sum((abs(u) for _, u in pairs), zero)).upper()

    degree, divisor = 0, 2
    while not magnitude / divisor <= tol / 32:
        degree += 1
        divisor *= 3
    cutoff = one
    while not (-cutoff).exp() <= tol / 32:
        cutoff *= 2
    exp_bound = (-cutoff).exp().upper()
    remainder = (magnitude / divisor + exp_bound).upper()

    first = arb((1, math.frexp(min(0.5, min(sf, default=0.5)))[1] - 1))
    H = cutoff
    while H < max(sf, default=0.0):
        H *= 2

    def polynomial(c, r, inverse):
        coeff = [zero] * (degree + 1)
        if inverse:
            coeff[0] = -a - weight_sum
        else:
            if c-r < cutoff:
                coeff[0] = (-c).exp()
                for k in range(1, degree + 1):
                    coeff[k] = coeff[k-1] * r / k
            coeff[0] -= a
        for v, u in pairs:
            if inverse:
                denom = H + v*c
                term, ratio = u*H / denom, v*r / denom
            else:
                denom = v + c
                term, ratio = -u*v / denom, r / denom
            coeff[0] += term
            for k in range(1, degree + 1):
                term *= ratio
                coeff[k] += term
        return arb_poly(coeff)

    # The heap uses exact Arb endpoints as keys. The unique index breaks ties.
    heap = []
    lower = (one - a - weight_sum).abs_lower()
    witness = zero
    if a.abs_lower() > lower:
        lower, witness = a.abs_lower(), None
    pushed = max_depth = 0

    def enqueue(p, c, r, inverse, depth):
        nonlocal pushed, max_depth, lower, witness
        if not (c.is_exact() and r.is_exact()):
            raise ArithmeticError("insufficient precision for subdivision")
        norm = sum((v.abs_upper() for v in p), zero)
        upper = (norm + remainder).upper()
        if not upper.is_finite():
            raise ArithmeticError("nonfinite interval bound")
        for t, y in ((c, p[0]), (c-r, p(1)), (c+r, p(-1))):
            value = (y.abs_lower() - remainder).lower()
            if value > lower:
                lower = value
                witness = (None if t.is_zero() else H/t) if inverse else t
        pushed += 1
        max_depth = max(max_depth, depth)
        heappush(heap, (-upper, pushed, p, c, r, inverse, depth))

    def block(c, r, inverse=False):
        enqueue(polynomial(c, r, inverse), c, r, inverse, 0)

    block(first / 2, first / 2)
    left = first
    while left < H:
        block(3*left / 2, left / 2)
        left *= 2
    block(one / 2, one / 2, True)
    blocks = pushed
    maps = [(d, arb_poly([d, 0.5])) for d in (-0.5, 0.5)]
    while not -heap[0][0] - lower <= tol / 2:
        _, _, p, c, r, inverse, depth = heappop(heap)
        if depth >= ctx.prec - 8 or pushed > 500000:
            raise ArithmeticError("subdivision limit reached before certification")
        for d, linear in maps:
            enqueue(p(linear), c-r*d, r/2, inverse, depth+1)
    upper = -heap[0][0]
    if not upper >= lower:
        raise ArithmeticError("inconsistent interval enclosures")
    lo, hi = _float_bound(lower, False), _float_bound(upper, True)
    digits = max(32, math.ceil(gap_bits * 0.302) + 8)
    return dict(
        upper=hi, lower=lo, tolerance_met=bool(arb(hi) - arb(lo) <= tol),
        upper_decimal=_decimal_bound(upper, True, digits),
        lower_decimal=_decimal_bound(lower, False, digits),
        tolerance=tf, terms=len(sf), nonzero_terms=len(pairs),
        precision_bits=ctx.prec, degree=degree,
        remainder_upper=_float_bound(remainder, True),
        blocks=blocks, subdivisions=len(heap)-blocks,
        nodes=pushed, leaves=len(heap), max_depth=max_depth,
        witness_x=None if witness is None else float(witness),
        tail_start=float(H), exp_cutoff=float(cutoff),
    )
