"""Robust scalar recovery from positive real Stieltjes readings.

Design a signed atomic quadrature in log-shift space. Its worst absolute
error over probability measures and adversarial reading errors is exactly
||g - a - Aw||_infty + delta ||w||_1, with g(v)=exp(-exp(v)) and
A(v,u)=expit(u-v). A grid LP and two-sided exchange locate the support.
Joint Newton iterations then seek interior stationary points of the
semi-infinite optimization problem. Every candidate is rescored on the
primal residual. Scoring is for design only, not a rigorous certificate.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.special import expit


def _lp(d, U, V, counts):
    # Columns represent signed weights by positive and negative parts.
    F = np.exp(-np.exp(V))
    A = expit(U[None, :] - V[:, None])
    X = np.c_[np.ones(len(V)), A, -A]
    cost = np.r_[0., np.full(2 * len(U), d), 1.]
    scale = np.clip(1.e-5 / d, 1., 100.)
    sol = linprog(
        cost * scale, A_ub=np.c_[np.r_[X, -X], -np.ones(2 * len(V))],
        b_ub=np.r_[F, -F], bounds=[(None, None)] + [(0., None)] * (len(cost)-1),
        method="highs-ds", options={"primal_feasibility_tolerance": 1.e-10,
                                    "dual_feasibility_tolerance": 1.e-10})
    counts["lp_solves"] += 1
    counts["lp_iterations"] += int(sol.nit or 0)
    if not sol.success:
        counts["lp_failures"] += 1
        return None
    w = sol.x[1:len(U)+1] - sol.x[len(U)+1:-1]
    zz = sol.ineqlin.marginals / scale
    z = zz[:len(V)] - zz[len(V):]
    iw = np.flatnonzero(abs(w) > 1.e-12)
    iz = np.flatnonzero(abs(z) > 1.e-12)
    return U[iw], w[iw], V[iz], z[iz], sol.x[0], sol.x[-1]


def _extrema(sol, L, R, dual):
    # Grid-bracketed extrema plus safeguarded local Newton corrections.
    u, w, v, z, a, _ = sol

    def evaluate(t, deriv=False):
        if dual:
            A = expit(t[:, None] - v[None, :])
            if not deriv:
                return A @ z
            B = A * (1-A)
            return B @ z, (B * (1-2*A)) @ z
        A = expit(u[None, :] - t[:, None])
        g = np.exp(-np.exp(t))
        if not deriv:
            return g - a - A @ w
        B = A * (1-A)
        gp = -np.exp(t)*g
        return gp + B @ w, gp*(1-np.exp(t)) - (B * (1-2*A)) @ w

    grid = np.linspace(L, R, int((R-L) / .018) + 2)
    p = abs(evaluate(grid))
    ii = np.flatnonzero((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:])) + 1
    x = grid[ii]
    for _ in range(4):
        h, hp = evaluate(x, True)
        x = np.clip(x - h / np.where(hp == 0, 1., hp), grid[ii-1], grid[ii+1])
    x = np.unique(np.r_[L, x, R] if dual else np.r_[-np.inf, x, np.inf])
    return x, max(abs(evaluate(x)).max(), p.max())


def _coalesce(U, w):
    # A discrete optimum often splits one atom across neighboring nodes.
    cut = np.flatnonzero((np.sign(w[1:]) != np.sign(w[:-1])) |
                         (np.diff(U) > .42)) + 1
    parts = np.split(np.arange(len(U)), cut)
    u = [U[p[0]] if len(p)==1 else np.average(U[p], weights=w[p]) for p in parts]
    return np.array(u), np.array([w[p].sum() for p in parts])


def _newton(d, sol, counts):
    """Stationarity with active signs fixed and free support locations.

    For e=g-a-Aw and q=A^T z impose e=E sign(z), q=d sign(w),
    sum(z)=0, ||z||_1=1 and e'=q'=0 at finite interior active sites.
    The number of active constraints need not equal the number of shifts.
    """
    u, w, v, z, a, E = sol
    v = v.copy()
    tau, sigma = np.sign(w), np.sign(z)
    m, l = len(u), len(v)
    r = np.flatnonzero(np.isfinite(v))
    y = np.r_[w, a, E, z, u, v[r]]
    b = np.cumsum([0, l, len(r), m+2, m])
    c = np.cumsum([0, m+2, l, m, len(r)])
    counts["newton_attempts"] += 1
    for _ in range(20):
        w = y[:m]
        a, E = y[m:m+2]
        z = y[c[1]:c[2]]
        u = y[c[2]:c[3]]
        v[r] = y[c[3]:]
        A = expit(u[None, :]-v[:, None])
        Ap = A * (1-A)
        App = Ap * (1-2*A)
        g = np.exp(-np.exp(v))
        gp = -np.exp(v[r]) * g[r]
        Q = np.c_[A, np.ones(l), sigma]
        p = g - Q @ y[:m+2]
        q = Q.T @ z - np.r_[tau*d, 0., 1.]
        pp = gp + Ap[r] @ w
        qp = Ap.T @ z
        res = np.r_[p, pp, q, qp]
        if (abs(res[:b[2]]).max() < 6.e-8 * E and
                abs(res[b[2]:]).max() < 6.e-8 * d):
            if (np.all(w*tau > 0) and np.all(z*sigma > 0) and
                    np.all(np.diff(u)>0) and np.all(np.diff(v)>0)):
                return u, w, v, z, a, E
            break
        J = np.zeros((len(y), len(y)))
        J[:l, :m+2] = -Q
        J[:l, c[2]:c[3]] = -Ap*w
        J[r, c[3]+np.arange(len(r))] = pp
        J[b[1]:b[2], :m] = Ap[r]
        J[b[1]:b[2], c[2]:c[3]] = App[r]*w
        J[b[1]:b[2], c[3]:] = np.diag(gp*(1-np.exp(v[r])) - App[r] @ w)
        J[b[2]:b[3], c[1]:c[2]] = Q.T
        J[b[2]:b[2]+m, c[2]:c[3]] = np.diag(qp)
        J[b[2]:b[2]+m, c[3]:] = -Ap[r].T*z[r]
        J[b[3]:, c[1]:c[2]] = Ap.T
        J[b[3]:, c[2]:c[3]] = np.diag(App.T @ z)
        J[b[3]:, c[3]:] = -App[r].T*z[r]
        counts["newton_iterations"] += 1
        try:
            step = np.linalg.solve(J, res)
        except np.linalg.LinAlgError:
            break
        h = np.max(abs(step[c[2]:]))
        if not np.isfinite(step).all() or h > 5:
            break
        y = y - step * min(1., .3/max(h, 1.e-9))
    return None


def _trim(u, w, n):
    k = int(np.argmax(np.convolve(abs(w), np.ones(n), mode="valid")))
    return u[k:k+n]


def design(delta, n):
    """Return a, positive shifts s, weights w and design counts. No H calls."""
    d = float(delta)
    n = int(n)
    if not 1.e-8 <= d <= 1.e-3 or n < 1:
        raise ValueError("Expected 1e-8 <= delta <= 1e-3 and n >= 1.")
    counts = dict(lp_solves=0, lp_iterations=0, lp_failures=0, newton_attempts=0,
                  newton_iterations=0, candidates=0, design_readings=0)
    best = .5
    result = dict(a=.5, s=np.empty(0), w=np.empty(0), counts=counts)

    def score(sol):
        nonlocal best
        u, w, v, z, a, E = sol
        vp, h = _extrema(sol, min(-12.,u[0]-8.), max(12.,u[-1]+8.), False)
        score = h + d * abs(w).sum()
        if len(u) <= n:
            counts["candidates"] += 1
            if score < best:
                best = score
                result.update(a=float(a), s=np.exp(u), w=w.copy())
        return vp, h

    # Repeated row and column generation. A box on the log-shifts gives
    # a handle on support size in budget-limited problems.
    L, R = -10., 14.
    U = np.linspace(L, R, int((R-L)/.266)+1)
    V = np.r_[-np.inf, np.linspace(L-3, R+3, int((R-L+6)/.127)+1), np.inf]
    fixed = None
    polished = False
    for it in range(12):
        raw = _lp(d, U, V, counts)
        if raw is None or not len(raw[0]):
            break
        u, w, v, z, a, E = raw
        vp, _ = score(raw)
        up, _ = _extrema(raw, L, R, True)
        um, wm = _coalesce(u, w)
        vm, zm = _coalesce(v, z)
        fixed = _trim(um, wm, min(n, len(um)))
        if it >= 3 and len(um) <= n:
            candidate = _newton(d, (um, wm, vm, zm, a, E), counts)
            if candidate is not None:
                _, h = score(candidate)
                if h <= candidate[-1] * (1+1.e-6):
                    _, q = _extrema(candidate, -35., 35., True)
                    if q <= d*(1+1.e-6) or len(um) == n:
                        polished = True
                        break
        if it in (4, 8) and len(um) > n:
            L, R = fixed[0]-.05, fixed[-1]+.05
        U = np.unique(np.clip(np.round(np.r_[up, u], 8), L, R))
        V = np.unique(np.r_[vp, v])
    if fixed is not None and not polished:
        # Enforce any remaining cardinality constraint before refitting.
        V = np.unique(np.r_[V, -np.inf, np.linspace(-19., 21., 251), np.inf])
        for _ in range(14):
            raw = _lp(d, fixed, V, counts)
            if raw is None or not len(raw[0]):
                break
            vp, h = score(raw)
            if h <= raw[-1]*(1+1.e-6):
                break
            V = np.unique(np.r_[vp, raw[2], V if len(V) < 200 else []])
    counts["readings"] = int(len(result["s"]))
    return result
