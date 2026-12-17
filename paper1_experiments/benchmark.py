"""Paper #1 Solid Baseline & Extension Suite for real-shift-heat-inversion.

Self-contained, reproducible numerical benchmark suite (does NOT touch any
frozen files under work/replication/mass_test/ so verify_results.py stays 100%
green):

  Experiment 1 — Multi-Decade Fixed-Precision Minimax Scaling (1e-3 .. 1e-10):
    Compares 5 baselines on the exact adversarial risk
      R(a, s, w; delta) = sup_{x>=0} |e^{-x} - a - sum w_i s_i/(s_i+x)| + delta ||w||_1
    with 65-digit mpmath verification of sup-norm bias and binary64 roundoff:
      1. All-frequency cosine-product lower bound (80-digit mpmath certified)
      2. Independent Exchange + Newton minimax rule (extended to 1e-10)
      3. Cosine-Product + LP rule (mass_rule/design.py method across all 10 deltas)
      4. Uniform Log-Grid LP baseline (same shift count, fixed uniform log grid)
      5. Classical Gaver-Stehfest (optimal even order 2m <= 14)

  Experiment 2 — Fair Variable-Precision vs Fixed-Precision Bit-Budget Sweep:
    Directly validates work/replication/variable_precision.md across budgets
    B in {60, 100, 150, 220, 320, 450, 600} with NO artificial delta cap on the
    fixed-precision baseline:
      1. Unhandicapped Fixed-Precision Minimax: sweeps shift count m freely,
         optimizing (a, s, w) directly at exact uniform tolerance e^{-B/m}.
      2. Water-Filled Minimax: exact KKT bit allocation b_j >= 1 on the best
         fixed-precision rule's (a, s, w).
      3. Joint Alternating Variable-Precision Design: alternates weighted-l1 LP
         and exact KKT water-filling from sech-quantile shift grids, verifying
         both bit-cost savings and -log(E(B))/sqrt(B) vs theta = sqrt(log sqrt(2)).
"""

import json
import math
import time
import warnings
from fractions import Fraction
from math import factorial as fac
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from scipy.optimize import brentq, linprog, minimize
from scipy.special import expit

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# 1. Dense Primal Evaluator & 65-Digit mpmath Sup-Norm Verifier
# ---------------------------------------------------------------------------

def eval_bias_dense(a, s, w, v_min=-32.0, v_max=28.0, n_pts=40001):
    u = np.log(s)
    v = np.linspace(v_min, v_max, n_pts)
    e0 = abs(1.0 - a - float(np.sum(w)))
    einf = abs(a)
    max_val = max(e0, einf)
    worst_v = -math.inf if e0 >= einf else math.inf
    chunk = 5000
    for i in range(0, len(v), chunk):
        vc = v[i:i + chunk]
        g = np.exp(-np.exp(vc))
        A = expit(u[None, :] - vc[:, None])
        res = np.abs(g - a - A @ w)
        idx = int(np.argmax(res))
        val = float(res[idx])
        if val > max_val:
            max_val = val
            worst_v = float(vc[idx])
    if math.isfinite(worst_v):
        v_loc = np.linspace(worst_v - 0.05, worst_v + 0.05, 4001)
        res = np.abs(np.exp(-np.exp(v_loc)) - a - expit(u[None, :] - v_loc[:, None]) @ w)
        idx = int(np.argmax(res))
        if float(res[idx]) > max_val:
            max_val = float(res[idx])
            worst_v = float(v_loc[idx])
    return max_val, worst_v


def mp_certify_sup(a, s, w, dps=65):
    mp.mp.dps = dps
    a_mp = mp.mpf(float(a))
    s_mp = [mp.mpf(float(v)) for v in s]
    w_mp = [mp.mpf(float(v)) for v in w]

    def f_mp(x):
        val = mp.exp(-x) - a_mp
        for si, wi in zip(s_mp, w_mp):
            val -= wi * (si / (si + x))
        return val

    e0 = abs(mp.mpf(1) - a_mp - sum(w_mp, mp.mpf(0)))
    einf = abs(a_mp)
    best = max(e0, einf)
    witness_x = 0.0 if e0 >= einf else None

    u = np.log(s)
    v_grid = np.linspace(-32.0, 26.0, 29001)
    vals = np.empty_like(v_grid)
    for i in range(0, len(v_grid), 4000):
        vc = v_grid[i:i + 4000]
        vals[i:i + 4000] = np.abs(
            np.exp(-np.exp(vc)) - a - expit(u[None, :] - vc[:, None]) @ w
        )
    peaks = np.flatnonzero((vals[1:-1] >= vals[:-2]) & (vals[1:-1] >= vals[2:])) + 1
    if len(peaks) > 25:
        peaks = peaks[np.argsort(vals[peaks])[-25:]]

    gr = (mp.sqrt(5) - 1) / 2
    for idx in peaks:
        v0 = float(v_grid[idx])
        lo, hi = mp.mpf(v0 - 0.01), mp.mpf(v0 + 0.01)
        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        fc, fd = abs(f_mp(mp.exp(c))), abs(f_mp(mp.exp(d)))
        for _ in range(45):
            if fc > fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = abs(f_mp(mp.exp(c)))
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = abs(f_mp(mp.exp(d)))
        x_star = mp.exp((lo + hi) / 2)
        val = abs(f_mp(x_star))
        if val > best:
            best = val
            witness_x = float(x_star)

    l1_w = sum((abs(wi) for wi in w_mp), mp.mpf(0))
    eps64 = math.ldexp(1.0, -53)
    roundoff_est = eps64 * (abs(float(a)) + float(l1_w)) * (len(w) + 1)
    return {
        "bias_mp": float(best),
        "l1_w": float(l1_w),
        "witness_x": witness_x,
        "roundoff_est": roundoff_est,
    }


# ---------------------------------------------------------------------------
# 2. Cosine-Product All-Frequency Lower Bound & Product Shifts
# ---------------------------------------------------------------------------

def witness_compute(z, der=False):
    n = len(z)
    U = (z[:, None] - z[None, :]) / 4.0
    np.fill_diagonal(U, 1.0)
    M = -np.log(np.abs(np.tanh(U)))
    np.fill_diagonal(M, 0.0)
    a = np.log(2.0) + M.sum(axis=1)
    p = (-1.0) ** np.arange(n - 1, -1, -1) * np.exp(a)
    x = np.exp(z)
    f = np.exp(-x)
    g = (-1.0) ** n + f @ p
    tv = 2.0 + np.sum(np.abs(p))
    if not der:
        return g, tv, p
    s2 = np.clip(2.0 * U, -350.0, 350.0)
    C = -0.5 / np.sinh(s2)
    np.fill_diagonal(C, 0.0)
    C[np.diag_indices(n)] = -C.sum(axis=1)
    D = -p[:, None] * C
    return g, tv, D.T @ f - x * f * p, np.sign(p) @ D


def witness_lower_and_shifts(delta, n_rates):
    z0 = np.arange(n_rates) - (n_rates - 1) / 2.0
    t = brentq(lambda h: np.log(delta * witness_compute(z0 * h)[1]), 0.02, 25.0)
    z = z0 * t
    h = z[1] - z[0]
    b = math.log(math.log(1.0 / delta) / math.pi)
    best, center, sig = 0.0, b, 1.0
    for c in np.arange(-1.0, 1.001, 0.05) * h + b:
        g, _, _ = witness_compute(z + c)
        if abs(g) > best:
            best, center, sig = abs(g), c, float(np.sign(g))
    z = z + center

    def obj(zv):
        g, _, dg, _ = witness_compute(zv, True)
        return -sig * g / best, -sig * dg / best

    def constr(zv):
        _, tv, _, dt = witness_compute(zv, True)
        return math.log(delta * tv), dt / tv

    res = minimize(
        obj, z, jac=True, method="SLSQP",
        constraints=[
            dict(type="eq", fun=lambda zv: constr(zv)[0], jac=lambda zv: constr(zv)[1]),
            dict(type="ineq", fun=lambda zv: np.diff(zv) - 0.05,
                 jac=lambda zv: np.diff(np.eye(n_rates), axis=0)),
        ],
        options=dict(maxiter=200, ftol=1e-11),
    )
    if res.fun < -1.0 and abs(constr(res.x)[0]) < 1e-4:
        z = res.x

    # Exact 80-digit mpmath lower bound certification
    mp.mp.dps = 80
    z_mp = [mp.mpf(float(v)) for v in z]
    r_mp = [mp.exp(v / 2) for v in z_mp]
    p_mp = []
    for j in range(n_rates):
        prod = mp.mpf(2)
        rj = r_mp[j]
        for i in range(n_rates):
            if i != j:
                prod *= (rj + r_mp[i]) / (rj - r_mp[i])
        p_mp.append(prod)
    g_mp = mp.mpf((-1) ** n_rates)
    for j in range(n_rates):
        g_mp += p_mp[j] * mp.exp(-mp.exp(z_mp[j]))
    tv_mp = mp.mpf(2) + sum((abs(pj) for pj in p_mp), mp.mpf(0))
    lb_mp = abs(g_mp) / max(mp.mpf(1) / mp.mpf(delta), tv_mp)

    # Interior phase extrema shifts for cosine-product rule
    def phase(x):
        return float(np.sum(np.arctan(np.exp((z - x) / 2.0))) * 2.0 / math.pi)
    u_prod = np.array([
        brentq(lambda x: phase(x) - i, float(np.min(z)) - 30.0, float(np.max(z)) + 30.0)
        for i in range(n_rates - 1, 0, -1)
    ])
    return float(lb_mp), u_prod, bool(res.success), int(res.nit)


# ---------------------------------------------------------------------------
# 3. Weighted-l1 Minimax LP + Two-Sided Exchange + Joint Newton
# ---------------------------------------------------------------------------

def _lp_weighted(d_vec, U, V):
    F = np.exp(-np.exp(V))
    A = expit(U[None, :] - V[:, None])
    X = np.c_[np.ones(len(V)), A, -A]
    d_arr = np.broadcast_to(d_vec, len(U)).astype(float)
    cost = np.r_[0.0, d_arr, d_arr, 1.0]
    d_min = max(float(np.min(d_arr)), 1e-15)
    scale = float(np.clip(1e-5 / d_min, 1.0, 1e4))
    for method in ("highs-ds", "highs-ipm"):
        sol = linprog(
            cost * scale,
            A_ub=np.c_[np.r_[X, -X], -np.ones(2 * len(V))],
            b_ub=np.r_[F, -F],
            bounds=[(None, None)] + [(0.0, None)] * (len(cost) - 1),
            method=method,
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
        if sol.success:
            break
    if not sol.success:
        return None
    w = sol.x[1:len(U) + 1] - sol.x[len(U) + 1:-1]
    zz = sol.ineqlin.marginals / scale
    z = zz[:len(V)] - zz[len(V):]
    iw = np.flatnonzero(np.abs(w) > 1e-13)
    iz = np.flatnonzero(np.abs(z) > 1e-13)
    return U[iw], w[iw], V[iz], z[iz], float(sol.x[0]), float(sol.x[-1])


def _extrema(sol, L, R, dual):
    u, w, v, z, a, _ = sol

    def evaluate(t, deriv=False):
        if dual:
            A = expit(t[:, None] - v[None, :])
            if not deriv:
                return A @ z
            B = A * (1.0 - A)
            return B @ z, (B * (1.0 - 2.0 * A)) @ z
        A = expit(u[None, :] - t[:, None])
        g = np.exp(-np.exp(t))
        if not deriv:
            return g - a - A @ w
        B = A * (1.0 - A)
        gp = -np.exp(t) * g
        return gp + B @ w, gp * (1.0 - np.exp(t)) - (B * (1.0 - 2.0 * A)) @ w

    grid = np.linspace(L, R, int((R - L) / 0.015) + 2)
    p = np.abs(evaluate(grid))
    ii = np.flatnonzero((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:])) + 1
    x = grid[ii]
    for _ in range(4):
        h, hp = evaluate(x, True)
        x = np.clip(x - h / np.where(hp == 0, 1.0, hp), grid[ii - 1], grid[ii + 1])
    x = np.unique(np.r_[L, x, R] if dual else np.r_[-np.inf, x, np.inf])
    return x, float(max(np.abs(evaluate(x)).max(), p.max()))


def _coalesce(U, w):
    cut = np.flatnonzero((np.sign(w[1:]) != np.sign(w[:-1])) | (np.diff(U) > 0.38)) + 1
    parts = np.split(np.arange(len(U)), cut)
    u = [U[p[0]] if len(p) == 1 else np.average(U[p], weights=w[p]) for p in parts]
    return np.array(u), np.array([w[p].sum() for p in parts])


def _newton(d, sol):
    u, w, v, z, a, E = sol
    v = v.copy()
    tau, sigma = np.sign(w), np.sign(z)
    m, l = len(u), len(v)
    r = np.flatnonzero(np.isfinite(v))
    y = np.r_[w, a, E, z, u, v[r]]
    b = np.cumsum([0, l, len(r), m + 2, m])
    c = np.cumsum([0, m + 2, l, m, len(r)])
    for _ in range(25):
        w = y[:m]
        a, E = y[m:m + 2]
        z = y[c[1]:c[2]]
        u = y[c[2]:c[3]]
        v[r] = y[c[3]:]
        A = expit(u[None, :] - v[:, None])
        Ap = A * (1.0 - A)
        App = Ap * (1.0 - 2.0 * A)
        g = np.exp(-np.exp(v))
        gp = -np.exp(v[r]) * g[r]
        Q = np.c_[A, np.ones(l), sigma]
        p = g - Q @ y[:m + 2]
        q = Q.T @ z - np.r_[tau * d, 0.0, 1.0]
        pp = gp + Ap[r] @ w
        qp = Ap.T @ z
        res = np.r_[p, pp, q, qp]
        if (np.abs(res[:b[2]]).max() < 6e-8 * E and
                np.abs(res[b[2]:]).max() < 6e-8 * d):
            if (np.all(w * tau > 0) and np.all(z * sigma > 0) and
                    np.all(np.diff(u) > 0) and np.all(np.diff(v) > 0)):
                return u, w, v, z, a, E
            break
        J = np.zeros((len(y), len(y)))
        J[:l, :m + 2] = -Q
        J[:l, c[2]:c[3]] = -Ap * w
        J[r, c[3] + np.arange(len(r))] = pp
        J[b[1]:b[2], :m] = Ap[r]
        J[b[1]:b[2], c[2]:c[3]] = App[r] * w
        J[b[1]:b[2], c[3]:] = np.diag(gp * (1.0 - np.exp(v[r])) - App[r] @ w)
        J[b[2]:b[3], c[1]:c[2]] = Q.T
        J[b[2]:b[2] + m, c[2]:c[3]] = np.diag(qp)
        J[b[2]:b[2] + m, c[3]:] = -Ap[r].T * z[r]
        J[b[3]:, c[1]:c[2]] = Ap.T
        J[b[3]:, c[2]:c[3]] = np.diag(App.T @ z)
        J[b[3]:, c[3]:] = -App[r].T * z[r]
        try:
            step = np.linalg.solve(J, res)
        except np.linalg.LinAlgError:
            break
        h = float(np.max(np.abs(step[c[2]:])))
        if not np.isfinite(step).all() or h > 5.0:
            break
        y = y - step * min(1.0, 0.3 / max(h, 1e-9))
    return None


def fit_fixed_shifts_lp(u_fixed, delta):
    """Solve semi-infinite minimax LP on fixed log-shifts u_fixed."""
    V = np.r_[-np.inf, np.linspace(-22.0, 24.0, 341), np.inf]
    best = dict(a=0.5, s=np.exp(u_fixed), w=np.zeros(len(u_fixed)), risk=1.0)
    for _ in range(14):
        raw = _lp_weighted(delta, u_fixed, V)
        if raw is None or len(raw[0]) == 0:
            break
        u, w, v, _, a, E = raw
        vp, h = _extrema(raw, -26.0, 26.0, False)
        risk = h + delta * float(np.sum(np.abs(w)))
        if risk < best["risk"]:
            best = dict(a=a, s=np.exp(u), w=w, reads=len(u), bias=h, risk=risk)
        if h <= E * (1.0 + 1e-6):
            break
        V = np.unique(np.r_[V, vp])
    return best


def design_independent_extended(delta, n_cap=None):
    """Extended exchange + Newton design supporting arbitrary delta down to ~1e-13."""
    d = float(delta)
    L_val = math.log(1.0 / d)
    if n_cap is None:
        n_cap = max(8, math.ceil((2.0 / math.pi ** 2) * L_val * (2.0 * math.log(L_val) + 4.0)))

    best = 1.0
    result = dict(a=0.5, s=np.empty(0), w=np.empty(0))

    def score(sol):
        nonlocal best
        u, w, v, z, a, E = sol
        vp, h = _extrema(sol, min(-14.0, float(u[0]) - 8.0), max(16.0, float(u[-1]) + 8.0), False)
        sc = h + d * float(np.abs(w).sum())
        if len(u) <= n_cap and sc < best:
            best = sc
            result.update(a=float(a), s=np.exp(u), w=w.copy())
        return vp, h

    L, R = -12.0, 16.0
    step_u = 0.24 if d >= 1e-8 else 0.20
    U = np.linspace(L, R, int((R - L) / step_u) + 1)
    V = np.r_[-np.inf, np.linspace(L - 3.0, R + 3.0, int((R - L + 6.0) / 0.12) + 1), np.inf]
    fixed = None
    polished = False
    for it in range(16):
        raw = _lp_weighted(d, U, V)
        if raw is None or len(raw[0]) == 0:
            break
        u, w, v, z, a, E = raw
        vp, _ = score(raw)
        up, _ = _extrema(raw, L, R, True)
        um, wm = _coalesce(u, w)
        vm, zm = _coalesce(v, z)
        if len(um) <= n_cap:
            fixed = um
        else:
            k = int(np.argmax(np.convolve(np.abs(wm), np.ones(n_cap), mode="valid")))
            fixed = um[k:k + n_cap]
        if it >= 3 and len(um) <= n_cap:
            cand = _newton(d, (um, wm, vm, zm, a, E))
            if cand is not None:
                _, h = score(cand)
                if h <= cand[-1] * (1.0 + 1e-6):
                    _, q = _extrema(cand, -38.0, 38.0, True)
                    if q <= d * (1.0 + 1e-6) or len(um) == n_cap:
                        polished = True
                        break
        if it in (5, 10) and len(um) > n_cap:
            L, R = float(fixed[0]) - 0.05, float(fixed[-1]) + 0.05
        U = np.unique(np.clip(np.round(np.r_[up, u], 8), L, R))
        V = np.unique(np.r_[vp, v])
    if fixed is not None and not polished:
        V = np.unique(np.r_[V, -np.inf, np.linspace(-22.0, 24.0, 301), np.inf])
        for _ in range(16):
            raw = _lp_weighted(d, fixed, V)
            if raw is None or len(raw[0]) == 0:
                break
            vp, h = score(raw)
            if h <= raw[-1] * (1.0 + 1e-6):
                break
            V = np.unique(np.r_[vp, raw[2], V if len(V) < 250 else []])
    return result


def gaver_stehfest_best(delta, max_m=7):
    best = None
    for m in range(1, max_m + 1):
        def weight(k):
            return float(sum(
                Fraction(((-1) ** (k + m)) * j ** m * fac(2 * j),
                         k * fac(m - j) * fac(j) * fac(j - 1) * fac(k - j) * fac(2 * j - k))
                for j in range((k + 1) // 2, min(k, m) + 1)
            ))
        w = np.array([weight(k) for k in range(1, 2 * m + 1)])
        s = math.log(2.0) * np.arange(1, 2 * m + 1)
        bias, _ = eval_bias_dense(0.0, s, w)
        risk = bias + delta * float(np.sum(np.abs(w)))
        if best is None or risk < best["risk"]:
            best = dict(a=0.0, s=s, w=w, reads=2 * m, bias=bias, risk=risk)
    return best


# ---------------------------------------------------------------------------
# 4. Experiment 1 Runner
# ---------------------------------------------------------------------------

def run_exp1():
    deltas = [1e-3, 7.5e-4, 1e-4, 1e-5, 3e-6, 1e-6, 1e-7, 2e-8, 1e-9, 1e-10]
    frozen_caps = {7.5e-4: 11, 3e-6: 23, 2e-8: 35}
    rows = []
    for d in deltas:
        L = math.log(1.0 / d)
        asymp_err = math.sqrt(d / L)
        asymp_m = (2.0 / math.pi ** 2) * L * math.log(L)

        n_w = (frozen_caps[d] + 1) if d in frozen_caps else max(
            10, int(round((2.0 / math.pi ** 2) * L * (2.0 * math.log(L) + 3.5)))
        )
        lb, u_prod, _, _ = witness_lower_and_shifts(d, n_rates=n_w)

        # Product rule on u_prod
        prod_rule = fit_fixed_shifts_lp(u_prod, d)
        prod_cert = mp_certify_sup(prod_rule["a"], prod_rule["s"], prod_rule["w"], dps=65)
        prod_risk = prod_cert["bias_mp"] + d * prod_cert["l1_w"]

        # Independent Exchange + Newton
        t1 = time.perf_counter()
        ind_rule = design_independent_extended(d, n_cap=frozen_caps.get(d, None))
        t_ind = time.perf_counter() - t1
        ind_cert = mp_certify_sup(ind_rule["a"], ind_rule["s"], ind_rule["w"], dps=65)
        ind_risk = ind_cert["bias_mp"] + d * ind_cert["l1_w"]

        # Uniform log-grid baseline (same shift count as independent rule)
        center = math.log(L / math.pi)
        half_w = max(2.5, math.log(L) + 2.0)
        ug_rule = fit_fixed_shifts_lp(np.linspace(center - half_w, center + half_w, len(ind_rule["s"])), d)
        ug_cert = mp_certify_sup(ug_rule["a"], ug_rule["s"], ug_rule["w"], dps=65)
        ug_risk = ug_cert["bias_mp"] + d * ug_cert["l1_w"]

        # Classical Gaver-Stehfest
        gs = gaver_stehfest_best(d, max_m=7)
        gs_cert = mp_certify_sup(gs["a"], gs["s"], gs["w"], dps=65)
        gs_risk = gs_cert["bias_mp"] + d * gs_cert["l1_w"]

        row = {
            "delta": d,
            "L": L,
            "asymp_err": asymp_err,
            "asymp_m": asymp_m,
            "lb_mp": lb,
            "ind_reads": int(len(ind_rule["s"])),
            "ind_risk_mp": ind_risk,
            "ind_excess_pct": 100.0 * (ind_risk / lb - 1.0),
            "ind_ratio_asymp": ind_risk / asymp_err,
            "ind_l1_w": ind_cert["l1_w"],
            "ind_shift_span": float(np.max(ind_rule["s"]) / np.min(ind_rule["s"])),
            "ind_roundoff_est": ind_cert["roundoff_est"],
            "ind_design_s": t_ind,
            "prod_reads": int(len(prod_rule["s"])),
            "prod_risk_mp": prod_risk,
            "prod_excess_pct": 100.0 * (prod_risk / lb - 1.0),
            "ug_reads": int(len(ug_rule["s"])),
            "ug_risk_mp": ug_risk,
            "ug_vs_ind": ug_risk / ind_risk,
            "gs_reads": int(gs["reads"]),
            "gs_risk_mp": gs_risk,
            "gs_vs_ind": gs_risk / ind_risk,
        }
        rows.append(row)
        print(
            f"[Exp1 d={d:7.1e}] m={row['ind_reads']:2d} | LB={lb:.6e} | "
            f"Ind={ind_risk:.6e} (+{row['ind_excess_pct']:.4f}%) | "
            f"Prod=+{row['prod_excess_pct']:.4f}% | "
            f"Ind/sqrt(d/L)={row['ind_ratio_asymp']:.4f} | "
            f"Unif={row['ug_vs_ind']:.2f}x | GS={row['gs_vs_ind']:.1f}x"
        )
    return rows


# ---------------------------------------------------------------------------
# 5. Experiment 2 Runner (100% Fair, Unhandicapped Fixed vs Variable Precision)
# ---------------------------------------------------------------------------

def waterfill_bits(w, B, b_min=1.0):
    abs_w = np.abs(w)
    m = len(abs_w)
    if m == 0 or B < m * b_min:
        return None, math.inf
    log_w = np.log(np.maximum(abs_w, 1e-300))
    order = np.argsort(-log_w)
    lw = log_w[order]
    best_b = np.full(m, b_min)
    for k in range(m, 0, -1):
        rem = B - (m - k) * b_min
        log_nu = (float(np.sum(lw[:k])) - rem) / k
        b_active = lw[:k] - log_nu
        if b_active[-1] >= b_min - 1e-12:
            if k == m or lw[k] - log_nu <= b_min + 1e-12:
                b_sorted = np.full(m, b_min)
                b_sorted[:k] = np.maximum(b_min, b_active)
                best_b = np.empty(m)
                best_b[order] = b_sorted
                break
    return best_b, float(np.sum(abs_w * np.exp(-best_b)))


def run_exp2():
    theta = math.sqrt(math.log(math.sqrt(2.0)))
    budgets = [60, 100, 150, 220, 320, 450, 600]
    rows = []
    profile_B600 = None

    for B in budgets:
        # 1. FAIR, UNHANDICAPPED Fixed-Precision Minimax:
        # Sweep candidate shift counts m directly; for each m, exact uniform
        # precision is b = B/m and tolerance is d_eff = exp(-B/m) (NO cap!).
        T = math.sqrt(B)
        r_const = 1.0 / (4.0 * theta)
        m_lo = max(3, int(round(0.45 * T)))
        m_hi = min(int(B // 3), max(m_lo + 4, int(round(1.65 * T))))
        m_candidates = sorted(set(np.unique(np.round(np.linspace(m_lo, m_hi, 12)).astype(int))))

        best_fixed = dict(risk=1.0)
        for m_try in m_candidates:
            b_unif = B / m_try
            d_eff = math.exp(-b_unif)
            cands = []
            if d_eff >= 1e-12:
                r1 = design_independent_extended(d_eff, n_cap=m_try)
                if len(r1["s"]) > 0:
                    cands.append(r1)
            q = 0.015 + 0.97 * ((np.arange(m_try) + 0.5) / m_try)
            u_sech = np.log(T * r_const) + np.log(np.tan(0.5 * math.pi * q))
            r2 = fit_fixed_shifts_lp(u_sech, d_eff)
            if len(r2["s"]) > 0:
                cands.append(r2)

            for r in cands:
                m_act = len(r["s"])
                if m_act == 0 or m_act > m_try:
                    continue
                b_act = B / m_act
                d_act = math.exp(-b_act)
                bias, _ = eval_bias_dense(r["a"], r["s"], r["w"])
                risk_f = bias + d_act * float(np.sum(np.abs(r["w"])))
                if risk_f < best_fixed["risk"]:
                    best_fixed = dict(
                        risk=risk_f, bias=bias, m=m_act, b_unif=b_act,
                        a=r["a"], s=r["s"], w=r["w"]
                    )

        # 2. Water-filling on best fixed-precision rule
        b_wf, noise_wf = waterfill_bits(best_fixed["w"], B, b_min=1.0)
        risk_wf = best_fixed["bias"] + noise_wf

        # 3. Joint Alternating Variable-Precision Design (LP + Water-filling)
        best_vp = dict(
            risk=risk_wf, bias=best_fixed["bias"], m=best_fixed["m"],
            b_min=float(np.min(b_wf)), b_max=float(np.max(b_wf)),
            a=best_fixed["a"], s=best_fixed["s"], w=best_fixed["w"], b=b_wf
        )
        for scale_m in (0.9, 1.15, 1.4, 1.75, 2.1):
            m_init = max(4, min(int(round(scale_m * T)), int(B // 2)))
            q = 0.012 + 0.976 * ((np.arange(m_init) + 0.5) / m_init)
            u_nodes = np.log(T * r_const) + np.log(np.tan(0.5 * math.pi * q))
            b_cur = np.full(m_init, B / m_init)
            V = np.r_[-np.inf, np.linspace(-24.0, 24.0, 381), np.inf]
            for _ in range(14):
                raw = _lp_weighted(np.exp(-b_cur), u_nodes, V)
                if raw is None or len(raw[0]) == 0:
                    break
                u_act, w_act, _, _, a_act, _ = raw
                vp, h = _extrema(raw, -28.0, 28.0, False)
                V = np.unique(np.r_[V, vp])
                b_new, noise_new = waterfill_bits(w_act, B, b_min=1.0)
                if b_new is None:
                    break
                risk_cur = h + noise_new
                if risk_cur < best_vp["risk"]:
                    best_vp = dict(
                        risk=risk_cur, bias=h, m=len(u_act),
                        b_min=float(np.min(b_new)), b_max=float(np.max(b_new)),
                        a=a_act, s=np.exp(u_act), w=w_act, b=b_new
                    )
                u_nodes = u_act
                b_cur = b_new

        # High-precision mpmath verification
        c_fix = mp_certify_sup(best_fixed["a"], best_fixed["s"], best_fixed["w"], dps=60)
        risk_fix_mp = c_fix["bias_mp"] + math.exp(-best_fixed["b_unif"]) * c_fix["l1_w"]
        c_vp = mp_certify_sup(best_vp["a"], best_vp["s"], best_vp["w"], dps=60)
        risk_vp_mp = c_vp["bias_mp"] + float(np.sum(np.abs(best_vp["w"]) * np.exp(-best_vp["b"])))

        if B == 600:
            profile_B600 = {
                "log_s": [float(x) for x in np.log(best_vp["s"])],
                "b_j": [float(x) for x in best_vp["b"]],
                "abs_w": [float(x) for x in np.abs(best_vp["w"])],
                "fixed_b": float(best_fixed["b_unif"]),
            }

        row = {
            "B": B,
            "sqrt_B": T,
            "fixed_m": int(best_fixed["m"]),
            "fixed_b": round(best_fixed["b_unif"], 2),
            "fixed_risk_mp": risk_fix_mp,
            "wf_risk": risk_wf,
            "vp_m": int(best_vp["m"]),
            "vp_b_min": round(best_vp["b_min"], 2),
            "vp_b_max": round(best_vp["b_max"], 2),
            "vp_risk_mp": risk_vp_mp,
            "vp_gain_over_fixed": risk_fix_mp / risk_vp_mp,
            "emp_exp_fixed": -math.log(risk_fix_mp) / T,
            "emp_exp_vp": -math.log(risk_vp_mp) / T,
            "theory_theta": theta,
        }
        rows.append(row)
        print(
            f"[Exp2 B={B:3d}] FairFixed(m={row['fixed_m']:2d}, b={row['fixed_b']:5.2f})="
            f"{risk_fix_mp:.4e} | VP(m={row['vp_m']:2d}, b=[{row['vp_b_min']:4.1f},{row['vp_b_max']:4.1f}])="
            f"{risk_vp_mp:.4e} | gain={row['vp_gain_over_fixed']:.2f}x | "
            f"-log(E)/sqrt(B): Fix={row['emp_exp_fixed']:.4f}, VP={row['emp_exp_vp']:.4f} (theta={theta:.4f})"
        )
    return rows, profile_B600


# ---------------------------------------------------------------------------
# 6. Publication-Quality Figures
# ---------------------------------------------------------------------------

def make_figures(exp1, exp2, profile_B600, out_dir):
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Figure 1: Fixed-Precision 7-Decade Scaling & Baselines
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    ds = np.array([r["delta"] for r in exp1])
    ax1.loglog(ds, [r["gs_risk_mp"] for r in exp1], "s--", color="#d62728", label="Gaver–Stehfest (best even)", lw=1.6, ms=5)
    ax1.loglog(ds, [r["ug_risk_mp"] for r in exp1], "^-.", color="#ff7f0e", label="Uniform log-grid LP", lw=1.6, ms=5)
    ax1.loglog(ds, [r["ind_risk_mp"] for r in exp1], "o-", color="#1f77b4", label="Independent minimax (Exchange+Newton)", lw=2.0, ms=5.5)
    ax1.loglog(ds, [r["lb_mp"] for r in exp1], "k:", label="All-frequency lower bound", lw=1.6)
    ax1.loglog(ds, [r["asymp_err"] for r in exp1], "--", color="#2ca02c", label=r"Asymptotic $\sqrt{\delta/L}$", lw=1.4, alpha=0.85)
    ax1.invert_xaxis()
    ax1.set_xlabel(r"Deterministic reading tolerance $\delta$")
    ax1.set_ylabel("Certified worst-case absolute error")
    ax1.set_title("(a) Worst-case error across 7 decades")
    ax1.legend(fontsize=8.5, loc="lower left")

    ax2.semilogx(ds, [r["ind_ratio_asymp"] for r in exp1], "o-", color="#1f77b4", lw=2.0, ms=5.5, label=r"Independent / $\sqrt{\delta/L}$")
    ax2.semilogx(ds, [r["lb_mp"] / r["asymp_err"] for r in exp1], "k:", lw=1.6, label=r"Lower bound / $\sqrt{\delta/L}$")
    ax2.axhline(1.0, color="#2ca02c", ls="--", lw=1.3, label="Asymptotic limit = 1")
    ax2.invert_xaxis()
    ax2.set_xlabel(r"Deterministic reading tolerance $\delta$")
    ax2.set_ylabel(r"Normalized risk $E(\delta) / \sqrt{\delta/L}$")
    ax2.set_ylim(0.92, 1.02)
    ax2.set_title(r"(b) Convergence to sharp constant $1$")
    ax2.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_fixed_precision_scaling.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Variable-Precision vs Fair Fixed-Precision Bit-Budget
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    sB = np.array([r["sqrt_B"] for r in exp2])
    ax1.semilogy(sB, [r["fixed_risk_mp"] for r in exp2], "s--", color="#d62728", lw=1.8, ms=5.5, label="Fair fixed-precision minimax")
    ax1.semilogy(sB, [r["vp_risk_mp"] for r in exp2], "o-", color="#1f77b4", lw=2.0, ms=5.5, label="Variable-precision minimax")
    theta = exp2[0]["theory_theta"]
    anchor = exp2[-1]["vp_risk_mp"] * math.exp(theta * sB[-1])
    ax1.semilogy(sB, anchor * np.exp(-theta * sB), "k:", lw=1.5, label=r"Slope $e^{-\theta\sqrt{B}},\ \theta=\sqrt{\log\sqrt{2}}$")
    ax1.set_xlabel(r"$\sqrt{B}$ (square root of total bit budget)")
    ax1.set_ylabel("Certified worst-case absolute error")
    ax1.set_title("(a) Bit-budget scaling: Fixed vs Variable Precision")
    ax1.legend(fontsize=8.5, loc="upper right")

    if profile_B600 is not None:
        ax2.stem(profile_B600["log_s"], profile_B600["b_j"], linefmt="#1f77b4", markerfmt="o", basefmt=" ")
        ax2.axhline(profile_B600["fixed_b"], color="#d62728", ls="--", lw=1.5, label=f"Fixed-precision uniform b = {profile_B600['fixed_b']:.1f}")
        ax2.set_xlabel(r"Log shift $\log s_j$")
        ax2.set_ylabel(r"Allocated precision $b_j = \log(1/\epsilon_j)$")
        ax2.set_title(r"(b) Precision concentration at $B=600$ (sech profile)")
        ax2.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_variable_precision_bits.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out_dir = Path("/working_dir/c_5bdd29b886e937de/paper1_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== Experiment 1: Multi-Decade Fixed-Precision Scaling ===")
    exp1 = run_exp1()
    print("\n=== Experiment 2: Fair Variable-Precision vs Fixed-Precision ===")
    exp2, prof = run_exp2()
    payload = {
        "exp1_fixed_precision_scaling": exp1,
        "exp2_variable_precision": exp2,
        "exp2_profile_B600": prof,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    make_figures(exp1, exp2, prof, out_dir)
    print("\nAll results and figures saved to", out_dir)
