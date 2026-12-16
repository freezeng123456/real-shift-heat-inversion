"""
v4.1 Core Algorithm Implementation for Project 04: real-shift-heat-inversion.

Implements all 4 peer-review Must-Fix items:
1. Break Module 1 / Module 2 Stage 1 circular dependency and force spectral lower bound
   lambda_min_hat = 0 (or a rigorously proven Poincare lower bound) to eliminate O(1)
   approximation error on [t*lambda_min, t*lambda_min_hat).
2. Fix block_shifted_cg_v4 with complete Z_{k+1}^{(j)} = Delta_{k+1}^{(j)} Z_k^{(j)} and
   X_{k+1}^{(j)} = X_k^{(j)} + P_hat_k^{(j)} (alpha_k Z_{k+1}^{(j)}) recurrences,
   condition-number monitoring kappa(alpha_k) > 1e8, smooth switch to QR-stabilized
   breakdown-free block shifted CG (BFBCG) or single-column shifted CG deflation, and
   shift-adaptive tolerances tau_cg^{(j)} <= c * delta * (lambda_min + s_j) / ||u||_2.
3. Improved pole-optimization SLP with log-pole parameterization u_k = log(s_k),
   trust-region step control, minimum log-gap separation (preventing pole collision),
   and lower convex hull elasticity selection (preventing premature truncation).
4. Eliminate negative-optimization Stage 2 multi-AMG / pure-Python L2 tiling overhead,
   keeping fully vectorized in-place BLAS active-set Shifted-CG (with fused dgemv
   accumulation when evaluating linear combinations).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.fft import dstn, idstn
from scipy.linalg import blas, qr, solveh_banded
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import LinearOperator


# ---------------------------------------------------------------------------
# Problem Construction & Exact Reference (2D Dirichlet Laplacian via DST-I)
# ---------------------------------------------------------------------------

def build_2d_laplacian(n: int, lmax_target: float = 100.0) -> Tuple[csr_matrix, np.ndarray, float, float]:
    """Build 2D n x n Dirichlet 5-point Laplacian scaled so lambda_max == lmax_target."""
    d1 = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    eye_n = eye(n, format="csr")
    L = (kron(eye_n, d1) + kron(d1, eye_n)).tocsr()

    k = np.arange(1, n + 1, dtype=np.float64)
    lam1d = 4.0 * np.sin(np.pi * k / (2.0 * (n + 1))) ** 2
    lam2d = lam1d[:, None] + lam1d[None, :]
    scale = lmax_target / float(lam2d.max())

    A = (L * scale).tocsr()
    lam_A = lam2d * scale
    return A, lam_A, float(lam_A.min()), float(lam_A.max())


def apply_exact_heat_dst(u: np.ndarray, lam_2d: np.ndarray, t: float = 1.0) -> np.ndarray:
    """Compute exact y = exp(-t * A) u via orthonormal 2D DST-I."""
    n = lam_2d.shape[0]
    u_hat = dstn(u.reshape(n, n), type=1, norm="ortho")
    y_hat = np.exp(-t * lam_2d) * u_hat
    return idstn(y_hat, type=1, norm="ortho").ravel()


def get_exact_eigenmode_2d(n: int, p: int = 1, q: int = 1) -> np.ndarray:
    """Return exact normalized (p, q)-th Dirichlet eigenmode on an n x n grid."""
    i = np.arange(1, n + 1, dtype=np.float64)
    v1 = np.sin(p * np.pi * i / (n + 1))
    v2 = np.sin(q * np.pi * i / (n + 1))
    mode = np.outer(v1, v2).ravel()
    mode /= np.linalg.norm(mode)
    return mode


# ---------------------------------------------------------------------------
# Must-Fix #1: Spectral Bounds Without Circular Dependency (lmin_hat = 0)
# ---------------------------------------------------------------------------

def estimate_spectral_bounds(
    A: csr_matrix | LinearOperator,
    k_lanczos: int = 20,
    safety_factor: float = 1.05,
    poincare_lower_bound: float = 0.0,
    use_unfixed_lanczos_lmin: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """
    Estimate spectral interval [lmin_hat, lmax_hat] for SPD operator A.

    In v4.1 (default), lmin_hat is forced to max(0.0, poincare_lower_bound) == 0.0,
    breaking the Module 1 / Stage 1 circular dependency and preventing short Lanczos
    overestimation of lambda_min from causing O(1) rational approximation error.
    Setting use_unfixed_lanczos_lmin=True reproduces the legacy broken behavior for
    red-team comparison only.
    """
    t0 = time.perf_counter()
    n = A.shape[0]
    if rng is None:
        rng = np.random.default_rng(12345)

    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    v_prev = np.zeros(n, dtype=np.float64)

    alphas: List[float] = []
    betas: List[float] = []
    beta = 0.0
    m_steps = min(k_lanczos, n)

    for _ in range(m_steps):
        w = A @ v
        if beta > 0.0:
            w -= beta * v_prev
        alpha = float(np.dot(v, w))
        w -= alpha * v
        alphas.append(alpha)
        beta = float(np.linalg.norm(w))
        if beta < 1e-14:
            break
        betas.append(beta)
        v_prev = v
        v = w / beta

    k_eff = len(alphas)
    T = np.diag(alphas)
    if len(betas) > 0:
        b_arr = np.array(betas[: k_eff - 1], dtype=np.float64)
        T += np.diag(b_arr, 1) + np.diag(b_arr, -1)
    ritz = np.linalg.eigvalsh(T)
    ritz_min = float(ritz[0])
    ritz_max = float(ritz[-1])

    lmax_hat = ritz_max * safety_factor
    if isinstance(A, csr_matrix):
        # Gershgorin upper bound is a rigorous ceiling
        abs_row_sum = np.asarray(np.abs(A).sum(axis=1)).ravel()
        gersh_max = float(abs_row_sum.max())
        lmax_hat = min(lmax_hat, gersh_max)

    if use_unfixed_lanczos_lmin:
        lmin_hat = max(0.0, ritz_min)
    else:
        lmin_hat = max(0.0, float(poincare_lower_bound))

    elapsed = time.perf_counter() - t0
    return {
        "lmin_hat": lmin_hat,
        "lmax_hat": lmax_hat,
        "ritz_min": ritz_min,
        "ritz_max": ritz_max,
        "lanczos_steps": k_eff,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Must-Fix #3: Log-Pole Trust-Region SLP + Lower Convex Hull Elasticity
# ---------------------------------------------------------------------------

def build_approx_grid(z_min: float, z_max: float, n_pts: int = 360) -> np.ndarray:
    """Build a dense Chebyshev/log-hybrid grid on [z_min, z_max] for minimax LP."""
    parts = [np.linspace(z_min, min(z_max, z_min + 2.5), n_pts // 3)]
    if z_max > z_min + 1e-6:
        # Log-spaced cluster near z_min where exp(-z) varies fastest
        span = z_max - z_min
        parts.append(z_min + np.geomspace(1e-5 * span, span, n_pts // 2))
        parts.append(np.linspace(z_min, z_max, n_pts // 4))
    z = np.unique(np.clip(np.concatenate(parts), z_min, z_max))
    return z


def solve_weights_lp(
    z: np.ndarray,
    y: np.ndarray,
    shifts: np.ndarray,
    w_bound: float = 5e4,
) -> Tuple[Optional[np.ndarray], float]:
    """Solve minimax L_inf LP for partial-fraction weights w given fixed real poles."""
    m = len(shifts)
    n = len(z)
    Phi = 1.0 / (z[:, None] + shifts[None, :])
    c = np.zeros(m + 1, dtype=np.float64)
    c[-1] = 1.0
    ones = -np.ones((n, 1), dtype=np.float64)
    A_ub = np.vstack([np.hstack([Phi, ones]), np.hstack([-Phi, ones])])
    b_ub = np.concatenate([y, -y])
    bounds = [(-w_bound, w_bound)] * m + [(0.0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None, float("inf")
    return res.x[:-1].copy(), float(res.fun)


def optimize_poles_log_slp(
    lmin_hat: float,
    lmax_hat: float,
    m: int,
    t: float = 1.0,
    s_floor: float = 0.15,
    s_max: Optional[float] = None,
    min_log_gap: float = 0.14,
    max_iter: int = 25,
    w_bound: float = 5e4,
    n_grid: int = 320,
) -> Dict[str, Any]:
    """
    Optimize m real poles s_j = exp(u_j) for exp(-t*lambda) on [lmin_hat, lmax_hat]
    using log-pole parameterization, trust-region SLP, and minimum log-gap separation.
    """
    t0 = time.perf_counter()
    z_min = t * lmin_hat
    z_max = t * lmax_hat
    if s_max is None:
        s_max = max(30.0, 0.5 * z_max)

    z = build_approx_grid(z_min, z_max, n_pts=n_grid)
    y = np.exp(-z)

    # Ensure feasible initial log-poles with guaranteed separation >= min_log_gap
    u_lo = math.log(max(s_floor * t, 1e-6))
    u_hi = math.log(max(s_max * t, s_floor * t * math.exp((m + 1) * min_log_gap)))
    init_hi = min(u_hi, math.log(max(20.0, s_floor * t * math.exp((m + 1) * min_log_gap))))
    init_lo = max(u_lo, math.log(max(s_floor * t, 0.18)))
    if init_hi - init_lo < (m - 1) * min_log_gap * 1.1:
        init_lo = u_lo
        init_hi = max(u_hi, u_lo + (m - 1) * min_log_gap * 1.2)
    u = np.linspace(init_lo, init_hi, m)

    w, err = solve_weights_lp(z, y, np.exp(u), w_bound=w_bound)
    if w is None:
        raise RuntimeError("Initial weight LP failed in optimize_poles_log_slp.")

    rho = 0.35
    n = len(z)
    ones = -np.ones((n, 1), dtype=np.float64)
    err_history = [err]
    accepted_steps = 0

    for _ in range(max_iter):
        s_z = np.exp(u)
        denom = z[:, None] + s_z[None, :]
        Phi = 1.0 / denom
        # Derivative wrt u_j = log(s_j): d/du_j (w_j / (z + s_j)) = -w_j * s_j / (z + s_j)^2
        J_u = -(w[None, :] * s_z[None, :]) / (denom * denom)

        c = np.zeros(2 * m + 1, dtype=np.float64)
        c[-1] = 1.0
        A_err1 = np.hstack([Phi, J_u, ones])
        A_err2 = np.hstack([-Phi, -J_u, ones])

        # Strict separation: (u[j+1] + du[j+1]) - (u[j] + du[j]) >= min_log_gap
        A_sep = np.zeros((m - 1, 2 * m + 1), dtype=np.float64)
        b_sep = np.zeros(m - 1, dtype=np.float64)
        for j in range(m - 1):
            A_sep[j, m + j] = 1.0
            A_sep[j, m + j + 1] = -1.0
            b_sep[j] = (u[j + 1] - u[j]) - min_log_gap

        A_ub = np.vstack([A_err1, A_err2, A_sep])
        b_ub = np.concatenate([y, -y, b_sep])

        bounds: List[Tuple[Optional[float], Optional[float]]] = [(-w_bound, w_bound)] * m
        for j in range(m):
            lo = max(-rho, u_lo - u[j])
            hi = min(rho, u_hi - u[j])
            bounds.append((lo, hi))
        bounds.append((0.0, None))

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            rho *= 0.5
            if rho < 1e-4:
                break
            continue

        du = res.x[m : 2 * m]
        eta_pred = float(res.fun)
        u_trial = u + du
        w_trial, err_trial = solve_weights_lp(z, y, np.exp(u_trial), w_bound=w_bound)

        actual_red = err - err_trial
        pred_red = max(err - eta_pred, 1e-16)
        ratio = actual_red / pred_red

        if actual_red > 0.0 and w_trial is not None:
            u, w, err = u_trial, w_trial, err_trial
            err_history.append(err)
            accepted_steps += 1
            if ratio > 0.75:
                rho = min(1.5 * rho, 0.5)
            elif ratio < 0.25:
                rho = max(0.5 * rho, 1e-4)
            if actual_red / max(err, 1e-16) < 1e-4:
                break
        else:
            rho *= 0.5
            if rho < 1e-4:
                break

    # Verify true max error on a finer validation grid
    z_val = build_approx_grid(z_min, z_max, n_pts=2000)
    s_z = np.exp(u)
    approx_val = (1.0 / (z_val[:, None] + s_z[None, :])) @ w
    true_linf_err = float(np.max(np.abs(np.exp(-z_val) - approx_val)))

    # Map back from z = t*lambda to operator shifts: (t*A + s_z I)^{-1} = (1/t) (A + (s_z/t) I)^{-1}
    shifts = s_z / t
    weights = w / t
    min_gap_achieved = float(np.min(np.diff(np.log(shifts)))) if m > 1 else float("inf")

    return {
        "m": m,
        "shifts": shifts,
        "weights": weights,
        "lp_err": err,
        "linf_err": true_linf_err,
        "min_log_gap": min_gap_achieved,
        "s_min": float(shifts[0]),
        "s_max": float(shifts[-1]),
        "err_history": err_history,
        "accepted_steps": accepted_steps,
        "elapsed_s": time.perf_counter() - t0,
    }


def compute_lower_convex_hull(
    points: Sequence[Tuple[float, float]],
    pareto_decreasing: bool = True,
) -> List[int]:
    """
    Compute indices of vertices on the lower convex hull of 2D points (x_i, y_i),
    sorted by increasing x_i. When pareto_decreasing=True, filters out Pareto-dominated
    points (where y_i does not improve over smaller x) before taking the lower convex
    hull, guaranteeing a convex and strictly monotone Pareto frontier.
    """
    indexed = sorted(enumerate(points), key=lambda kv: (kv[1][0], kv[1][1]))
    if pareto_decreasing:
        nondom: List[Tuple[int, Tuple[float, float]]] = []
        best_y = float("inf")
        for idx, pt in indexed:
            if pt[1] < best_y:
                nondom.append((idx, pt))
                best_y = pt[1]
        indexed = nondom

    hull: List[Tuple[int, Tuple[float, float]]] = []

    def cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    for idx, pt in indexed:
        while len(hull) >= 2 and cross(hull[-2][1], hull[-1][1], pt) <= 0.0:
            hull.pop()
        hull.append((idx, pt))
    return [idx for idx, _ in hull]


def select_poles_convex_hull_elasticity(
    lmin_hat: float,
    lmax_hat: float,
    delta_eval: float = 1e-4,
    t: float = 1.0,
    m_candidates: Sequence[int] = (6, 7, 8, 9, 10, 11, 12),
    s_floor: float = 0.15,
    min_log_gap: float = 0.14,
    w_bound: float = 5e4,
    elasticity_thresh: float = 0.08,
) -> Dict[str, Any]:
    """
    Sweep pole counts m using log-pole trust-region SLP, build the Pareto curve of
    (cg_cost_proxy, log10(error)), extract the lower convex hull, and select the
    best feasible configuration (linf_err <= delta_eval) via lower convex hull
    elasticity without premature truncation.
    """
    t0 = time.perf_counter()
    candidates: List[Dict[str, Any]] = []
    for m in m_candidates:
        cand = optimize_poles_log_slp(
            lmin_hat=lmin_hat,
            lmax_hat=lmax_hat,
            m=m,
            t=t,
            s_floor=s_floor,
            min_log_gap=min_log_gap,
            w_bound=w_bound,
        )
        # Cost proxy combines dominant CG iteration proxy sqrt((lmax+s_min)/(lmin+s_min))
        # with vector work factor (1 + 0.03 * m)
        kappa_eff = (lmax_hat + cand["s_min"]) / max(lmin_hat + cand["s_min"], 1e-12)
        cg_iter_proxy = math.sqrt(kappa_eff)
        cand["cg_cost_proxy"] = cg_iter_proxy * (1.0 + 0.03 * m)
        cand["feasible"] = bool(cand["linf_err"] <= delta_eval)
        candidates.append(cand)

    # Pareto frontier in (m, log10(linf_err)) and lower convex hull
    pts_err = [(float(c["m"]), math.log10(max(c["linf_err"], 1e-16))) for c in candidates]
    hull_err_idx = compute_lower_convex_hull(pts_err)

    feasible = [c for c in candidates if c["feasible"]]
    if not feasible:
        # Fallback: pick smallest error
        selected = min(candidates, key=lambda c: c["linf_err"])
        hull_cost_idx: List[int] = []
    else:
        # Lower convex hull of feasible (m, cg_cost_proxy) to avoid discrete jump truncation
        pts_cost = [(float(c["m"]), float(c["cg_cost_proxy"])) for c in feasible]
        hull_cost_idx = compute_lower_convex_hull(pts_cost)
        # Walk along lower convex hull while relative cost reduction elasticity exceeds threshold
        chosen_pos = 0
        for pos in range(len(hull_cost_idx) - 1):
            c_cur = feasible[hull_cost_idx[pos]]
            c_nxt = feasible[hull_cost_idx[pos + 1]]
            rel_cost_drop = (c_cur["cg_cost_proxy"] - c_nxt["cg_cost_proxy"]) / max(c_cur["cg_cost_proxy"], 1e-12)
            rel_m_inc = (c_nxt["m"] - c_cur["m"]) / float(c_cur["m"])
            elasticity = rel_cost_drop / max(rel_m_inc, 1e-12)
            if elasticity >= elasticity_thresh:
                chosen_pos = pos + 1
            else:
                break
        selected = feasible[hull_cost_idx[chosen_pos]]

    return {
        "selected": selected,
        "candidates": candidates,
        "hull_err_indices": hull_err_idx,
        "hull_cost_indices": hull_cost_idx,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Must-Fix #2 & #4: Shift-Adaptive Tolerance & Vectorized BLAS Shifted-CG
# ---------------------------------------------------------------------------

def compute_shift_adaptive_tols(
    shifts: np.ndarray,
    weights: Optional[np.ndarray],
    delta_eval: float,
    lmin_bound: float = 0.0,
    u_norm: float = 1.0,
    c_factor: float = 0.15,
    rtol_min: float = 1e-11,
    rtol_max: float = 1e-2,
) -> np.ndarray:
    """
    Compute shift-adaptive relative CG residual tolerances:
      tau_cg^{(j)} <= c * delta_eval * (lmin_bound + s_j) / (||u||_2 * scale_j)
    so that sum_j |w_j| * ||r^{(j)}||_2 / (lmin_bound + s_j) <= c_factor * delta_eval * ||u||_2.
    """
    shifts = np.asarray(shifts, dtype=np.float64)
    m = len(shifts)
    if weights is None:
        raw = c_factor * delta_eval * (lmin_bound + shifts) / max(u_norm, 1e-15)
    else:
        w_abs = np.maximum(np.abs(np.asarray(weights, dtype=np.float64)), 1e-12)
        # Bound each term's contribution to <= c_factor * delta_eval * ||u||_2 / m
        # Since relative residual is ||r_j|| / ||u||, required rtol_j <= c*delta*(lmin+s_j)/(m*|w_j|)
        # Also honor explicit tau_cg <= c*delta*(lmin+s_j)/||u||_2
        t_weighted = (c_factor * delta_eval * (lmin_bound + shifts)) / (m * w_abs)
        t_direct = (c_factor * delta_eval * (lmin_bound + shifts)) / max(u_norm, 1e-15)
        raw = np.minimum(t_weighted, t_direct)
    return np.clip(raw, rtol_min, rtol_max)


def independent_cg_solve(
    A: csr_matrix | LinearOperator,
    b: np.ndarray,
    shifts: np.ndarray,
    tols: float | np.ndarray = 1e-10,
    maxiter: int = 2000,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Standard independent CG baseline solving each (A + s_j I) x_j = b separately."""
    t0 = time.perf_counter()
    shifts = np.asarray(shifts, dtype=np.float64)
    n = b.shape[0]
    m = len(shifts)
    tol_arr = np.full(m, float(tols), dtype=np.float64) if np.ndim(tols) == 0 else np.asarray(tols, dtype=np.float64)
    b_norm = float(np.linalg.norm(b))
    X = np.zeros((n, m), dtype=np.float64, order="F")
    total_mv = 0
    iters_per_shift: List[int] = []

    if b_norm == 0.0:
        return X, {"matvecs": 0, "iters_per_shift": [0] * m, "elapsed_s": time.perf_counter() - t0}

    for j in range(m):
        s = float(shifts[j])
        tol_abs = float(tol_arr[j]) * b_norm
        x = X[:, j]
        r = b.copy()
        p = r.copy()
        rho = float(blas.ddot(r, r))
        it = 0
        for it in range(1, maxiter + 1):
            q = A @ p
            total_mv += 1
            blas.daxpy(p, q, a=s)
            pq = float(blas.ddot(p, q))
            if pq <= 0.0:
                break
            alpha = rho / pq
            blas.daxpy(p, x, a=alpha)
            blas.daxpy(q, r, a=-alpha)
            rho_new = float(blas.ddot(r, r))
            if math.sqrt(rho_new) <= tol_abs:
                break
            beta = rho_new / rho
            blas.dscal(beta, p)
            blas.daxpy(r, p, a=1.0)
            rho = rho_new
        iters_per_shift.append(it)

    return X, {
        "matvecs": total_mv,
        "iters_per_shift": iters_per_shift,
        "elapsed_s": time.perf_counter() - t0,
    }


def shifted_cg_solve_v3(
    A: csr_matrix | LinearOperator,
    b: np.ndarray,
    shifts: np.ndarray,
    rtol: float = 1e-10,
    maxiter: int = 2000,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Reference v3 active-set Shifted-CG: Fortran column-major active set +
    in-place BLAS (daxpy, dscal, dger), fixed rtol across all shifts.
    """
    t0 = time.perf_counter()
    shifts = np.asarray(shifts, dtype=np.float64)
    n = b.shape[0]
    m = len(shifts)
    order = np.argsort(shifts)
    s_sorted = shifts[order]
    s0 = float(s_sorted[0])
    sigmas = s_sorted - s0

    b_norm = float(np.linalg.norm(b))
    X_out = np.zeros((n, m), dtype=np.float64, order="F")
    if b_norm == 0.0:
        return X_out, {"matvecs": 0, "elapsed_s": time.perf_counter() - t0, "iters_per_shift": [0] * m}

    tol_abs = rtol * b_norm

    # Active set in Fortran order
    act_idx = list(range(m))
    m_act = m
    X_act = np.zeros((n, m_act), dtype=np.float64, order="F")
    P_act = np.empty((n, m_act), dtype=np.float64, order="F")
    for c in range(m_act):
        P_act[:, c] = b

    r = b.copy()
    p = b.copy()
    rho = float(blas.ddot(r, r))

    zeta_prev = np.ones(m_act, dtype=np.float64)
    zeta_curr = np.ones(m_act, dtype=np.float64)
    sig_act = sigmas.copy()

    alpha_prev = 1.0
    beta_prev = 0.0
    matvecs = 0
    iters_per_shift = [0] * m

    for k in range(1, maxiter + 1):
        q = A @ p
        matvecs += 1
        blas.daxpy(p, q, a=s0)

        pq = float(blas.ddot(p, q))
        if pq <= 0.0:
            break
        alpha = rho / pq

        # Update shifted scalars for active set
        denom = (
            alpha_prev * zeta_prev * (1.0 + sig_act * alpha)
            + alpha * beta_prev * (zeta_prev - zeta_curr)
        )
        zeta_next = (zeta_curr * zeta_prev * alpha_prev) / denom
        ratio = zeta_next / zeta_curr
        alpha_j = alpha * ratio

        # Update active X columns in-place via BLAS daxpy
        for c in range(m_act):
            blas.daxpy(P_act[:, c], X_act[:, c], a=float(alpha_j[c]))

        # Update seed residual
        blas.daxpy(q, r, a=-alpha)
        rho_new = float(blas.ddot(r, r))
        res_norm = math.sqrt(rho_new)

        # Check convergence per active shift
        res_j = np.abs(zeta_next) * res_norm
        conv_mask = res_j <= tol_abs

        if np.any(conv_mask):
            keep_cols = []
            for c in range(m_act):
                orig_j = order[act_idx[c]]
                if conv_mask[c]:
                    X_out[:, orig_j] = X_act[:, c]
                    iters_per_shift[orig_j] = k
                else:
                    keep_cols.append(c)
            if not keep_cols:
                break
            # Compact Fortran arrays
            X_act = np.asfortranarray(X_act[:, keep_cols])
            P_act = np.asfortranarray(P_act[:, keep_cols])
            act_idx = [act_idx[c] for c in keep_cols]
            sig_act = sig_act[keep_cols]
            zeta_prev = zeta_prev[keep_cols]
            zeta_curr = zeta_curr[keep_cols]
            zeta_next = zeta_next[keep_cols]
            ratio = ratio[keep_cols]
            m_act = len(keep_cols)

        beta = rho_new / rho
        blas.dscal(beta, p)
        blas.daxpy(r, p, a=1.0)

        # Update active P columns: P_act[:, c] = beta_j * P_act[:, c] + zeta_next[c] * r
        beta_j = beta * (ratio * ratio)
        for c in range(m_act):
            blas.dscal(float(beta_j[c]), P_act[:, c])
        blas.dger(1.0, r, zeta_next, a=P_act, overwrite_a=1)

        zeta_prev = zeta_curr
        zeta_curr = zeta_next
        alpha_prev = alpha
        beta_prev = beta
        rho = rho_new
    else:
        for c in range(m_act):
            orig_j = order[act_idx[c]]
            X_out[:, orig_j] = X_act[:, c]
            iters_per_shift[orig_j] = maxiter

    return X_out, {
        "matvecs": matvecs,
        "iters_per_shift": iters_per_shift,
        "elapsed_s": time.perf_counter() - t0,
    }


def shifted_cg_solve_v4(
    A: csr_matrix | LinearOperator,
    b: np.ndarray,
    shifts: np.ndarray,
    weights: Optional[np.ndarray] = None,
    tols: float | np.ndarray = 1e-10,
    maxiter: int = 2000,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    v4.1 Vectorized In-Place BLAS Active-Set Shifted-CG (Must-Fix #2 & #4).

    - No Stage 2 multi-AMG or pure-Python L2 tiling overhead.
    - Supports per-shift adaptive tolerances `tols`.
    - When `weights` is provided, accumulates y = sum_j w_j x_j directly via a single
      BLAS-2 dgemv per step (eliminating X_act allocation and write traffic).
    - When `weights` is None, returns the full (n, m) matrix X.
    """
    t0 = time.perf_counter()
    shifts = np.asarray(shifts, dtype=np.float64)
    n = b.shape[0]
    m = len(shifts)
    tol_arr = np.full(m, float(tols), dtype=np.float64) if np.ndim(tols) == 0 else np.asarray(tols, dtype=np.float64)

    order = np.argsort(shifts)
    s_sorted = shifts[order]
    tol_sorted = tol_arr[order]
    s0 = float(s_sorted[0])
    sigmas = s_sorted - s0

    fused = weights is not None
    if fused:
        w_sorted = np.asarray(weights, dtype=np.float64)[order]

    b_norm = float(np.linalg.norm(b))
    if b_norm == 0.0:
        out = np.zeros(n, dtype=np.float64) if fused else np.zeros((n, m), dtype=np.float64, order="F")
        return out, {"matvecs": 0, "elapsed_s": time.perf_counter() - t0, "iters_per_shift": [0] * m}

    tol_abs_act = tol_sorted * b_norm

    act_idx = list(range(m))
    m_act = m
    P_act = np.empty((n, m_act), dtype=np.float64, order="F")
    for c in range(m_act):
        P_act[:, c] = b

    if fused:
        y_out = np.zeros(n, dtype=np.float64)
        w_act = w_sorted.copy()
    else:
        X_out = np.zeros((n, m), dtype=np.float64, order="F")
        X_act = np.zeros((n, m_act), dtype=np.float64, order="F")

    r = b.copy()
    p = b.copy()
    rho = float(blas.ddot(r, r))

    zeta_prev = np.ones(m_act, dtype=np.float64)
    zeta_curr = np.ones(m_act, dtype=np.float64)
    sig_act = sigmas.copy()

    alpha_prev = 1.0
    beta_prev = 0.0
    matvecs = 0
    iters_per_shift = [0] * m

    for k in range(1, maxiter + 1):
        q = A @ p
        matvecs += 1
        blas.daxpy(p, q, a=s0)

        pq = float(blas.ddot(p, q))
        if pq <= 0.0:
            break
        alpha = rho / pq

        denom = (
            alpha_prev * zeta_prev * (1.0 + sig_act * alpha)
            + alpha * beta_prev * (zeta_prev - zeta_curr)
        )
        zeta_next = (zeta_curr * zeta_prev * alpha_prev) / denom
        ratio = zeta_next / zeta_curr
        alpha_j = alpha * ratio

        if fused:
            # Single BLAS-2 dgemv: y_out += P_act @ (w_act * alpha_j)
            coeff = w_act * alpha_j
            blas.dgemv(1.0, P_act, coeff, beta=1.0, y=y_out, overwrite_y=1)
        else:
            for c in range(m_act):
                blas.daxpy(P_act[:, c], X_act[:, c], a=float(alpha_j[c]))

        blas.daxpy(q, r, a=-alpha)
        rho_new = float(blas.ddot(r, r))
        res_norm = math.sqrt(rho_new)

        res_j = np.abs(zeta_next) * res_norm
        conv_mask = res_j <= tol_abs_act

        if np.any(conv_mask):
            keep_cols = []
            for c in range(m_act):
                orig_j = order[act_idx[c]]
                if conv_mask[c]:
                    if not fused:
                        X_out[:, orig_j] = X_act[:, c]
                    iters_per_shift[orig_j] = k
                else:
                    keep_cols.append(c)
            if not keep_cols:
                break
            P_act = np.asfortranarray(P_act[:, keep_cols])
            if fused:
                w_act = w_act[keep_cols]
            else:
                X_act = np.asfortranarray(X_act[:, keep_cols])
            act_idx = [act_idx[c] for c in keep_cols]
            sig_act = sig_act[keep_cols]
            tol_abs_act = tol_abs_act[keep_cols]
            zeta_prev = zeta_prev[keep_cols]
            zeta_curr = zeta_curr[keep_cols]
            zeta_next = zeta_next[keep_cols]
            ratio = ratio[keep_cols]
            m_act = len(keep_cols)

        beta = rho_new / rho
        blas.dscal(beta, p)
        blas.daxpy(r, p, a=1.0)

        beta_j = beta * (ratio * ratio)
        for c in range(m_act):
            blas.dscal(float(beta_j[c]), P_act[:, c])
        blas.dger(1.0, r, zeta_next, a=P_act, overwrite_a=1)

        zeta_prev = zeta_curr
        zeta_curr = zeta_next
        alpha_prev = alpha
        beta_prev = beta
        rho = rho_new
    else:
        for c in range(m_act):
            orig_j = order[act_idx[c]]
            if not fused:
                X_out[:, orig_j] = X_act[:, c]
            iters_per_shift[orig_j] = maxiter

    result = y_out if fused else X_out
    return result, {
        "matvecs": matvecs,
        "iters_per_shift": iters_per_shift,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Must-Fix #2: QR-Stabilized BFBCG Fallback + Fixed block_shifted_cg_v4
# ---------------------------------------------------------------------------

def bfbcg_shifted_solve(
    A: csr_matrix | LinearOperator,
    B: np.ndarray,
    shifts: np.ndarray,
    tols: float | np.ndarray = 1e-10,
    maxiter: int = 1000,
    drop_tol: float = 1e-12,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    QR-Stabilized Breakdown-Free Block Shifted CG (BFBCG via rank-revealing QR
    Block Lanczos + banded Cholesky shifted projection).

    Never inverts alpha_k or R_k^T R_k; automatically deflates rank-deficient or
    early-converging Krylov directions via QR pivoting, guaranteeing zero NaN/Inf.
    Returns X of shape (m, n, p) solving (A + s_j I) X[j] = B.
    """
    t0 = time.perf_counter()
    shifts = np.asarray(shifts, dtype=np.float64)
    n, p = B.shape
    m = len(shifts)
    tol_arr = np.full(m, float(tols), dtype=np.float64) if np.ndim(tols) == 0 else np.asarray(tols, dtype=np.float64)
    b_norms = np.linalg.norm(B, axis=0)
    b_norms_safe = np.where(b_norms > 0.0, b_norms, 1.0)

    # Initial rank-revealing QR of B
    Q0, R0, piv = qr(B, mode="economic", pivoting=True)
    diag_r0 = np.abs(np.diag(R0))
    r0_max = float(diag_r0[0]) if len(diag_r0) > 0 else 0.0
    rank0 = int(np.sum(diag_r0 > drop_tol * max(r0_max, 1e-30)))
    if rank0 == 0:
        return np.zeros((m, n, p), dtype=np.float64), {
            "matvecs": 0,
            "elapsed_s": time.perf_counter() - t0,
            "deflations": p,
        }

    V_blocks: List[np.ndarray] = [Q0[:, :rank0].copy()]
    # Undo column permutation so B = V_0 @ E0
    inv_piv = np.argsort(piv)
    E0 = R0[:rank0, inv_piv].copy()

    block_sizes: List[int] = [rank0]
    A_diag: List[np.ndarray] = []
    B_sub: List[np.ndarray] = []
    matvecs = 0
    deflations = p - rank0

    # Check convergence periodically using banded shifted projection
    X_out = np.zeros((m, n, p), dtype=np.float64)
    converged_shifts = np.zeros(m, dtype=bool)
    check_every = 5

    for k in range(maxiter):
        Vk = V_blocks[-1]
        bk = Vk.shape[1]
        W = A @ Vk
        matvecs += bk

        if k > 0:
            W -= V_blocks[-2] @ B_sub[-1].T
        Ak = Vk.T @ W
        Ak = 0.5 * (Ak + Ak.T)
        W -= Vk @ Ak
        # One-step local reorthogonalization for numerical stability
        if k > 0:
            W -= V_blocks[-2] @ (V_blocks[-2].T @ W)
        W -= Vk @ (Vk.T @ W)
        A_diag.append(Ak)

        # Rank-revealing QR of W for breakdown-free deflation
        Qk, Rk, piv_k = qr(W, mode="economic", pivoting=True)
        diag_rk = np.abs(np.diag(Rk))
        rk_max = float(diag_rk[0]) if len(diag_rk) > 0 else 0.0
        rank_next = int(np.sum(diag_rk > drop_tol * max(rk_max, 1e-30)))
        if rank_next > 0:
            inv_piv_k = np.argsort(piv_k)
            Bk = Rk[:rank_next, inv_piv_k].copy()
            deflations += bk - rank_next
        else:
            Bk = np.zeros((0, bk), dtype=np.float64)
            deflations += bk

        # Assemble banded matrix & check residual norm via Ritz boundary term ||Bk @ Y_last||
        if (k + 1) % check_every == 0 or rank_next == 0 or k == maxiter - 1:
            dim = sum(block_sizes)
            max_bw = max(block_sizes) * 2 - 1 if len(block_sizes) > 1 else max(block_sizes) - 1
            # Build symmetric lower-banded representation (bw + 1, dim)
            bw = max_bw
            ab_base = np.zeros((bw + 1, dim), dtype=np.float64)
            offsets = np.cumsum([0] + block_sizes)
            for bi in range(len(A_diag)):
                o0, o1 = offsets[bi], offsets[bi + 1]
                blk = A_diag[bi]
                sz = o1 - o0
                for r_i in range(sz):
                    for c_i in range(r_i + 1):
                        ab_base[r_i - c_i, o0 + c_i] = blk[r_i, c_i]
                if bi < len(B_sub):
                    o2 = offsets[bi + 2]
                    sub = B_sub[bi]
                    for r_i in range(o2 - o1):
                        for c_i in range(sz):
                            row_g = o1 + r_i
                            col_g = o0 + c_i
                            ab_base[row_g - col_g, col_g] = sub[r_i, c_i]

            rhs = np.zeros((dim, p), dtype=np.float64)
            rhs[:rank0, :] = E0

            all_conv = True
            for j in range(m):
                if converged_shifts[j]:
                    continue
                ab_j = ab_base.copy()
                ab_j[0, :] += shifts[j]
                Y_j = solveh_banded(ab_j, rhs, lower=True)
                # Exact residual norm in block Lanczos is ||B_k @ Y_j[last_block, :]||_2 per column
                if rank_next == 0:
                    col_res = np.zeros(p, dtype=np.float64)
                else:
                    last_y = Y_j[offsets[-2] : offsets[-1], :]
                    col_res = np.linalg.norm(Bk @ last_y, axis=0)
                if np.all(col_res <= tol_arr[j] * b_norms_safe):
                    # Reconstruct X_out[j] = V @ Y_j
                    X_j = np.zeros((n, p), dtype=np.float64)
                    for bi, Vb in enumerate(V_blocks):
                        X_j += Vb @ Y_j[offsets[bi] : offsets[bi + 1], :]
                    X_out[j] = X_j
                    converged_shifts[j] = True
                else:
                    all_conv = False

            if all_conv or rank_next == 0:
                # Reconstruct any remaining shifts if Krylov space terminated
                if not all_conv and rank_next == 0:
                    for j in range(m):
                        if not converged_shifts[j]:
                            ab_j = ab_base.copy()
                            ab_j[0, :] += shifts[j]
                            Y_j = solveh_banded(ab_j, rhs, lower=True)
                            X_j = np.zeros((n, p), dtype=np.float64)
                            for bi, Vb in enumerate(V_blocks):
                                X_j += Vb @ Y_j[offsets[bi] : offsets[bi + 1], :]
                            X_out[j] = X_j
                            converged_shifts[j] = True
                break

        B_sub.append(Bk)
        V_blocks.append(Qk[:, :rank_next].copy())
        block_sizes.append(rank_next)

    # Final reconstruction if maxiter reached without all shifts marked converged
    if not np.all(converged_shifts):
        dim = sum(block_sizes)
        bw = max(block_sizes) * 2 - 1 if len(block_sizes) > 1 else max(block_sizes) - 1
        ab_base = np.zeros((bw + 1, dim), dtype=np.float64)
        offsets = np.cumsum([0] + block_sizes)
        for bi in range(len(A_diag)):
            o0, o1 = offsets[bi], offsets[bi + 1]
            blk = A_diag[bi]
            sz = o1 - o0
            for r_i in range(sz):
                for c_i in range(r_i + 1):
                    ab_base[r_i - c_i, o0 + c_i] = blk[r_i, c_i]
            if bi < len(B_sub):
                o2 = offsets[bi + 2]
                sub = B_sub[bi]
                for r_i in range(o2 - o1):
                    for c_i in range(sz):
                        ab_base[(o1 + r_i) - (o0 + c_i), o0 + c_i] = sub[r_i, c_i]
        rhs = np.zeros((dim, p), dtype=np.float64)
        rhs[:rank0, :] = E0
        for j in range(m):
            if not converged_shifts[j]:
                ab_j = ab_base.copy()
                ab_j[0, :] += shifts[j]
                Y_j = solveh_banded(ab_j, rhs, lower=True)
                X_j = np.zeros((n, p), dtype=np.float64)
                for bi, Vb in enumerate(V_blocks):
                    X_j += Vb @ Y_j[offsets[bi] : offsets[bi + 1], :]
                X_out[j] = X_j

    return X_out, {
        "matvecs": matvecs,
        "deflations": deflations,
        "elapsed_s": time.perf_counter() - t0,
    }


def block_shifted_cg_v4(
    A: csr_matrix | LinearOperator,
    B: np.ndarray,
    shifts: np.ndarray,
    tols: float | np.ndarray = 1e-10,
    maxiter: int = 1000,
    kappa_thresh: float = 1e8,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Fixed Block Shifted CG (Must-Fix #2).

    Implements the complete block shifted recurrences:
      Delta_{k+1}^{(j)} = [I + sigma_j alpha_k + (I - Delta_k^{(j)}) alpha_{k-1}^{-1} beta_{k-1} alpha_k]^{-1}
      Z_{k+1}^{(j)}     = Delta_{k+1}^{(j)} Z_k^{(j)}
      X_{k+1}^{(j)}     = X_k^{(j)} + P_hat_k^{(j)} (alpha_k Z_{k+1}^{(j)})
      P_hat_{k+1}^{(j)} = R_{k+1} + P_hat_k^{(j)} (alpha_k Delta_{k+1}^{(j)} alpha_k^{-1} beta_k)

    Monitors kappa(alpha_k) > kappa_thresh (default 1e8), kappa(R_k^T R_k), kappa(P_k^T Q_k),
    and early column convergence. On breakdown or ill-conditioning, locks already-converged
    columns and smoothly switches remaining active columns to either single-column vectorized
    shifted_cg_solve_v4 (if 1 column remains) or QR-stabilized bfbcg_shifted_solve (if >= 2
    columns remain), guaranteeing zero NaN/Inf.
    """
    t0 = time.perf_counter()
    B = np.asarray(B, dtype=np.float64)
    if B.ndim == 1:
        B = B[:, None]
    n, p = B.shape
    shifts = np.asarray(shifts, dtype=np.float64)
    m = len(shifts)
    tol_arr = np.full(m, float(tols), dtype=np.float64) if np.ndim(tols) == 0 else np.asarray(tols, dtype=np.float64)

    if p == 1:
        X_1d, info_1d = shifted_cg_solve_v4(A, B[:, 0], shifts, weights=None, tols=tol_arr, maxiter=maxiter)
        X_out = X_1d.T[:, :, None]
        info_1d["fallback_triggered"] = False
        info_1d["fallback_mode"] = "none"
        return X_out, info_1d

    order = np.argsort(shifts)
    s_sorted = shifts[order]
    tol_sorted = tol_arr[order]
    s0 = float(s_sorted[0])
    sigmas = s_sorted - s0

    b_norms = np.linalg.norm(B, axis=0)
    b_norms_safe = np.where(b_norms > 0.0, b_norms, 1.0)

    X_s = np.zeros((m, n, p), dtype=np.float64)
    P_hat = np.broadcast_to(B, (m, n, p)).copy()
    Z = np.broadcast_to(np.eye(p, dtype=np.float64), (m, p, p)).copy()
    Delta = np.broadcast_to(np.eye(p, dtype=np.float64), (m, p, p)).copy()

    R = B.copy()
    P = B.copy()
    alpha_prev = np.eye(p, dtype=np.float64)
    beta_prev = np.zeros((p, p), dtype=np.float64)

    matvecs = 0
    fallback_triggered = False
    fallback_mode = "none"
    trigger_reason = ""
    trigger_iter = -1
    max_kappa_alpha = 1.0

    for k in range(maxiter):
        RtR = R.T @ R
        try:
            kappa_r = float(np.linalg.cond(RtR))
        except np.linalg.LinAlgError:
            kappa_r = float("inf")
        if not np.isfinite(kappa_r) or kappa_r > kappa_thresh:
            fallback_triggered = True
            trigger_reason = f"kappa(R^T R)={kappa_r:.2e} > {kappa_thresh:.0e}"
            trigger_iter = k
            break

        Q = A @ P + s0 * P
        matvecs += p
        PtQ = P.T @ Q
        try:
            kappa_pq = float(np.linalg.cond(PtQ))
            alpha = np.linalg.solve(PtQ, RtR)
            kappa_alpha = float(np.linalg.cond(alpha))
        except np.linalg.LinAlgError:
            kappa_pq = float("inf")
            kappa_alpha = float("inf")
            alpha = np.full((p, p), np.nan)

        if np.isfinite(kappa_alpha):
            max_kappa_alpha = max(max_kappa_alpha, kappa_alpha)

        if (
            not np.isfinite(kappa_pq)
            or kappa_pq > kappa_thresh
            or not np.isfinite(kappa_alpha)
            or kappa_alpha > kappa_thresh
            or not np.all(np.isfinite(alpha))
        ):
            fallback_triggered = True
            trigger_reason = f"kappa(alpha)={kappa_alpha:.2e}, kappa(P^T Q)={kappa_pq:.2e} > {kappa_thresh:.0e}"
            trigger_iter = k
            break

        R_next = R - Q @ alpha
        RtR_next = R_next.T @ R_next
        try:
            beta = np.linalg.solve(RtR, RtR_next)
        except np.linalg.LinAlgError:
            fallback_triggered = True
            trigger_reason = "singular R^T R during beta solve"
            trigger_iter = k
            break

        # Update all shifted systems using exact recurrences
        eye_p = np.eye(p, dtype=np.float64)
        shift_ok = True
        Z_next_all = np.empty_like(Z)
        Delta_next_all = np.empty_like(Delta)
        X_next_all = np.empty_like(X_s)
        P_hat_next_all = np.empty_like(P_hat)

        if k > 0:
            try:
                inv_ap_bp_a = np.linalg.solve(alpha_prev, beta_prev @ alpha)
            except np.linalg.LinAlgError:
                shift_ok = False
                inv_ap_bp_a = np.zeros((p, p))
        else:
            inv_ap_bp_a = np.zeros((p, p))

        if shift_ok:
            try:
                inv_a_b = np.linalg.solve(alpha, beta)
            except np.linalg.LinAlgError:
                shift_ok = False
                inv_a_b = np.zeros((p, p))

        if shift_ok:
            for j in range(m):
                if k == 0:
                    inv_Delta_next = eye_p + sigmas[j] * alpha
                else:
                    inv_Delta_next = eye_p + sigmas[j] * alpha + (eye_p - Delta[j]) @ inv_ap_bp_a
                try:
                    cond_d = float(np.linalg.cond(inv_Delta_next))
                    if not np.isfinite(cond_d) or cond_d > kappa_thresh:
                        shift_ok = False
                        break
                    Delta_next = np.linalg.inv(inv_Delta_next)
                except np.linalg.LinAlgError:
                    shift_ok = False
                    break

                # Exact Must-Fix #2 recurrences:
                Z_next = Delta_next @ Z[j]
                X_next = X_s[j] + P_hat[j] @ (alpha @ Z_next)
                beta_hat = alpha @ Delta_next @ inv_a_b
                P_hat_next = R_next + P_hat[j] @ beta_hat

                if not (np.all(np.isfinite(X_next)) and np.all(np.isfinite(Z_next))):
                    shift_ok = False
                    break
                Delta_next_all[j] = Delta_next
                Z_next_all[j] = Z_next
                X_next_all[j] = X_next
                P_hat_next_all[j] = P_hat_next

        if not shift_ok:
            fallback_triggered = True
            trigger_reason = "ill-conditioned Delta_{k+1}^{(j)} or non-finite shifted update"
            trigger_iter = k
            break

        # Commit step
        X_s = X_next_all
        Z = Z_next_all
        Delta = Delta_next_all
        P_hat = P_hat_next_all

        # Check convergence across all shifts and columns via R_next @ Z[j]
        all_converged = True
        col_converged_all_shifts = np.ones(p, dtype=bool)
        for j in range(m):
            res_j = np.linalg.norm(R_next @ Z[j], axis=0)
            conv_j = res_j <= tol_sorted[j] * b_norms_safe
            col_converged_all_shifts &= conv_j
            if not np.all(conv_j):
                all_converged = False

        if all_converged:
            break

        # Early column convergence check: if a strict subset of columns converged
        # (or R_next has a near-zero column), deflate cleanly before next step blows up!
        col_norms_next = np.linalg.norm(R_next, axis=0)
        min_tol = float(np.min(tol_sorted))
        early_col_zero = np.any(col_norms_next <= min_tol * b_norms_safe) and not np.all(
            col_norms_next <= min_tol * b_norms_safe
        )
        if np.any(col_converged_all_shifts) or early_col_zero:
            fallback_triggered = True
            trigger_reason = "early column convergence detected; deflating converged columns"
            trigger_iter = k + 1
            break

        P = R_next + P @ beta
        R = R_next
        alpha_prev = alpha
        beta_prev = beta

    # Smooth fallback / deflation branch
    if fallback_triggered:
        # Verify which columns are already converged across ALL shifts using true residuals
        active_cols: List[int] = []
        for c in range(p):
            col_ok = True
            for j in range(m):
                r_true = B[:, c] - (A @ X_s[j, :, c] + s_sorted[j] * X_s[j, :, c])
                if float(np.linalg.norm(r_true)) > tol_sorted[j] * b_norms_safe[c]:
                    col_ok = False
                    break
            if not col_ok:
                active_cols.append(c)

        if len(active_cols) == 1:
            fallback_mode = "single_col_shifted_cg"
            c_rem = active_cols[0]
            X_rem, info_rem = shifted_cg_solve_v4(
                A, B[:, c_rem], s_sorted, weights=None, tols=tol_sorted, maxiter=maxiter
            )
            matvecs += info_rem["matvecs"]
            for j in range(m):
                X_s[j, :, c_rem] = X_rem[:, j]
        elif len(active_cols) >= 2:
            fallback_mode = "qr_bfbcg"
            B_act = B[:, active_cols]
            X_rem, info_rem = bfbcg_shifted_solve(
                A, B_act, s_sorted, tols=tol_sorted, maxiter=maxiter
            )
            matvecs += info_rem["matvecs"]
            for loc_i, c_rem in enumerate(active_cols):
                X_s[:, :, c_rem] = X_rem[:, :, loc_i]
        else:
            fallback_mode = "already_converged"

    # Unsort shifts back to original order
    X_out = np.empty_like(X_s)
    for idx_sorted, orig_j in enumerate(order):
        X_out[orig_j] = X_s[idx_sorted]

    return X_out, {
        "matvecs": matvecs,
        "fallback_triggered": fallback_triggered,
        "fallback_mode": fallback_mode,
        "trigger_reason": trigger_reason,
        "trigger_iter": trigger_iter,
        "max_kappa_alpha": max_kappa_alpha,
        "has_nan_or_inf": bool(not np.all(np.isfinite(X_out))),
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# End-to-End v4.1 Pipeline
# ---------------------------------------------------------------------------

def real_shift_heat_eval_v4(
    A: csr_matrix | LinearOperator,
    u: np.ndarray,
    t: float = 1.0,
    delta_eval: float = 1e-4,
    m_candidates: Sequence[int] = (6, 7, 8, 9, 10, 11, 12),
    s_floor: float = 0.15,
    poincare_lower_bound: float = 0.0,
    adaptive_tol: bool = True,
    fixed_rtol: float = 1e-10,
    maxiter: int = 2000,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Full end-to-end v4.1 evaluation of exp(-t * A) u."""
    t_total = time.perf_counter()
    spec = estimate_spectral_bounds(
        A, k_lanczos=20, safety_factor=1.05, poincare_lower_bound=poincare_lower_bound
    )
    pole_res = select_poles_convex_hull_elasticity(
        lmin_hat=spec["lmin_hat"],
        lmax_hat=spec["lmax_hat"],
        delta_eval=delta_eval,
        t=t,
        m_candidates=m_candidates,
        s_floor=s_floor,
    )
    sel = pole_res["selected"]
    shifts = sel["shifts"]
    weights = sel["weights"]

    u_norm = float(np.linalg.norm(u))
    if adaptive_tol:
        tols = compute_shift_adaptive_tols(
            shifts, weights, delta_eval=delta_eval, lmin_bound=spec["lmin_hat"], u_norm=u_norm
        )
    else:
        tols = np.full(len(shifts), fixed_rtol, dtype=np.float64)

    y, solve_info = shifted_cg_solve_v4(
        A, u, shifts, weights=weights, tols=tols, maxiter=maxiter
    )

    return y, {
        "spec": spec,
        "pole_selection": {
            "m": sel["m"],
            "s_min": sel["s_min"],
            "s_max": sel["s_max"],
            "min_log_gap": sel["min_log_gap"],
            "linf_err": sel["linf_err"],
            "elapsed_s": pole_res["elapsed_s"],
        },
        "tols": tols.tolist(),
        "solve": solve_info,
        "total_elapsed_s": time.perf_counter() - t_total,
    }
