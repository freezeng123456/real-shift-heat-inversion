"""v7 Iteration 4: Fixed Complex WT-07 (h_wt = 6.0 / N_tot) + GMRES info==0 check +
Matched-Accuracy Comparison INCLUDING Preconditioner Setup Time (P = 1, 4, 16, 32 probes).
"""

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import linprog
from scipy.special import expit

warnings.filterwarnings("ignore", category=RuntimeWarning)


def build_high_contrast_2d(nx=60, contrast=1e6, aniso=50.0, seed=42):
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((nx, nx))
    for _ in range(3):
        raw = 0.25 * (
            np.roll(raw, 1, 0) + np.roll(raw, -1, 0)
            + np.roll(raw, 1, 1) + np.roll(raw, -1, 1)
        )
    normed = (raw - raw.min()) / max(raw.max() - raw.min(), 1e-12)
    kappa = np.exp(normed * math.log(contrast))
    kappa[nx // 4:nx // 2, nx // 4:nx // 2] = contrast
    kappa[nx // 2:3 * nx // 4, nx // 2:3 * nx // 4] = 1.0

    N = nx * nx
    h2 = 1.0 / ((nx + 1) ** 2)
    kx_e = 2.0 * kappa[:, :-1] * kappa[:, 1:] / (kappa[:, :-1] + kappa[:, 1:]) * aniso
    ky_n = 2.0 * kappa[:-1, :] * kappa[1:, :] / (kappa[:-1, :] + kappa[1:, :])
    diag = np.zeros((nx, nx))
    rows, cols, vals = [], [], []

    i_e, j_e = np.meshgrid(np.arange(nx), np.arange(nx - 1), indexing="ij")
    u_e, v_e = (i_e * nx + j_e).ravel(), (i_e * nx + (j_e + 1)).ravel()
    w_e = (kx_e / h2).ravel()
    rows.extend([u_e, v_e]); cols.extend([v_e, u_e]); vals.extend([-w_e, -w_e])
    np.add.at(diag.ravel(), u_e, w_e); np.add.at(diag.ravel(), v_e, w_e)

    i_n, j_n = np.meshgrid(np.arange(nx - 1), np.arange(nx), indexing="ij")
    u_n, v_n = (i_n * nx + j_n).ravel(), ((i_n + 1) * nx + j_n).ravel()
    w_n = (ky_n / h2).ravel()
    rows.extend([u_n, v_n]); cols.extend([v_n, u_n]); vals.extend([-w_n, -w_n])
    np.add.at(diag.ravel(), u_n, w_n); np.add.at(diag.ravel(), v_n, w_n)

    diag[:, 0] += (kappa[:, 0] * aniso) / h2
    diag[:, -1] += (kappa[:, -1] * aniso) / h2
    diag[0, :] += kappa[0, :] / h2
    diag[-1, :] += kappa[-1, :] / h2

    d_idx = np.arange(N)
    rows.append(d_idx); cols.append(d_idx); vals.append(diag.ravel())
    A = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    )
    scale = 100.0 / float(np.median(diag))
    return (A * scale).tocsc()


def make_smooth_vector(nx, rng):
    x = np.linspace(0.0, 1.0, nx)
    X, Y = np.meshgrid(x, x, indexing="ij")
    v = np.zeros((nx, nx))
    for kx in range(1, 4):
        for ky in range(1, 4):
            v += rng.standard_normal() * np.sin(kx * math.pi * X) * np.sin(ky * math.pi * Y) / (kx + ky)
    v = v.ravel()
    return v / np.linalg.norm(v)


def exact_quadform_reference(lu_exact, u, T=1.0, s0=1.0, m_steps=45):
    u = u / np.linalg.norm(u)
    N = len(u)
    Q = np.zeros((N, m_steps + 1))
    alphas, betas = np.zeros(m_steps), np.zeros(m_steps)
    Q[:, 0] = u
    prev = None
    for k in range(m_steps):
        w = lu_exact.solve(Q[:, k])
        if k > 0:
            w -= betas[k - 1] * Q[:, k - 1]
        a = float(np.dot(Q[:, k], w))
        alphas[k] = a
        w -= a * Q[:, k]
        for _ in range(2):
            w -= Q[:, :k + 1] @ (Q[:, :k + 1].T @ w)
        b = float(np.linalg.norm(w))
        betas[k] = b
        if (k + 1) >= 15 and ((k + 1) % 5 == 0 or b < 1e-14 or k == m_steps - 1):
            evals_inv, evecs = eigh_tridiagonal(alphas[:k + 1], betas[:k])
            lams = np.maximum(1.0 / np.maximum(evals_inv, 1e-300) - s0, 0.0)
            val = float(np.sum((evecs[0, :] ** 2) * np.exp(-T * lams)))
            if prev is not None and abs(val - prev) <= 1e-13 * max(1e-15, abs(val)):
                return val
            prev = val
        if b < 1e-14:
            return prev
        Q[:, k + 1] = w / b
    return prev


def _lp_weighted(d_vec, U, V):
    F = np.exp(-np.exp(V))
    A = expit(U[None, :] - V[:, None])
    X = np.c_[np.ones(len(V)), A, -A]
    d_arr = np.broadcast_to(d_vec, len(U)).astype(float)
    cost = np.r_[0.0, d_arr, d_arr, 1.0]
    d_min = max(float(np.min(d_arr)), 1e-14)
    scale = float(np.clip(1e-5 / d_min, 1.0, 1e4))
    for method in ("highs-ds", "highs-ipm"):
        sol = linprog(
            cost * scale,
            A_ub=np.c_[np.r_[X, -X], -np.ones(2 * len(V))],
            b_ub=np.r_[F, -F],
            bounds=[(None, None)] + [(0.0, None)] * (len(cost) - 1),
            method=method,
            options={"primal_feasibility_tolerance": 1e-10,
                     "dual_feasibility_tolerance": 1e-10},
        )
        if sol.success:
            break
    if not sol.success:
        return None
    w = sol.x[1:len(U) + 1] - sol.x[len(U) + 1:-1]
    iw = np.flatnonzero(np.abs(w) > 1e-12)
    return U[iw], w[iw], float(sol.x[0]), float(sol.x[-1])


def eval_bias_fast(a, u, w):
    v = np.linspace(-25.0, 22.0, 12001)
    res = np.abs(np.exp(-np.exp(v)) - a - expit(u[None, :] - v[:, None]) @ w)
    e0, einf = abs(1.0 - a - float(np.sum(w))), abs(a)
    idx = int(np.argmax(res))
    val = float(res[idx])
    if e0 >= val and e0 >= einf:
        return e0, -math.inf
    if einf >= val:
        return einf, math.inf
    return val, float(v[idx])


def design_fixed_minimax(delta=1e-5):
    U = np.linspace(-7.0, 12.0, 153)
    V = np.r_[-np.inf, np.linspace(-18.0, 18.0, 261), np.inf]
    best = dict(risk=1.0)
    for _ in range(8):
        raw = _lp_weighted(delta, U, V)
        if raw is None or len(raw[0]) == 0:
            break
        u, w, a, _ = raw
        cut = np.flatnonzero((np.sign(w[1:]) != np.sign(w[:-1])) | (np.diff(u) > 0.35)) + 1
        parts = np.split(np.arange(len(u)), cut)
        u_m = np.array([u[p[0]] if len(p) == 1 else np.average(u[p], weights=w[p]) for p in parts])
        w_m = np.array([w[p].sum() for p in parts])
        bias, wv = eval_bias_fast(a, u_m, w_m)
        if math.isfinite(wv):
            V = np.unique(np.r_[V, wv])
        risk = bias + delta * float(np.sum(np.abs(w_m)))
        if risk < best["risk"]:
            best = dict(a=a, u=u_m, s=np.exp(u_m), w=w_m, eps=np.full(len(u_m), delta),
                        bias=bias, risk=risk, m=len(u_m))
        U = u_m
    return best


def design_matched_vp_from_fixed(fix_rule, c_cost):
    w = fix_rule["w"]
    abs_w = np.abs(w)
    c = np.asarray(c_cost, dtype=float)
    noise_budget = float(np.sum(abs_w * fix_rule["eps"]))
    eps_vp = noise_budget * c / (np.maximum(abs_w, 1e-300) * float(np.sum(c)))
    eps_vp = np.minimum(eps_vp, 0.25)
    eps_vp *= noise_budget / float(np.sum(abs_w * eps_vp))
    return dict(
        a=fix_rule["a"], s=fix_rule["s"], w=w, eps=eps_vp,
        bias=fix_rule["bias"], risk=fix_rule["bias"] + float(np.sum(abs_w * eps_vp)),
        m=fix_rule["m"],
    )


def prebuild_real_shift_ilus(A, shifts, drop_tol=1e-2, fill_factor=5):
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")
    t0 = time.perf_counter()
    mats, ops = [], []
    for s in shifts:
        M = (A + float(s) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=drop_tol, fill_factor=fill_factor)
        mats.append(M)
        ops.append(spla.LinearOperator((N, N), matvec=ilu.solve))
    return mats, ops, (time.perf_counter() - t0) * 1000.0


def eval_real_shift_rule(mats, ops, rule, u):
    t0 = time.perf_counter()
    N = len(u)
    ys, mv_tot, post_noise, nonconv = [], 0, 0.0, 0
    for M, M_op, sj, ej, wj in zip(mats, ops, rule["s"], rule["eps"], rule["w"]):
        tol_r = max(1e-13, min(0.5, math.sqrt(float(ej))))
        mv = [0]
        def mvc(v, M_loc=M):
            mv[0] += 1
            return M_loc @ v
        A_op = spla.LinearOperator((N, N), matvec=mvc)
        x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
        if info != 0:
            nonconv += 1
        r = u - M @ x
        mv[0] += 1
        rnrm = float(np.linalg.norm(r))
        mv_tot += mv[0]
        yj = float(sj * (np.dot(u, x) + np.dot(x, r)))
        ys.append(yj)
        post_noise += abs(float(wj)) * (rnrm ** 2)
    val = float(rule["a"] + np.dot(rule["w"], ys))
    cert = float(rule["bias"] + post_noise)
    return val, cert, mv_tot, (time.perf_counter() - t0) * 1000.0, nonconv


def si_lanczos_with_precond(M_si, M_si_op, u, T=1.0, s0=1.0, k_steps=10, inner_rtol=1e-4):
    t0 = time.perf_counter()
    N = len(u)
    mv = [0]
    def mvc(v):
        mv[0] += 1
        return M_si @ v
    A_op = spla.LinearOperator((N, N), matvec=mvc)
    Q = np.zeros((N, k_steps + 1))
    alphas, betas = np.zeros(k_steps), np.zeros(k_steps)
    Q[:, 0] = u
    actual, nonconv = 0, 0
    for k in range(k_steps):
        w, info = spla.gmres(A_op, Q[:, k], M=M_si_op, rtol=inner_rtol, atol=0.0,
                             restart=30, maxiter=200)
        if info != 0:
            nonconv += 1
        actual += 1
        if k > 0:
            w -= betas[k - 1] * Q[:, k - 1]
        a = float(np.dot(Q[:, k], w))
        alphas[k] = a
        w -= a * Q[:, k]
        w -= Q[:, :k + 1] @ (Q[:, :k + 1].T @ w)
        b = float(np.linalg.norm(w))
        betas[k] = b
        if b < 1e-14:
            break
        Q[:, k + 1] = w / b
    evals_inv, evecs = eigh_tridiagonal(alphas[:actual], betas[:actual - 1])
    lams = np.maximum(1.0 / np.maximum(evals_inv, 1e-300) - s0, 0.0)
    val = float(np.sum((evecs[0, :] ** 2) * np.exp(-T * lams)))
    return val, mv[0], (time.perf_counter() - t0) * 1000.0, nonconv


def prebuild_wt_complex_ilus_FIXED(A, T=1.0, N_nodes=6, drop_tol=1e-2, fill_factor=5):
    """FIXED Weideman-Trefethen (2007) parabolic contour: h_wt = 6.0 / N_tot = 3.0 / N_nodes."""
    N = A.shape[0]
    N_tot = 2 * N_nodes
    mu_wt = 0.1309 * N_tot / T
    h_wt = 6.0 / N_tot  # FIXED! (was 3.0 / N_tot in Iter 3)
    u_pts = (np.arange(N_nodes) + 0.5) * h_wt
    z_pts = mu_wt * (1.0 - u_pts ** 2 + 2.0j * u_pts)
    dz_pts = mu_wt * (-2.0 * u_pts + 2.0j)
    I_sp = sp.eye(N, format="csc", dtype=np.complex128)
    A_c = A.astype(np.complex128)
    t0 = time.perf_counter()
    mats, ops = [], []
    for z in z_pts:
        M_c = (A_c + z * I_sp).tocsc()
        ilu = spla.spilu(M_c, drop_tol=drop_tol, fill_factor=fill_factor)
        mats.append(M_c)
        ops.append(spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128))
    return z_pts, dz_pts, h_wt, mats, ops, (time.perf_counter() - t0) * 1000.0


def eval_wt_complex(z_pts, dz_pts, h_wt, mats, ops, u, T=1.0, rtol=1e-4):
    t0 = time.perf_counter()
    N = len(u)
    uc = u.astype(np.complex128)
    mv_tot, acc, nonconv = 0, 0.0 + 0.0j, 0
    for z, dz, M_c, M_op in zip(z_pts, dz_pts, mats, ops):
        mv = [0]
        def mvc(v, M_loc=M_c):
            mv[0] += 1
            return M_loc @ v
        A_op = spla.LinearOperator((N, N), matvec=mvc, dtype=np.complex128)
        x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
        if info != 0:
            nonconv += 1
        mv_tot += mv[0]
        acc += np.exp(z * T) * np.vdot(uc, x) * dz
    val = float(np.real((h_wt / (math.pi * 1j)) * acc))
    return val, mv_tot, (time.perf_counter() - t0) * 1000.0, nonconv


def summarize(records, ilu_ms):
    abs_e = np.array([r["abs_err"] for r in records])
    rel_e = np.array([r["rel_err"] for r in records])
    mvs = np.array([r["mv"] for r in records])
    mss = np.array([r["ms"] for r in records])
    nonconv = int(sum(r["nonconv"] for r in records))
    ms_solve = float(mss.mean())
    out = dict(
        abs_mean=float(abs_e.mean()), abs_max=float(abs_e.max()),
        rel_mean=float(rel_e.mean()), rel_max=float(rel_e.max()),
        mv_mean=float(mvs.mean()),
        ilu_ms=float(ilu_ms),
        solve_ms=ms_solve,
        total_1probe_ms=float(ilu_ms + ms_solve),
        total_4probe_per_vec_ms=float(ilu_ms / 4.0 + ms_solve),
        total_16probe_per_vec_ms=float(ilu_ms / 16.0 + ms_solve),
        total_32probe_per_vec_ms=float(ilu_ms / 32.0 + ms_solve),
        nonconv_solves=nonconv,
    )
    if "cert" in records[0]:
        certs = np.array([r["cert"] for r in records])
        refs = np.array([r["ref"] for r in records])
        out["cert_rel_mean"] = float((certs / np.maximum(refs, 1e-15)).mean())
        out["cert_valid_rate"] = float(np.mean(abs_e <= certs + 1e-15))
    return out


def run_iter4():
    nx = 60
    A = build_high_contrast_2d(nx=nx, contrast=1e6, aniso=50.0, seed=42)
    N = A.shape[0]
    lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
    print(f"2D Stiff 60x60: N={N}, nnz={A.nnz}, Gershgorin lam_max={lam_max_g:.2e}")

    s0 = 1.0
    M_si = (A + s0 * sp.eye(N, format="csc")).tocsc()
    lu_exact = spla.splu(M_si)

    # Prebuild ILUs & record setup times
    t0 = time.perf_counter()
    ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
    si_ilu_ms = (time.perf_counter() - t0) * 1000.0
    M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)

    fix_hi = design_fixed_minimax(delta=1e-5)
    vp_hi = design_matched_vp_from_fixed(fix_hi, np.sqrt(1.0 + lam_max_g / (fix_hi["s"] + 1.0)))
    mats_hi, ops_hi, hi_ilu_ms = prebuild_real_shift_ilus(A, fix_hi["s"])

    fix_lo = design_fixed_minimax(delta=2e-4)
    vp_lo = design_matched_vp_from_fixed(fix_lo, np.sqrt(1.0 + lam_max_g / (fix_lo["s"] + 1.0)))
    mats_lo, ops_lo, lo_ilu_ms = prebuild_real_shift_ilus(A, fix_lo["s"])

    wt_cfgs = {}
    for N_nodes in (4, 6, 8):
        wt_cfgs[N_nodes] = prebuild_wt_complex_ilus_FIXED(A, T=1.0, N_nodes=N_nodes)

    print(
        f"ILU setup (ms): SI(1x)={si_ilu_ms:.1f} | Real-Hi(18x)={hi_ilu_ms:.1f} | "
        f"Real-Lo(11x)={lo_ilu_ms:.1f} | WT-4(4x)={wt_cfgs[4][5]:.1f} | "
        f"WT-6(6x)={wt_cfgs[6][5]:.1f} | WT-8(8x)={wt_cfgs[8][5]:.1f}"
    )

    rng = np.random.default_rng(2026)
    n_seeds = 10
    results = {"meta": dict(N=N, nnz=A.nnz, lam_max_g=lam_max_g, n_seeds=n_seeds), "vectors": {}}

    for vtype in ("smooth_lowfreq", "white_noise"):
        vecs, refs = [], []
        for _ in range(n_seeds):
            u = make_smooth_vector(nx, rng) if vtype == "smooth_lowfreq" else rng.standard_normal(N)
            u = u / np.linalg.norm(u)
            vecs.append(u)
            refs.append(exact_quadform_reference(lu_exact, u, T=1.0, s0=s0))

        buckets = {}
        ilu_map = {}

        def add(name, rec, ilu_ms):
            buckets.setdefault(name, []).append(rec)
            ilu_map[name] = ilu_ms

        for u, ref in zip(vecs, refs):
            # Real-shift Regime I & II
            for nm, mats, ops, rule, ims in (
                ("fixed_hi_var", mats_hi, ops_hi, fix_hi, hi_ilu_ms),
                ("vp_hi_var", mats_hi, ops_hi, vp_hi, hi_ilu_ms),
                ("fixed_lo_var", mats_lo, ops_lo, fix_lo, lo_ilu_ms),
                ("vp_lo_var", mats_lo, ops_lo, vp_lo, lo_ilu_ms),
            ):
                val, cert, mv, ms, nc = eval_real_shift_rule(mats, ops, rule, u)
                add(nm, dict(abs_err=abs(val - ref), rel_err=abs(val - ref) / ref,
                             cert=cert, ref=ref, mv=mv, ms=ms, nonconv=nc), ims)

            # SI-Lanczos sweep
            for nm, k_si, rt_si in (
                ("si_k8_rt1e3", 8, 1e-3), ("si_k12_rt1e4", 12, 1e-4),
                ("si_k8_rt2e2", 8, 2e-2), ("si_k8_rt5e2", 8, 5e-2),
            ):
                val, mv, ms, nc = si_lanczos_with_precond(M_si, M_si_op, u, k_steps=k_si, inner_rtol=rt_si)
                add(nm, dict(abs_err=abs(val - ref), rel_err=abs(val - ref) / ref,
                             mv=mv, ms=ms, nonconv=nc), si_ilu_ms)

            # FIXED Complex WT-07 matched-accuracy sweep (N_nodes in {4, 6, 8}, rtol in {1e-2, 1e-3, 1e-4})
            for N_nodes, rtol in ((4, 1e-3), (4, 1e-2), (6, 1e-4), (6, 1e-3), (6, 1e-2), (8, 1e-4), (8, 1e-3)):
                z_p, dz_p, h_w, m_w, o_w, ims = wt_cfgs[N_nodes]
                val, mv, ms, nc = eval_wt_complex(z_p, dz_p, h_w, m_w, o_w, u, rtol=rtol)
                nm = f"wt_N{N_nodes}_rt{rtol:.0e}"
                add(nm, dict(abs_err=abs(val - ref), rel_err=abs(val - ref) / ref,
                             mv=mv, ms=ms, nonconv=nc), ims)

        results["vectors"][vtype] = {nm: summarize(recs, ilu_map[nm]) for nm, recs in buckets.items()}
        print(f"\n=== {vtype} (10 seeds, ref mean={np.mean(refs):.4e}) ===")
        print(f"{'Method':16s} | {'rel_mean':>9s} | {'mv':>6s} | {'ILU':>5s} | {'1-vec':>6s} | {'16-p/v':>6s} | {'32-p/v':>6s} | {'nc':>2s}")
        for nm, s in results["vectors"][vtype].items():
            print(
                f"{nm:16s} | {s['rel_mean']:9.3e} | {s['mv_mean']:6.1f} | {s['ilu_ms']:5.1f} | "
                f"{s['total_1probe_ms']:6.1f} | {s['total_16probe_per_vec_ms']:6.1f} | "
                f"{s['total_32probe_per_vec_ms']:6.1f} | {s['nonconv_solves']:2d}"
            )

    out = Path("/working_dir/c_5bdd29b886e937de/v7_iter4_results.json")
    out.write_text(json.dumps(results, indent=2))
    print("\nSaved Iteration 4 results to", out)


if __name__ == "__main__":
    run_iter4()
