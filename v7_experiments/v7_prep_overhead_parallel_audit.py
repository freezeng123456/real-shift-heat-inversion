"""Independent Red-Team Full-Preparation-Overhead Parallel Timing Auditor (Audit #18)
for `real-shift-heat-inversion`.

HARD RULE: Read-only on all prior files in `/working_dir/c_5bdd29b886e937de/`.
Writes ONLY to:
  - /working_dir/c_5bdd29b886e937de/v7_prep_overhead_parallel_audit.py
  - /working_dir/c_5bdd29b886e937de/v7_prep_overhead_parallel_results.json

Protocol:
  - Strictly pins OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1 before NumPy/SciPy import.
  - Starts EVERY timed call from raw `A_csr` and raw `V` with:
      * ZERO precomputed `A_csc`
      * ZERO precomputed `lmax`
      * ZERO precomputed schedule / minimax LP / poles / tolerances
      * ZERO precomputed `spilu`
  - Tests 8 representative strict-iso-error cases across all 5 operators
    (D1, U1, U2, U3, unseen U4) and both tiers (lo m=11, hi m=18):
      lo: D1|lowfreq|K=8, U1|white_noise|K=32, U2|lowfreq|K=8,
          U2|white_noise|K=32, U3|white_noise|K=8, U4|lowfreq|K=32
      hi: U1|lowfreq|K=8, U2|lowfreq|K=8
  - 3 interleaved rotated repeats per case across all 4 methods
    (vp, fix_iso_cert, wt, si) and all 3 execution modes:
      * P1_full_prep      : 100% algorithmic prep + solves + agg + cert (serial)
      * P2_warm_full_prep : warm Pool(2) + 100% algorithmic prep + solves + agg + cert
      * P2_cold_full_prep : 100% algorithmic prep + Pool(2) fork/join + solves + agg + cert
  - Logs exact phase breakdown (prep_minimax_lp, prep_matrix_scalar, prep_scalar,
    prep_pool, prep_factor, solve_iter, post_agg_cert), OS rusage CPU time,
    eff_cores, loadavg, nc==0, strict iso-error, and cert_ok_rate==1.00.
  - Reports BOTH:
      (A) Strict Cold-LP Full-Prep (live unbroken timer including minimax LP)
      (B) Tabulated-Quadrature Full-Prep (subtracting matrix-independent minimax LP
          while retaining 100% of per-matrix prep, tocsc, lmax, KKT-VP, spilu,
          and Pool(2) fork/join).
"""

import os
import sys

# Strictly pin all BLAS/OpenMP threads to 1 BEFORE importing NumPy/SciPy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import multiprocessing as mp
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import eigh_tridiagonal

BASE_DIR = Path("/working_dir/c_5bdd29b886e937de")
sys.path.insert(0, str(BASE_DIR))

from v7_iter4_bench import (
    design_fixed_minimax,
    design_matched_vp_from_fixed,
    exact_quadform_reference,
)
from v7_cross_op_iso_e2e_audit import (
    ILU_DROP_TOL,
    ILU_FILL_FACTOR,
    blind_alt_buckets,
    build_op,
    make_probes,
    split_probes,
    wt_nodes,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Fork-inherited read-only state: ONLY raw A_csr and raw V (ZERO precomputed CSC, lmax, rules, ILUs)
_SHARED = {}


def _noop(x):
    return x


def _rusage_self_s():
    rs = resource.getrusage(resource.RUSAGE_SELF)
    return float(rs.ru_utime + rs.ru_stime)


def _rusage_self_and_children_s():
    rs = resource.getrusage(resource.RUSAGE_SELF)
    rc = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float((rs.ru_utime + rs.ru_stime) + (rc.ru_utime + rc.ru_stime))


def read_cgroup_quota():
    for p in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            txt = Path(p).read_text().strip()
            if txt:
                return f"{p}: {txt}"
        except OSError:
            pass
    return "unavailable"


# ---------------------------------------------------------------------------
# Worker Functions: Start from raw A_csr & V, perform CSC prep + shifted matrix
# + spilu + GMRES/Krylov + post/cert INSIDE the timer with phase timestamps.
# ---------------------------------------------------------------------------

def _w_real_shift_full(args):
    t0 = time.perf_counter()
    ru0 = _rusage_self_s()
    shifts_sub, w_sub, tols_sub, K = args

    # Raw CSR -> CSC conversion INSIDE timed worker
    t_csc0 = time.perf_counter()
    A_csc = _SHARED["A_csr"].tocsc()
    t_csc_ms = (time.perf_counter() - t_csc0) * 1000.0

    V = _SHARED["V"][:K]
    N = A_csc.shape[0]
    I_sp = sp.eye(N, format="csc")
    acc_wy = np.zeros(K, dtype=np.float64)
    post_noise = np.zeros(K, dtype=np.float64)
    nc = 0

    t_factor_ms = 0.0
    t_solve_ms = 0.0
    t_post_ms = 0.0

    for sj, wj, tol_r in zip(shifts_sub, w_sub, tols_sub):
        tf0 = time.perf_counter()
        M = (A_csc + float(sj) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
        A_op = spla.LinearOperator((N, N), matvec=M.dot)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
        t_factor_ms += (time.perf_counter() - tf0) * 1000.0

        aw = abs(float(wj))
        for k in range(K):
            u = V[k]
            ts0 = time.perf_counter()
            x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
            t_solve_ms += (time.perf_counter() - ts0) * 1000.0
            if info != 0:
                nc += 1
            tp0 = time.perf_counter()
            r = u - M @ x
            acc_wy[k] += wj * float(sj * (np.dot(u, x) + np.dot(x, r)))
            post_noise[k] += aw * float(np.dot(r, r))
            t_post_ms += (time.perf_counter() - tp0) * 1000.0

    w_cpu_ms = (_rusage_self_s() - ru0) * 1000.0
    w_wall_ms = (time.perf_counter() - t0) * 1000.0
    return (
        acc_wy,
        post_noise,
        nc,
        w_cpu_ms,
        w_wall_ms,
        dict(tocsc_ms=t_csc_ms, factor_ms=t_factor_ms, solve_ms=t_solve_ms, post_ms=t_post_ms),
    )


def _w_wt_shift_full(args):
    t0 = time.perf_counter()
    ru0 = _rusage_self_s()
    z_sub, dz_sub, rtol, K, T = args

    # Raw CSR -> complex CSC conversion INSIDE timed worker
    t_csc0 = time.perf_counter()
    A_c = _SHARED["A_csr"].tocsc().astype(np.complex128)
    t_csc_ms = (time.perf_counter() - t_csc0) * 1000.0

    V = _SHARED["V"][:K]
    N = A_c.shape[0]
    I_c = sp.eye(N, format="csc", dtype=np.complex128)
    acc = np.zeros(K, dtype=np.complex128)
    nc = 0

    t_factor_ms = 0.0
    t_solve_ms = 0.0
    t_post_ms = 0.0

    for z, dz in zip(z_sub, dz_sub):
        tf0 = time.perf_counter()
        M_c = (A_c + complex(z) * I_c).tocsc()
        ilu = spla.spilu(M_c, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
        A_op = spla.LinearOperator((N, N), matvec=M_c.dot, dtype=np.complex128)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128)
        ez_dz = np.exp(z * T) * dz
        t_factor_ms += (time.perf_counter() - tf0) * 1000.0

        for k in range(K):
            uc = V[k].astype(np.complex128)
            ts0 = time.perf_counter()
            x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
            t_solve_ms += (time.perf_counter() - ts0) * 1000.0
            if info != 0:
                nc += 1
            tp0 = time.perf_counter()
            acc[k] += ez_dz * np.vdot(uc, x)
            t_post_ms += (time.perf_counter() - tp0) * 1000.0

    w_cpu_ms = (_rusage_self_s() - ru0) * 1000.0
    w_wall_ms = (time.perf_counter() - t0) * 1000.0
    return (
        acc,
        nc,
        w_cpu_ms,
        w_wall_ms,
        dict(tocsc_ms=t_csc_ms, factor_ms=t_factor_ms, solve_ms=t_solve_ms, post_ms=t_post_ms),
    )


def _si_core_timed(M_si, M_op, u, k_steps, rtol, T=1.0, s0=1.0):
    N = len(u)
    A_op = spla.LinearOperator((N, N), matvec=M_si.dot)
    Q = np.zeros((N, k_steps + 1))
    alphas = np.zeros(k_steps)
    betas = np.zeros(k_steps)
    Q[:, 0] = u
    actual, nc = 0, 0
    ts0 = time.perf_counter()
    for k in range(k_steps):
        w, info = spla.gmres(A_op, Q[:, k], M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
        if info != 0:
            nc += 1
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
    solve_ms = (time.perf_counter() - ts0) * 1000.0

    tp0 = time.perf_counter()
    if actual == 1:
        evals_inv, evecs = np.array([alphas[0]]), np.array([[1.0]])
    else:
        evals_inv, evecs = eigh_tridiagonal(alphas[:actual], betas[:actual - 1])
    lams = np.maximum(1.0 / np.maximum(evals_inv, 1e-300) - s0, 0.0)
    val = float(np.sum((evecs[0, :] ** 2) * np.exp(-T * lams)))
    post_ms = (time.perf_counter() - tp0) * 1000.0
    return val, nc, solve_ms, post_ms


def _w_si_probe_full(args):
    t0 = time.perf_counter()
    ru0 = _rusage_self_s()
    k_steps, rtol, p0, p1 = args

    t_csc0 = time.perf_counter()
    A_csc = _SHARED["A_csr"].tocsc()
    t_csc_ms = (time.perf_counter() - t_csc0) * 1000.0

    V_sub = _SHARED["V"][p0:p1]
    K_sub = p1 - p0
    N = A_csc.shape[0]

    tf0 = time.perf_counter()
    M_si = (A_csc + sp.eye(N, format="csc")).tocsc()
    ilu = spla.spilu(M_si, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
    M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
    t_factor_ms = (time.perf_counter() - tf0) * 1000.0

    vals = np.empty(K_sub, dtype=np.float64)
    nc_tot = 0
    t_solve_ms = 0.0
    t_post_ms = 0.0
    for k in range(K_sub):
        v, nc, s_ms, p_ms = _si_core_timed(M_si, M_op, V_sub[k], k_steps, rtol)
        vals[k] = v
        nc_tot += nc
        t_solve_ms += s_ms
        t_post_ms += p_ms

    w_cpu_ms = (_rusage_self_s() - ru0) * 1000.0
    w_wall_ms = (time.perf_counter() - t0) * 1000.0
    return (
        p0,
        p1,
        vals,
        nc_tot,
        w_cpu_ms,
        w_wall_ms,
        dict(tocsc_ms=t_csc_ms, factor_ms=t_factor_ms, solve_ms=t_solve_ms, post_ms=t_post_ms),
    )


# ---------------------------------------------------------------------------
# Unbroken Zero-Precomputation Full-Prep Runners
# ---------------------------------------------------------------------------

def run_real_full_prep(A_csr, delta, mode, K, exec_mode, warm_pool=None, fork_ctx=None):
    t0 = time.perf_counter()
    ru_main0 = _rusage_self_s()
    ru_all0 = _rusage_self_and_children_s()

    # 1. Minimax LP schedule design (ZERO precomputation!)
    t_lp0 = time.perf_counter()
    fix_rule = design_fixed_minimax(delta=delta)
    t_lp_ms = (time.perf_counter() - t_lp0) * 1000.0

    # 2. Spectral bound + VP tolerance design + bucket split
    t_sc0 = time.perf_counter()
    if mode == "vp":
        lam_max_g = float(np.max(np.asarray(np.abs(A_csr).sum(axis=1)).ravel()))
        c_cost = np.sqrt(1.0 + lam_max_g / (fix_rule["s"] + 1.0))
        rule = design_matched_vp_from_fixed(fix_rule, c_cost)
    else:
        rule = fix_rule

    tols = [max(1e-13, min(0.5, math.sqrt(float(ej)))) for ej in rule["eps"]]
    shifts = [float(s) for s in rule["s"]]
    w = [float(x) for x in rule["w"]]
    a_val = float(rule["a"])
    bias_val = float(rule["bias"])

    if exec_mode == "P1_full_prep":
        t_mat_scalar_main_ms = (time.perf_counter() - t_sc0) * 1000.0
        acc_wy, post_noise, nc, w_cpu, w_wall, w_ph = _w_real_shift_full((shifts, w, tols, K))
        tp0 = time.perf_counter()
        vals = a_val + acc_wy
        certs = bias_val + post_noise
        t_main_post_ms = (time.perf_counter() - tp0) * 1000.0
        worker_cpu_ms = 0.0
        worker_walls = [float(w_wall)]
        w_phases = [w_ph]
        dispatch_wall_ms = float(w_wall)
    else:
        buckets = blind_alt_buckets(len(shifts), 2)
        tasks = [([shifts[j] for j in b], [w[j] for j in b], [tols[j] for j in b], K) for b in buckets if b]
        t_mat_scalar_main_ms = (time.perf_counter() - t_sc0) * 1000.0

        td0 = time.perf_counter()
        if exec_mode == "P2_warm_full_prep":
            parts = warm_pool.map(_w_real_shift_full, tasks)
        elif exec_mode == "P2_cold_full_prep":
            with fork_ctx.Pool(2) as cpool:
                parts = cpool.map(_w_real_shift_full, tasks)
        else:
            raise ValueError(exec_mode)
        dispatch_wall_ms = (time.perf_counter() - td0) * 1000.0

        tp0 = time.perf_counter()
        vals = a_val + np.sum([p[0] for p in parts], axis=0)
        certs = bias_val + np.sum([p[1] for p in parts], axis=0)
        nc = int(sum(p[2] for p in parts))
        t_main_post_ms = (time.perf_counter() - tp0) * 1000.0

        worker_cpu_ms = float(sum(p[3] for p in parts))
        worker_walls = [float(p[4]) for p in parts]
        w_phases = [p[5] for p in parts]

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (_rusage_self_s() - ru_main0) * 1000.0 + worker_cpu_ms
    reaped_cpu_ms = (
        (_rusage_self_and_children_s() - ru_all0) * 1000.0
        if exec_mode in ("P1_full_prep", "P2_cold_full_prep")
        else None
    )

    # Critical-path worker phase attribution (from bottleneck worker in P2, or sole worker in P1)
    b_idx = int(np.argmax(worker_walls))
    b_ph = w_phases[b_idx]
    prep_matrix_scalar_ms = t_mat_scalar_main_ms + b_ph["tocsc_ms"]
    prep_scalar_ms = t_lp_ms + prep_matrix_scalar_ms
    pool_ipc_ms = max(0.0, dispatch_wall_ms - worker_walls[b_idx])

    return dict(
        wall_ms=float(wall_ms),
        cpu_ms=float(total_cpu_ms),
        reaped_rusage_cpu_ms=(float(reaped_cpu_ms) if reaped_cpu_ms is not None else None),
        worker_walls=worker_walls,
        vals=vals,
        certs=certs,
        nc=int(nc),
        phases=dict(
            prep_minimax_lp_ms=float(t_lp_ms),
            prep_matrix_scalar_ms=float(prep_matrix_scalar_ms),
            prep_scalar_ms=float(prep_scalar_ms),
            prep_pool_ipc_ms=float(pool_ipc_ms),
            prep_factor_ms=float(b_ph["factor_ms"]),
            solve_iter_ms=float(b_ph["solve_ms"]),
            post_agg_cert_ms=float(b_ph["post_ms"] + t_main_post_ms),
            worker_sum_factor_ms=float(sum(p["factor_ms"] for p in w_phases)),
            worker_sum_solve_ms=float(sum(p["solve_ms"] for p in w_phases)),
            worker_sum_post_ms=float(sum(p["post_ms"] for p in w_phases) + t_main_post_ms),
        ),
    )


def run_wt_full_prep(N_nodes, rtol, K, exec_mode, warm_pool=None, fork_ctx=None, T=1.0):
    t0 = time.perf_counter()
    ru_main0 = _rusage_self_s()
    ru_all0 = _rusage_self_and_children_s()

    t_sc0 = time.perf_counter()
    z_pts, dz_pts, h_wt = wt_nodes(N_nodes, T=T)
    z_list = [complex(z) for z in z_pts]
    dz_list = [complex(dz) for dz in dz_pts]

    if exec_mode == "P1_full_prep":
        t_mat_scalar_main_ms = (time.perf_counter() - t_sc0) * 1000.0
        acc, nc, w_cpu, w_wall, w_ph = _w_wt_shift_full((z_list, dz_list, rtol, K, T))
        tp0 = time.perf_counter()
        vals = np.real((h_wt / (math.pi * 1j)) * acc)
        t_main_post_ms = (time.perf_counter() - tp0) * 1000.0
        worker_cpu_ms = 0.0
        worker_walls = [float(w_wall)]
        w_phases = [w_ph]
        dispatch_wall_ms = float(w_wall)
    else:
        buckets = blind_alt_buckets(N_nodes, 2)
        tasks = [([z_list[j] for j in b], [dz_list[j] for j in b], rtol, K, T) for b in buckets if b]
        t_mat_scalar_main_ms = (time.perf_counter() - t_sc0) * 1000.0

        td0 = time.perf_counter()
        if exec_mode == "P2_warm_full_prep":
            parts = warm_pool.map(_w_wt_shift_full, tasks)
        elif exec_mode == "P2_cold_full_prep":
            with fork_ctx.Pool(2) as cpool:
                parts = cpool.map(_w_wt_shift_full, tasks)
        else:
            raise ValueError(exec_mode)
        dispatch_wall_ms = (time.perf_counter() - td0) * 1000.0

        tp0 = time.perf_counter()
        vals = np.real((h_wt / (math.pi * 1j)) * np.sum([p[0] for p in parts], axis=0))
        nc = int(sum(p[1] for p in parts))
        t_main_post_ms = (time.perf_counter() - tp0) * 1000.0

        worker_cpu_ms = float(sum(p[2] for p in parts))
        worker_walls = [float(p[3]) for p in parts]
        w_phases = [p[4] for p in parts]

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (_rusage_self_s() - ru_main0) * 1000.0 + worker_cpu_ms
    reaped_cpu_ms = (
        (_rusage_self_and_children_s() - ru_all0) * 1000.0
        if exec_mode in ("P1_full_prep", "P2_cold_full_prep")
        else None
    )

    b_idx = int(np.argmax(worker_walls))
    b_ph = w_phases[b_idx]
    prep_matrix_scalar_ms = t_mat_scalar_main_ms + b_ph["tocsc_ms"]
    pool_ipc_ms = max(0.0, dispatch_wall_ms - worker_walls[b_idx])

    return dict(
        wall_ms=float(wall_ms),
        cpu_ms=float(total_cpu_ms),
        reaped_rusage_cpu_ms=(float(reaped_cpu_ms) if reaped_cpu_ms is not None else None),
        worker_walls=worker_walls,
        vals=vals,
        certs=None,
        nc=int(nc),
        phases=dict(
            prep_minimax_lp_ms=0.0,
            prep_matrix_scalar_ms=float(prep_matrix_scalar_ms),
            prep_scalar_ms=float(prep_matrix_scalar_ms),
            prep_pool_ipc_ms=float(pool_ipc_ms),
            prep_factor_ms=float(b_ph["factor_ms"]),
            solve_iter_ms=float(b_ph["solve_ms"]),
            post_agg_cert_ms=float(b_ph["post_ms"] + t_main_post_ms),
            worker_sum_factor_ms=float(sum(p["factor_ms"] for p in w_phases)),
            worker_sum_solve_ms=float(sum(p["solve_ms"] for p in w_phases)),
            worker_sum_post_ms=float(sum(p["post_ms"] for p in w_phases) + t_main_post_ms),
        ),
    )


def run_si_full_prep(k_steps, rtol, K, exec_mode, warm_pool=None, fork_ctx=None):
    t0 = time.perf_counter()
    ru_main0 = _rusage_self_s()
    ru_all0 = _rusage_self_and_children_s()

    t_sc0 = time.perf_counter()
    if exec_mode == "P1_full_prep" or K == 1:
        t_mat_scalar_main_ms = (time.perf_counter() - t_sc0) * 1000.0
        _, _, vals, nc, w_cpu, w_wall, w_ph = _w_si_probe_full((k_steps, rtol, 0, K))
        t_main_post_ms = 0.0
        worker_cpu_ms = 0.0
        worker_walls = [float(w_wall)]
        w_phases = [w_ph]
        dispatch_wall_ms = float(w_wall)
    else:
        chunks = split_probes(K, 2)
        tasks = [(k_steps, rtol, s, e) for s, e in chunks]
        t_mat_scalar_main_ms = (time.perf_counter() - t_sc0) * 1000.0

        td0 = time.perf_counter()
        if exec_mode == "P2_warm_full_prep":
            parts = warm_pool.map(_w_si_probe_full, tasks)
        elif exec_mode == "P2_cold_full_prep":
            with fork_ctx.Pool(2) as cpool:
                parts = cpool.map(_w_si_probe_full, tasks)
        else:
            raise ValueError(exec_mode)
        dispatch_wall_ms = (time.perf_counter() - td0) * 1000.0

        tp0 = time.perf_counter()
        vals = np.empty(K, dtype=np.float64)
        nc, worker_cpu_ms = 0, 0.0
        worker_walls = []
        w_phases = []
        for s, e, vs, c, cm, wm, ph in parts:
            vals[s:e] = vs
            nc += c
            worker_cpu_ms += cm
            worker_walls.append(float(wm))
            w_phases.append(ph)
        t_main_post_ms = (time.perf_counter() - tp0) * 1000.0

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (_rusage_self_s() - ru_main0) * 1000.0 + worker_cpu_ms
    reaped_cpu_ms = (
        (_rusage_self_and_children_s() - ru_all0) * 1000.0
        if (exec_mode in ("P1_full_prep", "P2_cold_full_prep") or K == 1)
        else None
    )

    b_idx = int(np.argmax(worker_walls))
    b_ph = w_phases[b_idx]
    prep_matrix_scalar_ms = t_mat_scalar_main_ms + b_ph["tocsc_ms"]
    pool_ipc_ms = max(0.0, dispatch_wall_ms - worker_walls[b_idx])

    return dict(
        wall_ms=float(wall_ms),
        cpu_ms=float(total_cpu_ms),
        reaped_rusage_cpu_ms=(float(reaped_cpu_ms) if reaped_cpu_ms is not None else None),
        worker_walls=worker_walls,
        vals=vals,
        certs=None,
        nc=int(nc),
        phases=dict(
            prep_minimax_lp_ms=0.0,
            prep_matrix_scalar_ms=float(prep_matrix_scalar_ms),
            prep_scalar_ms=float(prep_matrix_scalar_ms),
            prep_pool_ipc_ms=float(pool_ipc_ms),
            prep_factor_ms=float(b_ph["factor_ms"]),
            solve_iter_ms=float(b_ph["solve_ms"]),
            post_agg_cert_ms=float(b_ph["post_ms"] + t_main_post_ms),
            worker_sum_factor_ms=float(sum(p["factor_ms"] for p in w_phases)),
            worker_sum_solve_ms=float(sum(p["solve_ms"] for p in w_phases)),
            worker_sum_post_ms=float(sum(p["post_ms"] for p in w_phases) + t_main_post_ms),
        ),
    )


# ---------------------------------------------------------------------------
# Summary & Verdict Helpers
# ---------------------------------------------------------------------------

def summarize_mode(records):
    walls = [r["wall_ms"] for r in records]
    cpus = [r["cpu_ms"] for r in records]
    lp_ms = [r["phases"]["prep_minimax_lp_ms"] for r in records]
    walls_no_lp = [w - lp for w, lp in zip(walls, lp_ms)]
    cpus_no_lp = [c - lp for c, lp in zip(cpus, lp_ms)]

    q25_w, q50_w, q75_w = np.percentile(walls, [25, 50, 75])
    q25_c, q50_c, q75_c = np.percentile(cpus, [25, 50, 75])
    med_w = float(q50_w)
    med_c = float(q50_c)

    med_w_nolp = float(np.median(walls_no_lp))
    med_c_nolp = float(np.median(cpus_no_lp))

    reaped_vals = [r["reaped_rusage_cpu_ms"] for r in records if r["reaped_rusage_cpu_ms"] is not None]

    # Phase medians and % of total median wall_ms
    phase_keys = [
        "prep_minimax_lp_ms",
        "prep_matrix_scalar_ms",
        "prep_scalar_ms",
        "prep_pool_ipc_ms",
        "prep_factor_ms",
        "solve_iter_ms",
        "post_agg_cert_ms",
    ]
    phase_med = {}
    phase_pct = {}
    for pk in phase_keys:
        mv = float(np.median([r["phases"][pk] for r in records]))
        phase_med[pk] = mv
        phase_pct[pk.replace("_ms", "_pct")] = float(100.0 * mv / med_w) if med_w > 0 else 0.0

    out = dict(
        n_repeats=int(len(records)),
        median_ms=med_w,
        iqr_ms=float(q75_w - q25_w),
        cpu_median_ms=med_c,
        cpu_iqr_ms=float(q75_c - q25_c),
        eff_cores=float(med_c / med_w) if med_w > 0 else 0.0,
        tabulated_no_lp_median_ms=med_w_nolp,
        tabulated_no_lp_cpu_median_ms=med_c_nolp,
        tabulated_no_lp_eff_cores=float(med_c_nolp / med_w_nolp) if med_w_nolp > 0 else 0.0,
        phases_median_ms=phase_med,
        phases_pct_of_wall=phase_pct,
        all_wall_ms=[float(x) for x in walls],
        all_cpu_ms=[float(x) for x in cpus],
        all_wall_no_lp_ms=[float(x) for x in walls_no_lp],
        all_cpu_no_lp_ms=[float(x) for x in cpus_no_lp],
    )
    if reaped_vals:
        out["reaped_rusage_cpu_median_ms"] = float(np.median(reaped_vals))
        out["reaped_rusage_eff_cores"] = float(np.median(reaped_vals) / med_w) if med_w > 0 else 0.0
    return out


def paired_ratio(num_runs, den_runs):
    a = np.asarray(num_runs, dtype=float)
    b = np.asarray(den_runs, dtype=float)
    r = a / b
    q25, q50, q75 = np.percentile(r, [25, 50, 75])
    return dict(
        ratio_of_medians=float(np.median(a) / np.median(b)),
        paired_median=float(q50),
        paired_iqr=float(q75 - q25),
        paired_min=float(np.min(r)),
        paired_max=float(np.max(r)),
    )


def classify_verdict(wall_ratio, cpu_ratio, iso_ok, nc_comp, nc_vp):
    if nc_vp > 0 or nc_comp > 0:
        return "INVALID_NC"
    if not iso_ok:
        return "INVALID_ISO"
    if wall_ratio > 1.05 and cpu_ratio > 1.05:
        return "WIN"
    if wall_ratio < 0.95 or cpu_ratio < 0.95:
        return "LOSS"
    return "TIE"


# ---------------------------------------------------------------------------
# Forensic Line-Numbered Source-Code Timer-Boundary Table (Audits #14, #15, #16)
# ---------------------------------------------------------------------------

TIMER_BOUNDARY_AUDIT = {
    "Audit_14_v7_cross_op_iso_e2e_audit.py": {
        "timers": {
            "vp_fix": "run_e2e_real L317-L347",
            "wt": "run_e2e_wt L353-L372",
            "si": "run_e2e_si L378-L394 (K=1 blas2: run_si_mt_worker L417-L422)",
        },
        "steps": {
            "1_spectral_bound_lmax": {
                "vp": "INSIDE_TIMER (L321)",
                "fix_iso_cert": "N/A",
                "wt": "N/A",
                "si": "N/A",
            },
            "2_matrix_format_tocsc": {
                "vp": "OUTSIDE_TIMER (build_op L901 returns CSC; _SHARED['A'] L944)",
                "fix_iso_cert": "OUTSIDE_TIMER (build_op L901 returns CSC; _SHARED['A'] L944)",
                "wt": "OUTSIDE_TIMER for real CSC (L901/L944); INSIDE_TIMER for complex128 cast (L240)",
                "si": "OUTSIDE_TIMER (build_op L901 returns CSC; _SHARED['A'] L944)",
            },
            "3_schedule_quadrature_tol_design": {
                "vp": "HOISTED_SPLIT: minimax LP OUTSIDE_TIMER (L843 fr_lo=design_fixed_minimax ~595ms); KKT-VP c_cost/tols INSIDE_TIMER (L322-L327)",
                "fix_iso_cert": "HOISTED_SPLIT: minimax LP OUTSIDE_TIMER (L843 ~595ms); uniform tol extract INSIDE_TIMER (L327-L331)",
                "wt": "HOISTED_SPLIT: offline iso-error (N_nodes,rtol) calib OUTSIDE_TIMER (L933/L987); wt_nodes() INSIDE_TIMER (L356-L358)",
                "si": "OUTSIDE_TIMER for offline iso-error (k_steps,rtol) calib (L934/L993); runtime schedule N/A",
            },
            "4_worker_bucket_assignment": {
                "vp": "INSIDE_TIMER (L339 blind_alt_buckets)",
                "fix_iso_cert": "INSIDE_TIMER (L339 blind_alt_buckets)",
                "wt": "INSIDE_TIMER (L365 blind_alt_buckets)",
                "si": "INSIDE_TIMER (L385 split_probes for K>1; N/A for K=1)",
            },
            "5_shifted_matrix_construction": {
                "vp": "INSIDE_TIMER (L216, L221)",
                "fix_iso_cert": "INSIDE_TIMER (L216, L221)",
                "wt": "INSIDE_TIMER (L240, L243, L247)",
                "si": "INSIDE_TIMER (L300; L419 for K=1 blas2)",
            },
            "6_preconditioner_spilu": {
                "vp": "INSIDE_TIMER (L222)",
                "fix_iso_cert": "INSIDE_TIMER (L222)",
                "wt": "INSIDE_TIMER (L248)",
                "si": "INSIDE_TIMER (L301; L420 for K=1 blas2)",
            },
            "7_pool_fork_init_ipc_teardown": {
                "vp": "HOISTED_SPLIT: Pool(2) fork/warmup/join OUTSIDE_TIMER (L969-L970, warm-only); pool.map IPC INSIDE_TIMER (L341)",
                "fix_iso_cert": "HOISTED_SPLIT: Pool(2) fork/warmup/join OUTSIDE_TIMER (L969-L970, warm-only); pool.map IPC INSIDE_TIMER (L341)",
                "wt": "HOISTED_SPLIT: Pool(2) fork/warmup/join OUTSIDE_TIMER (L969-L970, warm-only); pool.map IPC INSIDE_TIMER (L367)",
                "si": "HOISTED_SPLIT: Pool(2) fork/warmup/join OUTSIDE_TIMER (L969-L970); K=1 blas2 subproc spawn/warmup OUTSIDE_TIMER (L412-L414, L437); pool.map IPC INSIDE_TIMER (L386)",
            },
            "8_aggregation_and_posterior_cert": {
                "vp": "INSIDE_TIMER (L231-L233, L335-L336, L342-L343)",
                "fix_iso_cert": "INSIDE_TIMER (L231-L233, L335-L336, L342-L343)",
                "wt": "INSIDE_TIMER for agg (L257, L362, L368); cert N/A",
                "si": "INSIDE_TIMER for Lanczos/agg (L288-L290, L390); cert N/A",
            },
        },
    },
    "Audit_15_v7_cross_case_real_parallel_audit.py": {
        "timers": {
            "vp_fix": "run_real L199-L238",
            "wt": "run_wt L253-L281",
            "si": "run_si L296-L323",
        },
        "steps": {
            "1_spectral_bound_lmax": {
                "vp": "INSIDE_TIMER (L204)",
                "fix_iso_cert": "N/A",
                "wt": "N/A",
                "si": "N/A",
            },
            "2_matrix_format_tocsc": {
                "vp": "OUTSIDE_TIMER (build_op L519 returns CSC; _SHARED['A'] L532)",
                "fix_iso_cert": "OUTSIDE_TIMER (build_op L519 returns CSC; _SHARED['A'] L532)",
                "wt": "OUTSIDE_TIMER for real CSC (L519/L532); INSIDE_TIMER for complex128 cast (L107)",
                "si": "OUTSIDE_TIMER (build_op L519 returns CSC; _SHARED['A'] L532)",
            },
            "3_schedule_quadrature_tol_design": {
                "vp": "HOISTED_SPLIT: minimax LP OUTSIDE_TIMER (L464 fr_lo=design_fixed_minimax ~595ms); KKT-VP c_cost/tols INSIDE_TIMER (L205-L210)",
                "fix_iso_cert": "HOISTED_SPLIT: minimax LP OUTSIDE_TIMER (L464 ~595ms); uniform tol extract INSIDE_TIMER (L210-L214)",
                "wt": "HOISTED_SPLIT: (N_nodes,rtol) loaded from Audit #14 OUTSIDE_TIMER (L515); wt_nodes() INSIDE_TIMER (L257-L259)",
                "si": "OUTSIDE_TIMER for (k_steps,rtol) loaded from Audit #14 (L516); runtime schedule N/A",
            },
            "4_worker_bucket_assignment": {
                "vp": "INSIDE_TIMER (L223 blind_alt_buckets)",
                "fix_iso_cert": "INSIDE_TIMER (L223 blind_alt_buckets)",
                "wt": "INSIDE_TIMER (L267 blind_alt_buckets)",
                "si": "INSIDE_TIMER (L305 split_probes for K>1; N/A for K=1)",
            },
            "5_shifted_matrix_construction": {
                "vp": "INSIDE_TIMER (L80, L85)",
                "fix_iso_cert": "INSIDE_TIMER (L80, L85)",
                "wt": "INSIDE_TIMER (L107, L110, L114)",
                "si": "INSIDE_TIMER (L170)",
            },
            "6_preconditioner_spilu": {
                "vp": "INSIDE_TIMER (L86)",
                "fix_iso_cert": "INSIDE_TIMER (L86)",
                "wt": "INSIDE_TIMER (L115)",
                "si": "INSIDE_TIMER (L171)",
            },
            "7_pool_fork_init_ipc_teardown": {
                "vp": "P2_warm: Pool OUTSIDE_TIMER (L553-L554), IPC INSIDE_TIMER (L226); P2_cold: Pool+IPC+join INSIDE_TIMER (L228-L229)",
                "fix_iso_cert": "P2_warm: Pool OUTSIDE_TIMER (L553-L554), IPC INSIDE_TIMER (L226); P2_cold: Pool+IPC+join INSIDE_TIMER (L228-L229)",
                "wt": "P2_warm: Pool OUTSIDE_TIMER (L553-L554), IPC INSIDE_TIMER (L270); P2_cold: Pool+IPC+join INSIDE_TIMER (L272-L273)",
                "si": "P2_warm: Pool OUTSIDE_TIMER (L553-L554), IPC INSIDE_TIMER (L308); P2_cold: Pool+IPC+join INSIDE_TIMER (L310-L311)",
            },
            "8_aggregation_and_posterior_cert": {
                "vp": "INSIDE_TIMER (L95-L97, L218-L219, L232-L233)",
                "fix_iso_cert": "INSIDE_TIMER (L95-L97, L218-L219, L232-L233)",
                "wt": "INSIDE_TIMER for agg (L124, L263, L276); cert N/A",
                "si": "INSIDE_TIMER for Lanczos/agg (L157-L159, L318); cert N/A",
            },
        },
    },
    "Audit_16_v7_cross_case_parallel_recheck_audit.py": {
        "timers": {
            "vp_fix": "run_real L238-L277",
            "wt": "run_wt L292-L320",
            "si": "run_si L335-L383",
        },
        "steps": {
            "1_spectral_bound_lmax": {
                "vp": "INSIDE_TIMER (L243)",
                "fix_iso_cert": "N/A",
                "wt": "N/A",
                "si": "N/A",
            },
            "2_matrix_format_tocsc": {
                "vp": "OUTSIDE_TIMER (build_op L739 returns CSC; _SHARED['A'] L871)",
                "fix_iso_cert": "OUTSIDE_TIMER (build_op L739 returns CSC; _SHARED['A'] L871)",
                "wt": "OUTSIDE_TIMER for real CSC (L739/L871); INSIDE_TIMER for complex128 cast (L134)",
                "si": "OUTSIDE_TIMER (build_op L739 returns CSC; _SHARED['A'] L871)",
            },
            "3_schedule_quadrature_tol_design": {
                "vp": "HOISTED_SPLIT: BOTH minimax LPs OUTSIDE_TIMER (L770 fr_lo ~595ms, L771 fr_hi ~780ms); KKT-VP c_cost/tols INSIDE_TIMER (L244-L249)",
                "fix_iso_cert": "HOISTED_SPLIT: BOTH minimax LPs OUTSIDE_TIMER (L770-L771); uniform tol extract INSIDE_TIMER (L249-L253)",
                "wt": "HOISTED_SPLIT: (N_nodes,rtol) loaded/calibrated OUTSIDE_TIMER (L811, L863); wt_nodes() INSIDE_TIMER (L296-L298)",
                "si": "OUTSIDE_TIMER for (k_steps,rtol) loaded/calibrated (L811, L864); runtime schedule N/A",
            },
            "4_worker_bucket_assignment": {
                "vp": "INSIDE_TIMER (L262 blind_alt_buckets)",
                "fix_iso_cert": "INSIDE_TIMER (L262 blind_alt_buckets)",
                "wt": "INSIDE_TIMER (L306 blind_alt_buckets)",
                "si": "INSIDE_TIMER (L344, L367 split_probes)",
            },
            "5_shifted_matrix_construction": {
                "vp": "INSIDE_TIMER (L107, L112)",
                "fix_iso_cert": "INSIDE_TIMER (L107, L112)",
                "wt": "INSIDE_TIMER (L134, L137, L141)",
                "si": "INSIDE_TIMER (L197; L362 in P2_cold_shared_ilu)",
            },
            "6_preconditioner_spilu": {
                "vp": "INSIDE_TIMER (L113)",
                "fix_iso_cert": "INSIDE_TIMER (L113)",
                "wt": "INSIDE_TIMER (L142)",
                "si": "INSIDE_TIMER (L198 per-worker; L363 in P2_cold_shared_ilu)",
            },
            "7_pool_fork_init_ipc_teardown": {
                "vp": "P2_warm: Pool OUTSIDE_TIMER (L893-L894), IPC INSIDE_TIMER (L265); P2_cold: INSIDE_TIMER (L267-L268) on 6/13 spot-check cases only",
                "fix_iso_cert": "P2_warm: Pool OUTSIDE_TIMER (L893-L894), IPC INSIDE_TIMER (L265); P2_cold: INSIDE_TIMER (L267-L268) on 6/13 spot-check cases only",
                "wt": "P2_warm: Pool OUTSIDE_TIMER (L893-L894), IPC INSIDE_TIMER (L309); P2_cold: INSIDE_TIMER (L311-L312) on 6/13 spot-check cases only",
                "si": "P2_warm: Pool OUTSIDE_TIMER (L893-L894), IPC INSIDE_TIMER (L347); P2_cold: INSIDE_TIMER (L349-L350, L369-L370) on 6/13 cases",
            },
            "8_aggregation_and_posterior_cert": {
                "vp": "INSIDE_TIMER (L122-L124, L257-L258, L271-L272)",
                "fix_iso_cert": "INSIDE_TIMER (L122-L124, L257-L258, L271-L272)",
                "wt": "INSIDE_TIMER for agg (L151, L302, L315); cert N/A",
                "si": "INSIDE_TIMER for Lanczos/agg (L184-L186, L355, L376); cert N/A",
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Main Audit #18 Driver
# ---------------------------------------------------------------------------

def main():
    t_global0 = time.perf_counter()
    resume = "--resume" in sys.argv
    prior14_path = BASE_DIR / "v7_cross_op_iso_e2e_results.json"
    prior16_path = BASE_DIR / "v7_cross_case_parallel_recheck_results.json"
    out_path = BASE_DIR / "v7_prep_overhead_parallel_results.json"

    prior14 = json.loads(prior14_path.read_text())
    prior16 = json.loads(prior16_path.read_text())
    existing = json.loads(out_path.read_text()) if (resume and out_path.exists()) else None
    prev_wall = float(existing.get("total_wall_seconds", 0.0)) if existing else 0.0

    try:
        aff = sorted(os.sched_getaffinity(0))
    except AttributeError:
        aff = list(range(os.cpu_count() or 1))

    CASES = [
        ("lo", 2e-4, "D1_2D_Stiff_60x60", "lowfreq", 8),
        ("lo", 2e-4, "U1_3D_Channels_16x16x16", "white_noise", 32),
        ("lo", 2e-4, "U2_ScaleFree_Graph_2500", "lowfreq", 8),
        ("lo", 2e-4, "U2_ScaleFree_Graph_2500", "white_noise", 32),
        ("lo", 2e-4, "U3_2D_Clustered_Islands_50x50", "white_noise", 8),
        ("lo", 2e-4, "U4_3D_LayeredJump_14x14x14", "lowfreq", 32),
        ("hi", 1e-5, "U1_3D_Channels_16x16x16", "lowfreq", 8),
        ("hi", 1e-5, "U2_ScaleFree_Graph_2500", "lowfreq", 8),
    ]

    repeats = 3
    exec_modes = ["P1_full_prep", "P2_warm_full_prep", "P2_cold_full_prep"]
    fork_ctx = mp.get_context("fork")

    print("=" * 116, flush=True)
    print("AUDIT #18: FULL-PREPARATION-OVERHEAD PARALLEL TIMING AUDIT (8 CASES, ZERO PRECOMPUTATION)", flush=True)
    print("=" * 116, flush=True)
    print(f"Host: cpu_count={os.cpu_count()}, affinity={aff}, loadavg={os.getloadavg()}, cgroup={read_cgroup_quota()}", flush=True)
    print(f"BLAS pinning: OMP={os.environ['OMP_NUM_THREADS']}, OPENBLAS={os.environ['OPENBLAS_NUM_THREADS']}, "
          f"MKL={os.environ['MKL_NUM_THREADS']}, NUMEXPR={os.environ['NUMEXPR_NUM_THREADS']}", flush=True)

    results = dict(
        audit_id="Audit #18 (Full-Preparation-Overhead Parallel Timing Auditor)",
        date="2026-12-16",
        hardware=dict(
            os_cpu_count=os.cpu_count(),
            sched_affinity=aff,
            cgroup_quota=read_cgroup_quota(),
            start_loadavg=list(os.getloadavg()),
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            blas_env=dict(
                OMP_NUM_THREADS=os.environ["OMP_NUM_THREADS"],
                OPENBLAS_NUM_THREADS=os.environ["OPENBLAS_NUM_THREADS"],
                MKL_NUM_THREADS=os.environ["MKL_NUM_THREADS"],
                NUMEXPR_NUM_THREADS=os.environ["NUMEXPR_NUM_THREADS"],
            ),
        ),
        timer_boundary_audit=TIMER_BOUNDARY_AUDIT,
        cases=(dict(existing.get("cases", {})) if existing else {}),
        summary={},
    )

    op_cache = {}
    probe_cache = {}

    for idx, (tier, delta, op_name, vtype, K) in enumerate(CASES, 1):
        case_key = f"{tier}|{op_name}|{vtype}|K={K}"
        if case_key in results["cases"]:
            print(f"[{idx}/{len(CASES)}] {case_key} -> ALREADY COMPLETED (checkpoint)", flush=True)
            continue

        if tier == "lo":
            blk = prior14["cells"][f"{op_name}|lo|{vtype}"]["P2"][str(K)]
            wt_cfg = blk["wt"]["config"]
            si_cfg = blk["si"]["config"]
        else:
            blk = prior16["cases"][case_key]["methods"]
            wt_cfg = blk["wt"]["config"]
            si_cfg = blk["si"]["config"]

        if op_name not in op_cache:
            A_orig, nx = build_op(op_name)
            N = A_orig.shape[0]
            lu_exact = spla.splu((A_orig + sp.eye(N, format="csc")).tocsc())
            # Store ONLY raw CSR for timed runs!
            A_csr = A_orig.tocsr()
            op_cache[op_name] = (A_orig, A_csr, nx, lu_exact)
        A_orig, A_csr, nx, lu_exact = op_cache[op_name]

        if (op_name, vtype) not in probe_cache:
            _, V_all = make_probes(op_name, A_orig, nx, lu_exact, vtype, n_probes=32)
            refs = np.array([exact_quadform_reference(lu_exact, V_all[k], T=1.0, s0=1.0) for k in range(32)])
            probe_cache[(op_name, vtype)] = (V_all, refs)
        V_all, refs = probe_cache[(op_name, vtype)]

        # Fork-shared read-only state: ONLY raw A_csr and raw V (ZERO precomputed CSC, lmax, rules, ILUs)
        _SHARED["A_csr"] = A_csr
        _SHARED["V"] = V_all[:K]

        methods = [
            ("vp", "real", dict(mode="vp", delta=delta)),
            ("fix_iso_cert", "real", dict(mode="fix", delta=delta)),
            ("wt", "wt", dict(N_nodes=wt_cfg["N_nodes"], rtol=wt_cfg["rtol"])),
            ("si", "si", dict(k_steps=si_cfg["k_steps"], rtol=si_cfg["rtol"])),
        ]

        load_before = list(os.getloadavg())
        print(
            f"\n[{idx}/{len(CASES)}] {case_key} | WT=(N{wt_cfg['N_nodes']},{wt_cfg['rtol']:.0e}) "
            f"| SI=(k{si_cfg['k_steps']},{si_cfg['rtol']:.0e}) | la={tuple(round(x, 2) for x in load_before)} "
            f"| t={time.perf_counter()-t_global0:.1f}s",
            flush=True,
        )

        raw = {mname: {em: [] for em in exec_modes} for mname, _, _ in methods}
        acc_meta = {}

        with fork_ctx.Pool(2) as warm_pool:
            warm_pool.map(_noop, [0, 1])

            for rep in range(repeats):
                m_rot = rep % len(methods)
                m_order = methods[m_rot:] + methods[:m_rot]
                e_rot = rep % len(exec_modes)
                e_order = exec_modes[e_rot:] + exec_modes[:e_rot]

                for mname, mkind, cfg in m_order:
                    for em in e_order:
                        if mkind == "real":
                            rec = run_real_full_prep(
                                A_csr, cfg["delta"], cfg["mode"], K, em,
                                warm_pool=warm_pool, fork_ctx=fork_ctx,
                            )
                        elif mkind == "wt":
                            rec = run_wt_full_prep(
                                cfg["N_nodes"], cfg["rtol"], K, em,
                                warm_pool=warm_pool, fork_ctx=fork_ctx,
                            )
                        else:
                            rec = run_si_full_prep(
                                cfg["k_steps"], cfg["rtol"], K, em,
                                warm_pool=warm_pool, fork_ctx=fork_ctx,
                            )
                        raw[mname][em].append(rec)

                        if rep == 0 and em == "P1_full_prep":
                            vals = rec["vals"]
                            rel_errs = np.abs(vals - refs[:K]) / refs[:K]
                            mm = dict(
                                rel_mean=float(np.mean(rel_errs)),
                                rel_max=float(np.max(rel_errs)),
                                nc=int(rec["nc"]),
                                config=cfg,
                            )
                            if rec["certs"] is not None:
                                mm["cert_ok_rate"] = float(np.mean(np.abs(vals - refs[:K]) <= rec["certs"] + 1e-15))
                                mm["cert_rel_mean"] = float(np.mean(rec["certs"] / refs[:K]))
                            acc_meta[mname] = mm
                        elif rec["nc"] > 0:
                            acc_meta[mname]["nc"] = max(acc_meta[mname]["nc"], int(rec["nc"]))

        load_after = list(os.getloadavg())

        case_out = dict(
            tier=tier,
            delta=float(delta),
            op_name=op_name,
            vtype=vtype,
            K=int(K),
            N=int(A_csr.shape[0]),
            nnz=int(A_csr.nnz),
            loadavg_before=load_before,
            loadavg_after=load_after,
            methods={},
            comparisons_cold_lp={},
            comparisons_tabulated_no_lp={},
        )

        for mname, _, _ in methods:
            m_entry = dict(acc_meta[mname])
            for em in exec_modes:
                m_entry[em] = summarize_mode(raw[mname][em])

            p1, p2w, p2c = m_entry["P1_full_prep"], m_entry["P2_warm_full_prep"], m_entry["P2_cold_full_prep"]
            prep_pool_ms = float(p2c["median_ms"] - p2w["median_ms"])
            m_entry["prep_pool_cold_minus_warm_ms"] = prep_pool_ms
            m_entry["prep_pool_pct_of_P2_cold"] = float(100.0 * prep_pool_ms / p2c["median_ms"]) if p2c["median_ms"] > 0 else 0.0

            m_entry["scaling_cold_lp"] = dict(
                S2_warm=paired_ratio(p1["all_wall_ms"], p2w["all_wall_ms"]),
                S2_cold=paired_ratio(p1["all_wall_ms"], p2c["all_wall_ms"]),
            )
            m_entry["scaling_tabulated_no_lp"] = dict(
                S2_warm=paired_ratio(p1["all_wall_no_lp_ms"], p2w["all_wall_no_lp_ms"]),
                S2_cold=paired_ratio(p1["all_wall_no_lp_ms"], p2c["all_wall_no_lp_ms"]),
            )
            case_out["methods"][mname] = m_entry

        vp_m = case_out["methods"]["vp"]
        for mname, mkind, _ in methods:
            if mname == "vp":
                continue
            cm = case_out["methods"][mname]
            iso_ok = (cm["cert_ok_rate"] >= 1.0 - 1e-12) if mkind == "real" else (cm["rel_mean"] <= vp_m["rel_mean"] + 1e-15)

            comp_lp = dict(strict_iso_ok=bool(iso_ok), by_mode={})
            comp_nolp = dict(strict_iso_ok=bool(iso_ok), by_mode={})
            for em in exec_modes:
                # Cold-LP regime (literal unbroken timer)
                w_sp = paired_ratio(cm[em]["all_wall_ms"], vp_m[em]["all_wall_ms"])
                c_sp = paired_ratio(cm[em]["all_cpu_ms"], vp_m[em]["all_cpu_ms"])
                comp_lp["by_mode"][em] = dict(
                    wall_speedup_vp=w_sp,
                    cpu_speedup_vp=c_sp,
                    verdict_vp=classify_verdict(w_sp["paired_median"], c_sp["paired_median"], iso_ok, cm["nc"], vp_m["nc"]),
                )
                # Tabulated-quadrature regime (subtracting matrix-independent minimax LP only)
                w_sp2 = paired_ratio(cm[em]["all_wall_no_lp_ms"], vp_m[em]["all_wall_no_lp_ms"])
                c_sp2 = paired_ratio(cm[em]["all_cpu_no_lp_ms"], vp_m[em]["all_cpu_no_lp_ms"])
                comp_nolp["by_mode"][em] = dict(
                    wall_speedup_vp=w_sp2,
                    cpu_speedup_vp=c_sp2,
                    verdict_vp=classify_verdict(w_sp2["paired_median"], c_sp2["paired_median"], iso_ok, cm["nc"], vp_m["nc"]),
                )
            case_out["comparisons_cold_lp"][mname] = comp_lp
            case_out["comparisons_tabulated_no_lp"][mname] = comp_nolp

        results["cases"][case_key] = case_out

        # Concise live telemetry
        for mname in ("vp", "fix_iso_cert", "wt", "si"):
            me = case_out["methods"][mname]
            p1, p2w, p2c = me["P1_full_prep"], me["P2_warm_full_prep"], me["P2_cold_full_prep"]
            ph = p2w["phases_median_ms"]
            sc_lp = me["scaling_cold_lp"]
            sc_nl = me["scaling_tabulated_no_lp"]
            v_str = ""
            if mname != "vp":
                v_lp = case_out["comparisons_cold_lp"][mname]["by_mode"]["P2_cold_full_prep"]["verdict_vp"]
                v_nl = case_out["comparisons_tabulated_no_lp"][mname]["by_mode"]["P2_cold_full_prep"]["verdict_vp"]
                v_str = f" | P2c_verdict(LP/noLP)={v_lp}/{v_nl}"
            print(
                f"  {mname:12s}: P1={p1['median_ms']:6.1f} | P2w={p2w['median_ms']:6.1f} | P2c={p2c['median_ms']:6.1f}ms "
                f"| LP={ph['prep_minimax_lp_ms']:5.1f} sc={ph['prep_matrix_scalar_ms']:.2f} pool={me['prep_pool_cold_minus_warm_ms']:4.1f} "
                f"fac={ph['prep_factor_ms']:5.1f} slv={ph['solve_iter_ms']:6.1f} "
                f"| S2c(LP/noLP)={sc_lp['S2_cold']['paired_median']:.2f}x/{sc_nl['S2_cold']['paired_median']:.2f}x"
                f"{v_str}",
                flush=True,
            )

        results["hardware"]["end_loadavg"] = list(os.getloadavg())
        results["total_wall_seconds"] = float(prev_wall + (time.perf_counter() - t_global0))
        out_path.write_text(json.dumps(results, indent=2))

    # Global Summary
    tallies_lp = {
        comp: {em: dict(WIN=0, LOSS=0, TIE=0, INVALID_ISO=0, INVALID_NC=0) for em in exec_modes}
        for comp in ("fix_iso_cert", "wt", "si")
    }
    tallies_nolp = {
        comp: {em: dict(WIN=0, LOSS=0, TIE=0, INVALID_ISO=0, INVALID_NC=0) for em in exec_modes}
        for comp in ("fix_iso_cert", "wt", "si")
    }
    total_nc = 0
    total_iso_viol = 0
    min_cert_ok = 1.0

    for ck, cdata in results["cases"].items():
        for m in ("vp", "fix_iso_cert", "wt", "si"):
            me = cdata["methods"][m]
            total_nc += int(me["nc"])
            if "cert_ok_rate" in me:
                min_cert_ok = min(min_cert_ok, float(me["cert_ok_rate"]))
        for comp in ("fix_iso_cert", "wt", "si"):
            if not cdata["comparisons_cold_lp"][comp]["strict_iso_ok"]:
                total_iso_viol += 1
            for em in exec_modes:
                tallies_lp[comp][em][cdata["comparisons_cold_lp"][comp]["by_mode"][em]["verdict_vp"]] += 1
                tallies_nolp[comp][em][cdata["comparisons_tabulated_no_lp"][comp]["by_mode"][em]["verdict_vp"]] += 1

    results["summary"] = dict(
        tallies_cold_lp=tallies_lp,
        tallies_tabulated_no_lp=tallies_nolp,
        total_nc=int(total_nc),
        total_strict_iso_violations=int(total_iso_viol),
        min_cert_ok_rate=float(min_cert_ok),
    )
    results["hardware"]["end_loadavg"] = list(os.getloadavg())
    results["total_wall_seconds"] = float(prev_wall + (time.perf_counter() - t_global0))
    out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 116, flush=True)
    print(f"AUDIT #18 COMPLETE | wall={results['total_wall_seconds']:.1f}s | nc={total_nc} | iso_viol={total_iso_viol} | min_cert={min_cert_ok:.4f}", flush=True)
    print("=" * 116, flush=True)
    for label, tal in [("REGIME A (100% Cold-LP Full-Prep)", tallies_lp), ("REGIME B (Tabulated-Quadrature Full-Prep)", tallies_nolp)]:
        print(f"\n--- {label} ---", flush=True)
        for comp in ("fix_iso_cert", "wt", "si"):
            t1, t2w, t2c = tal[comp]["P1_full_prep"], tal[comp]["P2_warm_full_prep"], tal[comp]["P2_cold_full_prep"]
            print(
                f"  vp vs {comp:12s} | P1: {t1['WIN']}W/{t1['TIE']}T/{t1['LOSS']}L "
                f"| P2_warm: {t2w['WIN']}W/{t2w['TIE']}T/{t2w['LOSS']}L "
                f"| P2_cold: {t2c['WIN']}W/{t2c['TIE']}T/{t2c['LOSS']}L",
                flush=True,
            )
    print(f"\nSAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
