"""Independent Red-Team Forensic Auditor (Audit #16):
Cross-Case Real Parallel Wall-Clock Recheck Under Strict Iso-Error
for `real-shift-heat-inversion`.

HARD RULE: Read-only on all prior artifacts. Writes ONLY to:
  - /working_dir/c_5bdd29b886e937de/v7_cross_case_parallel_recheck_audit.py
  - /working_dir/c_5bdd29b886e937de/v7_cross_case_parallel_recheck_results.json

Scope:
  1. Programmatic forensic audit of Audit #15 (v7_cross_case_real_parallel_results.json).
  2. SI-Lanczos spilu(A+I) picklability, fork-safety, and P=2 wall/CPU impact
     (P1 vs P2_warm per-worker ILU vs P2_cold per-worker ILU vs P2_cold fork-shared ILU).
  3. Clean-room randomized-order interleaved P=1 vs P2_warm (plus spot-checked P2_cold)
     verification across all 5 operators (D1, U1, U2, U3, unseen U4), covering BOTH:
       - lo tier (delta=2e-4, m=11, odd: 6 vs 5 shifts/worker): 7 key contended/borderline cases
       - hi tier (delta=1e-5, m=18, even: 9 vs 9 shifts/worker): 6 representative cases across all 5 ops
"""

import os
import sys

# Pin BLAS/OpenMP threads to 1 BEFORE importing NumPy/SciPy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import multiprocessing as mp
import pickle
import random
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

# Fork-inherited read-only state (ZERO pre-built ILUs for main benchmark)
_SHARED = {}
# Dedicated slot ONLY for the SI-Lanczos fork-shared spilu experiment
_SHARED_SI_FORK = {}


def _noop(x):
    return x


def _rusage_self_s():
    rs = resource.getrusage(resource.RUSAGE_SELF)
    return float(rs.ru_utime + rs.ru_stime)


def _rusage_self_and_reaped_children_s():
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
# Worker Functions with True OS resource.getrusage CPU & Wall Telemetry
# ---------------------------------------------------------------------------

def _w_real_shift(args):
    t0 = time.perf_counter()
    ru0 = _rusage_self_s()
    shifts_sub, w_sub, tols_sub, K = args
    A = _SHARED["A"]
    U = _SHARED["U"][:K]
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")
    acc_wy = np.zeros(K, dtype=np.float64)
    post_noise = np.zeros(K, dtype=np.float64)
    nc = 0
    for sj, wj, tol_r in zip(shifts_sub, w_sub, tols_sub):
        M = (A + float(sj) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
        A_op = spla.LinearOperator((N, N), matvec=M.dot)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
        aw = abs(float(wj))
        for k in range(K):
            u = U[k]
            x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
            if info != 0:
                nc += 1
            r = u - M @ x
            acc_wy[k] += wj * float(sj * (np.dot(u, x) + np.dot(x, r)))
            post_noise[k] += aw * float(np.dot(r, r))
    w_cpu_ms = (_rusage_self_s() - ru0) * 1000.0
    w_wall_ms = (time.perf_counter() - t0) * 1000.0
    return acc_wy, post_noise, nc, w_cpu_ms, w_wall_ms


def _w_wt_shift(args):
    t0 = time.perf_counter()
    ru0 = _rusage_self_s()
    z_sub, dz_sub, rtol, K, T = args
    A_c = _SHARED["A"].astype(np.complex128)
    U = _SHARED["U"][:K]
    N = A_c.shape[0]
    I_c = sp.eye(N, format="csc", dtype=np.complex128)
    acc = np.zeros(K, dtype=np.complex128)
    nc = 0
    for z, dz in zip(z_sub, dz_sub):
        M_c = (A_c + complex(z) * I_c).tocsc()
        ilu = spla.spilu(M_c, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
        A_op = spla.LinearOperator((N, N), matvec=M_c.dot, dtype=np.complex128)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128)
        ez_dz = np.exp(z * T) * dz
        for k in range(K):
            uc = U[k].astype(np.complex128)
            x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
            if info != 0:
                nc += 1
            acc[k] += ez_dz * np.vdot(uc, x)
    w_cpu_ms = (_rusage_self_s() - ru0) * 1000.0
    w_wall_ms = (time.perf_counter() - t0) * 1000.0
    return acc, nc, w_cpu_ms, w_wall_ms


def _si_core(M_si, M_op, u, k_steps, rtol, T=1.0, s0=1.0):
    N = len(u)
    A_op = spla.LinearOperator((N, N), matvec=M_si.dot)
    Q = np.zeros((N, k_steps + 1))
    alphas = np.zeros(k_steps)
    betas = np.zeros(k_steps)
    Q[:, 0] = u
    actual, nc = 0, 0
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
    if actual == 1:
        evals_inv, evecs = np.array([alphas[0]]), np.array([[1.0]])
    else:
        evals_inv, evecs = eigh_tridiagonal(alphas[:actual], betas[:actual - 1])
    lams = np.maximum(1.0 / np.maximum(evals_inv, 1e-300) - s0, 0.0)
    return float(np.sum((evecs[0, :] ** 2) * np.exp(-T * lams))), nc


def _w_si_probe_per_worker_ilu(args):
    t0 = time.perf_counter()
    ru0 = _rusage_self_s()
    k_steps, rtol, p0, p1 = args
    A = _SHARED["A"]
    U_sub = _SHARED["U"][p0:p1]
    K_sub = p1 - p0
    N = A.shape[0]
    M_si = (A + sp.eye(N, format="csc")).tocsc()
    ilu = spla.spilu(M_si, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
    M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
    vals = np.empty(K_sub, dtype=np.float64)
    nc_tot = 0
    for k in range(K_sub):
        v, nc = _si_core(M_si, M_op, U_sub[k], k_steps, rtol)
        vals[k] = v
        nc_tot += nc
    w_cpu_ms = (_rusage_self_s() - ru0) * 1000.0
    w_wall_ms = (time.perf_counter() - t0) * 1000.0
    return p0, p1, vals, nc_tot, w_cpu_ms, w_wall_ms


def _w_si_probe_shared_ilu(args):
    """Worker inheriting pre-forked spilu(A+I) via Linux fork copy-on-write."""
    t0 = time.perf_counter()
    ru0 = _rusage_self_s()
    k_steps, rtol, p0, p1 = args
    M_si = _SHARED_SI_FORK["M_si"]
    ilu = _SHARED_SI_FORK["ilu"]
    U_sub = _SHARED_SI_FORK["U"][p0:p1]
    K_sub = p1 - p0
    N = M_si.shape[0]
    M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
    vals = np.empty(K_sub, dtype=np.float64)
    nc_tot = 0
    for k in range(K_sub):
        v, nc = _si_core(M_si, M_op, U_sub[k], k_steps, rtol)
        vals[k] = v
        nc_tot += nc
    w_cpu_ms = (_rusage_self_s() - ru0) * 1000.0
    w_wall_ms = (time.perf_counter() - t0) * 1000.0
    return p0, p1, vals, nc_tot, w_cpu_ms, w_wall_ms


# ---------------------------------------------------------------------------
# Unbroken End-to-End Runners
# ---------------------------------------------------------------------------

def run_real(A, fix_rule, mode, K, exec_mode, warm_pool=None, fork_ctx=None):
    t0 = time.perf_counter()
    ru_main0 = _rusage_self_s()
    ru_all0 = _rusage_self_and_reaped_children_s()

    if mode == "vp":
        lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
        c_cost = np.sqrt(1.0 + lam_max_g / (fix_rule["s"] + 1.0))
        rule = design_matched_vp_from_fixed(fix_rule, c_cost)
    else:
        rule = fix_rule

    tols = [max(1e-13, min(0.5, math.sqrt(float(ej)))) for ej in rule["eps"]]
    shifts = [float(s) for s in rule["s"]]
    w = [float(x) for x in rule["w"]]
    a_val = float(rule["a"])
    bias_val = float(rule["bias"])

    if exec_mode == "P1":
        acc_wy, post_noise, nc, w_cpu, w_wall = _w_real_shift((shifts, w, tols, K))
        vals = a_val + acc_wy
        certs = bias_val + post_noise
        worker_cpu_ms = 0.0
        worker_walls = [float(w_wall)]
    else:
        buckets = blind_alt_buckets(len(shifts), 2)
        tasks = [([shifts[j] for j in b], [w[j] for j in b], [tols[j] for j in b], K) for b in buckets if b]
        if exec_mode == "P2_warm":
            parts = warm_pool.map(_w_real_shift, tasks)
        elif exec_mode == "P2_cold":
            with fork_ctx.Pool(2) as cpool:
                parts = cpool.map(_w_real_shift, tasks)
        else:
            raise ValueError(exec_mode)
        vals = a_val + np.sum([p[0] for p in parts], axis=0)
        certs = bias_val + np.sum([p[1] for p in parts], axis=0)
        nc = int(sum(p[2] for p in parts))
        worker_cpu_ms = float(sum(p[3] for p in parts))
        worker_walls = [float(p[4]) for p in parts]

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (_rusage_self_s() - ru_main0) * 1000.0 + worker_cpu_ms
    reaped_cpu_ms = (_rusage_self_and_reaped_children_s() - ru_all0) * 1000.0 if exec_mode in ("P1", "P2_cold") else None
    return dict(
        wall_ms=float(wall_ms),
        cpu_ms=float(total_cpu_ms),
        reaped_rusage_cpu_ms=(float(reaped_cpu_ms) if reaped_cpu_ms is not None else None),
        worker_walls=worker_walls,
        vals=vals,
        certs=certs,
        nc=int(nc),
    )


def run_wt(N_nodes, rtol, K, exec_mode, warm_pool=None, fork_ctx=None, T=1.0):
    t0 = time.perf_counter()
    ru_main0 = _rusage_self_s()
    ru_all0 = _rusage_self_and_reaped_children_s()

    z_pts, dz_pts, h_wt = wt_nodes(N_nodes, T=T)
    z_list = [complex(z) for z in z_pts]
    dz_list = [complex(dz) for dz in dz_pts]

    if exec_mode == "P1":
        acc, nc, w_cpu, w_wall = _w_wt_shift((z_list, dz_list, rtol, K, T))
        vals = np.real((h_wt / (math.pi * 1j)) * acc)
        worker_cpu_ms = 0.0
        worker_walls = [float(w_wall)]
    else:
        buckets = blind_alt_buckets(N_nodes, 2)
        tasks = [([z_list[j] for j in b], [dz_list[j] for j in b], rtol, K, T) for b in buckets if b]
        if exec_mode == "P2_warm":
            parts = warm_pool.map(_w_wt_shift, tasks)
        elif exec_mode == "P2_cold":
            with fork_ctx.Pool(2) as cpool:
                parts = cpool.map(_w_wt_shift, tasks)
        else:
            raise ValueError(exec_mode)
        vals = np.real((h_wt / (math.pi * 1j)) * np.sum([p[0] for p in parts], axis=0))
        nc = int(sum(p[1] for p in parts))
        worker_cpu_ms = float(sum(p[2] for p in parts))
        worker_walls = [float(p[3]) for p in parts]

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (_rusage_self_s() - ru_main0) * 1000.0 + worker_cpu_ms
    reaped_cpu_ms = (_rusage_self_and_reaped_children_s() - ru_all0) * 1000.0 if exec_mode in ("P1", "P2_cold") else None
    return dict(
        wall_ms=float(wall_ms),
        cpu_ms=float(total_cpu_ms),
        reaped_rusage_cpu_ms=(float(reaped_cpu_ms) if reaped_cpu_ms is not None else None),
        worker_walls=worker_walls,
        vals=vals,
        certs=None,
        nc=int(nc),
    )


def run_si(k_steps, rtol, K, exec_mode, warm_pool=None, fork_ctx=None):
    t0 = time.perf_counter()
    ru_main0 = _rusage_self_s()
    ru_all0 = _rusage_self_and_reaped_children_s()

    if exec_mode == "P1" or K == 1:
        _, _, vals, nc, w_cpu, w_wall = _w_si_probe_per_worker_ilu((k_steps, rtol, 0, K))
        worker_cpu_ms = 0.0
        worker_walls = [float(w_wall)]
    elif exec_mode in ("P2_warm", "P2_cold"):
        chunks = split_probes(K, 2)
        tasks = [(k_steps, rtol, s, e) for s, e in chunks]
        if exec_mode == "P2_warm":
            parts = warm_pool.map(_w_si_probe_per_worker_ilu, tasks)
        else:
            with fork_ctx.Pool(2) as cpool:
                parts = cpool.map(_w_si_probe_per_worker_ilu, tasks)
        vals = np.empty(K, dtype=np.float64)
        nc, worker_cpu_ms = 0, 0.0
        worker_walls = []
        for s, e, vs, c, cm, wm in parts:
            vals[s:e] = vs
            nc += c
            worker_cpu_ms += cm
            worker_walls.append(float(wm))
    elif exec_mode == "P2_cold_shared_ilu":
        A = _SHARED["A"]
        N = A.shape[0]
        M_si = (A + sp.eye(N, format="csc")).tocsc()
        ilu = spla.spilu(M_si, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
        _SHARED_SI_FORK["M_si"] = M_si
        _SHARED_SI_FORK["ilu"] = ilu
        _SHARED_SI_FORK["U"] = _SHARED["U"]
        chunks = split_probes(K, 2)
        tasks = [(k_steps, rtol, s, e) for s, e in chunks]
        with fork_ctx.Pool(2) as cpool:
            parts = cpool.map(_w_si_probe_shared_ilu, tasks)
        _SHARED_SI_FORK.clear()
        vals = np.empty(K, dtype=np.float64)
        nc, worker_cpu_ms = 0, 0.0
        worker_walls = []
        for s, e, vs, c, cm, wm in parts:
            vals[s:e] = vs
            nc += c
            worker_cpu_ms += cm
            worker_walls.append(float(wm))
    else:
        raise ValueError(exec_mode)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (_rusage_self_s() - ru_main0) * 1000.0 + worker_cpu_ms
    reaped_cpu_ms = (
        (_rusage_self_and_reaped_children_s() - ru_all0) * 1000.0
        if (exec_mode in ("P1", "P2_cold", "P2_cold_shared_ilu") or K == 1)
        else None
    )
    return dict(
        wall_ms=float(wall_ms),
        cpu_ms=float(total_cpu_ms),
        reaped_rusage_cpu_ms=(float(reaped_cpu_ms) if reaped_cpu_ms is not None else None),
        worker_walls=worker_walls,
        vals=vals,
        certs=None,
        nc=int(nc),
    )


# ---------------------------------------------------------------------------
# Strict Iso-Error Calibration for hi-tier (m=18, delta=1e-5)
# ---------------------------------------------------------------------------

def calibrate_hi_case(A, U_probes, refs, K, target_rel_mean):
    """Find fastest WT-07 and SI-Lanczos configs satisfying rel_mean <= target_rel_mean and nc == 0."""
    N = A.shape[0]
    U = U_probes[:K]
    rtols = [1e-1, 5e-2, 2e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 1e-5]

    A_c = A.astype(np.complex128)
    I_c = sp.eye(N, format="csc", dtype=np.complex128)
    best_wt = None
    for N_nodes in [4, 5, 6, 7, 8, 9]:
        z_pts, dz_pts, h_wt = wt_nodes(N_nodes, T=1.0)
        t_f0 = time.perf_counter()
        factors = []
        for z, dz in zip(z_pts, dz_pts):
            M_c = (A_c + complex(z) * I_c).tocsc()
            ilu = spla.spilu(M_c, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
            A_op = spla.LinearOperator((N, N), matvec=M_c.dot, dtype=np.complex128)
            M_op = spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128)
            ez_dz = np.exp(z * 1.0) * dz
            factors.append((A_op, M_op, ez_dz))
        t_fact = (time.perf_counter() - t_f0) * 1000.0

        for rtol in rtols:
            t_s0 = time.perf_counter()
            acc = np.zeros(K, dtype=np.complex128)
            nc = 0
            for A_op, M_op, ez_dz in factors:
                for k in range(K):
                    uc = U[k].astype(np.complex128)
                    x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
                    if info != 0:
                        nc += 1
                    acc[k] += ez_dz * np.vdot(uc, x)
            t_solve = (time.perf_counter() - t_s0) * 1000.0
            vals = np.real((h_wt / (math.pi * 1j)) * acc)
            rel_mean = float(np.mean(np.abs(vals - refs[:K]) / refs[:K]))
            if nc == 0 and rel_mean <= target_rel_mean:
                est_ms = t_fact + t_solve
                if best_wt is None or est_ms < best_wt["est_ms"]:
                    best_wt = dict(N_nodes=N_nodes, rtol=rtol, rel_mean=rel_mean, est_ms=est_ms)
                break
        if best_wt is not None and N_nodes >= best_wt["N_nodes"] + 1:
            break

    M_si = (A + sp.eye(N, format="csc")).tocsc()
    t_f0 = time.perf_counter()
    ilu_si = spla.spilu(M_si, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
    t_si_fact = (time.perf_counter() - t_f0) * 1000.0
    M_op_si = spla.LinearOperator((N, N), matvec=ilu_si.solve)

    best_si = None
    for k_steps in range(4, 19):
        for rtol in rtols:
            t_s0 = time.perf_counter()
            vals = np.empty(K, dtype=np.float64)
            nc_tot = 0
            for k in range(K):
                v, nc = _si_core(M_si, M_op_si, U[k], k_steps, rtol)
                vals[k] = v
                nc_tot += nc
            t_solve = (time.perf_counter() - t_s0) * 1000.0
            rel_mean = float(np.mean(np.abs(vals - refs[:K]) / refs[:K]))
            if nc_tot == 0 and rel_mean <= target_rel_mean:
                est_ms = t_si_fact + t_solve
                if best_si is None or est_ms < best_si["est_ms"]:
                    best_si = dict(k_steps=k_steps, rtol=rtol, rel_mean=rel_mean, est_ms=est_ms)
                break
        if best_si is not None and k_steps >= best_si["k_steps"] + 1:
            break

    if best_wt is None or best_si is None:
        raise RuntimeError(f"Failed hi calibration: wt={best_wt}, si={best_si}, target={target_rel_mean}")
    return (
        dict(N_nodes=best_wt["N_nodes"], rtol=best_wt["rtol"]),
        dict(k_steps=best_si["k_steps"], rtol=best_si["rtol"]),
    )


# ---------------------------------------------------------------------------
# Statistics & Verdict Helpers
# ---------------------------------------------------------------------------

def summarize_runs(records):
    walls = [r["wall_ms"] for r in records]
    cpus = [r["cpu_ms"] for r in records]
    q25_w, q50_w, q75_w = np.percentile(walls, [25, 50, 75])
    q25_c, q50_c, q75_c = np.percentile(cpus, [25, 50, 75])
    med_w = float(q50_w)
    med_c = float(q50_c)

    w_lists = [r["worker_walls"] for r in records]
    n_w = len(w_lists[0])
    imb_ratios, max_w_list, overheads = [], [], []
    for r in records:
        ww = r["worker_walls"]
        mx = max(ww)
        mn = sum(ww) / len(ww)
        imb_ratios.append(mx / mn if mn > 0 else 1.0)
        max_w_list.append(mx)
        overheads.append(r["wall_ms"] - mx)

    per_worker_med = [float(np.median([wl[i] for wl in w_lists])) for i in range(n_w)]
    reaped_vals = [r["reaped_rusage_cpu_ms"] for r in records if r["reaped_rusage_cpu_ms"] is not None]

    out = dict(
        n_repeats=int(len(records)),
        median_ms=med_w,
        iqr_ms=float(q75_w - q25_w),
        mean_ms=float(np.mean(walls)),
        cpu_median_ms=med_c,
        cpu_iqr_ms=float(q75_c - q25_c),
        eff_cores=float(med_c / med_w) if med_w > 0 else 0.0,
        worker_median_ms=per_worker_med,
        worker_max_median_ms=float(np.median(max_w_list)),
        load_imbalance_median=float(np.median(imb_ratios)),
        pool_overhead_median_ms=float(np.median(overheads)),
        all_wall_ms=[float(x) for x in walls],
        all_cpu_ms=[float(x) for x in cpus],
        all_worker_walls=[[float(x) for x in wl] for wl in w_lists],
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
# Part 1: Programmatic Forensic Audit of Audit #15
# ---------------------------------------------------------------------------

def audit_15_forensic_check(d15):
    total_nc = 0
    total_iso_viol = 0
    min_cert = 1.0
    contended_vp = []
    contended_any = []
    wall_cpu_flips = []

    for ck, c in d15["cases"].items():
        K = c["K"]
        for m in ("vp", "fix_iso_cert", "wt", "si"):
            me = c["methods"][m]
            total_nc += int(me["nc"])
            if "cert_ok_rate" in me:
                min_cert = min(min_cert, float(me["cert_ok_rate"]))
        ec_vp = c["methods"]["vp"]["P2_warm"]["eff_cores"]
        if ec_vp < 1.5:
            contended_vp.append(dict(case=ck, vp_eff_cores=ec_vp, loadavg_before=c["loadavg_before"], loadavg_after=c["loadavg_after"]))
        ecs = {m: c["methods"][m]["P2_warm"]["eff_cores"] for m in ("vp", "fix_iso_cert", "wt", "si") if not (m == "si" and K == 1)}
        if any(v < 1.5 for v in ecs.values()):
            contended_any.append(dict(case=ck, eff_cores=ecs))

        for comp in ("fix_iso_cert", "wt", "si"):
            cmp = c["comparisons"][comp]
            if not cmp["strict_iso_ok"]:
                total_iso_viol += 1
            for em in ("P1", "P2_warm", "P2_cold"):
                w = cmp["by_mode"][em]["wall_speedup_vp"]["paired_median"]
                cp = cmp["by_mode"][em]["cpu_speedup_vp"]["paired_median"]
                if (w < 0.95 and cp > 1.05) or (w > 1.05 and cp < 0.95):
                    wall_cpu_flips.append(dict(case=ck, comp=comp, mode=em, wall_ratio=w, cpu_ratio=cp))

    u1_k32 = d15["cases"]["U1_3D_Channels_16x16x16|white_noise|K=32"]
    return dict(
        recomputed_total_nc=int(total_nc),
        reported_total_nc=int(d15["summary"]["total_nc"]),
        recomputed_strict_iso_violations=int(total_iso_viol),
        reported_strict_iso_violations=int(d15["summary"]["total_strict_iso_violations"]),
        recomputed_min_cert_ok_rate=float(min_cert),
        reported_min_cert_ok_rate=float(d15["summary"]["min_cert_ok_rate"]),
        n_contended_vp_eff_cores_lt_1_5=len(contended_vp),
        n_contended_any_eff_cores_lt_1_5=len(contended_any),
        contended_vp_cases=[x["case"] for x in contended_vp],
        wall_vs_cpu_opposite_sign_flips=wall_cpu_flips,
        u1_white_noise_k32_audit15=dict(
            loadavg_before=u1_k32["loadavg_before"],
            loadavg_after=u1_k32["loadavg_after"],
            vp_P2w_eff_cores=u1_k32["methods"]["vp"]["P2_warm"]["eff_cores"],
            fix_P2w_eff_cores=u1_k32["methods"]["fix_iso_cert"]["P2_warm"]["eff_cores"],
            P1_wall_sp=u1_k32["comparisons"]["fix_iso_cert"]["by_mode"]["P1"]["wall_speedup_vp"]["paired_median"],
            P1_cpu_sp=u1_k32["comparisons"]["fix_iso_cert"]["by_mode"]["P1"]["cpu_speedup_vp"]["paired_median"],
            P2w_wall_sp=u1_k32["comparisons"]["fix_iso_cert"]["by_mode"]["P2_warm"]["wall_speedup_vp"]["paired_median"],
            P2w_cpu_sp=u1_k32["comparisons"]["fix_iso_cert"]["by_mode"]["P2_warm"]["cpu_speedup_vp"]["paired_median"],
        ),
    )


# ---------------------------------------------------------------------------
# Part 2: SI-Lanczos spilu(A+I) Picklability, Fork-Safety & P=2 Impact
# ---------------------------------------------------------------------------

def run_si_spilu_fork_experiment(op_cache, probe_cache, prior14, fork_ctx):
    A_d1, _, _ = op_cache["D1_2D_Stiff_60x60"]
    N_d1 = A_d1.shape[0]
    M_d1 = (A_d1 + sp.eye(N_d1, format="csc")).tocsc()
    ilu_d1 = spla.spilu(M_d1, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)

    picklable = False
    pickle_error = None
    try:
        pickle.dumps(ilu_d1)
        picklable = True
    except Exception as e:
        pickle_error = f"{type(e).__name__}: {e}"

    test_cases = [
        ("D1_2D_Stiff_60x60", "lowfreq", 8),
        ("U1_3D_Channels_16x16x16", "white_noise", 32),
        ("U2_ScaleFree_Graph_2500", "lowfreq", 8),
        ("U4_3D_LayeredJump_14x14x14", "lowfreq", 32),
    ]
    exp_results = {}
    for op_name, vtype, K in test_cases:
        A, _, _ = op_cache[op_name]
        U_probes, _ = probe_cache[(op_name, vtype)]
        si_cfg = prior14["cells"][f"{op_name}|lo|{vtype}"]["P2"][str(K)]["si"]["config"]
        k_steps, rtol = si_cfg["k_steps"], si_cfg["rtol"]

        N = A.shape[0]
        M_si = (A + sp.eye(N, format="csc")).tocsc()
        spilu_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = spla.spilu(M_si, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
            spilu_times.append((time.perf_counter() - t0) * 1000.0)
        spilu_med_ms = float(np.median(spilu_times))

        _SHARED["A"] = A
        _SHARED["U"] = U_probes
        modes = ["P1", "P2_warm", "P2_cold", "P2_cold_shared_ilu"]
        raw = {m: [] for m in modes}
        ref_vals = None
        shared_max_diff = 0.0

        with fork_ctx.Pool(2) as wp:
            wp.map(_noop, [0, 1])
            for rep in range(3):
                rot = rep % len(modes)
                for m in modes[rot:] + modes[:rot]:
                    rec = run_si(k_steps, rtol, K, m, warm_pool=wp, fork_ctx=fork_ctx)
                    raw[m].append(rec)
                    if m == "P1" and ref_vals is None:
                        ref_vals = rec["vals"]
                    if m == "P2_cold_shared_ilu" and ref_vals is not None:
                        shared_max_diff = max(shared_max_diff, float(np.max(np.abs(rec["vals"] - ref_vals))))

        sums = {m: summarize_runs(raw[m]) for m in modes}
        ck = f"{op_name}|{vtype}|K={K}"
        exp_results[ck] = dict(
            si_config=si_cfg,
            spilu_A_plus_I_median_ms=spilu_med_ms,
            fork_shared_vs_P1_max_abs_diff=float(shared_max_diff),
            P1=sums["P1"],
            P2_warm_per_worker_ilu=sums["P2_warm"],
            P2_cold_per_worker_ilu=sums["P2_cold"],
            P2_cold_shared_ilu=sums["P2_cold_shared_ilu"],
            delta_wall_shared_minus_warm_ms=float(sums["P2_cold_shared_ilu"]["median_ms"] - sums["P2_warm"]["median_ms"]),
            delta_wall_shared_minus_cold_per_worker_ms=float(sums["P2_cold_shared_ilu"]["median_ms"] - sums["P2_cold"]["median_ms"]),
            delta_cpu_shared_minus_warm_ms=float(sums["P2_cold_shared_ilu"]["cpu_median_ms"] - sums["P2_warm"]["cpu_median_ms"]),
            S2_warm_per_worker=paired_ratio(sums["P1"]["all_wall_ms"], sums["P2_warm"]["all_wall_ms"])["paired_median"],
            S2_cold_shared_ilu=paired_ratio(sums["P1"]["all_wall_ms"], sums["P2_cold_shared_ilu"]["all_wall_ms"])["paired_median"],
        )

    return dict(
        spilu_picklable=picklable,
        spilu_pickle_error=pickle_error,
        spilu_fork_safe_bit_exact=all(v["fork_shared_vs_P1_max_abs_diff"] < 1e-13 for v in exp_results.values()),
        cases=exp_results,
    )


# ---------------------------------------------------------------------------
# Main Audit #16 Driver (Supports --resume from own checkpoint)
# ---------------------------------------------------------------------------

def main():
    t_global0 = time.perf_counter()
    resume = "--resume" in sys.argv
    prior14_path = BASE_DIR / "v7_cross_op_iso_e2e_results.json"
    prior15_path = BASE_DIR / "v7_cross_case_real_parallel_results.json"
    out_path = BASE_DIR / "v7_cross_case_parallel_recheck_results.json"

    prior14 = json.loads(prior14_path.read_text())
    prior15 = json.loads(prior15_path.read_text())

    try:
        aff = sorted(os.sched_getaffinity(0))
    except AttributeError:
        aff = list(range(os.cpu_count() or 1))

    existing = json.loads(out_path.read_text()) if (resume and out_path.exists()) else None

    print("=" * 112, flush=True)
    print(f"AUDIT #16: INDEPENDENT RED-TEAM CROSS-CASE REAL PARALLEL RECHECK (resume={resume})", flush=True)
    print("=" * 112, flush=True)
    print(f"Host: cpu_count={os.cpu_count()}, affinity={aff}, loadavg={os.getloadavg()}, cgroup={read_cgroup_quota()}", flush=True)

    a15_check = audit_15_forensic_check(prior15)

    all_ops = [
        "D1_2D_Stiff_60x60",
        "U1_3D_Channels_16x16x16",
        "U2_ScaleFree_Graph_2500",
        "U3_2D_Clustered_Islands_50x50",
        "U4_3D_LayeredJump_14x14x14",
    ]
    op_cache = {}
    for op_name in all_ops:
        A, nx = build_op(op_name)
        N = A.shape[0]
        lu_exact = spla.splu((A + sp.eye(N, format="csc")).tocsc())
        op_cache[op_name] = (A, nx, lu_exact)

    probe_pairs = [
        ("D1_2D_Stiff_60x60", "lowfreq"),
        ("D1_2D_Stiff_60x60", "white_noise"),
        ("U1_3D_Channels_16x16x16", "lowfreq"),
        ("U1_3D_Channels_16x16x16", "white_noise"),
        ("U2_ScaleFree_Graph_2500", "lowfreq"),
        ("U2_ScaleFree_Graph_2500", "white_noise"),
        ("U3_2D_Clustered_Islands_50x50", "white_noise"),
        ("U4_3D_LayeredJump_14x14x14", "lowfreq"),
    ]
    probe_cache = {}
    for op_name, vtype in probe_pairs:
        A, nx, lu_exact = op_cache[op_name]
        _, U_probes = make_probes(op_name, A, nx, lu_exact, vtype, n_probes=32)
        refs = np.array([exact_quadform_reference(lu_exact, U_probes[k], T=1.0, s0=1.0) for k in range(32)])
        probe_cache[(op_name, vtype)] = (U_probes, refs)

    fork_ctx = mp.get_context("fork")

    if existing and "si_spilu_fork_experiment" in existing:
        si_fork_exp = existing["si_spilu_fork_experiment"]
        print("[PART 2] Reusing completed SI-Lanczos fork-sharing experiment from checkpoint.", flush=True)
    else:
        print("\n[PART 2: SI-LANCZOS spilu(A+I) FORK-SHARING EXPERIMENT]", flush=True)
        si_fork_exp = run_si_spilu_fork_experiment(op_cache, probe_cache, prior14, fork_ctx)

    fr_lo = design_fixed_minimax(delta=2e-4)  # m=11 (odd: 6 vs 5 shifts/worker)
    fr_hi = design_fixed_minimax(delta=1e-5)  # m=18 (even: 9 vs 9 shifts/worker)
    assert len(fr_lo["s"]) == 11 and len(fr_hi["s"]) == 18

    # (tier, op_name, vtype, K, n_repeats, spot_cold)
    CASE_SPECS = [
        ("lo", "D1_2D_Stiff_60x60", "lowfreq", 8, 5, True),
        ("lo", "D1_2D_Stiff_60x60", "white_noise", 32, 3, False),
        ("lo", "U1_3D_Channels_16x16x16", "white_noise", 32, 3, True),
        ("lo", "U2_ScaleFree_Graph_2500", "lowfreq", 8, 3, False),
        ("lo", "U2_ScaleFree_Graph_2500", "white_noise", 32, 3, False),
        ("lo", "U3_2D_Clustered_Islands_50x50", "white_noise", 8, 5, True),
        ("lo", "U4_3D_LayeredJump_14x14x14", "lowfreq", 32, 3, True),
        ("hi", "D1_2D_Stiff_60x60", "lowfreq", 8, 3, True),
        ("hi", "D1_2D_Stiff_60x60", "white_noise", 32, 3, False),
        ("hi", "U1_3D_Channels_16x16x16", "lowfreq", 8, 3, False),
        ("hi", "U2_ScaleFree_Graph_2500", "lowfreq", 8, 3, False),
        ("hi", "U3_2D_Clustered_Islands_50x50", "white_noise", 8, 3, False),
        ("hi", "U4_3D_LayeredJump_14x14x14", "lowfreq", 32, 5, True),
    ]

    rng_order = random.Random(20261216)
    shuffled_specs = list(CASE_SPECS)
    rng_order.shuffle(shuffled_specs)
    randomized_order_keys = [f"{t}|{op}|{vt}|K={K}" for t, op, vt, K, _, _ in shuffled_specs]

    completed_cases = dict(existing.get("cases", {})) if existing else {}
    prev_wall = float(existing.get("total_wall_seconds", 0.0)) if existing else 0.0

    # Calibrate only remaining hi-tier cases
    hi_cfgs = {}
    for tier, op_name, vtype, K, _, _ in shuffled_specs:
        ck = f"{tier}|{op_name}|{vtype}|K={K}"
        if tier != "hi" or ck in completed_cases:
            continue
        A, _, _ = op_cache[op_name]
        U_probes, refs = probe_cache[(op_name, vtype)]
        _SHARED["A"] = A
        _SHARED["U"] = U_probes
        vp_cal = run_real(A, fr_hi, "vp", K, "P1")
        vp_rel_mean = float(np.mean(np.abs(vp_cal["vals"] - refs[:K]) / refs[:K]))
        wt_cfg, si_cfg = calibrate_hi_case(A, U_probes, refs, K, vp_rel_mean)
        hi_cfgs[ck] = dict(vp_rel_mean=vp_rel_mean, wt=wt_cfg, si=si_cfg)
        print(
            f"  [CAL] {ck:42s} | vp_rel={vp_rel_mean:.2e} | WT=(N{wt_cfg['N_nodes']},{wt_cfg['rtol']:.0e}) "
            f"| SI=(k{si_cfg['k_steps']},{si_cfg['rtol']:.0e}) | t={time.perf_counter()-t_global0:.1f}s",
            flush=True,
        )

    results = dict(
        hardware=dict(
            os_cpu_count=os.cpu_count(),
            sched_affinity=aff,
            cgroup_quota=read_cgroup_quota(),
            start_loadavg=(existing["hardware"]["start_loadavg"] if existing else list(os.getloadavg())),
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
        protocol=dict(
            audit_id="Audit #16 (Independent Red-Team Recheck)",
            date="2026-12-16",
            tiers=dict(
                lo=dict(delta=2e-4, m=len(fr_lo["s"]), shifts_per_worker=[6, 5]),
                hi=dict(delta=1e-5, m=len(fr_hi["s"]), shifts_per_worker=[9, 9]),
            ),
            ilu=dict(drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR),
            randomized_order_seed=20261216,
            randomized_case_order=randomized_order_keys,
            cpu_accounting="OS resource.getrusage(RUSAGE_SELF) summed across parent + workers (plus RUSAGE_CHILDREN for P1/P2_cold)",
            verdict_rule="WIN iff paired wall > 1.05x AND paired CPU > 1.05x AND iso_ok AND nc==0; LOSS if < 0.95x; TIE otherwise",
        ),
        audit_15_forensic_check=a15_check,
        si_spilu_fork_experiment=si_fork_exp,
        cases=completed_cases,
        summary={},
    )

    for idx, (tier, op_name, vtype, K, n_reps, spot_cold) in enumerate(shuffled_specs, 1):
        case_key = f"{tier}|{op_name}|{vtype}|K={K}"
        if case_key in results["cases"]:
            print(f"[{idx:2d}/{len(shuffled_specs)}] {case_key} -> ALREADY COMPLETED (checkpoint)", flush=True)
            continue

        fix_rule = fr_lo if tier == "lo" else fr_hi
        if tier == "lo":
            prior_blk = prior14["cells"][f"{op_name}|lo|{vtype}"]["P2"][str(K)]
            wt_cfg = prior_blk["wt"]["config"]
            si_cfg = prior_blk["si"]["config"]
        else:
            wt_cfg = hi_cfgs[case_key]["wt"]
            si_cfg = hi_cfgs[case_key]["si"]

        A, _, _ = op_cache[op_name]
        U_probes, refs = probe_cache[(op_name, vtype)]
        _SHARED["A"] = A
        _SHARED["U"] = U_probes

        methods = [
            ("vp", "real", dict(mode="vp")),
            ("fix_iso_cert", "real", dict(mode="fix")),
            ("wt", "wt", dict(N_nodes=wt_cfg["N_nodes"], rtol=wt_cfg["rtol"])),
            ("si", "si", dict(k_steps=si_cfg["k_steps"], rtol=si_cfg["rtol"])),
        ]
        exec_modes = ["P1", "P2_warm", "P2_cold"] if spot_cold else ["P1", "P2_warm"]

        load_before = list(os.getloadavg())
        print(
            f"\n[{idx:2d}/{len(shuffled_specs)}] {case_key} (reps={n_reps}, modes={exec_modes}) "
            f"| WT=(N{wt_cfg['N_nodes']},{wt_cfg['rtol']:.0e}) | SI=(k{si_cfg['k_steps']},{si_cfg['rtol']:.0e}) "
            f"| la={tuple(round(x, 2) for x in load_before)} | t={time.perf_counter()-t_global0:.1f}s",
            flush=True,
        )

        raw = {mname: {em: [] for em in exec_modes} for mname, _, _ in methods}
        acc_meta = {}

        with fork_ctx.Pool(2) as warm_pool:
            warm_pool.map(_noop, [0, 1])

            for rep in range(n_reps):
                m_rot = rep % len(methods)
                m_order = methods[m_rot:] + methods[:m_rot]
                e_rot = rep % len(exec_modes)
                e_order = exec_modes[e_rot:] + exec_modes[:e_rot]

                for mname, mkind, cfg in m_order:
                    for em in e_order:
                        if mkind == "real":
                            rec = run_real(A, fix_rule, cfg["mode"], K, em, warm_pool=warm_pool, fork_ctx=fork_ctx)
                        elif mkind == "wt":
                            rec = run_wt(cfg["N_nodes"], cfg["rtol"], K, em, warm_pool=warm_pool, fork_ctx=fork_ctx)
                        else:
                            rec = run_si(cfg["k_steps"], cfg["rtol"], K, em, warm_pool=warm_pool, fork_ctx=fork_ctx)
                        raw[mname][em].append(rec)

                        if rep == 0 and em == "P1":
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
            m_shifts=len(fix_rule["s"]),
            op_name=op_name,
            vtype=vtype,
            K=int(K),
            N=int(A.shape[0]),
            nnz=int(A.nnz),
            n_repeats=int(n_reps),
            exec_modes=exec_modes,
            loadavg_before=load_before,
            loadavg_after=load_after,
            methods={},
            comparisons={},
        )

        for mname, _, _ in methods:
            m_entry = dict(acc_meta[mname])
            for em in exec_modes:
                m_entry[em] = summarize_runs(raw[mname][em])
            s2_warm = paired_ratio(m_entry["P1"]["all_wall_ms"], m_entry["P2_warm"]["all_wall_ms"])
            sc_dict = dict(
                S2_warm=s2_warm,
                eta2_warm_median=float(s2_warm["paired_median"] / 2.0),
            )
            if "P2_cold" in exec_modes:
                s2_cold = paired_ratio(m_entry["P1"]["all_wall_ms"], m_entry["P2_cold"]["all_wall_ms"])
                sc_dict["S2_cold"] = s2_cold
                sc_dict["eta2_cold_median"] = float(s2_cold["paired_median"] / 2.0)
                sc_dict["cold_minus_warm_ms"] = float(m_entry["P2_cold"]["median_ms"] - m_entry["P2_warm"]["median_ms"])
            m_entry["scaling"] = sc_dict
            case_out["methods"][mname] = m_entry

        vp_m = case_out["methods"]["vp"]
        for mname, mkind, _ in methods:
            if mname == "vp":
                continue
            cm = case_out["methods"][mname]
            if mkind == "real":
                iso_ok = (cm["cert_ok_rate"] >= 1.0 - 1e-12)
            else:
                iso_ok = (cm["rel_mean"] <= vp_m["rel_mean"] + 1e-15)

            comp_out = dict(strict_iso_ok=bool(iso_ok), by_mode={})
            for em in exec_modes:
                w_sp = paired_ratio(cm[em]["all_wall_ms"], vp_m[em]["all_wall_ms"])
                c_sp = paired_ratio(cm[em]["all_cpu_ms"], vp_m[em]["all_cpu_ms"])
                verdict = classify_verdict(
                    w_sp["paired_median"], c_sp["paired_median"], iso_ok, cm["nc"], vp_m["nc"]
                )
                comp_out["by_mode"][em] = dict(
                    wall_speedup_vp=w_sp,
                    cpu_speedup_vp=c_sp,
                    verdict_vp=verdict,
                )
            v_p1 = comp_out["by_mode"]["P1"]["verdict_vp"]
            v_p2w = comp_out["by_mode"]["P2_warm"]["verdict_vp"]
            comp_out["flip_P1_to_P2_warm"] = (f"{v_p1}->{v_p2w}" if v_p1 != v_p2w else "NONE")
            case_out["comparisons"][mname] = comp_out

        results["cases"][case_key] = case_out

        for mname in ("vp", "fix_iso_cert", "wt", "si"):
            me = case_out["methods"][mname]
            p1, p2w = me["P1"], me["P2_warm"]
            sc = me["scaling"]
            cold_str = ""
            if "P2_cold" in exec_modes:
                p2c = me["P2_cold"]
                cold_str = f" | P2c={p2c['median_ms']:6.1f}ms (S2={sc['S2_cold']['paired_median']:.2f}x, +{sc['cold_minus_warm_ms']:4.1f}ms)"
            v_str = ""
            if mname != "vp":
                bm = case_out["comparisons"][mname]["by_mode"]
                v_str = (
                    f" | vp_sp(P1/P2w)={bm['P1']['wall_speedup_vp']['paired_median']:.2f}x({bm['P1']['cpu_speedup_vp']['paired_median']:.2f}c)[{bm['P1']['verdict_vp']}]/"
                    f"{bm['P2_warm']['wall_speedup_vp']['paired_median']:.2f}x({bm['P2_warm']['cpu_speedup_vp']['paired_median']:.2f}c)[{bm['P2_warm']['verdict_vp']}]"
                )
            print(
                f"  {mname:12s}: P1={p1['median_ms']:6.1f}ms | P2w={p2w['median_ms']:6.1f}ms "
                f"(S2={sc['S2_warm']['paired_median']:.2f}x, ec={p2w['eff_cores']:.2f}, imb={p2w['load_imbalance_median']:.2f})"
                f"{cold_str}{v_str}",
                flush=True,
            )

        results["hardware"]["end_loadavg"] = list(os.getloadavg())
        results["total_wall_seconds"] = float(prev_wall + (time.perf_counter() - t_global0))
        out_path.write_text(json.dumps(results, indent=2))

    # Build Tier-Separated Summaries (lo vs hi) + Head-to-Head vs Audit #15
    tier_summaries = {}
    total_nc = 0
    total_iso_viol = 0
    min_cert_ok = 1.0
    n_contended_vp = 0

    for tier in ("lo", "hi"):
        tallies = {
            comp: {em: dict(WIN=0, LOSS=0, TIE=0, INVALID_ISO=0, INVALID_NC=0) for em in ("P1", "P2_warm")}
            for comp in ("fix_iso_cert", "wt", "si")
        }
        scaling_agg = {
            m: dict(S2_warm=[], eff_cores_P2w=[], imb_P2w=[])
            for m in ("vp", "fix_iso_cert", "wt", "si")
        }
        t_cases = [c for c in results["cases"].values() if c["tier"] == tier]
        for cdata in t_cases:
            for m in ("vp", "fix_iso_cert", "wt", "si"):
                me = cdata["methods"][m]
                total_nc += int(me["nc"])
                if "cert_ok_rate" in me:
                    min_cert_ok = min(min_cert_ok, float(me["cert_ok_rate"]))
                scaling_agg[m]["S2_warm"].append(me["scaling"]["S2_warm"]["paired_median"])
                scaling_agg[m]["eff_cores_P2w"].append(me["P2_warm"]["eff_cores"])
                scaling_agg[m]["imb_P2w"].append(me["P2_warm"]["load_imbalance_median"])
            if cdata["methods"]["vp"]["P2_warm"]["eff_cores"] < 1.5:
                n_contended_vp += 1
            for comp in ("fix_iso_cert", "wt", "si"):
                c = cdata["comparisons"][comp]
                if not c["strict_iso_ok"]:
                    total_iso_viol += 1
                for em in ("P1", "P2_warm"):
                    tallies[comp][em][c["by_mode"][em]["verdict_vp"]] += 1

        sc_sum = {}
        for m, d in scaling_agg.items():
            sc_sum[m] = {
                k: dict(median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)))
                for k, v in d.items()
            }
        tier_summaries[tier] = dict(n_cases=len(t_cases), tallies=tallies, scaling_summary=sc_sum)

    h2h_vs_15 = {}
    for ck, cdata in results["cases"].items():
        if cdata["tier"] != "lo":
            continue
        k15 = f"{cdata['op_name']}|{cdata['vtype']}|K={cdata['K']}"
        c15 = prior15["cases"][k15]
        h2h_vs_15[k15] = dict(
            audit15_vp_S2_warm=c15["methods"]["vp"]["scaling"]["S2_warm"]["paired_median"],
            audit16_vp_S2_warm=cdata["methods"]["vp"]["scaling"]["S2_warm"]["paired_median"],
            audit15_vp_eff_cores=c15["methods"]["vp"]["P2_warm"]["eff_cores"],
            audit16_vp_eff_cores=cdata["methods"]["vp"]["P2_warm"]["eff_cores"],
            verdicts_P2_warm={
                comp: dict(
                    audit15=c15["comparisons"][comp]["by_mode"]["P2_warm"]["verdict_vp"],
                    audit16=cdata["comparisons"][comp]["by_mode"]["P2_warm"]["verdict_vp"],
                    audit15_wall_sp=c15["comparisons"][comp]["by_mode"]["P2_warm"]["wall_speedup_vp"]["paired_median"],
                    audit16_wall_sp=cdata["comparisons"][comp]["by_mode"]["P2_warm"]["wall_speedup_vp"]["paired_median"],
                    audit15_cpu_sp=c15["comparisons"][comp]["by_mode"]["P2_warm"]["cpu_speedup_vp"]["paired_median"],
                    audit16_cpu_sp=cdata["comparisons"][comp]["by_mode"]["P2_warm"]["cpu_speedup_vp"]["paired_median"],
                )
                for comp in ("fix_iso_cert", "wt", "si")
            },
        )

    results["summary"] = dict(
        by_tier=tier_summaries,
        head_to_head_lo_vs_audit15=h2h_vs_15,
        total_nc=int(total_nc),
        total_strict_iso_violations=int(total_iso_viol),
        min_cert_ok_rate=float(min_cert_ok),
        n_contended_vp_eff_cores_lt_1_5=int(n_contended_vp),
    )
    results["hardware"]["end_loadavg"] = list(os.getloadavg())
    results["total_wall_seconds"] = float(prev_wall + (time.perf_counter() - t_global0))
    out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 112, flush=True)
    print(f"AUDIT #16 COMPLETE | wall={results['total_wall_seconds']:.1f}s | nc={total_nc} | iso_viol={total_iso_viol} | min_cert={min_cert_ok:.4f} | contended_vp={n_contended_vp}/{len(shuffled_specs)}", flush=True)
    print("=" * 112, flush=True)
    for tier in ("lo", "hi"):
        ts = tier_summaries[tier]
        print(f"\n--- TIER {tier.upper()} ({ts['n_cases']} cases) ---", flush=True)
        for comp in ("fix_iso_cert", "wt", "si"):
            t1, t2 = ts["tallies"][comp]["P1"], ts["tallies"][comp]["P2_warm"]
            print(
                f"  vp vs {comp:12s} | P1: {t1['WIN']}W/{t1['TIE']}T/{t1['LOSS']}L "
                f"| P2_warm: {t2['WIN']}W/{t2['TIE']}T/{t2['LOSS']}L",
                flush=True,
            )
        for m in ("vp", "fix_iso_cert", "wt", "si"):
            sd = ts["scaling_summary"][m]
            print(
                f"  {m:12s}: S2_warm={sd['S2_warm']['median']:.2f}x [{sd['S2_warm']['min']:.2f}, {sd['S2_warm']['max']:.2f}] "
                f"| ec={sd['eff_cores_P2w']['median']:.2f} | imb={sd['imb_P2w']['median']:.2f}",
                flush=True,
            )
    print(f"\nSAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
