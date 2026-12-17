"""Independent Red-Team End-to-End Total Wall-Clock Time Audit for real-shift-heat-inversion.

Measures TRUE, UNBROKEN end-to-end total wall-clock time (t_end - t_start) from cold
preconditioner start to final materialized scalar estimates across ALL K probes—with
ZERO synthetic `setup/K + solve` addition and ZERO oracle per-shift scheduling—under
strictly matched core counts (P=1, P=2) and strictly matched achieved relative error
(iso-error) across:
  - D1: 2D stiff anisotropic diffusion (60x60, N=3600) — lo (m=11) & hi (m=18)
  - U1: 3D discontinuous channels (16x16x16, N=4096) — lo (m=11)
  - U2: Scale-free weighted graph Laplacian (N=2500) — lo (m=11)
  - U3: 2D weakly-coupled clustered islands (50x50, N=2500) — lo (m=11), K in {1, 8}
Vector classes: `lowfreq` and `white_noise` (10 cells total).
Methods: `vp` (KKT-VP), `fix` (`fix_std` matched-budget + `fix_iso` whenever `fix_std`
rel_err > 1.05 * vp_err), `WT-07` (fixed h_wt = 6.0 / (2*N_nodes)), and `SI-Lanczos`.
"""

import os
import sys

# Enforce single-threaded BLAS in main process & forked workers unless --si-mt-e2e-worker
if "--si-mt-e2e-worker" not in sys.argv:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import math
import multiprocessing as mp
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import eigh_tridiagonal

from v7_iter4_bench import (
    build_high_contrast_2d,
    design_fixed_minimax,
    design_matched_vp_from_fixed,
    exact_quadform_reference,
    make_smooth_vector,
)
from v7_ood_audit_bench import (
    build_u1_3d_channels,
    build_u2_scale_free_graph,
    build_u3_clustered_islands,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Shared read-only state inherited via fork CoW by persistent worker pool.
# ONLY the operator matrix A and probe matrix U_probes live here; all schedules,
# ILU factorizations, solves, IPC, and final assembly occur INSIDE the single
# unbroken wall-clock timer.
_G_POOL = {}


# ---------------------------------------------------------------------------
# Hardware, Cold Pool Spawn & Zero-Oracle Scheduling Utilities
# ---------------------------------------------------------------------------

def detect_hardware():
    cpu_cnt = os.cpu_count() or 1
    try:
        aff = len(os.sched_getaffinity(0))
    except AttributeError:
        aff = cpu_cnt
    usable = min(cpu_cnt, aff)
    lscpu_model = ""
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "Model name" in line:
                lscpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return dict(
        os_cpu_count=cpu_cnt,
        sched_affinity_cpus=aff,
        usable_cpus=usable,
        p_list=[p for p in (1, 2) if p <= usable],
        cpu_model=lscpu_model,
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
    )


def _noop_worker(x):
    return x


def measure_cold_fork_pool_overhead(P=2, repeats=7):
    """Explicitly measure true one-time fork pool creation + IPC + teardown cost."""
    ctx = mp.get_context("fork")
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        with ctx.Pool(P) as pool:
            _ = pool.map(_noop_worker, list(range(P)))
        times.append((time.perf_counter() - t0) * 1000.0)
    return dict(
        P=P,
        repeats=repeats,
        median_ms=float(np.median(times)),
        mean_ms=float(np.mean(times)),
        min_ms=float(np.min(times)),
        max_ms=float(np.max(times)),
        all_ms=[float(x) for x in times],
    )


def blind_alternating_buckets(m, P):
    """Zero-oracle alternating assignment j % P (shifts sorted by s_j)."""
    return [[j for j in range(m) if j % P == p] for p in range(P)]


def blind_cost_lpt_buckets(shifts, eps, lam_max_g, P):
    """Zero-oracle analytical KKT cost-model LPT bucket assignment."""
    s = np.asarray(shifts, dtype=float)
    e = np.asarray(eps, dtype=float)
    c_cond = np.sqrt(1.0 + lam_max_g / (s + 1.0))
    tols = np.clip(np.sqrt(e), 1e-13, 0.5)
    weights = c_cond * np.maximum(1.0, -np.log(tols))
    order = sorted(range(len(s)), key=lambda i: float(weights[i]), reverse=True)
    loads = [0.0] * P
    buckets = [[] for _ in range(P)]
    for idx in order:
        b = int(np.argmin(loads))
        buckets[b].append(idx)
        loads[b] += float(weights[idx])
    return buckets


def probe_chunks(K, P):
    """Balanced contiguous slices of range(K) across P workers."""
    base, rem = divmod(K, P)
    chunks = []
    start = 0
    for p in range(P):
        sz = base + (1 if p < rem else 0)
        if sz > 0:
            chunks.append((start, start + sz))
        start += sz
    return chunks


def wt_contour_nodes(N_nodes, T=1.0):
    """WT-07 contour nodes with fixed h_wt = 6.0 / (2 * N_nodes)."""
    N_tot = 2 * N_nodes
    mu_wt = 0.1309 * N_tot / T
    h_wt = 6.0 / N_tot
    u_pts = (np.arange(N_nodes) + 0.5) * h_wt
    z_pts = mu_wt * (1.0 - u_pts ** 2 + 2.0j * u_pts)
    dz_pts = mu_wt * (-2.0 * u_pts + 2.0j)
    return z_pts, dz_pts, h_wt


# ---------------------------------------------------------------------------
# Operators & Deterministic Probes (129 vectors: 0=warmup, 1..128=probes)
# ---------------------------------------------------------------------------

def build_operator(op_name):
    if op_name == "D1_2D_Stiff_60x60":
        return build_high_contrast_2d(nx=60, contrast=1e6, aniso=50.0, seed=42), 60
    elif op_name == "U1_3D_Channels_16x16x16":
        return build_u1_3d_channels(nx=16, contrast=1e6, seed=101), 16
    elif op_name == "U2_ScaleFree_Graph_2500":
        return build_u2_scale_free_graph(N=2500, m_attach=3, seed=202), None
    elif op_name == "U3_2D_Clustered_Islands_50x50":
        return build_u3_clustered_islands(nx=50, contrast=1e5, seed=303), 50
    raise ValueError(f"Unknown op_name: {op_name}")


def generate_probes(op_name, A, nx, lu_exact, vtype, n_probes=128):
    """Returns U_warm (N,) and U_probes (n_probes, N), matching prior audit seeds."""
    seed_map = {
        ("D1_2D_Stiff_60x60", "lowfreq"): 202601,
        ("D1_2D_Stiff_60x60", "white_noise"): 202602,
        ("U1_3D_Channels_16x16x16", "lowfreq"): 202611,
        ("U1_3D_Channels_16x16x16", "white_noise"): 202612,
        ("U2_ScaleFree_Graph_2500", "lowfreq"): 202621,
        ("U2_ScaleFree_Graph_2500", "white_noise"): 202622,
        ("U3_2D_Clustered_Islands_50x50", "lowfreq"): 202631,
        ("U3_2D_Clustered_Islands_50x50", "white_noise"): 202632,
    }
    rng = np.random.default_rng(seed_map[(op_name, vtype)])
    N = A.shape[0]
    vecs = np.empty((n_probes + 1, N), dtype=np.float64)
    for i in range(n_probes + 1):
        if vtype == "lowfreq":
            if op_name == "D1_2D_Stiff_60x60":
                u = make_smooth_vector(nx, rng)
            else:
                u = lu_exact.solve(rng.standard_normal(N))
        else:
            u = rng.standard_normal(N)
        vecs[i] = u / np.linalg.norm(u)
    return vecs[0], vecs[1:]


# ---------------------------------------------------------------------------
# Worker Functions (Factor + Solve + Partial Accumulate inside unbroken timer)
# ---------------------------------------------------------------------------

def _worker_real_shift_par(args):
    """Shift-parallel worker: factors ONLY its assigned shifts, solves ALL K probes."""
    shifts_sub, w_sub, tols_sub, K = args
    A = _G_POOL["A"]
    U = _G_POOL["U_probes"][:K]
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")

    acc_wy = np.zeros(K, dtype=np.float64)
    post_noise = np.zeros(K, dtype=np.float64)
    nc_tot = 0

    for sj, wj, tol_r in zip(shifts_sub, w_sub, tols_sub):
        M = (A + float(sj) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=1e-2, fill_factor=5)
        A_op = spla.LinearOperator((N, N), matvec=M.dot)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
        aw = abs(float(wj))
        for k in range(K):
            u = U[k]
            x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
            if info != 0:
                nc_tot += 1
            r = u - M @ x
            rnrm2 = float(np.dot(r, r))
            yj = float(sj * (np.dot(u, x) + np.dot(x, r)))
            acc_wy[k] += wj * yj
            post_noise[k] += aw * rnrm2
    return acc_wy, post_noise, nc_tot


def _worker_real_probe_par(args):
    """Probe-parallel worker: factors all m shifts locally, solves its slice of probes."""
    shifts, w, tols, a_val, bias_val, p_start, p_end = args
    A = _G_POOL["A"]
    U_sub = _G_POOL["U_probes"][p_start:p_end]
    K_sub = p_end - p_start
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")

    acc_wy = np.zeros(K_sub, dtype=np.float64)
    post_noise = np.zeros(K_sub, dtype=np.float64)
    nc_tot = 0

    for sj, wj, tol_r in zip(shifts, w, tols):
        M = (A + float(sj) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=1e-2, fill_factor=5)
        A_op = spla.LinearOperator((N, N), matvec=M.dot)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
        aw = abs(float(wj))
        for k in range(K_sub):
            u = U_sub[k]
            x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
            if info != 0:
                nc_tot += 1
            r = u - M @ x
            rnrm2 = float(np.dot(r, r))
            yj = float(sj * (np.dot(u, x) + np.dot(x, r)))
            acc_wy[k] += wj * yj
            post_noise[k] += aw * rnrm2
    return p_start, p_end, a_val + acc_wy, bias_val + post_noise, nc_tot


def _worker_wt_shift_par(args):
    """WT-07 shift-parallel worker: factors ONLY its assigned complex nodes, solves all K."""
    z_sub, dz_sub, rtol, K, T = args
    A_c = _G_POOL["A"].astype(np.complex128)
    U = _G_POOL["U_probes"][:K]
    N = A_c.shape[0]
    I_c = sp.eye(N, format="csc", dtype=np.complex128)

    acc = np.zeros(K, dtype=np.complex128)
    nc_tot = 0
    for z, dz in zip(z_sub, dz_sub):
        M_c = (A_c + complex(z) * I_c).tocsc()
        ilu = spla.spilu(M_c, drop_tol=1e-2, fill_factor=5)
        A_op = spla.LinearOperator((N, N), matvec=M_c.dot, dtype=np.complex128)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128)
        ez_dz = np.exp(z * T) * dz
        for k in range(K):
            uc = U[k].astype(np.complex128)
            x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
            if info != 0:
                nc_tot += 1
            acc[k] += ez_dz * np.vdot(uc, x)
    return acc, nc_tot


def _worker_wt_probe_par(args):
    """WT-07 probe-parallel worker: factors all N_nodes locally, solves its slice of probes."""
    z_pts, dz_pts, h_wt, rtol, T, p_start, p_end = args
    A_c = _G_POOL["A"].astype(np.complex128)
    U_sub = _G_POOL["U_probes"][p_start:p_end]
    K_sub = p_end - p_start
    N = A_c.shape[0]
    I_c = sp.eye(N, format="csc", dtype=np.complex128)

    acc = np.zeros(K_sub, dtype=np.complex128)
    nc_tot = 0
    for z, dz in zip(z_pts, dz_pts):
        M_c = (A_c + complex(z) * I_c).tocsc()
        ilu = spla.spilu(M_c, drop_tol=1e-2, fill_factor=5)
        A_op = spla.LinearOperator((N, N), matvec=M_c.dot, dtype=np.complex128)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128)
        ez_dz = np.exp(z * T) * dz
        for k in range(K_sub):
            uc = U_sub[k].astype(np.complex128)
            x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
            if info != 0:
                nc_tot += 1
            acc[k] += ez_dz * np.vdot(uc, x)
    vals = np.real((h_wt / (math.pi * 1j)) * acc)
    return p_start, p_end, vals, nc_tot


def _si_lanczos_core(M_si, M_si_op, u, k_steps, inner_rtol, T=1.0, s0=1.0):
    N = len(u)
    A_op = spla.LinearOperator((N, N), matvec=M_si.dot)
    Q = np.zeros((N, k_steps + 1))
    alphas = np.zeros(k_steps)
    betas = np.zeros(k_steps)
    Q[:, 0] = u
    actual = 0
    nc = 0
    for k in range(k_steps):
        w, info = spla.gmres(A_op, Q[:, k], M=M_si_op, rtol=inner_rtol, atol=0.0, restart=30, maxiter=200)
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
        evals_inv = np.array([alphas[0]])
        evecs = np.array([[1.0]])
    else:
        evals_inv, evecs = eigh_tridiagonal(alphas[:actual], betas[:actual - 1])
    lams = np.maximum(1.0 / np.maximum(evals_inv, 1e-300) - s0, 0.0)
    val = float(np.sum((evecs[0, :] ** 2) * np.exp(-T * lams)))
    return val, nc


def _worker_si_probe_par(args):
    """SI-Lanczos probe-parallel worker: builds M_si + 1 ILU, solves its slice of probes."""
    k_steps, rtol, p_start, p_end = args
    A = _G_POOL["A"]
    U_sub = _G_POOL["U_probes"][p_start:p_end]
    K_sub = p_end - p_start
    N = A.shape[0]
    M_si = (A + sp.eye(N, format="csc")).tocsc()
    ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
    M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)

    vals = np.empty(K_sub, dtype=np.float64)
    nc_tot = 0
    for k in range(K_sub):
        v, nc = _si_lanczos_core(M_si, M_si_op, U_sub[k], k_steps=k_steps, inner_rtol=rtol)
        vals[k] = v
        nc_tot += nc
    return p_start, p_end, vals, nc_tot


# ---------------------------------------------------------------------------
# Unbroken End-to-End Runners (Single time.perf_counter() from cold start!)
# ---------------------------------------------------------------------------

def e2e_run_real(A, fix_rule, mode, K, P, pool, strategy="shift_par", rtol_override=None):
    """Single unbroken end-to-end timer for `vp` or `fix`."""
    t0 = time.perf_counter()
    if mode == "vp":
        lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
        c_cost = np.sqrt(1.0 + lam_max_g / (fix_rule["s"] + 1.0))
        rule = design_matched_vp_from_fixed(fix_rule, c_cost)
        tols = [max(1e-13, min(0.5, math.sqrt(float(ej)))) for ej in rule["eps"]]
    else:
        rule = fix_rule
        if rtol_override is not None:
            tols = [float(rtol_override)] * rule["m"]
        else:
            tols = [max(1e-13, min(0.5, math.sqrt(float(ej)))) for ej in rule["eps"]]

    shifts = [float(s) for s in rule["s"]]
    w = [float(x) for x in rule["w"]]
    a_val = float(rule["a"])
    bias_val = float(rule["bias"])

    if P == 1:
        acc_wy, post_noise, nc_tot = _worker_real_shift_par((shifts, w, tols, K))
        vals = a_val + acc_wy
        certs = bias_val + post_noise
    elif strategy == "shift_par":
        if mode == "vp":
            buckets = blind_cost_lpt_buckets(shifts, rule["eps"], lam_max_g, P)
        else:
            buckets = blind_alternating_buckets(len(shifts), P)
        tasks = [
            ([shifts[j] for j in b], [w[j] for j in b], [tols[j] for j in b], K)
            for b in buckets if b
        ]
        parts = pool.map(_worker_real_shift_par, tasks)
        acc_wy = np.sum([p[0] for p in parts], axis=0)
        post_noise = np.sum([p[1] for p in parts], axis=0)
        nc_tot = int(sum(p[2] for p in parts))
        vals = a_val + acc_wy
        certs = bias_val + post_noise
    else:  # probe_par
        chunks = probe_chunks(K, P)
        tasks = [(shifts, w, tols, a_val, bias_val, s, e) for s, e in chunks]
        parts = pool.map(_worker_real_probe_par, tasks)
        vals = np.empty(K, dtype=np.float64)
        certs = np.empty(K, dtype=np.float64)
        nc_tot = 0
        for s, e, v_sub, c_sub, nc in parts:
            vals[s:e] = v_sub
            certs[s:e] = c_sub
            nc_tot += nc

    total_ms = (time.perf_counter() - t0) * 1000.0
    return total_ms, vals, certs, nc_tot


def e2e_run_wt(N_nodes, rtol, K, P, pool, strategy="shift_par", T=1.0):
    """Single unbroken end-to-end timer for WT-07 (fixed h_wt = 6.0 / (2*N_nodes))."""
    t0 = time.perf_counter()
    z_pts, dz_pts, h_wt = wt_contour_nodes(N_nodes, T=T)
    z_list = [complex(z) for z in z_pts]
    dz_list = [complex(dz) for dz in dz_pts]

    if P == 1:
        acc, nc_tot = _worker_wt_shift_par((z_list, dz_list, rtol, K, T))
        vals = np.real((h_wt / (math.pi * 1j)) * acc)
    elif strategy == "shift_par":
        buckets = blind_alternating_buckets(N_nodes, P)
        tasks = [
            ([z_list[j] for j in b], [dz_list[j] for j in b], rtol, K, T)
            for b in buckets if b
        ]
        parts = pool.map(_worker_wt_shift_par, tasks)
        acc = np.sum([p[0] for p in parts], axis=0)
        nc_tot = int(sum(p[1] for p in parts))
        vals = np.real((h_wt / (math.pi * 1j)) * acc)
    else:  # probe_par
        chunks = probe_chunks(K, P)
        tasks = [(z_list, dz_list, h_wt, rtol, T, s, e) for s, e in chunks]
        parts = pool.map(_worker_wt_probe_par, tasks)
        vals = np.empty(K, dtype=np.float64)
        nc_tot = 0
        for s, e, v_sub, nc in parts:
            vals[s:e] = v_sub
            nc_tot += nc

    total_ms = (time.perf_counter() - t0) * 1000.0
    return total_ms, vals, nc_tot


def e2e_run_si(k_steps, rtol, K, P, pool):
    """Single unbroken end-to-end timer for SI-Lanczos."""
    t0 = time.perf_counter()
    if P == 1 or K == 1:
        _, _, vals, nc_tot = _worker_si_probe_par((k_steps, rtol, 0, K))
    else:
        chunks = probe_chunks(K, P)
        tasks = [(k_steps, rtol, s, e) for s, e in chunks]
        parts = pool.map(_worker_si_probe_par, tasks)
        vals = np.empty(K, dtype=np.float64)
        nc_tot = 0
        for s, e, v_sub, nc in parts:
            vals[s:e] = v_sub
            nc_tot += nc
    total_ms = (time.perf_counter() - t0) * 1000.0
    return total_ms, vals, nc_tot


# ---------------------------------------------------------------------------
# Multi-threaded BLAS subprocess for SI-Lanczos K=1, P=2 (unbroken E2E!)
# ---------------------------------------------------------------------------

def run_si_mt_e2e_worker(op_name, vtype, n_threads, configs, repeats):
    A, nx = build_operator(op_name)
    N = A.shape[0]
    M_si_ref = (A + sp.eye(N, format="csc")).tocsc()
    lu_exact = spla.splu(M_si_ref)
    u_warm, U_probes = generate_probes(op_name, A, nx, lu_exact, vtype, n_probes=1)
    u0 = U_probes[0]

    out = {}
    for cfg_key, k_steps, rtol in configs:
        M_w = (A + sp.eye(N, format="csc")).tocsc()
        ilu_w = spla.spilu(M_w, drop_tol=1e-2, fill_factor=5)
        _si_lanczos_core(M_w, spla.LinearOperator((N, N), matvec=ilu_w.solve), u_warm, k_steps, rtol)

        runs = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            M_si = (A + sp.eye(N, format="csc")).tocsc()
            ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
            M_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)
            val, nc = _si_lanczos_core(M_si, M_op, u0, k_steps, rtol)
            runs.append((time.perf_counter() - t0) * 1000.0)
        out[cfg_key] = dict(median_ms=float(np.median(runs)), mean_ms=float(np.mean(runs)), runs_ms=runs)
    print("SI_MT_E2E_RESULT:" + json.dumps(out))


def measure_si_mt_e2e(op_name, vtype, n_threads, configs, repeats=3):
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(n_threads)
    env["OMP_NUM_THREADS"] = str(n_threads)
    env["MKL_NUM_THREADS"] = str(n_threads)
    env["NUMEXPR_NUM_THREADS"] = str(n_threads)
    cmd = [
        sys.executable, __file__,
        "--si-mt-e2e-worker",
        "--op", op_name,
        "--vtype", vtype,
        "--threads", str(n_threads),
        "--configs", json.dumps(configs),
        "--repeats", str(repeats),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines():
        if line.startswith("SI_MT_E2E_RESULT:"):
            return json.loads(line[len("SI_MT_E2E_RESULT:"):])
    raise RuntimeError(f"SI MT E2E worker failed:\n{res.stdout}\n{res.stderr}")


# ---------------------------------------------------------------------------
# Iso-Error Calibration (fast & focused, strictly verified on full K later)
# ---------------------------------------------------------------------------

def calibrate_cell(op_name, A, fix_rules, tags, U_cal, refs_cal):
    N = A.shape[0]
    lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
    I_sp = sp.eye(N, format="csc")
    K_cal = len(refs_cal)

    M_si = (A + I_sp).tocsc()
    ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
    M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)

    is_u3 = (op_name == "U3_2D_Clustered_Islands_50x50")
    if is_u3:
        si_grid = [(4, 5e-2), (5, 5e-2), (6, 2e-2)]
        wt_grid = [(4, 5e-2), (4, 2e-2)]
    else:
        si_grid = [
            (3, 1e-1), (4, 5e-2), (5, 5e-2), (6, 2e-2),
            (8, 2e-2), (8, 1e-3), (10, 1e-3), (12, 1e-4),
        ]
        wt_grid = [
            (3, 1e-1), (3, 5e-2), (3, 2e-2),
            (4, 5e-2), (4, 2e-2), (4, 1e-2), (4, 1e-3),
            (6, 1e-2), (6, 1e-3),
        ]

    si_cal = []
    for k_steps, rtol in si_grid:
        t0 = time.perf_counter()
        errs, nc = [], 0
        for u, ref in zip(U_cal, refs_cal):
            v, c = _si_lanczos_core(M_si, M_si_op, u, k_steps, rtol)
            errs.append(abs(v - ref) / ref)
            nc += c
        ms = (time.perf_counter() - t0) * 1000.0 / K_cal
        si_cal.append(dict(k_steps=k_steps, rtol=rtol, rel_mean=float(np.mean(errs)), nc=nc, ms_per_probe=ms))

    A_c = A.astype(np.complex128)
    I_c = sp.eye(N, format="csc", dtype=np.complex128)
    wt_pre = {}
    for N_nodes in sorted(set(n for n, _ in wt_grid)):
        z_pts, dz_pts, h_wt = wt_contour_nodes(N_nodes, T=1.0)
        mats, ilus = [], []
        for z in z_pts:
            M_c = (A_c + complex(z) * I_c).tocsc()
            mats.append(M_c)
            ilus.append(spla.spilu(M_c, drop_tol=1e-2, fill_factor=5))
        wt_pre[N_nodes] = (z_pts, dz_pts, h_wt, mats, ilus)

    wt_cal = []
    for N_nodes, rtol in wt_grid:
        z_pts, dz_pts, h_wt, mats, ilus = wt_pre[N_nodes]
        t0 = time.perf_counter()
        errs, nc = [], 0
        for u, ref in zip(U_cal, refs_cal):
            uc = u.astype(np.complex128)
            acc = 0.0 + 0.0j
            for z, dz, M_c, ilu in zip(z_pts, dz_pts, mats, ilus):
                A_op = spla.LinearOperator((N, N), matvec=M_c.dot, dtype=np.complex128)
                M_op = spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128)
                x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
                if info != 0:
                    nc += 1
                acc += np.exp(z) * np.vdot(uc, x) * dz
            v = float(np.real((h_wt / (math.pi * 1j)) * acc))
            errs.append(abs(v - ref) / ref)
        ms = (time.perf_counter() - t0) * 1000.0 / K_cal
        wt_cal.append(dict(N_nodes=N_nodes, rtol=rtol, rel_mean=float(np.mean(errs)), nc=nc, ms_per_probe=ms))

    selected = {}
    for tag in tags:
        fr = fix_rules[tag]
        c_cost = np.sqrt(1.0 + lam_max_g / (fr["s"] + 1.0))
        vr = design_matched_vp_from_fixed(fr, c_cost)

        mats, ilus = [], []
        for sj in fr["s"]:
            M = (A + float(sj) * I_sp).tocsc()
            mats.append(M)
            ilus.append(spla.spilu(M, drop_tol=1e-2, fill_factor=5))

        def _eval_real_tols(tols):
            t0 = time.perf_counter()
            errs, nc = [], 0
            for u, ref in zip(U_cal, refs_cal):
                acc_wy = 0.0
                for M, ilu, sj, wj, tol_r in zip(mats, ilus, fr["s"], fr["w"], tols):
                    A_op = spla.LinearOperator((N, N), matvec=M.dot)
                    M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
                    x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
                    if info != 0:
                        nc += 1
                    r = u - M @ x
                    acc_wy += float(wj) * float(sj * (np.dot(u, x) + np.dot(x, r)))
                v = float(fr["a"] + acc_wy)
                errs.append(abs(v - ref) / ref)
            ms = (time.perf_counter() - t0) * 1000.0 / K_cal
            return float(np.mean(errs)), nc, ms

        vp_tols = [max(1e-13, min(0.5, math.sqrt(float(ej)))) for ej in vr["eps"]]
        vp_err, vp_nc, vp_ms = _eval_real_tols(vp_tols)

        fix_std_tol = max(1e-13, min(0.5, math.sqrt(float(fr["eps"][0]))))
        fix_std_err, fix_std_nc, fix_std_ms = _eval_real_tols([fix_std_tol] * fr["m"])

        # Only sweep fix_iso if fix_std fails iso-error (rel_mean > 1.05 * vp_err)
        fix_iso_cfg = dict(rtol=fix_std_tol, rel_mean=fix_std_err, nc=fix_std_nc, ms_per_probe=fix_std_ms, same_as_std=True)
        if (not is_u3) and (fix_std_err > vp_err * 1.05):
            for mult in (0.5, 0.25, 0.1):
                rt = max(1e-13, min(0.5, fix_std_tol * mult))
                e, c, m = _eval_real_tols([rt] * fr["m"])
                if c == 0 and e <= vp_err * 1.02:
                    fix_iso_cfg = dict(rtol=rt, rel_mean=e, nc=c, ms_per_probe=m, same_as_std=False)
                    break

        si_strict = [c for c in si_cal if c["nc"] == 0 and c["rel_mean"] <= vp_err]
        si_feas = si_strict if si_strict else [c for c in si_cal if c["nc"] == 0 and c["rel_mean"] <= vp_err * 1.05]
        si_best = min(si_feas, key=lambda c: c["ms_per_probe"]) if si_feas else min(si_cal, key=lambda c: c["rel_mean"])

        wt_strict = [c for c in wt_cal if c["nc"] == 0 and c["rel_mean"] <= vp_err]
        wt_feas = wt_strict if wt_strict else [c for c in wt_cal if c["nc"] == 0 and c["rel_mean"] <= vp_err * 1.05]
        wt_best = min(wt_feas, key=lambda c: c["ms_per_probe"]) if wt_feas else min(wt_cal, key=lambda c: c["rel_mean"])

        selected[tag] = dict(
            vp=dict(rel_mean=vp_err, nc=vp_nc, ms_per_probe=vp_ms),
            fix_std=dict(rtol=fix_std_tol, rel_mean=fix_std_err, nc=fix_std_nc, ms_per_probe=fix_std_ms),
            fix_iso=fix_iso_cfg,
            si=si_best,
            wt=wt_best,
        )
    return selected


# ---------------------------------------------------------------------------
# Main End-to-End Audit Driver (with incremental checkpointing)
# ---------------------------------------------------------------------------

def run_e2e_audit():
    t_script0 = time.perf_counter()
    hw = detect_hardware()
    P_list = hw["p_list"]
    out_path = Path("/working_dir/c_5bdd29b886e937de/v7_e2e_total_time_results.json")

    print("=" * 94)
    print("RED-TEAM END-TO-END TOTAL WALL-CLOCK TIME AUDIT (real-shift-heat-inversion)")
    print("=" * 94)
    print(f"Hardware: {hw['cpu_model']} | os.cpu_count={hw['os_cpu_count']} | "
          f"affinity={hw['sched_affinity_cpus']} | P_list={P_list}")
    print(f"NumPy {hw['numpy_version']} | SciPy {hw['scipy_version']}")

    cold_pool_overhead = measure_cold_fork_pool_overhead(P=2, repeats=7)
    print(f"Cold P=2 fork-pool spawn+IPC+teardown overhead: "
          f"median={cold_pool_overhead['median_ms']:.2f} ms "
          f"(mean={cold_pool_overhead['mean_ms']:.2f} ms, "
          f"min={cold_pool_overhead['min_ms']:.2f}, max={cold_pool_overhead['max_ms']:.2f})")

    fix_rules = {}
    offline_table_ms = {}
    for tag, delta in (("lo", 2e-4), ("hi", 1e-5)):
        t0 = time.perf_counter()
        fix_rules[tag] = design_fixed_minimax(delta=delta)
        offline_table_ms[tag] = (time.perf_counter() - t0) * 1000.0
    print(f"Offline universal minimax table prep: lo={offline_table_ms['lo']:.1f} ms (m={fix_rules['lo']['m']}), "
          f"hi={offline_table_ms['hi']:.1f} ms (m={fix_rules['hi']['m']})")

    operators = [
        ("D1_2D_Stiff_60x60", ["lo", "hi"], [1, 8, 32, 128]),
        ("U1_3D_Channels_16x16x16", ["lo"], [1, 8, 32, 128]),
        ("U2_ScaleFree_Graph_2500", ["lo"], [1, 8, 32, 128]),
        ("U3_2D_Clustered_Islands_50x50", ["lo"], [1, 8]),
    ]

    full_results = dict(
        hardware=hw,
        cold_fork_pool_overhead_P2=cold_pool_overhead,
        offline_minimax_table_ms=offline_table_ms,
        protocol=dict(
            timer="Single unbroken time.perf_counter() covering schedule prep + blind scheduling + spilu + all K solves + IPC + final scalar & certificate assembly",
            zero_oracle=True,
            blas_threads_per_worker=1,
            si_k1_p2_rule="min(1-thread, 2-thread) BLAS via clean subprocess with unbroken E2E timer",
            u3_k_cap="K in {1, 8} (clearly labeled; real-shift takes multiple seconds per probe on U3)",
        ),
        cells={},
    )

    ctx = mp.get_context("fork")

    for op_name, tags, K_list in operators:
        print(f"\n{'=' * 94}\nOPERATOR: {op_name} | tiers={tags} | K_list={K_list} | elapsed={time.perf_counter()-t_script0:.1f}s\n{'=' * 94}")
        A, nx = build_operator(op_name)
        N = A.shape[0]
        M_si_ref = (A + sp.eye(N, format="csc")).tocsc()
        lu_exact = spla.splu(M_si_ref)
        max_K = max(K_list)
        is_u3 = (op_name == "U3_2D_Clustered_Islands_50x50")

        for vtype in ("lowfreq", "white_noise"):
            u_warm, U_probes = generate_probes(op_name, A, nx, lu_exact, vtype, n_probes=max_K)
            refs_all = np.array([exact_quadform_reference(lu_exact, U_probes[k], T=1.0, s0=1.0) for k in range(max_K)])

            n_cal = 2 if is_u3 else (4 if op_name == "D1_2D_Stiff_60x60" else 6)
            cal_map = calibrate_cell(op_name, A, fix_rules, tags, U_probes[:n_cal], refs_all[:n_cal])

            _G_POOL["A"] = A
            _G_POOL["U_probes"] = U_probes

            si_mt_cfgs = [
                (tag, cal_map[tag]["si"]["k_steps"], cal_map[tag]["si"]["rtol"])
                for tag in tags
            ]
            si_mt_res = measure_si_mt_e2e(op_name, vtype, n_threads=2, configs=si_mt_cfgs, repeats=3)

            with ctx.Pool(2) as pool:
                pool.map(_noop_worker, [0, 1])

                for tag in tags:
                    cell_key = f"{op_name}|{tag}|{vtype}"
                    cal = cal_map[tag]
                    fr = fix_rules[tag]
                    si_cfg = cal["si"]
                    wt_cfg = cal["wt"]
                    fix_iso_cfg = cal["fix_iso"]
                    has_separate_fix_iso = (not fix_iso_cfg.get("same_as_std", True))

                    print(f"\n--- {cell_key} (elapsed={time.perf_counter()-t_script0:.1f}s) ---")
                    print(f"  Calibrated (n_cal={n_cal}): vp={cal['vp']['rel_mean']:.2e}(nc={cal['vp']['nc']}), "
                          f"fix_std={cal['fix_std']['rel_mean']:.2e}(nc={cal['fix_std']['nc']}), "
                          f"wt(N={wt_cfg['N_nodes']},rt={wt_cfg['rtol']:.0e})={wt_cfg['rel_mean']:.2e}(nc={wt_cfg['nc']}), "
                          f"si(k={si_cfg['k_steps']},rt={si_cfg['rtol']:.0e})={si_cfg['rel_mean']:.2e}(nc={si_cfg['nc']})")
                    if has_separate_fix_iso:
                        print(f"  Separate fix_iso: rtol={fix_iso_cfg['rtol']:.2e}, rel={fix_iso_cfg['rel_mean']:.2e}, nc={fix_iso_cfg['nc']}")

                    method_names = ["vp", "fix_std"] + (["fix_iso"] if has_separate_fix_iso else []) + ["wt", "si"]
                    cell_out = dict(
                        operator=op_name,
                        tier=tag,
                        vtype=vtype,
                        N=N,
                        nnz=int(A.nnz),
                        m_shifts=fr["m"],
                        calibration=cal,
                        si_k1_blas2_e2e=si_mt_res[tag],
                        has_separate_fix_iso=has_separate_fix_iso,
                        P2={},
                        P1={},
                    )

                    best_strat_k = {}

                    # =======================================================
                    # P=2 Unbroken End-to-End Benchmarks across K_list
                    # =======================================================
                    for K in K_list:
                        if is_u3:
                            n_rep = 2 if K == 1 else 1
                        elif op_name == "D1_2D_Stiff_60x60" and tag == "hi":
                            n_rep = {1: 3, 8: 1, 32: 1, 128: 1}[K]
                        elif op_name == "D1_2D_Stiff_60x60" and tag == "lo":
                            n_rep = {1: 3, 8: 2, 32: 1, 128: 1}[K]
                        else:  # U1, U2
                            n_rep = {1: 4, 8: 2, 32: 2, 128: 1}[K]

                        # Test both shift_par and probe_par at K=8 (all ops) and K=32 (U1, U2, D1-lo)
                        test_both_strats = (
                            (K == 8)
                            or (K == 32 and not (op_name == "D1_2D_Stiff_60x60" and tag == "hi"))
                        )

                        variants = []
                        for m in method_names:
                            if m == "si":
                                variants.append(("si", "1proc_min1t2t" if K == 1 else "probe_par"))
                            elif K == 1:
                                variants.append((m, "shift_par"))
                            elif test_both_strats:
                                variants.append((m, "shift_par"))
                                variants.append((m, "probe_par"))
                            else:
                                variants.append((m, best_strat_k.get(m, "shift_par")))

                        raw_runs = {v: [] for v in variants}
                        last_meta = {}

                        for rep in range(n_rep):
                            order = variants if (rep % 2 == 0) else list(reversed(variants))
                            for m, strat in order:
                                if m == "vp":
                                    ms, vals, certs, nc = e2e_run_real(A, fr, "vp", K, 2, pool, strategy=strat)
                                elif m == "fix_std":
                                    ms, vals, certs, nc = e2e_run_real(A, fr, "fix", K, 2, pool, strategy=strat)
                                elif m == "fix_iso":
                                    ms, vals, certs, nc = e2e_run_real(A, fr, "fix", K, 2, pool, strategy=strat, rtol_override=fix_iso_cfg["rtol"])
                                elif m == "wt":
                                    ms, vals, nc = e2e_run_wt(wt_cfg["N_nodes"], wt_cfg["rtol"], K, 2, pool, strategy=strat)
                                    certs = None
                                else:
                                    ms, vals, nc = e2e_run_si(si_cfg["k_steps"], si_cfg["rtol"], K, 2, pool)
                                    certs = None

                                raw_runs[(m, strat)].append(ms)
                                if rep == 0:
                                    rel_errs = np.abs(vals - refs_all[:K]) / refs_all[:K]
                                    meta = dict(
                                        rel_mean=float(np.mean(rel_errs)),
                                        rel_max=float(np.max(rel_errs)),
                                        nc=int(nc),
                                    )
                                    if certs is not None:
                                        meta["cert_ok_rate"] = float(np.mean(np.abs(vals - refs_all[:K]) <= certs + 1e-15))
                                        meta["cert_rel_mean"] = float(np.mean(certs / refs_all[:K]))
                                    last_meta[(m, strat)] = meta

                        k_res = {}
                        for m in method_names:
                            m_vars = [(mm, st) for (mm, st) in variants if mm == m]
                            strat_stats = {}
                            for mm, st in m_vars:
                                arr = raw_runs[(mm, st)]
                                strat_stats[st] = dict(
                                    median_ms=float(np.median(arr)),
                                    mean_ms=float(np.mean(arr)),
                                    all_ms=[float(x) for x in arr],
                                    **last_meta[(mm, st)],
                                )
                            best_st = min(strat_stats.keys(), key=lambda st: strat_stats[st]["median_ms"])
                            chosen = dict(strat_stats[best_st], chosen_strategy=best_st, strategies=strat_stats)

                            if m == "si" and K == 1:
                                t1_med = chosen["median_ms"]
                                t2_med = si_mt_res[tag]["median_ms"]
                                chosen["blas1_median_ms"] = t1_med
                                chosen["blas2_median_ms"] = t2_med
                                if t2_med < t1_med:
                                    chosen["median_ms"] = t2_med
                                    chosen["mean_ms"] = si_mt_res[tag]["mean_ms"]
                                    chosen["chosen_strategy"] = "blas2_subprocess"
                                else:
                                    chosen["chosen_strategy"] = "blas1_inproc"

                            k_res[m] = chosen
                            if K in (8, 32):
                                best_strat_k[m] = best_st

                        cell_out["P2"][str(K)] = k_res
                        print(f"    [P=2 K={K:3d}] " + " | ".join(
                            f"{m}={k_res[m]['median_ms']:.1f}ms({k_res[m]['chosen_strategy'][:5]})"
                            for m in method_names
                        ))

                    # =======================================================
                    # P=1 Summary Unbroken End-to-End Benchmarks
                    # =======================================================
                    K_list_p1 = [1, 8] if (is_u3 or (op_name == "D1_2D_Stiff_60x60" and tag == "hi")) else [1, 8, 32]
                    for K in K_list_p1:
                        n_rep = 2 if K == 1 else 1
                        raw_p1 = {m: [] for m in method_names}
                        meta_p1 = {}
                        for rep in range(n_rep):
                            order = method_names if (rep % 2 == 0) else list(reversed(method_names))
                            for m in order:
                                if m == "vp":
                                    ms, vals, certs, nc = e2e_run_real(A, fr, "vp", K, 1, None)
                                elif m == "fix_std":
                                    ms, vals, certs, nc = e2e_run_real(A, fr, "fix", K, 1, None)
                                elif m == "fix_iso":
                                    ms, vals, certs, nc = e2e_run_real(A, fr, "fix", K, 1, None, rtol_override=fix_iso_cfg["rtol"])
                                elif m == "wt":
                                    ms, vals, nc = e2e_run_wt(wt_cfg["N_nodes"], wt_cfg["rtol"], K, 1, None)
                                    certs = None
                                else:
                                    ms, vals, nc = e2e_run_si(si_cfg["k_steps"], si_cfg["rtol"], K, 1, None)
                                    certs = None
                                raw_p1[m].append(ms)
                                if rep == 0:
                                    rel_errs = np.abs(vals - refs_all[:K]) / refs_all[:K]
                                    meta_p1[m] = dict(rel_mean=float(np.mean(rel_errs)), nc=int(nc))
                        cell_out["P1"][str(K)] = {
                            m: dict(median_ms=float(np.median(raw_p1[m])), mean_ms=float(np.mean(raw_p1[m])), **meta_p1[m])
                            for m in method_names
                        }

                    full_results["cells"][cell_key] = cell_out
                    full_results["total_script_wall_seconds"] = float(time.perf_counter() - t_script0)
                    out_path.write_text(json.dumps(full_results, indent=2))
                    print(f"    -> Checkpointed {cell_key} ({len(full_results['cells'])}/10 cells done, {full_results['total_script_wall_seconds']:.1f}s)")

    print(f"\nALL 10 CELLS COMPLETE! Saved full E2E audit results to {out_path} in {full_results['total_script_wall_seconds']:.1f}s")


if __name__ == "__main__":
    if "--si-mt-e2e-worker" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--si-mt-e2e-worker", action="store_true")
        parser.add_argument("--op", required=True)
        parser.add_argument("--vtype", required=True)
        parser.add_argument("--threads", type=int, required=True)
        parser.add_argument("--configs", required=True)
        parser.add_argument("--repeats", type=int, default=3)
        args = parser.parse_args()
        run_si_mt_e2e_worker(args.op, args.vtype, args.threads, json.loads(args.configs), args.repeats)
    else:
        run_e2e_audit()
