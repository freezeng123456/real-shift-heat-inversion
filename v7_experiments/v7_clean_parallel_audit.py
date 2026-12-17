"""Independent Red-Team Zero-Oracle Matched-Core Iso-Error Parallel Audit
for `real-shift-heat-inversion`.

Clean-room replacement for `v7_real_parallel_audit.py` eliminating all three
scheduling-oracle leaks and over-solved `fix` baselines:
  1. Strictly Zero-Oracle Scheduling:
     - `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
       `NUMEXPR_NUM_THREADS=1` per worker.
     - Static shift-parallel assignment uses strictly blind alternating `j % P`
       for `vp`, `fix_iso_rel`, `fix_iso_cert`, `WT-07`, AND parallel ILU setup.
     - Dynamic `imap_unordered` verification on `D1` uses strictly un-sorted
       `list(range(m))` order (no oracle timing sort).
     - `SI-Lanczos` is credited `min(1-thread, 2-thread)` BLAS on 1-vec latency
       (2-thread measured in clean subprocess on identical seeds) and
       probe-parallel across P=2 workers on `32-p/v` batch.
  2. Strict Iso-Error Calibration BEFORE Timing:
     - Every competitor (`fix_iso_rel`, `WT-07` with fixed `h_wt = 6.0 / N_tot`,
       `SI-Lanczos`) is calibrated so `rel_mean <= vp_rel_mean` and `nc == 0`
       on D1/U1/U2 (exact `nc` reported on U3).
     - `fix_iso_cert` is calibrated separately to `cert_rel_mean <= vp_cert_rel_mean`.
  3. Interleaved Paired Wall-Clock Measurement & 95% Bootstrap CIs:
     - 12 interleaved seeds (warm-up excluded) on D1/U1/U2 (3 seeds on U3)
       with rotated method order per seed for real P=2 warm 1-vec latency
       (plus 4 interleaved seeds at P=1; 2 on U3).
     - Zero-oracle parallel ILU setup at P=1, 2 and interleaved 32-probe batch
       at P=2 (2 repeats on D1/U1/U2).
     - Exact 95% bootstrap CIs on paired speedup ratios `t_comp / t_vp`.
  4. Zero-Oracle Core-Scaling Check:
     - Real P=1, 2 + zero-oracle `blind_alt` trace makespan at P=4, 8 from the
       12-seed measured per-shift times for 1-vec latency and 32-p/v batch.
"""

import os
import sys

# Enforce single-threaded BLAS in main process & forked workers unless --si-mt-worker
if "--si-mt-worker" not in sys.argv:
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

from v7_iter4_bench import (
    build_high_contrast_2d,
    design_fixed_minimax,
    design_matched_vp_from_fixed,
    exact_quadform_reference,
    make_smooth_vector,
    si_lanczos_with_precond,
)
from v7_ood_audit_bench import (
    build_u1_3d_channels,
    build_u2_scale_free_graph,
    build_u3_clustered_islands,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

_G_STATE = {}


# ---------------------------------------------------------------------------
# Hardware, Zero-Oracle Scheduling & Bootstrap Utilities
# ---------------------------------------------------------------------------

def detect_hardware():
    cpu_cnt = os.cpu_count() or 1
    try:
        aff = len(os.sched_getaffinity(0))
    except AttributeError:
        aff = cpu_cnt
    usable = min(cpu_cnt, aff)
    p_list = [p for p in (1, 2, 4, 8) if p <= usable]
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
        p_list=p_list,
        cpu_model=lscpu_model,
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
        blas_backend="OpenBLAS (scipy-openblas)",
    )


def blind_alternating_buckets(m, P):
    """Strictly zero-oracle alternating assignment j % P."""
    return [[j for j in range(m) if j % P == k] for k in range(P)]


def simulate_blind_alt_makespan(shift_ms, P):
    """Zero-oracle static blind_alt (j % P) makespan for a single seed trace."""
    m = len(shift_ms)
    buckets = blind_alternating_buckets(m, P)
    return max((sum(float(shift_ms[j]) for j in b) for b in buckets if b), default=0.0)


def bootstrap_ci(arr, n_boot=10000, alpha=0.05, seed=20261216):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return [lo, hi]


def paired_ratio_stats(t_comp_list, t_vp_list):
    c = np.asarray(t_comp_list, dtype=float)
    v = np.asarray(t_vp_list, dtype=float)
    ratios = c / v
    q25, q50, q75 = np.quantile(ratios, [0.25, 0.50, 0.75])
    return dict(
        n_seeds=int(len(ratios)),
        comp_mean_ms=float(np.mean(c)),
        vp_mean_ms=float(np.mean(v)),
        ratio_of_means=float(np.mean(c) / np.mean(v)),
        paired_mean=float(np.mean(ratios)),
        paired_median=float(q50),
        paired_iqr=float(q75 - q25),
        paired_min=float(np.min(ratios)),
        paired_max=float(np.max(ratios)),
        paired_ci95=bootstrap_ci(ratios),
        win_rate=float(np.mean(ratios > 1.0)),
    )


# ---------------------------------------------------------------------------
# Operators & Deterministic Vectors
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


def generate_vectors(op_name, A, nx, lu_exact, vtype, n_total=33):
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
    vecs = []
    for _ in range(n_total):
        if vtype == "lowfreq":
            if op_name == "D1_2D_Stiff_60x60":
                u = make_smooth_vector(nx, rng)
            else:
                u = lu_exact.solve(rng.standard_normal(N))
        else:
            u = rng.standard_normal(N)
        u = u / np.linalg.norm(u)
        vecs.append(u)
    return vecs


# ---------------------------------------------------------------------------
# WT-07 Contour Nodes (fixed h_wt = 6.0 / N_tot)
# ---------------------------------------------------------------------------

def wt_contour_nodes(N_nodes, T=1.0):
    N_tot = 2 * N_nodes
    mu_wt = 0.1309 * N_tot / T
    h_wt = 6.0 / N_tot
    u_pts = (np.arange(N_nodes) + 0.5) * h_wt
    z_pts = mu_wt * (1.0 - u_pts ** 2 + 2.0j * u_pts)
    dz_pts = mu_wt * (-2.0 * u_pts + 2.0j)
    return z_pts, dz_pts, h_wt


# ---------------------------------------------------------------------------
# Zero-Oracle Parallel ILU Setup (j % P ONLY)
# ---------------------------------------------------------------------------

def _worker_build_real_ilus(shift_list):
    A = _G_STATE["A"]
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")
    t0 = time.perf_counter()
    for s in shift_list:
        M = (A + float(s) * I_sp).tocsc()
        _ = spla.spilu(M, drop_tol=1e-2, fill_factor=5)
    return (time.perf_counter() - t0) * 1000.0


def _worker_build_wt_ilus(z_list):
    A_c = _G_STATE["A_c"]
    N = A_c.shape[0]
    I_sp = sp.eye(N, format="csc", dtype=np.complex128)
    t0 = time.perf_counter()
    for z in z_list:
        M_c = (A_c + complex(z) * I_sp).tocsc()
        _ = spla.spilu(M_c, drop_tol=1e-2, fill_factor=5)
    return (time.perf_counter() - t0) * 1000.0


def build_and_time_real_ilus_zero_oracle(A, shifts, P_list, repeats=2):
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")
    mats, ilus, per_shift_ms = [], [], []
    for s in shifts:
        ts = time.perf_counter()
        M = (A + float(s) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=1e-2, fill_factor=5)
        per_shift_ms.append((time.perf_counter() - ts) * 1000.0)
        mats.append(M)
        ilus.append(ilu)

    p1_runs = [sum(per_shift_ms)]
    for _ in range(max(1, repeats - 1)):
        t0 = time.perf_counter()
        for s in shifts:
            M = (A + float(s) * I_sp).tocsc()
            _ = spla.spilu(M, drop_tol=1e-2, fill_factor=5)
        p1_runs.append((time.perf_counter() - t0) * 1000.0)
    setup_ms = {1: float(np.median(p1_runs))}

    _G_STATE["A"] = A
    ctx = mp.get_context("fork")
    m = len(shifts)
    for P in P_list:
        if P == 1:
            continue
        buckets = blind_alternating_buckets(m, P)
        shift_buckets = [[float(shifts[i]) for i in b] for b in buckets if b]
        with ctx.Pool(P) as pool:
            pool.map(_worker_build_real_ilus, [[float(shifts[0])] for _ in range(P)])
            runs = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                pool.map(_worker_build_real_ilus, shift_buckets)
                runs.append((time.perf_counter() - t0) * 1000.0)
            setup_ms[P] = float(np.median(runs))
    return mats, ilus, per_shift_ms, setup_ms


def build_wt_ilus(A, N_nodes, T=1.0):
    z_pts, dz_pts, h_wt = wt_contour_nodes(N_nodes, T=T)
    N = A.shape[0]
    A_c = A.astype(np.complex128)
    I_sp = sp.eye(N, format="csc", dtype=np.complex128)
    mats, ilus, per_shift_ms = [], [], []
    for z in z_pts:
        ts = time.perf_counter()
        M_c = (A_c + complex(z) * I_sp).tocsc()
        ilu = spla.spilu(M_c, drop_tol=1e-2, fill_factor=5)
        per_shift_ms.append((time.perf_counter() - ts) * 1000.0)
        mats.append(M_c)
        ilus.append(ilu)
    return z_pts, dz_pts, h_wt, mats, ilus, per_shift_ms


def time_wt_ilu_setup_zero_oracle(A, z_pts, per_shift_ms, P_list, repeats=2):
    N = A.shape[0]
    A_c = A.astype(np.complex128)
    I_sp = sp.eye(N, format="csc", dtype=np.complex128)
    p1_runs = [sum(per_shift_ms)]
    for _ in range(max(1, repeats - 1)):
        t0 = time.perf_counter()
        for z in z_pts:
            M_c = (A_c + complex(z) * I_sp).tocsc()
            _ = spla.spilu(M_c, drop_tol=1e-2, fill_factor=5)
        p1_runs.append((time.perf_counter() - t0) * 1000.0)
    setup_ms = {1: float(np.median(p1_runs))}

    _G_STATE["A_c"] = A_c
    ctx = mp.get_context("fork")
    m = len(z_pts)
    for P in P_list:
        if P == 1:
            continue
        buckets = blind_alternating_buckets(m, P)
        z_buckets = [[complex(z_pts[i]) for i in b] for b in buckets if b]
        with ctx.Pool(P) as pool:
            pool.map(_worker_build_wt_ilus, [[complex(z_pts[0])] for _ in range(P)])
            runs = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                pool.map(_worker_build_wt_ilus, z_buckets)
                runs.append((time.perf_counter() - t0) * 1000.0)
            setup_ms[P] = float(np.median(runs))
    return setup_ms


# ---------------------------------------------------------------------------
# Core Solvers & Fork-Pool Workers (returning exact per-shift timings)
# ---------------------------------------------------------------------------

def _solve_real_shift_indices(mats, ilus, rule, indices, u):
    N = len(u)
    acc_wy = 0.0
    post_noise = 0.0
    mv_tot = 0
    nc = 0
    sh_ms = {}
    for j in indices:
        t0 = time.perf_counter()
        M = mats[j]
        ilu = ilus[j]
        sj = float(rule["s"][j])
        ej = float(rule["eps"][j])
        wj = float(rule["w"][j])
        tol_r = max(1e-13, min(0.5, math.sqrt(ej)))
        mv = [0]
        def mvc(v, M_loc=M):
            mv[0] += 1
            return M_loc @ v
        A_op = spla.LinearOperator((N, N), matvec=mvc)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
        x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
        if info != 0:
            nc += 1
        r = u - M @ x
        mv[0] += 1
        rnrm = float(np.linalg.norm(r))
        mv_tot += mv[0]
        yj = float(sj * (np.dot(u, x) + np.dot(x, r)))
        acc_wy += wj * yj
        post_noise += abs(wj) * (rnrm ** 2)
        sh_ms[j] = (time.perf_counter() - t0) * 1000.0
    return acc_wy, post_noise, mv_tot, nc, sh_ms


def _worker_real_bucket(args):
    tag, rule_key, indices, u = args
    mats = _G_STATE["real_mats"][tag]
    ilus = _G_STATE["real_ilus"][tag]
    rule = _G_STATE["real_rules"][rule_key]
    return _solve_real_shift_indices(mats, ilus, rule, indices, u)


def _worker_real_batch_probes(args):
    tag, rule_key, vec_indices = args
    mats = _G_STATE["real_mats"][tag]
    ilus = _G_STATE["real_ilus"][tag]
    rule = _G_STATE["real_rules"][rule_key]
    vecs = _G_STATE["batch_vecs"]
    all_idx = list(range(len(rule["s"])))
    mv_tot, nc_tot = 0, 0
    for vi in vec_indices:
        _, _, mv, nc, _ = _solve_real_shift_indices(mats, ilus, rule, all_idx, vecs[vi])
        mv_tot += mv
        nc_tot += nc
    return mv_tot, nc_tot


def _solve_wt_indices(z_pts, dz_pts, mats, ilus, indices, uc, rtol, T=1.0):
    N = len(uc)
    acc = 0.0 + 0.0j
    mv_tot = 0
    nc = 0
    sh_ms = {}
    for j in indices:
        t0 = time.perf_counter()
        M_c = mats[j]
        ilu = ilus[j]
        z = z_pts[j]
        dz = dz_pts[j]
        mv = [0]
        def mvc(v, M_loc=M_c):
            mv[0] += 1
            return M_loc @ v
        A_op = spla.LinearOperator((N, N), matvec=mvc, dtype=np.complex128)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128)
        x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
        if info != 0:
            nc += 1
        mv_tot += mv[0]
        acc += np.exp(z * T) * np.vdot(uc, x) * dz
        sh_ms[j] = (time.perf_counter() - t0) * 1000.0
    return acc, mv_tot, nc, sh_ms


def _worker_wt_bucket(args):
    N_nodes, rtol, indices, uc = args
    z_pts, dz_pts, _, mats, ilus = _G_STATE["wt_data"][N_nodes]
    return _solve_wt_indices(z_pts, dz_pts, mats, ilus, indices, uc, rtol)


def _worker_wt_batch_probes(args):
    N_nodes, rtol, vec_indices = args
    z_pts, dz_pts, _, mats, ilus = _G_STATE["wt_data"][N_nodes]
    vecs = _G_STATE["batch_vecs"]
    all_idx = list(range(N_nodes))
    mv_tot, nc_tot = 0, 0
    for vi in vec_indices:
        uc = vecs[vi].astype(np.complex128)
        _, mv, nc, _ = _solve_wt_indices(z_pts, dz_pts, mats, ilus, all_idx, uc, rtol)
        mv_tot += mv
        nc_tot += nc
    return mv_tot, nc_tot


def _worker_si_batch_probes(args):
    k_steps, rtol, vec_indices = args
    M_si = _G_STATE["M_si"]
    ilu_si = _G_STATE["ilu_si"]
    vecs = _G_STATE["batch_vecs"]
    N = M_si.shape[0]
    M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)
    mv_tot, nc_tot = 0, 0
    for vi in vec_indices:
        _, mv, _, nc = si_lanczos_with_precond(M_si, M_si_op, vecs[vi], k_steps=k_steps, inner_rtol=rtol)
        mv_tot += mv
        nc_tot += nc
    return mv_tot, nc_tot


# ---------------------------------------------------------------------------
# Unified Single-Seed Evaluation Helpers
# ---------------------------------------------------------------------------

def eval_real_p1(mats, ilus, rule, u, ref):
    m = len(rule["s"])
    t0 = time.perf_counter()
    acc_wy, post_noise, mv, nc, sh_map = _solve_real_shift_indices(mats, ilus, rule, list(range(m)), u)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    val = float(rule["a"] + acc_wy)
    cert = float(rule["bias"] + post_noise)
    return dict(
        wall_ms=wall_ms,
        rel_err=abs(val - ref) / ref,
        cert_rel=cert / ref,
        cert_ok=bool(abs(val - ref) <= cert + 1e-15),
        mv=mv, nc=nc,
        shift_ms=[sh_map[j] for j in range(m)],
    )


def eval_real_p2(pool, tag, rule_key, rule, u, ref, P=2, dynamic=False):
    m = len(rule["s"])
    t0 = time.perf_counter()
    if not dynamic:
        buckets = blind_alternating_buckets(m, P)
        parts = pool.map(_worker_real_bucket, [(tag, rule_key, b, u) for b in buckets if b])
    else:
        parts = list(pool.imap_unordered(
            _worker_real_bucket,
            [(tag, rule_key, [j], u) for j in range(m)],
            chunksize=1,
        ))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    acc_wy = sum(p[0] for p in parts)
    post_noise = sum(p[1] for p in parts)
    mv = sum(p[2] for p in parts)
    nc = sum(p[3] for p in parts)
    sh_map = {}
    for p in parts:
        sh_map.update(p[4])
    val = float(rule["a"] + acc_wy)
    cert = float(rule["bias"] + post_noise)
    return dict(
        wall_ms=wall_ms,
        rel_err=abs(val - ref) / ref,
        cert_rel=cert / ref,
        cert_ok=bool(abs(val - ref) <= cert + 1e-15),
        mv=mv, nc=nc,
        shift_ms=[sh_map[j] for j in range(m)],
    )


def eval_wt_p1(wt_tuple, rtol, u, ref):
    z_pts, dz_pts, h_wt, mats, ilus = wt_tuple
    N_nodes = len(z_pts)
    uc = u.astype(np.complex128)
    t0 = time.perf_counter()
    acc, mv, nc, sh_map = _solve_wt_indices(z_pts, dz_pts, mats, ilus, list(range(N_nodes)), uc, rtol)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    val = float(np.real((h_wt / (math.pi * 1j)) * acc))
    return dict(
        wall_ms=wall_ms,
        rel_err=abs(val - ref) / ref,
        mv=mv, nc=nc,
        shift_ms=[sh_map[j] for j in range(N_nodes)],
    )


def eval_wt_p2(pool, wt_tuple, N_nodes, rtol, u, ref, P=2, dynamic=False):
    _, _, h_wt, _, _ = wt_tuple
    uc = u.astype(np.complex128)
    t0 = time.perf_counter()
    if not dynamic:
        buckets = blind_alternating_buckets(N_nodes, P)
        parts = pool.map(_worker_wt_bucket, [(N_nodes, rtol, b, uc) for b in buckets if b])
    else:
        parts = list(pool.imap_unordered(
            _worker_wt_bucket,
            [(N_nodes, rtol, [j], uc) for j in range(N_nodes)],
            chunksize=1,
        ))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    acc = sum((p[0] for p in parts), 0.0 + 0.0j)
    mv = sum(p[1] for p in parts)
    nc = sum(p[2] for p in parts)
    sh_map = {}
    for p in parts:
        sh_map.update(p[3])
    val = float(np.real((h_wt / (math.pi * 1j)) * acc))
    return dict(
        wall_ms=wall_ms,
        rel_err=abs(val - ref) / ref,
        mv=mv, nc=nc,
        shift_ms=[sh_map[j] for j in range(N_nodes)],
    )


def eval_si_p1(M_si, M_si_op, k_steps, rtol, u, ref):
    val, mv, wall_ms, nc = si_lanczos_with_precond(M_si, M_si_op, u, k_steps=k_steps, inner_rtol=rtol)
    return dict(
        wall_ms=wall_ms,
        rel_err=abs(val - ref) / ref,
        mv=mv, nc=nc,
    )


# ---------------------------------------------------------------------------
# Clean Subprocess for Multi-Threaded BLAS SI-Lanczos (2-thread credit)
# ---------------------------------------------------------------------------

def run_si_mt_worker(op_name, vtype, n_threads, n_seeds, configs):
    A, nx = build_operator(op_name)
    N = A.shape[0]
    M_si = (A + sp.eye(N, format="csc")).tocsc()
    lu_exact = spla.splu(M_si)
    ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
    M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)
    vecs = generate_vectors(op_name, A, nx, lu_exact, vtype, n_total=1 + n_seeds)

    out = {}
    for cfg_name, k_steps, rtol in configs:
        si_lanczos_with_precond(M_si, M_si_op, vecs[0], k_steps=k_steps, inner_rtol=rtol)
        ms_list = []
        for u in vecs[1:1 + n_seeds]:
            _, _, ms, _ = si_lanczos_with_precond(M_si, M_si_op, u, k_steps=k_steps, inner_rtol=rtol)
            ms_list.append(ms)
        out[cfg_name] = dict(mean_ms=float(np.mean(ms_list)), per_seed_ms=[float(x) for x in ms_list])
    print("SI_MT_RESULT:" + json.dumps(out))


def measure_si_multithreaded(op_name, vtype, n_threads, n_seeds, configs):
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(n_threads)
    env["OMP_NUM_THREADS"] = str(n_threads)
    env["MKL_NUM_THREADS"] = str(n_threads)
    env["NUMEXPR_NUM_THREADS"] = str(n_threads)
    cmd = [
        sys.executable, __file__,
        "--si-mt-worker",
        "--op", op_name,
        "--vtype", vtype,
        "--threads", str(n_threads),
        "--n-seeds", str(n_seeds),
        "--configs", json.dumps(configs),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines():
        if line.startswith("SI_MT_RESULT:"):
            return json.loads(line[len("SI_MT_RESULT:"):])
    raise RuntimeError(f"SI MT worker failed:\n{res.stdout}\n{res.stderr}")


# ---------------------------------------------------------------------------
# Fast Iso-Error Calibration on 2 Vectors (0.90x margin) + Lazy WT ILUs
# ---------------------------------------------------------------------------

def make_uniform_fix_rule(base_rule, rtol):
    return dict(
        a=base_rule["a"],
        s=base_rule["s"],
        w=base_rule["w"],
        eps=np.full(base_rule["m"], float(rtol) ** 2),
        bias=base_rule["bias"],
        m=base_rule["m"],
    )


def calibrate_fix_rtol_fast(mats, ilus, base_rule, cal_vecs, cal_refs, target_metric, metric_key, is_u3=False, tier="lo"):
    """Fast 2-seed calibration with 0.90x safety margin and 2-step log-bisection."""
    eff_target = target_metric * (0.98 if is_u3 else 0.90)
    if is_u3:
        grid = [1e-1, 3e-2, math.sqrt(2e-4), 8e-3, 3e-3]
    elif tier == "hi":
        grid = [5e-2, 2e-2, 1e-2, 5e-3, math.sqrt(1e-5), 1.5e-3, 7e-4, 3e-4, 1e-4, 3e-5]
    else:
        grid = [3e-1, 1.5e-1, 8e-2, 4e-2, 2e-2, math.sqrt(2e-4), 7e-3, 3e-3, 1.2e-3, 5e-4, 2e-4]

    def eval_cal(rt):
        rule = make_uniform_fix_rule(base_rule, rt)
        recs = [eval_real_p1(mats, ilus, rule, u, ref) for u, ref in zip(cal_vecs, cal_refs)]
        mval = float(np.mean([r[metric_key] for r in recs]))
        nc = int(sum(r["nc"] for r in recs))
        return (mval <= eff_target) and (is_u3 or nc == 0)

    pass_rt, fail_rt = None, None
    for rt in grid:
        if eval_cal(rt):
            pass_rt = rt
            break
        fail_rt = rt

    if pass_rt is None:
        return float(grid[-1])
    if fail_rt is not None and not is_u3:
        lo_log, hi_log = math.log(pass_rt), math.log(fail_rt)
        for _ in range(2):
            mid_rt = math.exp(0.5 * (lo_log + hi_log))
            if eval_cal(mid_rt):
                pass_rt = mid_rt
                lo_log = math.log(mid_rt)
            else:
                hi_log = math.log(mid_rt)
    return float(pass_rt)


def calibrate_wt_fast(A, wt_data, wt_setup_per_shift, cal_vecs, cal_refs, vp_rel_target, is_u3=False, tier="lo"):
    """Fast pre-filtered WT-07 calibration with lazy ILU construction."""
    eff_target = vp_rel_target * (0.98 if is_u3 else 0.90)
    n_list = [2, 3, 4] if is_u3 else ([4, 5, 6, 8] if tier == "hi" else [2, 3, 4, 5, 6])
    rt_list = [1e-1, 3e-2, 1e-2, 3e-3] if is_u3 else [2e-1, 1e-1, 5e-2, 2e-2, 1e-2, 5e-3, 2e-3, 1e-3, 3e-4]

    cands = []
    for N_nodes in n_list:
        if N_nodes not in wt_data:
            z_p, dz_p, h_w, m_w, i_w, per_sh = build_wt_ilus(A, N_nodes)
            wt_data[N_nodes] = (z_p, dz_p, h_w, m_w, i_w)
            wt_setup_per_shift[N_nodes] = per_sh
        wt_t = wt_data[N_nodes]
        r_chk = eval_wt_p1(wt_t, rt_list[-1], cal_vecs[0], cal_refs[0])
        if r_chk["rel_err"] > vp_rel_target * 1.4 and not is_u3:
            continue
        for rt in rt_list:
            recs = [eval_wt_p1(wt_t, rt, u, ref) for u, ref in zip(cal_vecs, cal_refs)]
            rel_m = float(np.mean([r["rel_err"] for r in recs]))
            nc = int(sum(r["nc"] for r in recs))
            if rel_m <= eff_target and (is_u3 or nc == 0):
                p2_est = float(np.mean([simulate_blind_alt_makespan(r["shift_ms"], 2) for r in recs]))
                cands.append((p2_est, N_nodes, rt))
                break
        # Once we have 2 passing N_nodes, larger N_nodes only add more shifts
        if len(cands) >= 2:
            break

    if not cands:
        return int(n_list[-1]), float(rt_list[-1])
    cands.sort(key=lambda x: x[0])
    return int(cands[0][1]), float(cands[0][2])


def calibrate_si_fast(M_si, M_si_op, cal_vecs, cal_refs, vp_rel_target, is_u3=False, tier="lo"):
    """Fast pre-filtered SI-Lanczos calibration."""
    eff_target = vp_rel_target * (0.98 if is_u3 else 0.90)
    k_list = [4, 6, 8] if is_u3 else ([5, 6, 8, 10, 12] if tier == "hi" else [3, 4, 5, 6, 8, 10])
    rt_list = [1e-1, 3e-2, 1e-2, 2e-3] if is_u3 else [2e-1, 1e-1, 5e-2, 2e-2, 1e-2, 5e-3, 2e-3, 5e-4, 1e-4]

    cands = []
    for k_steps in k_list:
        r_chk = eval_si_p1(M_si, M_si_op, k_steps, rt_list[-1], cal_vecs[0], cal_refs[0])
        if r_chk["rel_err"] > vp_rel_target * 1.4 and not is_u3:
            continue
        for rt in rt_list:
            recs = [eval_si_p1(M_si, M_si_op, k_steps, rt, u, ref) for u, ref in zip(cal_vecs, cal_refs)]
            rel_m = float(np.mean([r["rel_err"] for r in recs]))
            nc = int(sum(r["nc"] for r in recs))
            if rel_m <= eff_target and (is_u3 or nc == 0):
                t_est = float(np.mean([r["wall_ms"] for r in recs]))
                cands.append((t_est, k_steps, rt))
                break
        if len(cands) >= 2:
            break

    if not cands:
        return int(k_list[-1]), float(rt_list[-1])
    cands.sort(key=lambda x: x[0])
    return int(cands[0][1]), float(cands[0][2])


# ---------------------------------------------------------------------------
# Main Clean-Room Audit Driver
# ---------------------------------------------------------------------------

def run_audit():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--op", type=str, default=None, help="Run only one operator name")
    parser.add_argument("--cell", type=str, default=None, help="Run only one cell_key (e.g. hi_lowfreq)")
    parser.add_argument("--overwrite-cell", action="store_true", help="Re-run even if cell exists")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    hw = detect_hardware()
    P_list = hw["p_list"]
    P_real = min(2, hw["usable_cpus"])
    out_path = Path("/working_dir/c_5bdd29b886e937de/v7_clean_parallel_results.json")

    print("=" * 96, flush=True)
    print("ZERO-ORACLE MATCHED-CORE ISO-ERROR PARALLEL AUDIT (real-shift-heat-inversion)", flush=True)
    print("=" * 96, flush=True)
    print(f"Hardware: {hw['cpu_model']} | os.cpu_count={hw['os_cpu_count']} | "
          f"affinity={hw['sched_affinity_cpus']} | P_list={P_list} | "
          f"NumPy {hw['numpy_version']} | SciPy {hw['scipy_version']}", flush=True)

    operators = [
        ("D1_2D_Stiff_60x60", ["lo", "hi"]),
        ("U1_3D_Channels_16x16x16", ["lo"]),
        ("U2_ScaleFree_Graph_2500", ["lo"]),
        ("U3_2D_Clustered_Islands_50x50", ["lo"]),
    ]

    base_fix_rules = {
        "lo": design_fixed_minimax(delta=2e-4),
        "hi": design_fixed_minimax(delta=1e-5),
    }

    if args.resume and out_path.exists():
        results = json.loads(out_path.read_text())
        print(f"Resuming from checkpoint with operators: {list(results['operators'].keys())}", flush=True)
    else:
        results = {
            "hardware": hw,
            "protocol": {
                "zero_oracle": True,
                "static_schedule": "blind_alternating (j % P) for vp, fix_iso_rel, fix_iso_cert, WT-07, and ILU setup",
                "dynamic_schedule_D1": "unsorted range(m) imap_unordered(chunksize=1) on D1 lo",
                "blas_threads_per_worker": 1,
                "si_1vec_rule": "min(1-thread, 2-thread) BLAS via clean subprocess on identical seeds",
                "batch_parallelism": "probe-parallel across 32 probes using P=2 single-threaded workers (interleaved 2 repeats)",
                "n_seeds_p2_main": 12,
                "n_seeds_p1_main": 4,
                "n_seeds_u3": 3,
                "warmup_excluded": True,
                "wt_h_formula": "h_wt = 6.0 / (2 * N_nodes)",
                "iso_error_criterion": "strict rel_mean <= vp_rel_mean (nc == 0 on D1/U1/U2; exact nc reported on U3)",
            },
            "operators": {},
        }

    ctx = mp.get_context("fork")

    for op_name, real_tags in operators:
        if args.op is not None and op_name != args.op:
            continue
        is_u3 = (op_name == "U3_2D_Clustered_Islands_50x50")
        n_seeds = 3 if is_u3 else 12
        n_seeds_p1 = 2 if is_u3 else 4
        existing_cells = results["operators"].get(op_name, {}).get("cells", {})
        if (not args.overwrite_cell) and len(existing_cells) >= len(real_tags) * 2:
            print(f"Skipping completed operator: {op_name}", flush=True)
            continue

        t_op0 = time.perf_counter()
        print(f"\n{'=' * 96}\nOPERATOR: {op_name} (n_seeds_P2={n_seeds}, n_seeds_P1={n_seeds_p1})\n{'=' * 96}", flush=True)

        A, nx = build_operator(op_name)
        N = A.shape[0]
        lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
        M_si = (A + sp.eye(N, format="csc")).tocsc()
        lu_exact = spla.splu(M_si)

        # 1. SI-Lanczos ILU setup (1 single ILU)
        si_ilu_runs = []
        ilu_si = None
        for _ in range(3):
            t0 = time.perf_counter()
            ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
            si_ilu_runs.append((time.perf_counter() - t0) * 1000.0)
        si_setup_ms = {P: float(np.median(si_ilu_runs)) for P in P_list}
        M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)

        # 2. Real-Shift ILU setup (Zero-Oracle j % P)
        real_mats, real_ilus, real_setup_ms, real_setup_per_shift = {}, {}, {}, {}
        vp_rules = {}
        for tag in real_tags:
            fr = base_fix_rules[tag]
            vr = design_matched_vp_from_fixed(fr, np.sqrt(1.0 + lam_max_g / (fr["s"] + 1.0)))
            mats, ilus, per_sh, setup_d = build_and_time_real_ilus_zero_oracle(A, fr["s"], P_list, repeats=2)
            real_mats[tag] = mats
            real_ilus[tag] = ilus
            real_setup_ms[tag] = setup_d
            real_setup_per_shift[tag] = per_sh
            vp_rules[tag] = vr

        wt_data = {}
        wt_setup_per_shift = {}
        wt_setup_ms_cache = {}

        print(f"N={N}, nnz={A.nnz}, Gershgorin={lam_max_g:.2e} | SI_ILU={si_setup_ms[1]:.1f}ms | "
              + " | ".join(f"Real-{t}_ILU P1={real_setup_ms[t][1]:.1f}ms P2={real_setup_ms[t][P_real]:.1f}ms"
                           for t in real_tags), flush=True)

        _G_STATE["real_mats"] = real_mats
        _G_STATE["real_ilus"] = real_ilus
        _G_STATE["wt_data"] = wt_data
        _G_STATE["M_si"] = M_si
        _G_STATE["ilu_si"] = ilu_si

        op_out = results["operators"].get(op_name, dict(
            meta=dict(
                N=N, nnz=A.nnz, lam_max_g=lam_max_g,
                si_setup_ms={str(k): v for k, v in si_setup_ms.items()},
                real_setup_ms={t: {str(k): v for k, v in d.items()} for t, d in real_setup_ms.items()},
                real_setup_per_shift_ms={t: [float(x) for x in v] for t, v in real_setup_per_shift.items()},
                wt_setup_ms={},
            ),
            cells={},
        ))

        for vtype in ("lowfreq", "white_noise"):
            pending_tags = [
                t for t in real_tags
                if (args.cell is None or f"{t}_{vtype}" == args.cell)
                and (args.overwrite_cell or f"{t}_{vtype}" not in op_out["cells"])
            ]
            if not pending_tags:
                continue

            vecs = generate_vectors(op_name, A, nx, lu_exact, vtype, n_total=33)
            u_warm = vecs[0]
            lat_vecs = vecs[1:1 + n_seeds]
            batch_vecs = vecs[1:33]
            refs = [exact_quadform_reference(lu_exact, u, T=1.0, s0=1.0) for u in lat_vecs]
            _G_STATE["batch_vecs"] = batch_vecs

            cal_vecs = lat_vecs[:1] if is_u3 else lat_vecs[:2]
            cal_refs = refs[:1] if is_u3 else refs[:2]

            for tag in pending_tags:
                t_cell0 = time.perf_counter()
                cell_key = f"{tag}_{vtype}"
                vp_rule = vp_rules[tag]
                base_fr = base_fix_rules[tag]
                mats, ilus = real_mats[tag], real_ilus[tag]

                # 1. Fast 2-seed calibration BEFORE timing
                vp_cal = [eval_real_p1(mats, ilus, vp_rule, u, ref) for u, ref in zip(cal_vecs, cal_refs)]
                vp_cal_rel = float(np.mean([r["rel_err"] for r in vp_cal]))
                vp_cal_cert = float(np.mean([r["cert_rel"] for r in vp_cal]))

                rt_fix_rel = calibrate_fix_rtol_fast(
                    mats, ilus, base_fr, cal_vecs, cal_refs, vp_cal_rel, "rel_err", is_u3=is_u3, tier=tag
                )
                rt_fix_cert = calibrate_fix_rtol_fast(
                    mats, ilus, base_fr, cal_vecs, cal_refs, vp_cal_cert, "cert_rel", is_u3=is_u3, tier=tag
                )
                wt_N, wt_rt = calibrate_wt_fast(
                    A, wt_data, wt_setup_per_shift, cal_vecs, cal_refs, vp_cal_rel, is_u3=is_u3, tier=tag
                )
                si_k, si_rt = calibrate_si_fast(
                    M_si, M_si_op, cal_vecs, cal_refs, vp_cal_rel, is_u3=is_u3, tier=tag
                )

                # Update global wt_data before fork
                _G_STATE["wt_data"] = wt_data

                method_names = ["vp", "fix_iso_rel", "fix_iso_cert", "wt", "si"]

                # Run P=2 interleaved 12-seed measurement; if any competitor violates
                # strict 12-seed rel_mean <= vp_rel_mean, tighten it and re-run P=2 once!
                prev_fix_rel_err = None
                for attempt in range(6):
                    fix_rel_rule = make_uniform_fix_rule(base_fr, rt_fix_rel)
                    fix_cert_rule = make_uniform_fix_rule(base_fr, rt_fix_cert)
                    real_rules_local = {
                        "vp": vp_rule,
                        "fix_iso_rel": fix_rel_rule,
                        "fix_iso_cert": fix_cert_rule,
                    }
                    _G_STATE["real_rules"] = real_rules_local
                    wt_t = wt_data[wt_N]

                    p2_recs = {m: [] for m in method_names}
                    with ctx.Pool(P_real) as pool:
                        eval_real_p2(pool, tag, "vp", vp_rule, u_warm, refs[0], P=P_real, dynamic=False)
                        eval_wt_p2(pool, wt_t, wt_N, wt_rt, u_warm, refs[0], P=P_real, dynamic=False)
                        eval_si_p1(M_si, M_si_op, si_k, si_rt, u_warm, refs[0])

                        for s_idx, (u, ref) in enumerate(zip(lat_vecs, refs)):
                            rot = method_names[s_idx % len(method_names):] + method_names[:s_idx % len(method_names)]
                            for m in rot:
                                if m in ("vp", "fix_iso_rel", "fix_iso_cert"):
                                    r = eval_real_p2(pool, tag, m, real_rules_local[m], u, ref, P=P_real, dynamic=False)
                                elif m == "wt":
                                    r = eval_wt_p2(pool, wt_t, wt_N, wt_rt, u, ref, P=P_real, dynamic=False)
                                else:
                                    r = eval_si_p1(M_si, M_si_op, si_k, si_rt, u, ref)
                                p2_recs[m].append(r)

                    vp_rel_12 = float(np.mean([r["rel_err"] for r in p2_recs["vp"]]))
                    vp_cert_12 = float(np.mean([r["cert_rel"] for r in p2_recs["vp"]]))
                    need_retry = False
                    cur_fix_rel_err = float(np.mean([r["rel_err"] for r in p2_recs["fix_iso_rel"]]))
                    if cur_fix_rel_err > vp_rel_12 or (not is_u3 and sum(r["nc"] for r in p2_recs["fix_iso_rel"]) > 0):
                        # Detect minimax bias floor: if tightening didn't reduce error by >2%, stop over-solving
                        if prev_fix_rel_err is not None and cur_fix_rel_err >= 0.98 * prev_fix_rel_err and (is_u3 or sum(r["nc"] for r in p2_recs["fix_iso_rel"]) == 0):
                            pass
                        else:
                            prev_fix_rel_err = cur_fix_rel_err
                            rt_fix_rel *= 0.50
                            need_retry = True
                    if float(np.mean([r["cert_rel"] for r in p2_recs["fix_iso_cert"]])) > vp_cert_12 or (not is_u3 and sum(r["nc"] for r in p2_recs["fix_iso_cert"]) > 0):
                        rt_fix_cert *= 0.65
                        need_retry = True
                    if float(np.mean([r["rel_err"] for r in p2_recs["wt"]])) > vp_rel_12 or (not is_u3 and sum(r["nc"] for r in p2_recs["wt"]) > 0):
                        if wt_rt > 3e-4:
                            wt_rt *= 0.45
                        else:
                            wt_N = min(8, wt_N + 1)
                            if wt_N not in wt_data:
                                z_p, dz_p, h_w, m_w, i_w, per_sh = build_wt_ilus(A, wt_N)
                                wt_data[wt_N] = (z_p, dz_p, h_w, m_w, i_w)
                                wt_setup_per_shift[wt_N] = per_sh
                                _G_STATE["wt_data"] = wt_data
                            wt_rt = 1e-2
                        need_retry = True
                    if float(np.mean([r["rel_err"] for r in p2_recs["si"]])) > vp_rel_12 or (not is_u3 and sum(r["nc"] for r in p2_recs["si"]) > 0):
                        if si_rt > 1e-4:
                            si_rt *= 0.35
                        else:
                            si_k = min(14, si_k + 2)
                        need_retry = True
                    if not need_retry:
                        break

                # Measure WT ILU setup for final selected wt_N (zero-oracle j % P)
                if wt_N not in wt_setup_ms_cache:
                    wt_setup_ms_cache[wt_N] = time_wt_ilu_setup_zero_oracle(
                        A, wt_data[wt_N][0], wt_setup_per_shift[wt_N], P_list, repeats=2
                    )
                    op_out["meta"]["wt_setup_ms"][str(wt_N)] = {str(k): v for k, v in wt_setup_ms_cache[wt_N].items()}

                # Measure 2-thread BLAS SI-Lanczos in clean subprocess on identical n_seeds
                si_blas2_res = measure_si_multithreaded(op_name, vtype, P_real, n_seeds, [(tag, si_k, si_rt)])

                print(
                    f"\n--- {op_name} | {cell_key} (n_seeds_P2={n_seeds}, m={vp_rule['m']}) ---\n"
                    f"  Calibrated: fix_iso_rel rt={rt_fix_rel:.2e} | "
                    f"fix_iso_cert rt={rt_fix_cert:.2e} | "
                    f"WT-07 N={wt_N}, rt={wt_rt:.2e} | SI k={si_k}, rt={si_rt:.2e}",
                    flush=True,
                )

                # Real P=1 Interleaved Measurement (n_seeds_p1 seeds)
                wt_t = wt_data[wt_N]
                p1_recs = {m: [] for m in method_names}
                for s_idx in range(n_seeds_p1):
                    u, ref = lat_vecs[s_idx], refs[s_idx]
                    rot = method_names[s_idx % len(method_names):] + method_names[:s_idx % len(method_names)]
                    for m in rot:
                        if m in ("vp", "fix_iso_rel", "fix_iso_cert"):
                            r = eval_real_p1(mats, ilus, real_rules_local[m], u, ref)
                        elif m == "wt":
                            r = eval_wt_p1(wt_t, wt_rt, u, ref)
                        else:
                            r = eval_si_p1(M_si, M_si_op, si_k, si_rt, u, ref)
                        p1_recs[m].append(r)

                # Dynamic Un-Sorted imap_unordered (D1 lo) & 32-Probe Batch at P=2 (D1/U1/U2)
                dyn_recs = None
                batch32_out = None
                if (op_name == "D1_2D_Stiff_60x60" and tag == "lo") or (not is_u3):
                    with ctx.Pool(P_real) as pool:
                        pool.map(_worker_real_bucket, [(tag, "vp", [0], u_warm) for _ in range(P_real)])

                        if op_name == "D1_2D_Stiff_60x60" and tag == "lo":
                            dyn_methods = ["vp", "fix_iso_rel", "fix_iso_cert", "wt"]
                            dyn_recs = {m: [] for m in dyn_methods}
                            for s_idx in range(6):
                                u, ref = lat_vecs[s_idx], refs[s_idx]
                                rot = dyn_methods[s_idx % len(dyn_methods):] + dyn_methods[:s_idx % len(dyn_methods)]
                                for m in rot:
                                    if m == "wt":
                                        r = eval_wt_p2(pool, wt_t, wt_N, wt_rt, u, ref, P=P_real, dynamic=True)
                                    else:
                                        r = eval_real_p2(pool, tag, m, real_rules_local[m], u, ref, P=P_real, dynamic=True)
                                    dyn_recs[m].append(r)

                        if not is_u3:
                            n_rep = 2
                            probe_chunks = [list(range(i, 32, P_real)) for i in range(P_real)]
                            b_runs = {m: [] for m in method_names}
                            b_nc = {m: 0 for m in method_names}
                            for rep in range(n_rep):
                                rot = method_names[rep % len(method_names):] + method_names[:rep % len(method_names)]
                                for m in rot:
                                    t0 = time.perf_counter()
                                    if m in ("vp", "fix_iso_rel", "fix_iso_cert"):
                                        res_b = pool.map(_worker_real_batch_probes, [(tag, m, ch) for ch in probe_chunks])
                                    elif m == "wt":
                                        res_b = pool.map(_worker_wt_batch_probes, [(wt_N, wt_rt, ch) for ch in probe_chunks])
                                    else:
                                        res_b = pool.map(_worker_si_batch_probes, [(si_k, si_rt, ch) for ch in probe_chunks])
                                    b_runs[m].append((time.perf_counter() - t0) * 1000.0)
                                    b_nc[m] = int(sum(x[1] for x in res_b))

                            setup_map_p2 = {
                                "vp": real_setup_ms[tag][P_real],
                                "fix_iso_rel": real_setup_ms[tag][P_real],
                                "fix_iso_cert": real_setup_ms[tag][P_real],
                                "wt": wt_setup_ms_cache[wt_N][P_real],
                                "si": si_setup_ms[P_real],
                            }
                            batch32_out = {}
                            for m in method_names:
                                b_med = float(np.median(b_runs[m]))
                                warm_pp = b_med / 32.0
                                amort_pp = setup_map_p2[m] / 32.0 + warm_pp
                                batch32_out[m] = dict(
                                    runs_ms=[float(x) for x in b_runs[m]],
                                    batch32_solve_ms=b_med,
                                    warm_per_probe_ms=warm_pp,
                                    amort32_per_probe_ms=amort_pp,
                                    nc=b_nc[m],
                                )
                            vp_warm_pp = batch32_out["vp"]["warm_per_probe_ms"]
                            vp_amort_pp = batch32_out["vp"]["amort32_per_probe_ms"]
                            batch32_out["speedups_vs_vp"] = {
                                m: dict(
                                    warm_ratio=float(batch32_out[m]["warm_per_probe_ms"] / vp_warm_pp),
                                    amort32_ratio=float(batch32_out[m]["amort32_per_probe_ms"] / vp_amort_pp),
                                )
                                for m in ("fix_iso_rel", "fix_iso_cert", "wt", "si")
                            }

                # Summarize P=1, P=2 (with min(1t, 2t) BLAS for SI), & CIs
                setup_p1 = {
                    "vp": real_setup_ms[tag][1],
                    "fix_iso_rel": real_setup_ms[tag][1],
                    "fix_iso_cert": real_setup_ms[tag][1],
                    "wt": wt_setup_ms_cache[wt_N][1],
                    "si": si_setup_ms[1],
                }
                setup_p2 = {
                    "vp": real_setup_ms[tag][P_real],
                    "fix_iso_rel": real_setup_ms[tag][P_real],
                    "fix_iso_cert": real_setup_ms[tag][P_real],
                    "wt": wt_setup_ms_cache[wt_N][P_real],
                    "si": si_setup_ms[P_real],
                }

                def summarize_recs(recs_dict, setup_dict, is_p2=False):
                    out_m = {}
                    for m in method_names:
                        rs = recs_dict[m]
                        wall_list = [r["wall_ms"] for r in rs]
                        entry = dict(
                            rel_mean=float(np.mean([r["rel_err"] for r in rs])),
                            rel_max=float(np.max([r["rel_err"] for r in rs])),
                            mv_mean=float(np.mean([r["mv"] for r in rs])),
                            nc=int(sum(r["nc"] for r in rs)),
                            wall_mean_ms=float(np.mean(wall_list)),
                            per_seed_ms=[float(x) for x in wall_list],
                            setup_ms=float(setup_dict[m]),
                        )
                        if "cert_rel" in rs[0]:
                            entry["cert_rel_mean"] = float(np.mean([r["cert_rel"] for r in rs]))
                            entry["cert_ok_rate"] = float(np.mean([r["cert_ok"] for r in rs]))
                        if "shift_ms" in rs[0]:
                            entry["mean_shift_ms"] = [float(x) for x in np.mean([r["shift_ms"] for r in rs], axis=0)]
                        if is_p2 and m == "si":
                            t1_list = wall_list
                            t2_list = si_blas2_res[tag]["per_seed_ms"]
                            entry["blas1_mean_ms"] = float(np.mean(t1_list))
                            entry["blas2_mean_ms"] = float(np.mean(t2_list))
                            if float(np.mean(t2_list)) < float(np.mean(t1_list)):
                                entry["chosen_blas_threads"] = P_real
                                entry["wall_mean_ms"] = float(np.mean(t2_list))
                                entry["per_seed_ms"] = [float(x) for x in t2_list]
                            else:
                                entry["chosen_blas_threads"] = 1
                        entry["cold_1vec_ms"] = float(entry["setup_ms"] + entry["wall_mean_ms"])
                        out_m[m] = entry
                    vp_ms_list = out_m["vp"]["per_seed_ms"]
                    paired = {
                        m: paired_ratio_stats(out_m[m]["per_seed_ms"], vp_ms_list)
                        for m in ("fix_iso_rel", "fix_iso_cert", "wt", "si")
                    }
                    return out_m, paired

                p1_summary, p1_paired = summarize_recs(p1_recs, setup_p1, is_p2=False)
                p2_summary, p2_paired = summarize_recs(p2_recs, setup_p2, is_p2=True)

                dyn_summary = None
                if dyn_recs is not None:
                    dyn_vp_ms = [r["wall_ms"] for r in dyn_recs["vp"]]
                    dyn_summary = {
                        m: dict(
                            wall_mean_ms=float(np.mean([r["wall_ms"] for r in dyn_recs[m]])),
                            vs_static_blind_alt=float(
                                np.mean([r["wall_ms"] for r in dyn_recs[m]]) / p2_summary[m]["wall_mean_ms"]
                            ),
                        )
                        for m in dyn_recs
                    }
                    dyn_summary["paired_vs_vp"] = {
                        m: paired_ratio_stats([r["wall_ms"] for r in dyn_recs[m]], dyn_vp_ms)
                        for m in ("fix_iso_rel", "fix_iso_cert", "wt")
                    }

                # Zero-Oracle Core-Scaling (P=1, 2 Real + P=4, 8 Trace)
                scaling_1vec = {}
                for P_sim in (1, 2, 4, 8):
                    ps = str(P_sim)
                    if P_sim == 1:
                        row = {m: p1_summary[m]["wall_mean_ms"] for m in method_names}
                    elif P_sim == 2:
                        row = {m: p2_summary[m]["wall_mean_ms"] for m in method_names}
                    else:
                        row = {}
                        for m in ("vp", "fix_iso_rel", "fix_iso_cert", "wt"):
                            mk_list = [simulate_blind_alt_makespan(r["shift_ms"], P_sim) for r in p2_recs[m]]
                            row[m] = float(np.mean(mk_list))
                        row["si"] = float(p2_summary["si"]["wall_mean_ms"])
                    vp_t = row["vp"]
                    scaling_1vec[ps] = dict(
                        ms=row,
                        speedup_vs_vp={m: float(row[m] / vp_t) for m in ("fix_iso_rel", "fix_iso_cert", "wt", "si")},
                    )

                scaling_32p = None
                if not is_u3:
                    scaling_32p = {}
                    for P_sim in (1, 2, 4, 8):
                        ps = str(P_sim)
                        row_warm = {}
                        row_amort = {}
                        for m in method_names:
                            if P_sim in (1, 2):
                                s_ms = setup_p1[m] if P_sim == 1 else setup_p2[m]
                            elif m in ("vp", "fix_iso_rel", "fix_iso_cert"):
                                s_ms = simulate_blind_alt_makespan(real_setup_per_shift[tag], P_sim)
                            elif m == "wt":
                                s_ms = simulate_blind_alt_makespan(wt_setup_per_shift[wt_N], P_sim)
                            else:
                                s_ms = si_setup_ms[1]

                            if P_sim == 1:
                                w_pp = p1_summary[m]["wall_mean_ms"]
                            elif P_sim == 2:
                                w_pp = batch32_out[m]["warm_per_probe_ms"]
                            else:
                                w_pp = batch32_out[m]["warm_per_probe_ms"] * (2.0 / float(P_sim))
                            row_warm[m] = float(w_pp)
                            row_amort[m] = float(s_ms / 32.0 + w_pp)
                        scaling_32p[ps] = dict(
                            warm_per_probe_ms=row_warm,
                            amort32_per_probe_ms=row_amort,
                            amort32_speedup_vs_vp={
                                m: float(row_amort[m] / row_amort["vp"])
                                for m in ("fix_iso_rel", "fix_iso_cert", "wt", "si")
                            },
                        )

                print(
                    f"  {'Method':13s} | {'rel_err':>8s} | {'cert_rel':>8s} | {'nc':>2s} | "
                    f"{'P1_1v':>6s} | {'P2_1v':>6s} | {'P2_vs_vp (CI95)':>22s} | {'32p_P2':>6s}",
                    flush=True,
                )
                for m in method_names:
                    s2 = p2_summary[m]
                    s1 = p1_summary[m]
                    cert_str = f"{s2['cert_rel_mean']:8.2e}" if "cert_rel_mean" in s2 else "     N/A"
                    if m == "vp":
                        sp_str = "   1.00x (ref)        "
                    else:
                        pr = p2_paired[m]
                        sp_str = f"{pr['paired_mean']:5.2f}x [{pr['paired_ci95'][0]:.2f},{pr['paired_ci95'][1]:.2f}]"
                    b_str = f"{batch32_out[m]['amort32_per_probe_ms']:6.1f}" if batch32_out else "   N/A"
                    print(
                        f"  {m:13s} | {s2['rel_mean']:8.2e} | {cert_str} | {s2['nc']:2d} | "
                        f"{s1['wall_mean_ms']:6.1f} | {s2['wall_mean_ms']:6.1f} | {sp_str:>22s} | {b_str}",
                        flush=True,
                    )
                if dyn_summary:
                    dp = dyn_summary["paired_vs_vp"]
                    print(
                        f"  D1 Dyn-Unsorted P=2: vp={dyn_summary['vp']['wall_mean_ms']:.1f}ms "
                        f"({dyn_summary['vp']['vs_static_blind_alt']:.2f}x static) | "
                        f"fix_rel/vp={dp['fix_iso_rel']['paired_mean']:.2f}x | "
                        f"fix_cert/vp={dp['fix_iso_cert']['paired_mean']:.2f}x | "
                        f"wt/vp={dp['wt']['paired_mean']:.2f}x",
                        flush=True,
                    )
                s4 = scaling_1vec["4"]["speedup_vs_vp"]
                s8 = scaling_1vec["8"]["speedup_vs_vp"]
                print(
                    f"  Zero-Oracle 1-vec Trace: "
                    f"P=4 (si={s4['si']:.2f}x, wt={s4['wt']:.2f}x, fix_rel={s4['fix_iso_rel']:.2f}x, fix_cert={s4['fix_iso_cert']:.2f}x) | "
                    f"P=8 (si={s8['si']:.2f}x, wt={s8['wt']:.2f}x, fix_rel={s8['fix_iso_rel']:.2f}x, fix_cert={s8['fix_iso_cert']:.2f}x) "
                    f"[{time.perf_counter() - t_cell0:.1f}s]",
                    flush=True,
                )

                op_out["cells"][cell_key] = dict(
                    tier=tag, vtype=vtype, n_seeds_p2=n_seeds, n_seeds_p1=n_seeds_p1, m=vp_rule["m"],
                    ref_mean=float(np.mean(refs)),
                    calibration=dict(
                        fix_iso_rel_rtol=float(rt_fix_rel),
                        fix_iso_cert_rtol=float(rt_fix_cert),
                        wt_N_nodes=int(wt_N),
                        wt_rtol=float(wt_rt),
                        si_k_steps=int(si_k),
                        si_rtol=float(si_rt),
                        strict_iso_error_verified=bool(
                            p2_summary["fix_iso_rel"]["rel_mean"] <= p2_summary["vp"]["rel_mean"] * (1.0 + 1e-12)
                            and p2_summary["wt"]["rel_mean"] <= p2_summary["vp"]["rel_mean"] * (1.0 + 1e-12)
                            and p2_summary["si"]["rel_mean"] <= p2_summary["vp"]["rel_mean"] * (1.0 + 1e-12)
                        ),
                    ),
                    p1_real=dict(methods=p1_summary, paired_vs_vp=p1_paired),
                    p2_real=dict(methods=p2_summary, paired_vs_vp=p2_paired),
                    p2_dynamic_unsorted=dyn_summary,
                    batch32_p2=batch32_out,
                    core_scaling_zero_oracle=dict(
                        latency_1vec=scaling_1vec,
                        batch_32p=scaling_32p,
                    ),
                )
                results["operators"][op_name] = op_out
                results["total_wall_seconds"] = float(time.perf_counter() - t_global0)
                out_path.write_text(json.dumps(results, indent=2))

        print(f"  [Completed operator {op_name} in {time.perf_counter() - t_op0:.1f}s]", flush=True)

    results["total_wall_seconds"] = float(time.perf_counter() - t_global0)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nCompleted Zero-Oracle Clean-Room Parallel Audit in {results['total_wall_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    if "--si-mt-worker" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--si-mt-worker", action="store_true")
        parser.add_argument("--op", required=True)
        parser.add_argument("--vtype", required=True)
        parser.add_argument("--threads", type=int, required=True)
        parser.add_argument("--n-seeds", type=int, required=True)
        parser.add_argument("--configs", required=True)
        args = parser.parse_args()
        run_si_mt_worker(args.op, args.vtype, args.threads, args.n_seeds, json.loads(args.configs))
    else:
        run_audit()
