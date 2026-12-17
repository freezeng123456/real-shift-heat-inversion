"""Independent Red-Team Parallel Performance Audit for real-shift-heat-inversion.

Measures REAL multi-core wall-clock runtime (time.perf_counter) under matched
core counts (P in P_list, never oversubscribing available CPUs) and strict
iso-error matching across:
  - D1: 2D stiff anisotropic diffusion (60x60, N=3600)
  - U1: 3D discontinuous channels (16x16x16, N=4096)
  - U2: Scale-free weighted graph Laplacian (N=2500)

Benchmarks:
  1. Parallel ILU setup wall-clock (setup_par_ms) across P workers.
  2. Real 1-vec warm solve latency (solve_1vec_par_ms) using:
     - LPT-scheduled fork pool (and dynamic per-shift pool check on D1) with
       single-threaded BLAS per worker for fix, vp, WT-07.
     - Both 1-threaded and P-threaded BLAS (in clean subprocess) for SI-Lanczos,
       picking the faster of the two at each P so SI-Lanczos is never handicapped.
  3. Real 1-vec cold total latency = setup_par_ms + solve_1vec_par_ms.
  4. Real 32-probe batch throughput (32-p/v) = setup_par_ms/32 + batch32_ms/32,
     where EVERY method (SI-Lanczos, WT-07, fix, vp) parallelizes across the 32
     probes using P single-threaded workers.
  5. Exact parallel efficiency & IPC/load-imbalance audit vs idealized max_j T_j
     and theoretical zero-overhead LPT lower bounds for P in {2, 4, 8, m}.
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
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Global state inherited via fork CoW by worker processes
_G_STATE = {}


# ---------------------------------------------------------------------------
# Hardware & LPT utilities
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


def lpt_partition(times, P):
    """Longest Processing Time first partition of indices 0..m-1 into P buckets."""
    m = len(times)
    order = sorted(range(m), key=lambda i: float(times[i]), reverse=True)
    loads = [0.0] * P
    buckets = [[] for _ in range(P)]
    for idx in order:
        b = int(np.argmin(loads))
        buckets[b].append(idx)
        loads[b] += float(times[idx])
    return buckets, max(loads) if loads else 0.0


# ---------------------------------------------------------------------------
# Operators & vector generation (deterministic across subprocesses)
# ---------------------------------------------------------------------------

def build_operator(op_name):
    if op_name == "D1_2D_Stiff_60x60":
        return build_high_contrast_2d(nx=60, contrast=1e6, aniso=50.0, seed=42), 60
    elif op_name == "U1_3D_Channels_16x16x16":
        return build_u1_3d_channels(nx=16, contrast=1e6, seed=101), 16
    elif op_name == "U2_ScaleFree_Graph_2500":
        return build_u2_scale_free_graph(N=2500, m_attach=3, seed=202), None
    raise ValueError(f"Unknown op_name: {op_name}")


def generate_vectors(op_name, A, nx, lu_exact, vtype, n_total=33):
    """Generate n_total unit-norm vectors: vecs[0] is warm-up, vecs[1:9] are
    the 8 latency seeds, vecs[1:33] are the 32 batch probes."""
    seed_map = {
        ("D1_2D_Stiff_60x60", "lowfreq"): 202601,
        ("D1_2D_Stiff_60x60", "white_noise"): 202602,
        ("U1_3D_Channels_16x16x16", "lowfreq"): 202611,
        ("U1_3D_Channels_16x16x16", "white_noise"): 202612,
        ("U2_ScaleFree_Graph_2500", "lowfreq"): 202621,
        ("U2_ScaleFree_Graph_2500", "white_noise"): 202622,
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
# WT-07 contour nodes (fixed h_wt = 6.0 / N_tot)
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
# Parallel ILU setup workers & driver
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


def measure_real_ilu_setup(A, shifts, P_list, repeats=2):
    """Build real-shift ILUs in parent (for warm solves) and measure real
    parallel ILU setup wall-clock across P in P_list."""
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")
    mats, ilus, per_shift_ms = [], [], []
    t_seq0 = time.perf_counter()
    for s in shifts:
        ts = time.perf_counter()
        M = (A + float(s) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=1e-2, fill_factor=5)
        per_shift_ms.append((time.perf_counter() - ts) * 1000.0)
        mats.append(M)
        ilus.append(ilu)
    seq_first = (time.perf_counter() - t_seq0) * 1000.0

    setup_ms = {1: seq_first}
    # Measure clean repeat for P=1
    p1_runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for s in shifts:
            M = (A + float(s) * I_sp).tocsc()
            _ = spla.spilu(M, drop_tol=1e-2, fill_factor=5)
        p1_runs.append((time.perf_counter() - t0) * 1000.0)
    setup_ms[1] = float(np.median(p1_runs))

    _G_STATE["A"] = A
    ctx = mp.get_context("fork")
    for P in P_list:
        if P == 1:
            continue
        buckets, _ = lpt_partition(per_shift_ms, P)
        shift_buckets = [[float(shifts[i]) for i in b] for b in buckets]
        with ctx.Pool(P) as pool:
            # Warm-up pool
            pool.map(_worker_build_real_ilus, [[float(shifts[0])] for _ in range(P)])
            runs = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                pool.map(_worker_build_real_ilus, shift_buckets)
                runs.append((time.perf_counter() - t0) * 1000.0)
            setup_ms[P] = float(np.median(runs))
    return mats, ilus, per_shift_ms, setup_ms


def measure_wt_ilu_setup(A, N_nodes, P_list, T=1.0, repeats=2):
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

    p1_runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for z in z_pts:
            M_c = (A_c + complex(z) * I_sp).tocsc()
            _ = spla.spilu(M_c, drop_tol=1e-2, fill_factor=5)
        p1_runs.append((time.perf_counter() - t0) * 1000.0)
    setup_ms = {1: float(np.median(p1_runs))}

    _G_STATE["A_c"] = A_c
    ctx = mp.get_context("fork")
    for P in P_list:
        if P == 1:
            continue
        buckets, _ = lpt_partition(per_shift_ms, P)
        z_buckets = [[complex(z_pts[i]) for i in b] for b in buckets]
        with ctx.Pool(P) as pool:
            pool.map(_worker_build_wt_ilus, [[complex(z_pts[0])] for _ in range(P)])
            runs = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                pool.map(_worker_build_wt_ilus, z_buckets)
                runs.append((time.perf_counter() - t0) * 1000.0)
            setup_ms[P] = float(np.median(runs))
    return z_pts, dz_pts, h_wt, mats, ilus, per_shift_ms, setup_ms


# ---------------------------------------------------------------------------
# Single-shift / bucket / batch worker functions (inherited via fork CoW)
# ---------------------------------------------------------------------------

def _solve_real_shift_indices(mats, ilus, rule, indices, u):
    N = len(u)
    acc_wy = 0.0
    post_noise = 0.0
    mv_tot = 0
    nc = 0
    for j in indices:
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
    return acc_wy, post_noise, mv_tot, nc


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
    nc_tot = 0
    mv_tot = 0
    for vi in vec_indices:
        _, _, mv, nc = _solve_real_shift_indices(mats, ilus, rule, all_idx, vecs[vi])
        mv_tot += mv
        nc_tot += nc
    return mv_tot, nc_tot


def _solve_wt_indices(z_pts, dz_pts, mats, ilus, indices, uc, rtol, T=1.0):
    N = len(uc)
    acc = 0.0 + 0.0j
    mv_tot = 0
    nc = 0
    for j in indices:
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
    return acc, mv_tot, nc


def _worker_wt_bucket(args):
    N_nodes, rtol, indices, uc = args
    z_pts, dz_pts, _, mats, ilus = _G_STATE["wt_data"][N_nodes]
    return _solve_wt_indices(z_pts, dz_pts, mats, ilus, indices, uc, rtol)


def _worker_wt_batch_probes(args):
    N_nodes, rtol, vec_indices = args
    z_pts, dz_pts, _, mats, ilus = _G_STATE["wt_data"][N_nodes]
    vecs = _G_STATE["batch_vecs"]
    all_idx = list(range(N_nodes))
    nc_tot = 0
    mv_tot = 0
    for vi in vec_indices:
        uc = vecs[vi].astype(np.complex128)
        _, mv, nc = _solve_wt_indices(z_pts, dz_pts, mats, ilus, all_idx, uc, rtol)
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
    nc_tot = 0
    mv_tot = 0
    for vi in vec_indices:
        _, mv, _, nc = si_lanczos_with_precond(M_si, M_si_op, vecs[vi], k_steps=k_steps, inner_rtol=rtol)
        mv_tot += mv
        nc_tot += nc
    return mv_tot, nc_tot


# ---------------------------------------------------------------------------
# Multi-threaded SI-Lanczos subprocess benchmark (fair P-core 1-vec latency)
# ---------------------------------------------------------------------------

def run_si_mt_worker(op_name, vtype, n_threads, configs):
    """Invoked in a clean subprocess with OPENBLAS_NUM_THREADS=n_threads."""
    A, nx = build_operator(op_name)
    N = A.shape[0]
    M_si = (A + sp.eye(N, format="csc")).tocsc()
    lu_exact = spla.splu(M_si)
    ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
    M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)
    vecs = generate_vectors(op_name, A, nx, lu_exact, vtype, n_total=9)

    out = {}
    for cfg_name, k_steps, rtol in configs:
        # Warm-up
        si_lanczos_with_precond(M_si, M_si_op, vecs[0], k_steps=k_steps, inner_rtol=rtol)
        ms_list = []
        for u in vecs[1:9]:
            _, _, ms, _ = si_lanczos_with_precond(M_si, M_si_op, u, k_steps=k_steps, inner_rtol=rtol)
            ms_list.append(ms)
        out[cfg_name] = float(np.mean(ms_list))
    print("SI_MT_RESULT:" + json.dumps(out))


def measure_si_multithreaded(op_name, vtype, n_threads, configs):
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
        "--configs", json.dumps(configs),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines():
        if line.startswith("SI_MT_RESULT:"):
            return json.loads(line[len("SI_MT_RESULT:"):])
    raise RuntimeError(f"SI MT worker failed:\n{res.stdout}\n{res.stderr}")


# ---------------------------------------------------------------------------
# Sequential detailed evaluators (recording per-shift timings for LPT & max_j)
# ---------------------------------------------------------------------------

def eval_real_seq_detailed(mats, ilus, rule, u):
    N = len(u)
    ys, mv_tot, post_noise, nc = [], 0, 0.0, 0
    shift_ms = []
    t_all = time.perf_counter()
    for M, ilu, sj, ej, wj in zip(mats, ilus, rule["s"], rule["eps"], rule["w"]):
        t0 = time.perf_counter()
        tol_r = max(1e-13, min(0.5, math.sqrt(float(ej))))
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
        ys.append(float(sj * (np.dot(u, x) + np.dot(x, r))))
        post_noise += abs(float(wj)) * (rnrm ** 2)
        shift_ms.append((time.perf_counter() - t0) * 1000.0)
    total_ms = (time.perf_counter() - t_all) * 1000.0
    val = float(rule["a"] + np.dot(rule["w"], ys))
    cert = float(rule["bias"] + post_noise)
    return val, cert, mv_tot, total_ms, shift_ms, nc


def eval_wt_seq_detailed(z_pts, dz_pts, h_wt, mats, ilus, u, rtol, T=1.0):
    N = len(u)
    uc = u.astype(np.complex128)
    acc, mv_tot, nc = 0.0 + 0.0j, 0, 0
    shift_ms = []
    t_all = time.perf_counter()
    for z, dz, M_c, ilu in zip(z_pts, dz_pts, mats, ilus):
        t0 = time.perf_counter()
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
        shift_ms.append((time.perf_counter() - t0) * 1000.0)
    total_ms = (time.perf_counter() - t_all) * 1000.0
    val = float(np.real((h_wt / (math.pi * 1j)) * acc))
    return val, mv_tot, total_ms, shift_ms, nc


# ---------------------------------------------------------------------------
# Main Audit Driver
# ---------------------------------------------------------------------------

def run_audit():
    hw = detect_hardware()
    P_list = hw["p_list"]
    print("=" * 88)
    print("INDEPENDENT RED-TEAM PARALLEL PERFORMANCE AUDIT (real-shift-heat-inversion)")
    print("=" * 88)
    print(f"Hardware: {hw['cpu_model']} | os.cpu_count={hw['os_cpu_count']} | "
          f"usable={hw['usable_cpus']} | P_list={P_list}")
    print(f"Python/Libs: NumPy {hw['numpy_version']} | SciPy {hw['scipy_version']} | {hw['blas_backend']}")

    operators = [
        ("D1_2D_Stiff_60x60", ["lo", "hi"]),
        ("U1_3D_Channels_16x16x16", ["lo"]),
        ("U2_ScaleFree_Graph_2500", ["lo"]),
    ]

    si_grid = [
        ("si_k3_rt1e1", 3, 1e-1),
        ("si_k4_rt1e1", 4, 1e-1),
        ("si_k4_rt5e2", 4, 5e-2),
        ("si_k5_rt5e2", 5, 5e-2),
        ("si_k6_rt5e2", 6, 5e-2),
        ("si_k6_rt2e2", 6, 2e-2),
        ("si_k8_rt5e2", 8, 5e-2),
        ("si_k8_rt2e2", 8, 2e-2),
        ("si_k8_rt1e3", 8, 1e-3),
        ("si_k12_rt1e4", 12, 1e-4),
    ]

    wt_grid = [
        (2, 1e-1), (2, 5e-2),
        (3, 1e-1), (3, 5e-2), (3, 2e-2), (3, 1e-2),
        (4, 5e-2), (4, 2e-2), (4, 1e-2), (4, 1e-3),
        (6, 1e-2), (6, 1e-3),
    ]

    full_results = {
        "hardware": hw,
        "protocol": {
            "n_latency_seeds": 8,
            "n_batch_probes": 32,
            "warmup_excluded": True,
            "blas_threads_per_worker": 1,
            "si_1vec_blas_comparison": "min(1-thread, P-thread) tested via clean subprocess",
            "batch_parallelism": "probe-parallel across 32 probes using P single-threaded workers for ALL methods",
            "wt_h_formula": "h_wt = 6.0 / (2 * N_nodes)",
        },
        "operators": {},
    }

    # Pre-design real-shift fixed minimax rules once
    fix_rules = {
        "lo": design_fixed_minimax(delta=2e-4),
        "hi": design_fixed_minimax(delta=1e-5),
    }

    for op_name, real_tags in operators:
        print(f"\n{'=' * 88}\nOPERATOR: {op_name}\n{'=' * 88}")
        A, nx = build_operator(op_name)
        N = A.shape[0]
        lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
        M_si = (A + sp.eye(N, format="csc")).tocsc()
        lu_exact = spla.splu(M_si)

        # 1. Measure SI-Lanczos ILU setup (1 single ILU, cannot split across workers)
        si_ilu_runs = []
        ilu_si = None
        for _ in range(3):
            t0 = time.perf_counter()
            ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
            si_ilu_runs.append((time.perf_counter() - t0) * 1000.0)
        si_setup_ms = {P: float(np.median(si_ilu_runs)) for P in P_list}
        M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)

        # 2. Measure Real-Shift ILU setup (P=1 and P=2)
        real_mats, real_ilus, real_rules, real_setup_ms = {}, {}, {}, {}
        for tag in real_tags:
            fr = fix_rules[tag]
            vr = design_matched_vp_from_fixed(fr, np.sqrt(1.0 + lam_max_g / (fr["s"] + 1.0)))
            mats, ilus, _, setup_dict = measure_real_ilu_setup(A, fr["s"], P_list, repeats=2)
            real_mats[tag] = mats
            real_ilus[tag] = ilus
            real_rules[f"fix_{tag}"] = fr
            real_rules[f"vp_{tag}"] = vr
            real_setup_ms[tag] = setup_dict

        # 3. Measure WT-07 ILU setup (P=1 and P=2)
        wt_nodes_needed = sorted(set(n for n, _ in wt_grid))
        wt_data, wt_setup_ms = {}, {}
        for N_nodes in wt_nodes_needed:
            z_p, dz_p, h_w, m_w, i_w, _, setup_dict = measure_wt_ilu_setup(A, N_nodes, P_list, repeats=2)
            wt_data[N_nodes] = (z_p, dz_p, h_w, m_w, i_w)
            wt_setup_ms[N_nodes] = setup_dict

        print(f"N={N}, nnz={A.nnz}, Gershgorin={lam_max_g:.2e}")
        print(f"ILU setup (ms) P=1 -> P={P_list[-1]}:")
        print(f"  SI (1 ILU)        : {si_setup_ms[1]:6.1f} -> {si_setup_ms[P_list[-1]]:6.1f}")
        for tag in real_tags:
            m_sh = real_rules[f"fix_{tag}"]["m"]
            print(f"  Real-{tag} ({m_sh:2d} ILUs) : {real_setup_ms[tag][1]:6.1f} -> {real_setup_ms[tag][P_list[-1]]:6.1f}")
        for N_nodes in wt_nodes_needed:
            print(f"  WT-N{N_nodes} ({N_nodes:2d} ILUs)    : {wt_setup_ms[N_nodes][1]:6.1f} -> {wt_setup_ms[N_nodes][P_list[-1]]:6.1f}")

        op_out = {
            "meta": dict(
                N=N, nnz=A.nnz, lam_max_g=lam_max_g,
                si_setup_ms={str(k): v for k, v in si_setup_ms.items()},
                real_setup_ms={t: {str(k): v for k, v in d.items()} for t, d in real_setup_ms.items()},
                wt_setup_ms={str(n): {str(k): v for k, v in d.items()} for n, d in wt_setup_ms.items()},
            ),
            "vtypes": {},
        }

        # Populate global state for fork pools
        _G_STATE["real_mats"] = real_mats
        _G_STATE["real_ilus"] = real_ilus
        _G_STATE["real_rules"] = real_rules
        _G_STATE["wt_data"] = wt_data
        _G_STATE["M_si"] = M_si
        _G_STATE["ilu_si"] = ilu_si

        for vtype in ("lowfreq", "white_noise"):
            vecs = generate_vectors(op_name, A, nx, lu_exact, vtype, n_total=33)
            u_warm = vecs[0]
            lat_vecs = vecs[1:9]      # 8 seeds for latency & accuracy
            batch_vecs = vecs[1:33]   # 32 probes for batch throughput
            refs = [exact_quadform_reference(lu_exact, u, T=1.0, s0=1.0) for u in lat_vecs]
            _G_STATE["batch_vecs"] = batch_vecs

            print(f"\n--- {op_name} | {vtype} (8 latency seeds, 32 batch probes, ref_mean={np.mean(refs):.4e}) ---")

            # ===============================================================
            # A. Sequential (P=1) sweep across ALL methods + per-shift times
            # ===============================================================
            methods = {}

            # A1. Real-shift (fix & vp)
            for tag in real_tags:
                for prefix in ("fix", "vp"):
                    rkey = f"{prefix}_{tag}"
                    rule = real_rules[rkey]
                    mats, ilus = real_mats[tag], real_ilus[tag]
                    # Warm-up
                    eval_real_seq_detailed(mats, ilus, rule, u_warm)
                    recs = []
                    for u, ref in zip(lat_vecs, refs):
                        val, cert, mv, seq_ms, sh_ms, nc = eval_real_seq_detailed(mats, ilus, rule, u)
                        recs.append(dict(
                            rel=abs(val - ref) / ref, cert_rel=cert / ref,
                            cert_ok=bool(abs(val - ref) <= cert + 1e-15),
                            mv=mv, seq_ms=seq_ms, shift_ms=sh_ms, nc=nc,
                        ))
                    mean_sh = np.mean([r["shift_ms"] for r in recs], axis=0)
                    lpt_bounds = {}
                    for p_hyp in (2, 4, 8, rule["m"]):
                        _, mk = lpt_partition(mean_sh, min(p_hyp, rule["m"]))
                        lpt_bounds[str(p_hyp)] = float(mk)
                    methods[rkey] = dict(
                        family="real_shift", tag=tag, m_shifts=rule["m"],
                        rel_mean=float(np.mean([r["rel"] for r in recs])),
                        rel_max=float(np.max([r["rel"] for r in recs])),
                        cert_rel_mean=float(np.mean([r["cert_rel"] for r in recs])),
                        cert_ok_rate=float(np.mean([r["cert_ok"] for r in recs])),
                        mv_mean=float(np.mean([r["mv"] for r in recs])),
                        nc=int(sum(r["nc"] for r in recs)),
                        setup_par_ms={str(P): real_setup_ms[tag][P] for P in P_list},
                        solve_1vec_par_ms={"1": float(np.mean([r["seq_ms"] for r in recs]))},
                        sim_max_shift_ms=float(np.mean([max(r["shift_ms"]) for r in recs])),
                        mean_shift_ms=[float(x) for x in mean_sh],
                        lpt_zero_overhead_bounds_ms=lpt_bounds,
                    )

            # A2. SI-Lanczos (P=1 single-threaded)
            for nm, k_si, rt_si in si_grid:
                si_lanczos_with_precond(M_si, M_si_op, u_warm, k_steps=k_si, inner_rtol=rt_si)
                recs = []
                for u, ref in zip(lat_vecs, refs):
                    val, mv, seq_ms, nc = si_lanczos_with_precond(M_si, M_si_op, u, k_steps=k_si, inner_rtol=rt_si)
                    recs.append(dict(rel=abs(val - ref) / ref, mv=mv, seq_ms=seq_ms, nc=nc))
                methods[nm] = dict(
                    family="si_lanczos", k_steps=k_si, rtol=rt_si, m_shifts=1,
                    rel_mean=float(np.mean([r["rel"] for r in recs])),
                    rel_max=float(np.max([r["rel"] for r in recs])),
                    mv_mean=float(np.mean([r["mv"] for r in recs])),
                    nc=int(sum(r["nc"] for r in recs)),
                    setup_par_ms={str(P): si_setup_ms[P] for P in P_list},
                    solve_1vec_par_ms={"1": float(np.mean([r["seq_ms"] for r in recs]))},
                    sim_max_shift_ms=float(np.mean([r["seq_ms"] for r in recs])),
                )

            # A3. WT-07 (P=1)
            for N_nodes, rtol in wt_grid:
                nm = f"wt_N{N_nodes}_rt{rtol:.0e}"
                z_p, dz_p, h_w, m_w, i_w = wt_data[N_nodes]
                eval_wt_seq_detailed(z_p, dz_p, h_w, m_w, i_w, u_warm, rtol=rtol)
                recs = []
                for u, ref in zip(lat_vecs, refs):
                    val, mv, seq_ms, sh_ms, nc = eval_wt_seq_detailed(z_p, dz_p, h_w, m_w, i_w, u, rtol=rtol)
                    recs.append(dict(rel=abs(val - ref) / ref, mv=mv, seq_ms=seq_ms, shift_ms=sh_ms, nc=nc))
                mean_sh = np.mean([r["shift_ms"] for r in recs], axis=0)
                lpt_bounds = {}
                for p_hyp in (2, 4, 8, N_nodes):
                    _, mk = lpt_partition(mean_sh, min(p_hyp, N_nodes))
                    lpt_bounds[str(p_hyp)] = float(mk)
                methods[nm] = dict(
                    family="wt07", N_nodes=N_nodes, rtol=rtol, m_shifts=N_nodes,
                    rel_mean=float(np.mean([r["rel"] for r in recs])),
                    rel_max=float(np.max([r["rel"] for r in recs])),
                    mv_mean=float(np.mean([r["mv"] for r in recs])),
                    nc=int(sum(r["nc"] for r in recs)),
                    setup_par_ms={str(P): wt_setup_ms[N_nodes][P] for P in P_list},
                    solve_1vec_par_ms={"1": float(np.mean([r["seq_ms"] for r in recs]))},
                    sim_max_shift_ms=float(np.mean([max(r["shift_ms"]) for r in recs])),
                    mean_shift_ms=[float(x) for x in mean_sh],
                    lpt_zero_overhead_bounds_ms=lpt_bounds,
                )

            # ===============================================================
            # B. Select iso-error matched competitors for each vp tier
            # ===============================================================
            selected_si = set()
            selected_wt = set()
            iso_matches = {}
            for tag in real_tags:
                vp_err = methods[f"vp_{tag}"]["rel_mean"]
                # Fastest SI-Lanczos with rel_mean <= vp_err and nc == 0
                si_cands = [
                    nm for nm, m in methods.items()
                    if m["family"] == "si_lanczos" and m["nc"] == 0 and m["rel_mean"] <= vp_err * 1.02
                ]
                si_best = min(si_cands, key=lambda nm: methods[nm]["solve_1vec_par_ms"]["1"]) if si_cands else None
                # Fastest WT-07 with rel_mean <= vp_err and nc == 0
                wt_cands = [
                    nm for nm, m in methods.items()
                    if m["family"] == "wt07" and m["nc"] == 0 and m["rel_mean"] <= vp_err * 1.02
                ]
                wt_best = min(wt_cands, key=lambda nm: methods[nm]["solve_1vec_par_ms"]["1"]) if wt_cands else None
                # Also pick best WT by sim_max_shift_ms (for Claim B comparison)
                wt_best_par = min(wt_cands, key=lambda nm: methods[nm]["sim_max_shift_ms"]) if wt_cands else None

                iso_matches[tag] = dict(
                    vp_rel_mean=vp_err,
                    si_iso_seq=si_best,
                    wt_iso_seq=wt_best,
                    wt_iso_par=wt_best_par,
                )
                if si_best:
                    selected_si.add(si_best)
                if wt_best:
                    selected_wt.add(wt_best)
                if wt_best_par:
                    selected_wt.add(wt_best_par)
            # Also always include si_k8_rt2e2 (the previous audit's baseline) for direct comparison
            selected_si.add("si_k8_rt2e2")

            # ===============================================================
            # C. Real Multi-Core (P > 1) 1-Vec Latency Measurement
            # ===============================================================
            ctx = mp.get_context("fork")
            for P in P_list:
                if P == 1:
                    continue

                # C1. SI-Lanczos with P-threaded BLAS in clean subprocess
                si_cfg_tuples = [
                    (nm, methods[nm]["k_steps"], methods[nm]["rtol"])
                    for nm in sorted(selected_si)
                ]
                si_mt_ms = measure_si_multithreaded(op_name, vtype, P, si_cfg_tuples)
                for nm in selected_si:
                    t1 = methods[nm]["solve_1vec_par_ms"]["1"]
                    tp = si_mt_ms[nm]
                    methods[nm][f"solve_1vec_blas{P}_ms"] = tp
                    methods[nm]["solve_1vec_par_ms"][str(P)] = min(t1, tp)

                # C2. Real-shift & WT-07 shift-parallel 1-vec latency in pre-warmed fork pool
                with ctx.Pool(P) as pool:
                    # Warm-up pool
                    pool.map(_worker_real_bucket, [
                        (real_tags[0], f"vp_{real_tags[0]}", [0], u_warm) for _ in range(P)
                    ])

                    # Real-shift (LPT static buckets; plus dynamic per-shift check on D1 lo)
                    for tag in real_tags:
                        for prefix in ("fix", "vp"):
                            rkey = f"{prefix}_{tag}"
                            m_info = methods[rkey]
                            buckets, _ = lpt_partition(m_info["mean_shift_ms"], P)
                            # Warm-up this rule
                            pool.map(_worker_real_bucket, [(tag, rkey, b, u_warm) for b in buckets if b])
                            par_times = []
                            nc_par = 0
                            for u, ref in zip(lat_vecs, refs):
                                t0 = time.perf_counter()
                                parts = pool.map(_worker_real_bucket, [(tag, rkey, b, u) for b in buckets if b])
                                par_ms = (time.perf_counter() - t0) * 1000.0
                                par_times.append(par_ms)
                                nc_par += sum(p[3] for p in parts)
                            m_info["solve_1vec_par_ms"][str(P)] = float(np.mean(par_times))
                            m_info[f"nc_par_P{P}"] = nc_par

                            # Also measure dynamic per-shift pool dispatch on D1 lo to quantify IPC overhead
                            if op_name == "D1_2D_Stiff_60x60" and tag == "lo":
                                dyn_times = []
                                m_sh = m_info["m_shifts"]
                                order = sorted(range(m_sh), key=lambda i: m_info["mean_shift_ms"][i], reverse=True)
                                for u in lat_vecs:
                                    t0 = time.perf_counter()
                                    list(pool.imap_unordered(
                                        _worker_real_bucket,
                                        [(tag, rkey, [j], u) for j in order],
                                        chunksize=1,
                                    ))
                                    dyn_times.append((time.perf_counter() - t0) * 1000.0)
                                m_info[f"solve_1vec_dyn_P{P}_ms"] = float(np.mean(dyn_times))

                    # WT-07 (LPT static buckets)
                    for nm in sorted(selected_wt):
                        m_info = methods[nm]
                        N_nodes = m_info["N_nodes"]
                        rtol = m_info["rtol"]
                        buckets, _ = lpt_partition(m_info["mean_shift_ms"], P)
                        uc_warm = u_warm.astype(np.complex128)
                        pool.map(_worker_wt_bucket, [(N_nodes, rtol, b, uc_warm) for b in buckets if b])
                        par_times = []
                        nc_par = 0
                        for u in lat_vecs:
                            uc = u.astype(np.complex128)
                            t0 = time.perf_counter()
                            parts = pool.map(_worker_wt_bucket, [(N_nodes, rtol, b, uc) for b in buckets if b])
                            par_ms = (time.perf_counter() - t0) * 1000.0
                            par_times.append(par_ms)
                            nc_par += sum(p[2] for p in parts)
                        m_info["solve_1vec_par_ms"][str(P)] = float(np.mean(par_times))
                        m_info[f"nc_par_P{P}"] = nc_par

            # ===============================================================
            # D. Real 32-Probe Batch Throughput (P=1 and P=2, probe-parallel)
            # ===============================================================
            batch_targets = (
                [f"{p}_{t}" for t in real_tags for p in ("fix", "vp")]
                + sorted(selected_si)
                + sorted(selected_wt)
            )
            probe_chunks = {
                P: [list(range(i, 32, P)) for i in range(P)]
                for P in P_list
            }

            # P=1 direct in-process 32-probe batch
            for nm in batch_targets:
                m_info = methods[nm]
                t0 = time.perf_counter()
                if m_info["family"] == "real_shift":
                    _, nc_b = _worker_real_batch_probes((m_info["tag"], nm, list(range(32))))
                elif m_info["family"] == "si_lanczos":
                    _, nc_b = _worker_si_batch_probes((m_info["k_steps"], m_info["rtol"], list(range(32))))
                else:
                    _, nc_b = _worker_wt_batch_probes((m_info["N_nodes"], m_info["rtol"], list(range(32))))
                b_ms = (time.perf_counter() - t0) * 1000.0
                m_info["batch32_solve_ms"] = {"1": b_ms}
                m_info["batch32_nc"] = {"1": nc_b}

            # P > 1 probe-parallel 32-probe batch in pre-warmed fork pool
            for P in P_list:
                if P == 1:
                    continue
                chunks = probe_chunks[P]
                with ctx.Pool(P) as pool:
                    # Warm-up
                    pool.map(_worker_si_batch_probes, [(3, 1e-1, [0]) for _ in range(P)])
                    for nm in batch_targets:
                        m_info = methods[nm]
                        t0 = time.perf_counter()
                        if m_info["family"] == "real_shift":
                            res = pool.map(_worker_real_batch_probes, [(m_info["tag"], nm, ch) for ch in chunks])
                        elif m_info["family"] == "si_lanczos":
                            res = pool.map(_worker_si_batch_probes, [(m_info["k_steps"], m_info["rtol"], ch) for ch in chunks])
                        else:
                            res = pool.map(_worker_wt_batch_probes, [(m_info["N_nodes"], m_info["rtol"], ch) for ch in chunks])
                        b_ms = (time.perf_counter() - t0) * 1000.0
                        m_info["batch32_solve_ms"][str(P)] = b_ms
                        m_info["batch32_nc"][str(P)] = sum(r[1] for r in res)

            # Compute derived total_1vec_cold_ms and amortized_32p_ms for all measured P
            for nm in batch_targets:
                m_info = methods[nm]
                m_info["cold_1vec_ms"] = {}
                m_info["amort32_per_probe_ms"] = {}
                for P in P_list:
                    ps = str(P)
                    m_info["cold_1vec_ms"][ps] = m_info["setup_par_ms"][ps] + m_info["solve_1vec_par_ms"][ps]
                    m_info["amort32_per_probe_ms"][ps] = (
                        m_info["setup_par_ms"][ps] / 32.0 + m_info["batch32_solve_ms"][ps] / 32.0
                    )

            # Print concise summary table for this (op, vtype)
            Pmax = str(P_list[-1])
            print(f"{'Method':16s} | {'rel_err':>8s} | {'nc':>2s} | "
                  f"{'1v_P1':>6s} | {'1v_P'+Pmax:>6s} | {'simMax':>6s} | "
                  f"{'coldP'+Pmax:>6s} | {'32p_P1':>6s} | {'32p_P'+Pmax:>6s}")
            print("-" * 88)
            for nm in batch_targets:
                m = methods[nm]
                print(
                    f"{nm:16s} | {m['rel_mean']:8.2e} | {m['nc']:2d} | "
                    f"{m['solve_1vec_par_ms']['1']:6.1f} | {m['solve_1vec_par_ms'][Pmax]:6.1f} | "
                    f"{m['sim_max_shift_ms']:6.1f} | {m['cold_1vec_ms'][Pmax]:6.1f} | "
                    f"{m['amort32_per_probe_ms']['1']:6.1f} | {m['amort32_per_probe_ms'][Pmax]:6.1f}"
                )
            print("  Iso-error matches:", iso_matches)

            op_out["vtypes"][vtype] = dict(
                ref_mean=float(np.mean(refs)),
                iso_matches=iso_matches,
                batch_targets=batch_targets,
                methods=methods,
            )

        full_results["operators"][op_name] = op_out

    out_path = Path("/working_dir/c_5bdd29b886e937de/v7_real_parallel_results.json")
    out_path.write_text(json.dumps(full_results, indent=2))
    print(f"\nSaved full real parallel audit results to {out_path}")


if __name__ == "__main__":
    if "--si-mt-worker" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--si-mt-worker", action="store_true")
        parser.add_argument("--op", required=True)
        parser.add_argument("--vtype", required=True)
        parser.add_argument("--threads", type=int, required=True)
        parser.add_argument("--configs", required=True)
        args = parser.parse_args()
        run_si_mt_worker(args.op, args.vtype, args.threads, json.loads(args.configs))
    else:
        run_audit()
