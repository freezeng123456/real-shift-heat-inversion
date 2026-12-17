"""Independent Red-Team Forensic Auditor: Cross-Case Real Parallel Wall-Clock
Runtime Under Strict Iso-Error for `real-shift-heat-inversion`.

Clean-room, strictly thread-pinned (OMP/OPENBLAS/MKL/NUMEXPR=1) interleaved
P=1 vs P=2 (warm-pool steady-state AND cold-fork E2E) benchmark across all
5 benchmark operators (D1, U1, U2, U3, unseen U4), both vector classes
(lowfreq, white_noise), and K in {1, 8, 32}, covering all 4 methods:
  - vp           : variable-precision real-shift (j % P)
  - fix_iso_cert : fixed-precision iso-certified real-shift (j % P)
  - wt           : Weideman-Trefethen 2007 contour (pole % P)
  - si           : Shift-and-Invert Lanczos (P=1 and true RHS-parallel P=2 for K>=2)

Strict iso-error configurations are loaded read-only from Audit #14
(`v7_cross_op_iso_e2e_results.json`) and re-verified live on every run.
No existing files in `/working_dir/c_5bdd29b886e937de/` are modified.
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

# Fork-inherited read-only state: ONLY A and U_probes (ZERO pre-built ILUs)
_SHARED = {}


def _noop(x):
    return x


# ---------------------------------------------------------------------------
# Worker Functions with Per-Worker Wall-Clock & CPU-Time Telemetry
# ---------------------------------------------------------------------------

def _w_real_shift(args):
    t0 = time.perf_counter()
    c0 = time.process_time()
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
    w_cpu_ms = (time.process_time() - c0) * 1000.0
    w_wall_ms = (time.perf_counter() - t0) * 1000.0
    return acc_wy, post_noise, nc, w_cpu_ms, w_wall_ms


def _w_wt_shift(args):
    t0 = time.perf_counter()
    c0 = time.process_time()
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
    w_cpu_ms = (time.process_time() - c0) * 1000.0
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


def _w_si_probe(args):
    t0 = time.perf_counter()
    c0 = time.process_time()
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
    w_cpu_ms = (time.process_time() - c0) * 1000.0
    w_wall_ms = (time.perf_counter() - t0) * 1000.0
    return p0, p1, vals, nc_tot, w_cpu_ms, w_wall_ms


# ---------------------------------------------------------------------------
# Resource Accounting Helper
# ---------------------------------------------------------------------------

def _rusage_total_s():
    rs = resource.getrusage(resource.RUSAGE_SELF)
    rc = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (rs.ru_utime + rs.ru_stime) + (rc.ru_utime + rc.ru_stime)


# ---------------------------------------------------------------------------
# Unbroken End-to-End Runners (P=1, P=2 warm pool, P=2 cold fork)
# ---------------------------------------------------------------------------

def run_real(A, fix_rule, mode, K, exec_mode, warm_pool=None, fork_ctx=None):
    t0 = time.perf_counter()
    c_main0 = time.process_time()
    ru0 = _rusage_total_s()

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
    total_cpu_ms = (time.process_time() - c_main0) * 1000.0 + worker_cpu_ms
    rusage_cpu_ms = (_rusage_total_s() - ru0) * 1000.0 if exec_mode in ("P1", "P2_cold") else None
    return dict(
        wall_ms=float(wall_ms),
        cpu_ms=float(total_cpu_ms),
        rusage_cpu_ms=(float(rusage_cpu_ms) if rusage_cpu_ms is not None else None),
        worker_walls=worker_walls,
        vals=vals,
        certs=certs,
        nc=int(nc),
    )


def run_wt(N_nodes, rtol, K, exec_mode, warm_pool=None, fork_ctx=None, T=1.0):
    t0 = time.perf_counter()
    c_main0 = time.process_time()
    ru0 = _rusage_total_s()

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
    total_cpu_ms = (time.process_time() - c_main0) * 1000.0 + worker_cpu_ms
    rusage_cpu_ms = (_rusage_total_s() - ru0) * 1000.0 if exec_mode in ("P1", "P2_cold") else None
    return dict(
        wall_ms=float(wall_ms),
        cpu_ms=float(total_cpu_ms),
        rusage_cpu_ms=(float(rusage_cpu_ms) if rusage_cpu_ms is not None else None),
        worker_walls=worker_walls,
        vals=vals,
        certs=None,
        nc=int(nc),
    )


def run_si(k_steps, rtol, K, exec_mode, warm_pool=None, fork_ctx=None):
    t0 = time.perf_counter()
    c_main0 = time.process_time()
    ru0 = _rusage_total_s()

    if exec_mode == "P1" or K == 1:
        _, _, vals, nc, w_cpu, w_wall = _w_si_probe((k_steps, rtol, 0, K))
        worker_cpu_ms = 0.0
        worker_walls = [float(w_wall)]
    else:
        chunks = split_probes(K, 2)
        tasks = [(k_steps, rtol, s, e) for s, e in chunks]
        if exec_mode == "P2_warm":
            parts = warm_pool.map(_w_si_probe, tasks)
        elif exec_mode == "P2_cold":
            with fork_ctx.Pool(2) as cpool:
                parts = cpool.map(_w_si_probe, tasks)
        else:
            raise ValueError(exec_mode)
        vals = np.empty(K, dtype=np.float64)
        nc, worker_cpu_ms = 0, 0.0
        worker_walls = []
        for s, e, vs, c, cm, wm in parts:
            vals[s:e] = vs
            nc += c
            worker_cpu_ms += cm
            worker_walls.append(float(wm))

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (time.process_time() - c_main0) * 1000.0 + worker_cpu_ms
    rusage_cpu_ms = (_rusage_total_s() - ru0) * 1000.0 if (exec_mode in ("P1", "P2_cold") or K == 1) else None
    return dict(
        wall_ms=float(wall_ms),
        cpu_ms=float(total_cpu_ms),
        rusage_cpu_ms=(float(rusage_cpu_ms) if rusage_cpu_ms is not None else None),
        worker_walls=worker_walls,
        vals=vals,
        certs=None,
        nc=int(nc),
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

    # Worker imbalance & pool/dispatch overhead
    w_lists = [r["worker_walls"] for r in records]
    n_w = len(w_lists[0])
    imb_ratios = []
    max_w_list = []
    overheads = []
    for r in records:
        ww = r["worker_walls"]
        mx = max(ww)
        mn = sum(ww) / len(ww)
        imb_ratios.append(mx / mn if mn > 0 else 1.0)
        max_w_list.append(mx)
        overheads.append(r["wall_ms"] - mx)

    per_worker_med = [float(np.median([wl[i] for wl in w_lists])) for i in range(n_w)]
    ru_vals = [r["rusage_cpu_ms"] for r in records if r["rusage_cpu_ms"] is not None]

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
    if ru_vals:
        out["rusage_cpu_median_ms"] = float(np.median(ru_vals))
        out["rusage_eff_cores"] = float(np.median(ru_vals) / med_w) if med_w > 0 else 0.0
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
# Main Interleaved Benchmark Driver
# ---------------------------------------------------------------------------

def main():
    t_global0 = time.perf_counter()
    prior_path = BASE_DIR / "v7_cross_op_iso_e2e_results.json"
    out_path = BASE_DIR / "v7_cross_case_real_parallel_results.json"
    prior = json.loads(prior_path.read_text())

    try:
        aff = sorted(os.sched_getaffinity(0))
    except AttributeError:
        aff = list(range(os.cpu_count() or 1))

    # 18 representative cases: all 5 operators, 9 lowfreq + 9 white_noise, K in {1, 8, 32}
    CASES = [
        ("D1_2D_Stiff_60x60", "lowfreq", 1),
        ("D1_2D_Stiff_60x60", "lowfreq", 8),
        ("D1_2D_Stiff_60x60", "white_noise", 8),
        ("D1_2D_Stiff_60x60", "white_noise", 32),
        ("U1_3D_Channels_16x16x16", "white_noise", 1),
        ("U1_3D_Channels_16x16x16", "lowfreq", 8),
        ("U1_3D_Channels_16x16x16", "white_noise", 32),
        ("U2_ScaleFree_Graph_2500", "white_noise", 1),
        ("U2_ScaleFree_Graph_2500", "lowfreq", 8),
        ("U2_ScaleFree_Graph_2500", "white_noise", 32),
        ("U3_2D_Clustered_Islands_50x50", "lowfreq", 1),
        ("U3_2D_Clustered_Islands_50x50", "lowfreq", 8),
        ("U3_2D_Clustered_Islands_50x50", "white_noise", 8),
        ("U3_2D_Clustered_Islands_50x50", "white_noise", 32),
        ("U4_3D_LayeredJump_14x14x14", "white_noise", 1),
        ("U4_3D_LayeredJump_14x14x14", "lowfreq", 8),
        ("U4_3D_LayeredJump_14x14x14", "white_noise", 8),
        ("U4_3D_LayeredJump_14x14x14", "lowfreq", 32),
    ]

    repeats = 3
    exec_modes = ["P1", "P2_warm", "P2_cold"]
    fr_lo = design_fixed_minimax(delta=2e-4)
    fork_ctx = mp.get_context("fork")

    print("=" * 112, flush=True)
    print("CROSS-CASE REAL PARALLEL WALL-CLOCK AUDIT (P=1 vs P=2_warm vs P=2_cold, STRICT ISO-ERROR, 18 CASES)", flush=True)
    print("=" * 112, flush=True)
    print(f"Host: cpu_count={os.cpu_count()}, affinity={aff}, loadavg={os.getloadavg()}, cgroup={read_cgroup_quota()}", flush=True)
    print(f"Python/NumPy/SciPy: {sys.version.split()[0]} / {np.__version__} / {scipy.__version__}", flush=True)
    print(f"BLAS pinning: OMP={os.environ['OMP_NUM_THREADS']}, OPENBLAS={os.environ['OPENBLAS_NUM_THREADS']}, "
          f"MKL={os.environ['MKL_NUM_THREADS']}, NUMEXPR={os.environ['NUMEXPR_NUM_THREADS']}", flush=True)

    results = dict(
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
        protocol=dict(
            tier="lo (delta=2e-4, m=11)",
            ilu=dict(drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR),
            n_cases=len(CASES),
            repeats=repeats,
            exec_modes=exec_modes,
            interleaved=True,
            strict_iso_error_source="v7_cross_op_iso_e2e_results.json (re-verified live on every run)",
            si_k1_policy="serial_1rhs (single RHS cannot split across 2 workers under pinned 1-thread BLAS)",
            si_k_ge_2_policy="true RHS-parallel across P=2 workers (K/2 probes per worker, fresh spilu(A+I) per worker)",
            verdict_rule="WIN iff paired wall > 1.05x AND paired CPU > 1.05x AND iso_ok AND nc==0; LOSS if < 0.95x; TIE otherwise",
        ),
        cases={},
        summary={},
    )

    # Cache built operators and probes per (op, vtype) to avoid redundant splu setup
    op_cache = {}
    probe_cache = {}

    for idx, (op_name, vtype, K) in enumerate(CASES, 1):
        case_key = f"{op_name}|{vtype}|K={K}"
        prior_cell_key = f"{op_name}|lo|{vtype}"
        prior_blk = prior["cells"][prior_cell_key]["P2"][str(K)]
        wt_cfg = prior_blk["wt"]["config"]
        si_cfg = prior_blk["si"]["config"]

        if op_name not in op_cache:
            A, nx = build_op(op_name)
            N = A.shape[0]
            lu_exact = spla.splu((A + sp.eye(N, format="csc")).tocsc())
            op_cache[op_name] = (A, nx, lu_exact)
        A, nx, lu_exact = op_cache[op_name]

        if (op_name, vtype) not in probe_cache:
            _, U_probes = make_probes(op_name, A, nx, lu_exact, vtype, n_probes=32)
            refs = np.array([exact_quadform_reference(lu_exact, U_probes[k], T=1.0, s0=1.0) for k in range(32)])
            probe_cache[(op_name, vtype)] = (U_probes, refs)
        U_probes, refs = probe_cache[(op_name, vtype)]

        # Fork-shared read-only data (ZERO pre-built ILUs)
        _SHARED["A"] = A
        _SHARED["U"] = U_probes

        methods = [
            ("vp", "real", dict(mode="vp")),
            ("fix_iso_cert", "real", dict(mode="fix")),
            ("wt", "wt", dict(N_nodes=wt_cfg["N_nodes"], rtol=wt_cfg["rtol"])),
            ("si", "si", dict(k_steps=si_cfg["k_steps"], rtol=si_cfg["rtol"])),
        ]

        load_before = list(os.getloadavg())
        print(
            f"\n[{idx:2d}/{len(CASES)}] {case_key} | WT=(N{wt_cfg['N_nodes']},{wt_cfg['rtol']:.0e}) "
            f"| SI=(k{si_cfg['k_steps']},{si_cfg['rtol']:.0e}) | loadavg={tuple(round(x,2) for x in load_before)} "
            f"| elapsed={time.perf_counter()-t_global0:.1f}s",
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
                            rec = run_real(A, fr_lo, cfg["mode"], K, em, warm_pool=warm_pool, fork_ctx=fork_ctx)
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
                        else:
                            # Ensure nc accumulated/checked across all repeats & modes
                            if rec["nc"] > 0:
                                acc_meta[mname]["nc"] = max(acc_meta[mname]["nc"], int(rec["nc"]))

        load_after = list(os.getloadavg())

        # Assemble per-method stats and P=1 -> P=2 scaling
        case_out = dict(
            op_name=op_name,
            vtype=vtype,
            K=int(K),
            N=int(A.shape[0]),
            nnz=int(A.nnz),
            loadavg_before=load_before,
            loadavg_after=load_after,
            methods={},
            comparisons={},
        )

        for mname, mkind, cfg in methods:
            m_entry = dict(acc_meta[mname])
            for em in exec_modes:
                m_entry[em] = summarize_runs(raw[mname][em])

            # Parallel scaling S2 and efficiency eta2
            s2_warm = paired_ratio(m_entry["P1"]["all_wall_ms"], m_entry["P2_warm"]["all_wall_ms"])
            s2_cold = paired_ratio(m_entry["P1"]["all_wall_ms"], m_entry["P2_cold"]["all_wall_ms"])
            m_entry["scaling"] = dict(
                S2_warm=s2_warm,
                eta2_warm_median=float(s2_warm["paired_median"] / 2.0),
                S2_cold=s2_cold,
                eta2_cold_median=float(s2_cold["paired_median"] / 2.0),
                cold_minus_warm_ms=float(m_entry["P2_cold"]["median_ms"] - m_entry["P2_warm"]["median_ms"]),
            )
            case_out["methods"][mname] = m_entry

        # Strict iso-error & WIN/LOSS/TIE verdicts at P1, P2_warm, P2_cold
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
            v_p2c = comp_out["by_mode"]["P2_cold"]["verdict_vp"]
            comp_out["flip_P1_to_P2_warm"] = (f"{v_p1}->{v_p2w}" if v_p1 != v_p2w else "NONE")
            comp_out["flip_P1_to_P2_cold"] = (f"{v_p1}->{v_p2c}" if v_p1 != v_p2c else "NONE")
            case_out["comparisons"][mname] = comp_out

        results["cases"][case_key] = case_out

        # Concise live telemetry printout
        for mname in ("vp", "fix_iso_cert", "wt", "si"):
            me = case_out["methods"][mname]
            p1, p2w, p2c = me["P1"], me["P2_warm"], me["P2_cold"]
            sc = me["scaling"]
            v_str = ""
            if mname != "vp":
                c = case_out["comparisons"][mname]
                bm = c["by_mode"]
                v_str = (
                    f" | vp_sp(P1/P2w/P2c)={bm['P1']['wall_speedup_vp']['paired_median']:.2f}x[{bm['P1']['verdict_vp']}]/"
                    f"{bm['P2_warm']['wall_speedup_vp']['paired_median']:.2f}x[{bm['P2_warm']['verdict_vp']}]/"
                    f"{bm['P2_cold']['wall_speedup_vp']['paired_median']:.2f}x[{bm['P2_cold']['verdict_vp']}]"
                )
            print(
                f"  {mname:12s}: P1={p1['median_ms']:6.1f}ms | P2w={p2w['median_ms']:6.1f}ms "
                f"(S2={sc['S2_warm']['paired_median']:.2f}x, ec={p2w['eff_cores']:.2f}, imb={p2w['load_imbalance_median']:.2f}) "
                f"| P2c={p2c['median_ms']:6.1f}ms (S2={sc['S2_cold']['paired_median']:.2f}x, +{sc['cold_minus_warm_ms']:4.1f}ms)"
                f"{v_str}",
                flush=True,
            )

        # Save incremental checkpoint
        results["hardware"]["end_loadavg"] = list(os.getloadavg())
        results["total_wall_seconds"] = float(time.perf_counter() - t_global0)
        out_path.write_text(json.dumps(results, indent=2))

    # Global Summary & Flip Analysis
    tallies = {
        comp: {
            em: dict(WIN=0, LOSS=0, TIE=0, INVALID_ISO=0, INVALID_NC=0)
            for em in exec_modes
        }
        for comp in ("fix_iso_cert", "wt", "si")
    }
    flips_warm = {comp: [] for comp in ("fix_iso_cert", "wt", "si")}
    flips_cold = {comp: [] for comp in ("fix_iso_cert", "wt", "si")}
    scaling_agg = {
        m: dict(S2_warm=[], S2_cold=[], eff_cores_P2w=[], imb_P2w=[], cold_minus_warm_ms=[])
        for m in ("vp", "fix_iso_cert", "wt", "si")
    }
    si_k_ge_2_scaling = dict(S2_warm=[], S2_cold=[], eff_cores_P2w=[], imb_P2w=[])
    total_nc = 0
    total_iso_violations = 0
    min_cert_ok = 1.0

    for ck, cdata in results["cases"].items():
        K = cdata["K"]
        for m in ("vp", "fix_iso_cert", "wt", "si"):
            me = cdata["methods"][m]
            total_nc += int(me["nc"])
            if "cert_ok_rate" in me:
                min_cert_ok = min(min_cert_ok, me["cert_ok_rate"])
            scaling_agg[m]["S2_warm"].append(me["scaling"]["S2_warm"]["paired_median"])
            scaling_agg[m]["S2_cold"].append(me["scaling"]["S2_cold"]["paired_median"])
            scaling_agg[m]["eff_cores_P2w"].append(me["P2_warm"]["eff_cores"])
            scaling_agg[m]["imb_P2w"].append(me["P2_warm"]["load_imbalance_median"])
            scaling_agg[m]["cold_minus_warm_ms"].append(me["scaling"]["cold_minus_warm_ms"])
            if m == "si" and K >= 2:
                si_k_ge_2_scaling["S2_warm"].append(me["scaling"]["S2_warm"]["paired_median"])
                si_k_ge_2_scaling["S2_cold"].append(me["scaling"]["S2_cold"]["paired_median"])
                si_k_ge_2_scaling["eff_cores_P2w"].append(me["P2_warm"]["eff_cores"])
                si_k_ge_2_scaling["imb_P2w"].append(me["P2_warm"]["load_imbalance_median"])

        for comp in ("fix_iso_cert", "wt", "si"):
            c = cdata["comparisons"][comp]
            if not c["strict_iso_ok"]:
                total_iso_violations += 1
            for em in exec_modes:
                v = c["by_mode"][em]["verdict_vp"]
                tallies[comp][em][v] += 1
            if c["flip_P1_to_P2_warm"] != "NONE":
                flips_warm[comp].append(f"{ck}: {c['flip_P1_to_P2_warm']}")
            if c["flip_P1_to_P2_cold"] != "NONE":
                flips_cold[comp].append(f"{ck}: {c['flip_P1_to_P2_cold']}")

    scaling_summary = {}
    for m, d in scaling_agg.items():
        scaling_summary[m] = {
            k: dict(median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)))
            for k, v in d.items()
        }
    scaling_summary["si_K_ge_2_only"] = {
        k: dict(median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)))
        for k, v in si_k_ge_2_scaling.items()
    }

    results["summary"] = dict(
        tallies=tallies,
        flips_P1_to_P2_warm=flips_warm,
        flips_P1_to_P2_cold=flips_cold,
        scaling_summary=scaling_summary,
        total_nc=int(total_nc),
        total_strict_iso_violations=int(total_iso_violations),
        min_cert_ok_rate=float(min_cert_ok),
    )
    results["hardware"]["end_loadavg"] = list(os.getloadavg())
    results["total_wall_seconds"] = float(time.perf_counter() - t_global0)
    out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 112, flush=True)
    print("FINAL SUMMARY (18 CASES ACROSS D1, U1, U2, U3, U4 | P=1 vs P=2_warm vs P=2_cold)", flush=True)
    print("=" * 112, flush=True)
    print(f"Total nc={total_nc} | iso_violations={total_iso_violations} | min_cert_ok={min_cert_ok:.4f} | wall={results['total_wall_seconds']:.1f}s", flush=True)
    for comp in ("fix_iso_cert", "wt", "si"):
        t1, t2w, t2c = tallies[comp]["P1"], tallies[comp]["P2_warm"], tallies[comp]["P2_cold"]
        print(
            f"  vp vs {comp:12s} | P1: {t1['WIN']:2d}W/{t1['TIE']:2d}T/{t1['LOSS']:2d}L "
            f"| P2_warm: {t2w['WIN']:2d}W/{t2w['TIE']:2d}T/{t2w['LOSS']:2d}L "
            f"| P2_cold: {t2c['WIN']:2d}W/{t2c['TIE']:2d}T/{t2c['LOSS']:2d}L",
            flush=True,
        )
        if flips_warm[comp]:
            print(f"    Flips P1->P2_warm: {flips_warm[comp]}", flush=True)
        if flips_cold[comp]:
            print(f"    Flips P1->P2_cold: {flips_cold[comp]}", flush=True)

    print("\nScaling Summary (median [min, max]):", flush=True)
    for m, sd in scaling_summary.items():
        print(
            f"  {m:15s}: S2_warm={sd['S2_warm']['median']:.2f}x [{sd['S2_warm']['min']:.2f}, {sd['S2_warm']['max']:.2f}] "
            f"| S2_cold={sd['S2_cold']['median']:.2f}x [{sd['S2_cold']['min']:.2f}, {sd['S2_cold']['max']:.2f}] "
            f"| ec_P2w={sd['eff_cores_P2w']['median']:.2f} | imb_P2w={sd['imb_P2w']['median']:.2f}",
            flush=True,
        )
    print(f"SAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
