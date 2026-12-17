"""Independent Red-Team Quiet-Host Zero-Oracle End-to-End (E2E) Audit
for `real-shift-heat-inversion`.

Clean-room, single-script unbroken E2E benchmark with ZERO post-hoc patching:
  1. Host-Quietness & Telemetry Verification:
     - Records os.cpu_count(), sched_getaffinity(0), os.getloadavg() before & after
       every cell.
     - Measures BOTH unbroken wall-clock time (time.perf_counter) AND summed
       worker + main CPU time (eff_cores = total_cpu_ms / wall_ms) on every run.
     - Explicitly measures one-time cold P=2 fork pool spawn + teardown overhead.
  2. Strictly Zero-Oracle & Symmetric Scheduling:
     - ZERO measured per-shift timings anywhere in shift partitioning, task
       ordering, or ILU setup.
     - Symmetric zero-oracle alternating assignment (j % P) for ALL multi-shift
       methods (vp, fix_iso_cert, WT-07) inside the unbroken E2E timer.
     - Explicit interleaved check of vp (blind_alt) vs vp (blind_kkt_lpt) on
       D1 | lo | white_noise at K=32, P=2.
     - Locks OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1 per worker.
     - SI-Lanczos at K=1, P=2 credited min(1-thread, 2-thread) BLAS via clean
       subprocess; for K >= 8, parallelized across probes on P=2 workers.
  3. Single Unbroken E2E Timer + Built-In Pareto Brackets:
     - Every timing brackets: schedule prep + zero-oracle shift assignment +
       parallel/seq spilu + all K solves + IPC aggregation + final scalar &
       certificate assembly (t_end - t_start).
     - Matched P=2 across 6 decisive cells + P=1 sanity check on D1|lo|lowfreq
       and D1|lo|white_noise at K=1, 8.
     - 5 interleaved rotated repeats at K=1, 8 and 3 interleaved rotated repeats
       at K=32.
"""

import os
import sys

# Lock single-threaded BLAS in main process and forked workers unless --si-mt-worker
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
from scipy.linalg import eigh_tridiagonal

BASE_DIR = Path("/working_dir/c_5bdd29b886e937de")
sys.path.insert(0, str(BASE_DIR))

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

# Read-only fork-inherited state: ONLY A and U_probes (zero pre-built ILUs or timings).
_SHARED = {}


# ---------------------------------------------------------------------------
# Operators, Deterministic Probes & Zero-Oracle Scheduling
# ---------------------------------------------------------------------------

def build_op(op_name):
    if op_name == "D1_2D_Stiff_60x60":
        return build_high_contrast_2d(nx=60, contrast=1e6, aniso=50.0, seed=42), 60
    if op_name == "U1_3D_Channels_16x16x16":
        return build_u1_3d_channels(nx=16, contrast=1e6, seed=101), 16
    if op_name == "U2_ScaleFree_Graph_2500":
        return build_u2_scale_free_graph(N=2500, m_attach=3, seed=202), None
    if op_name == "U3_2D_Clustered_Islands_50x50":
        return build_u3_clustered_islands(nx=50, contrast=1e5, seed=303), 50
    raise ValueError(f"Unknown operator: {op_name}")


def make_probes(op_name, A, nx, lu_exact, vtype, n_probes=32):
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


def _noop(x):
    return x


def blind_alt_buckets(m, P):
    """Strictly zero-oracle alternating assignment j % P."""
    return [[j for j in range(m) if j % P == p] for p in range(P)]


def blind_kkt_lpt_buckets(shifts, eps, lam_max_g, P):
    """Zero-oracle KKT-cost LPT assignment using ONLY analytical Gershgorin bound."""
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


def split_probes(K, P):
    base, rem = divmod(K, P)
    chunks, start = [], 0
    for p in range(P):
        sz = base + (1 if p < rem else 0)
        if sz > 0:
            chunks.append((start, start + sz))
        start += sz
    return chunks


def wt_nodes(N_nodes, T=1.0):
    """Weideman-Trefethen 2007 parabola nodes with fixed h_wt = 6.0 / N_tot."""
    N_tot = 2 * N_nodes
    mu_wt = 0.1309 * N_tot / T
    h_wt = 6.0 / N_tot
    u_pts = (np.arange(N_nodes) + 0.5) * h_wt
    z_pts = mu_wt * (1.0 - u_pts ** 2 + 2.0j * u_pts)
    dz_pts = mu_wt * (-2.0 * u_pts + 2.0j)
    return z_pts, dz_pts, h_wt


# ---------------------------------------------------------------------------
# Worker Functions (return worker process_time CPU ms alongside results)
# ---------------------------------------------------------------------------

def _w_real_shift(args):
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
        ilu = spla.spilu(M, drop_tol=1e-2, fill_factor=5)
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
    return acc_wy, post_noise, nc, (time.process_time() - c0) * 1000.0


def _w_wt_shift(args):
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
        ilu = spla.spilu(M_c, drop_tol=1e-2, fill_factor=5)
        A_op = spla.LinearOperator((N, N), matvec=M_c.dot, dtype=np.complex128)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128)
        ez_dz = np.exp(z * T) * dz
        for k in range(K):
            uc = U[k].astype(np.complex128)
            x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
            if info != 0:
                nc += 1
            acc[k] += ez_dz * np.vdot(uc, x)
    return acc, nc, (time.process_time() - c0) * 1000.0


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
    c0 = time.process_time()
    k_steps, rtol, p0, p1 = args
    A = _SHARED["A"]
    U_sub = _SHARED["U"][p0:p1]
    K_sub = p1 - p0
    N = A.shape[0]
    M_si = (A + sp.eye(N, format="csc")).tocsc()
    ilu = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
    M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
    vals = np.empty(K_sub, dtype=np.float64)
    nc_tot = 0
    for k in range(K_sub):
        v, nc = _si_core(M_si, M_op, U_sub[k], k_steps, rtol)
        vals[k] = v
        nc_tot += nc
    return p0, p1, vals, nc_tot, (time.process_time() - c0) * 1000.0


# ---------------------------------------------------------------------------
# Unbroken End-to-End Runners (main + worker CPU time tracked on every run)
# ---------------------------------------------------------------------------

def run_e2e_real(A, fix_rule, mode, K, P, pool=None, assign_mode="blind_alt"):
    t0 = time.perf_counter()
    c_main0 = time.process_time()

    if mode == "vp":
        lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
        c_cost = np.sqrt(1.0 + lam_max_g / (fix_rule["s"] + 1.0))
        rule = design_matched_vp_from_fixed(fix_rule, c_cost)
    else:
        lam_max_g = None
        rule = fix_rule

    tols = [max(1e-13, min(0.5, math.sqrt(float(ej)))) for ej in rule["eps"]]
    shifts = [float(s) for s in rule["s"]]
    w = [float(x) for x in rule["w"]]
    a_val = float(rule["a"])
    bias_val = float(rule["bias"])

    if P == 1 or pool is None:
        acc_wy, post_noise, nc, _ = _w_real_shift((shifts, w, tols, K))
        vals = a_val + acc_wy
        certs = bias_val + post_noise
        worker_cpu_ms = 0.0
    else:
        if assign_mode == "blind_kkt_lpt" and mode == "vp":
            buckets = blind_kkt_lpt_buckets(shifts, rule["eps"], lam_max_g, P)
        else:
            buckets = blind_alt_buckets(len(shifts), P)
        tasks = [([shifts[j] for j in b], [w[j] for j in b], [tols[j] for j in b], K) for b in buckets if b]
        parts = pool.map(_w_real_shift, tasks)
        vals = a_val + np.sum([p[0] for p in parts], axis=0)
        certs = bias_val + np.sum([p[1] for p in parts], axis=0)
        nc = int(sum(p[2] for p in parts))
        worker_cpu_ms = float(sum(p[3] for p in parts))

    wall_ms = (time.perf_counter() - t0) * 1000.0
    main_cpu_ms = (time.process_time() - c_main0) * 1000.0
    total_cpu_ms = main_cpu_ms + worker_cpu_ms
    return wall_ms, total_cpu_ms, vals, certs, nc


def run_e2e_wt(N_nodes, rtol, K, P, pool=None, T=1.0):
    t0 = time.perf_counter()
    c_main0 = time.process_time()

    z_pts, dz_pts, h_wt = wt_nodes(N_nodes, T=T)
    z_list = [complex(z) for z in z_pts]
    dz_list = [complex(dz) for dz in dz_pts]

    if P == 1 or pool is None:
        acc, nc, _ = _w_wt_shift((z_list, dz_list, rtol, K, T))
        vals = np.real((h_wt / (math.pi * 1j)) * acc)
        worker_cpu_ms = 0.0
    else:
        buckets = blind_alt_buckets(N_nodes, P)
        tasks = [([z_list[j] for j in b], [dz_list[j] for j in b], rtol, K, T) for b in buckets if b]
        parts = pool.map(_w_wt_shift, tasks)
        vals = np.real((h_wt / (math.pi * 1j)) * np.sum([p[0] for p in parts], axis=0))
        nc = int(sum(p[1] for p in parts))
        worker_cpu_ms = float(sum(p[2] for p in parts))

    wall_ms = (time.perf_counter() - t0) * 1000.0
    main_cpu_ms = (time.process_time() - c_main0) * 1000.0
    total_cpu_ms = main_cpu_ms + worker_cpu_ms
    return wall_ms, total_cpu_ms, vals, nc


def run_e2e_si(k_steps, rtol, K, P, pool=None):
    t0 = time.perf_counter()
    c_main0 = time.process_time()

    if P == 1 or pool is None or K == 1:
        _, _, vals, nc, _ = _w_si_probe((k_steps, rtol, 0, K))
        worker_cpu_ms = 0.0
    else:
        chunks = split_probes(K, P)
        parts = pool.map(_w_si_probe, [(k_steps, rtol, s, e) for s, e in chunks])
        vals = np.empty(K, dtype=np.float64)
        nc, worker_cpu_ms = 0, 0.0
        for s, e, vs, c, cm in parts:
            vals[s:e] = vs
            nc += c
            worker_cpu_ms += cm

    wall_ms = (time.perf_counter() - t0) * 1000.0
    main_cpu_ms = (time.process_time() - c_main0) * 1000.0
    total_cpu_ms = main_cpu_ms + worker_cpu_ms
    return wall_ms, total_cpu_ms, vals, nc


# ---------------------------------------------------------------------------
# Clean Subprocess for 2-Thread BLAS SI-Lanczos at K=1, P=2
# ---------------------------------------------------------------------------

def run_si_mt_worker(op_name, vtype, configs, repeats):
    A, nx = build_op(op_name)
    N = A.shape[0]
    lu_exact = spla.splu((A + sp.eye(N, format="csc")).tocsc())
    u_warm, U = make_probes(op_name, A, nx, lu_exact, vtype, n_probes=1)
    u0 = U[0]
    out = {}
    for key, k_steps, rtol in configs:
        # One untimed warm-up on u_warm
        M_w = (A + sp.eye(N, format="csc")).tocsc()
        ilu_w = spla.spilu(M_w, drop_tol=1e-2, fill_factor=5)
        _si_core(M_w, spla.LinearOperator((N, N), matvec=ilu_w.solve), u_warm, k_steps, rtol)
        runs, cpus = [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            c0 = time.process_time()
            M_si = (A + sp.eye(N, format="csc")).tocsc()
            ilu = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
            _si_core(M_si, spla.LinearOperator((N, N), matvec=ilu.solve), u0, k_steps, rtol)
            runs.append((time.perf_counter() - t0) * 1000.0)
            cpus.append((time.process_time() - c0) * 1000.0)
        out[key] = stats_of(runs, cpus)
    print("SI_MT_OUT:" + json.dumps(out))


def measure_si_blas2(op_name, vtype, configs, repeats=5):
    env = os.environ.copy()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "2"
    cmd = [
        sys.executable, __file__, "--si-mt-worker",
        "--op", op_name, "--vtype", vtype,
        "--configs", json.dumps(configs), "--repeats", str(repeats),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines():
        if line.startswith("SI_MT_OUT:"):
            return json.loads(line[len("SI_MT_OUT:"):])
    raise RuntimeError(f"SI MT worker failed:\n{res.stdout}\n{res.stderr}")


# ---------------------------------------------------------------------------
# Telemetry & Summary Statistics
# ---------------------------------------------------------------------------

def stats_of(runs, cpus):
    q25_w, q50_w, q75_w = np.percentile(runs, [25, 50, 75])
    q25_c, q50_c, q75_c = np.percentile(cpus, [25, 50, 75])
    med_w = float(q50_w)
    med_c = float(q50_c)
    return dict(
        n_repeats=int(len(runs)),
        median_ms=med_w,
        iqr_ms=float(q75_w - q25_w),
        mean_ms=float(np.mean(runs)),
        cpu_median_ms=med_c,
        cpu_iqr_ms=float(q75_c - q25_c),
        eff_cores=float(med_c / med_w) if med_w > 0 else 0.0,
        all_ms=[float(x) for x in runs],
        all_cpu_ms=[float(x) for x in cpus],
    )


def paired_speedup(comp_runs, vp_runs):
    c = np.asarray(comp_runs, dtype=float)
    v = np.asarray(vp_runs, dtype=float)
    ratios = c / v
    q25, q50, q75 = np.percentile(ratios, [25, 50, 75])
    return dict(
        ratio_of_medians=float(np.median(c) / np.median(v)),
        paired_median=float(q50),
        paired_iqr=float(q75 - q25),
        paired_min=float(np.min(ratios)),
        paired_max=float(np.max(ratios)),
    )


def measure_cold_fork_pool_overhead(ctx, repeats=5):
    walls, cpus = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        c0 = time.process_time()
        with ctx.Pool(2) as pool:
            pool.map(_noop, [0, 1])
        walls.append((time.perf_counter() - t0) * 1000.0)
        cpus.append((time.process_time() - c0) * 1000.0)
    return stats_of(walls, cpus)


# ---------------------------------------------------------------------------
# Main Audit Driver
# ---------------------------------------------------------------------------

def run_block(A, fr, refs, methods, K, P, pool, repeats, si_blas2=None):
    raw_w = {mname: [] for mname, _, _ in methods}
    raw_c = {mname: [] for mname, _, _ in methods}
    meta = {}
    n_m = len(methods)

    for rep in range(repeats):
        # Cyclic rotation per repeat cancels monotonic host/thermal drift
        rot = rep % n_m
        order = methods[rot:] + methods[:rot]
        for mname, mkind, cfg in order:
            if mkind == "real":
                ms, cms, vals, certs, nc = run_e2e_real(
                    A, fr, cfg["mode"], K, P, pool=pool,
                    assign_mode=cfg.get("assign_mode", "blind_alt"),
                )
            elif mkind == "wt":
                ms, cms, vals, nc = run_e2e_wt(cfg["N_nodes"], cfg["rtol"], K, P, pool=pool)
                certs = None
            else:
                ms, cms, vals, nc = run_e2e_si(cfg["k_steps"], cfg["rtol"], K, P, pool=pool)
                certs = None

            raw_w[mname].append(ms)
            raw_c[mname].append(cms)
            if rep == 0:
                rel_errs = np.abs(vals - refs[:K]) / refs[:K]
                m_meta = dict(
                    rel_mean=float(np.mean(rel_errs)),
                    rel_max=float(np.max(rel_errs)),
                    nc=int(nc),
                )
                if certs is not None:
                    m_meta["cert_ok_rate"] = float(np.mean(np.abs(vals - refs[:K]) <= certs + 1e-15))
                    m_meta["cert_rel_mean"] = float(np.mean(certs / refs[:K]))
                meta[mname] = m_meta

    k_out = {}
    for mname, mkind, cfg in methods:
        st = stats_of(raw_w[mname], raw_c[mname])
        entry = dict(st, **meta[mname])
        if mkind == "real":
            entry["schedule"] = cfg.get("assign_mode", "blind_alt") if P > 1 else "sequential"
        elif mkind == "wt":
            entry["schedule"] = "blind_alt" if P > 1 else "sequential"
        else:
            entry["schedule"] = "probe_par" if (P > 1 and K > 1) else "sequential"

        # Credit SI-Lanczos with min(1-thread, 2-thread) BLAS at K=1, P=2
        if mkind == "si" and K == 1 and P == 2 and si_blas2 is not None and mname in si_blas2:
            b2 = si_blas2[mname]
            entry["blas1_median_ms"] = entry["median_ms"]
            entry["blas1_cpu_median_ms"] = entry["cpu_median_ms"]
            entry["blas2_median_ms"] = b2["median_ms"]
            entry["blas2_cpu_median_ms"] = b2["cpu_median_ms"]
            entry["blas2_eff_cores"] = b2["eff_cores"]
            if b2["median_ms"] < entry["median_ms"]:
                entry["median_ms"] = b2["median_ms"]
                entry["iqr_ms"] = b2["iqr_ms"]
                entry["mean_ms"] = b2["mean_ms"]
                entry["cpu_median_ms"] = b2["cpu_median_ms"]
                entry["cpu_iqr_ms"] = b2["cpu_iqr_ms"]
                entry["eff_cores"] = b2["eff_cores"]
                entry["all_ms"] = b2["all_ms"]
                entry["all_cpu_ms"] = b2["all_cpu_ms"]
                entry["schedule"] = "blas2_subproc"
            else:
                entry["schedule"] = "blas1_inproc"
        k_out[mname] = entry

    # Paired speedups vs vp (both wall-clock and CPU time)
    vp_e = k_out["vp"]
    for mname, _, _ in methods:
        if mname == "vp":
            continue
        ce = k_out[mname]
        ce["speedup_vs_vp_wall"] = paired_speedup(ce["all_ms"], vp_e["all_ms"])
        ce["speedup_vs_vp_cpu"] = paired_speedup(ce["all_cpu_ms"], vp_e["all_cpu_ms"])

    return k_out


def main():
    t_global0 = time.perf_counter()
    out_path = BASE_DIR / "v7_zero_oracle_e2e_results.json"

    try:
        aff = sorted(os.sched_getaffinity(0))
    except AttributeError:
        aff = list(range(os.cpu_count() or 1))

    ctx = mp.get_context("fork")

    print("=" * 100, flush=True)
    print("QUIET-HOST ZERO-ORACLE UNBROKEN E2E AUDIT (real-shift-heat-inversion)", flush=True)
    print("=" * 100, flush=True)
    print(f"Host: os.cpu_count={os.cpu_count()}, affinity={aff}, start_loadavg={os.getloadavg()}", flush=True)
    print(f"Python/NumPy/SciPy: {sys.version.split()[0]} / {np.__version__} / {scipy.__version__}", flush=True)

    # Measure one-time cold P=2 fork pool spawn + teardown overhead
    cold_pool = measure_cold_fork_pool_overhead(ctx, repeats=5)
    print(
        f"Cold P=2 fork pool spawn+teardown: median={cold_pool['median_ms']:.2f} ms "
        f"(IQR={cold_pool['iqr_ms']:.2f} ms, all={[round(x, 2) for x in cold_pool['all_ms']]})",
        flush=True,
    )

    fix_rules = {
        "lo": design_fixed_minimax(delta=2e-4),
        "hi": design_fixed_minimax(delta=1e-5),
    }

    cells_spec = [
        (
            "D1_2D_Stiff_60x60", "lo", "lowfreq", [1, 8, 32], [1, 8],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N3_2e2", "wt", dict(N_nodes=3, rtol=2e-2)),
                ("si_k6_2e2", "si", dict(k_steps=6, rtol=2e-2)),
            ],
        ),
        (
            "D1_2D_Stiff_60x60", "lo", "white_noise", [1, 8, 32], [1, 8],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N4_5e2", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("wt_N4_2e2", "wt", dict(N_nodes=4, rtol=2e-2)),
                ("si_k8_2e2", "si", dict(k_steps=8, rtol=2e-2)),
            ],
        ),
        (
            "D1_2D_Stiff_60x60", "hi", "white_noise", [1, 8, 32], [],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N5_5e3", "wt", dict(N_nodes=5, rtol=5e-3)),
                ("si_k10_5e3", "si", dict(k_steps=10, rtol=5e-3)),
            ],
        ),
        (
            "U1_3D_Channels_16x16x16", "lo", "lowfreq", [1, 8, 32], [],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N4_5e2", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("si_k4_5e2", "si", dict(k_steps=4, rtol=5e-2)),
            ],
        ),
        (
            "U2_ScaleFree_Graph_2500", "lo", "white_noise", [1, 8, 32], [],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N4_2e2", "wt", dict(N_nodes=4, rtol=2e-2)),
                ("si_k5_5e2", "si", dict(k_steps=5, rtol=5e-2)),
            ],
        ),
        (
            "U3_2D_Clustered_Islands_50x50", "lo", "lowfreq", [1], [],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N4_5e2", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("si_k4_5e2", "si", dict(k_steps=4, rtol=5e-2)),
            ],
        ),
    ]

    results = dict(
        hardware=dict(
            os_cpu_count=os.cpu_count(),
            sched_affinity=aff,
            start_loadavg=list(os.getloadavg()),
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            blas_env_worker=dict(
                OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS"),
                OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
                MKL_NUM_THREADS=os.environ.get("MKL_NUM_THREADS"),
                NUMEXPR_NUM_THREADS=os.environ.get("NUMEXPR_NUM_THREADS"),
            ),
        ),
        protocol=dict(
            zero_oracle=True,
            symmetric_schedule="blind_alt (j % P) for vp, fix_iso_cert, WT-07",
            si_k1_p2_rule="min(1-thread, 2-thread) BLAS",
            si_k_ge_8_rule="probe_par across P=2 workers",
            fix_iso_cert_def="design_fixed_minimax(delta) matched a-priori certificate risk (rtol = sqrt(delta))",
            repeats_K1_K8=5,
            repeats_K32=3,
            unbroken_timer=True,
            post_hoc_patches=0,
        ),
        cold_fork_pool_p2_overhead=cold_pool,
        cells={},
        p1_p2_sanity={},
        blind_alt_vs_kkt_lpt_d1_lo_wn_K32={},
    )

    op_cache = {}

    for idx, (op_name, tier, vtype, K_p2_list, K_p1_list, methods) in enumerate(cells_spec):
        cell_key = f"{op_name}|{tier}|{vtype}"
        print(
            f"\n=== [{idx+1}/6] {cell_key} | loadavg={tuple(round(x, 2) for x in os.getloadavg())} "
            f"| elapsed={time.perf_counter()-t_global0:.1f}s ===",
            flush=True,
        )

        if op_name not in op_cache:
            A, nx = build_op(op_name)
            N = A.shape[0]
            lu_exact = spla.splu((A + sp.eye(N, format="csc")).tocsc())
            op_cache[op_name] = (A, nx, lu_exact)
        A, nx, lu_exact = op_cache[op_name]

        max_K = max(K_p2_list)
        _, U_probes = make_probes(op_name, A, nx, lu_exact, vtype, n_probes=max_K)
        refs = np.array([exact_quadform_reference(lu_exact, U_probes[k], T=1.0, s0=1.0) for k in range(max_K)])

        _SHARED["A"] = A
        _SHARED["U"] = U_probes

        fr = fix_rules[tier]
        si_cfgs = [(mname, cfg["k_steps"], cfg["rtol"]) for mname, mkind, cfg in methods if mkind == "si"]
        si_blas2 = measure_si_blas2(op_name, vtype, si_cfgs, repeats=5)

        cell_res = dict(
            loadavg_before=list(os.getloadavg()),
            m_real_shifts=int(fr["m"]),
            delta=float(fr["eps"][0]),
            P2={},
            P1={},
        )

        # Matched P=2 unbroken E2E runs
        with ctx.Pool(2) as pool:
            pool.map(_noop, [0, 1])

            for K in K_p2_list:
                reps = 3 if K == 32 else 5
                k_out = run_block(A, fr, refs, methods, K, P=2, pool=pool, repeats=reps, si_blas2=si_blas2)
                cell_res["P2"][str(K)] = k_out
                line = " | ".join(
                    f"{mn}={k_out[mn]['median_ms']:.1f}ms"
                    f"(cpu={k_out[mn]['cpu_median_ms']:.1f},ec={k_out[mn]['eff_cores']:.2f},"
                    f"err={k_out[mn]['rel_mean']:.2e},nc={k_out[mn]['nc']})"
                    for mn, _, _ in methods
                )
                print(f"  P2 K={K:2d} ({reps}r): {line}", flush=True)

            # Extra zero-oracle check: blind_alt vs blind_kkt_lpt on D1|lo|white_noise K=32
            if cell_key == "D1_2D_Stiff_60x60|lo|white_noise":
                alt_w, alt_c, lpt_w, lpt_c = [], [], [], []
                for rep in range(5):
                    pair = [("alt", "blind_alt"), ("lpt", "blind_kkt_lpt")]
                    if rep % 2 == 1:
                        pair = list(reversed(pair))
                    for tag, amode in pair:
                        ms, cms, _, _, _ = run_e2e_real(A, fr, "vp", 32, P=2, pool=pool, assign_mode=amode)
                        if tag == "alt":
                            alt_w.append(ms)
                            alt_c.append(cms)
                        else:
                            lpt_w.append(ms)
                            lpt_c.append(cms)
                lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
                c_cost = np.sqrt(1.0 + lam_max_g / (fr["s"] + 1.0))
                vp_rule = design_matched_vp_from_fixed(fr, c_cost)
                alt_b = blind_alt_buckets(len(vp_rule["s"]), 2)
                lpt_b = blind_kkt_lpt_buckets(vp_rule["s"], vp_rule["eps"], lam_max_g, 2)
                comp_res = dict(
                    blind_alt=stats_of(alt_w, alt_c),
                    blind_kkt_lpt=stats_of(lpt_w, lpt_c),
                    alt_buckets=alt_b,
                    lpt_buckets=lpt_b,
                    lpt_over_alt_wall=paired_speedup(lpt_w, alt_w),
                    lpt_over_alt_cpu=paired_speedup(lpt_c, alt_c),
                )
                results["blind_alt_vs_kkt_lpt_d1_lo_wn_K32"] = comp_res
                print(
                    f"  VP sched check (K=32, 5r): blind_alt={comp_res['blind_alt']['median_ms']:.1f}ms "
                    f"(ec={comp_res['blind_alt']['eff_cores']:.2f}, buckets={alt_b}) vs "
                    f"blind_kkt_lpt={comp_res['blind_kkt_lpt']['median_ms']:.1f}ms "
                    f"(ec={comp_res['blind_kkt_lpt']['eff_cores']:.2f}, buckets={lpt_b}) | "
                    f"lpt/alt={comp_res['lpt_over_alt_wall']['paired_median']:.3f}x",
                    flush=True,
                )

        # P=1 sanity check on D1|lo|lowfreq and D1|lo|white_noise at K=1, 8
        for K in K_p1_list:
            reps = 5
            k_out_p1 = run_block(A, fr, refs, methods, K, P=1, pool=None, repeats=reps)
            cell_res["P1"][str(K)] = k_out_p1
            k_out_p2 = cell_res["P2"][str(K)]
            p1_p2_entry = {}
            for mn, _, _ in methods:
                w1, w2 = k_out_p1[mn]["median_ms"], k_out_p2[mn]["median_ms"]
                c1, c2 = k_out_p1[mn]["cpu_median_ms"], k_out_p2[mn]["cpu_median_ms"]
                p1_p2_entry[mn] = dict(
                    p1_wall_ms=w1,
                    p2_wall_ms=w2,
                    p1_over_p2_wall=float(w1 / w2) if w2 > 0 else 0.0,
                    p1_cpu_ms=c1,
                    p2_cpu_ms=c2,
                    p1_over_p2_cpu=float(c1 / c2) if c2 > 0 else 0.0,
                    p1_eff_cores=k_out_p1[mn]["eff_cores"],
                    p2_eff_cores=k_out_p2[mn]["eff_cores"],
                )
            results["p1_p2_sanity"].setdefault(cell_key, {})[str(K)] = p1_p2_entry
            sline = " | ".join(
                f"{mn}: P1/P2={p1_p2_entry[mn]['p1_over_p2_wall']:.2f}x"
                f"(ec1={p1_p2_entry[mn]['p1_eff_cores']:.2f},ec2={p1_p2_entry[mn]['p2_eff_cores']:.2f})"
                for mn, _, _ in methods
            )
            print(f"  P1/P2 K={K:2d} (5r): {sline}", flush=True)

        cell_res["loadavg_after"] = list(os.getloadavg())
        results["cells"][cell_key] = cell_res
        results["hardware"]["end_loadavg"] = list(os.getloadavg())
        results["total_wall_seconds"] = float(time.perf_counter() - t_global0)
        out_path.write_text(json.dumps(results, indent=2))

    print(f"\nDONE in {time.perf_counter()-t_global0:.1f}s | saved to {out_path}", flush=True)


if __name__ == "__main__":
    if "--si-mt-worker" in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument("--si-mt-worker", action="store_true")
        p.add_argument("--op", required=True)
        p.add_argument("--vtype", required=True)
        p.add_argument("--configs", required=True)
        p.add_argument("--repeats", type=int, default=5)
        a = p.parse_args()
        run_si_mt_worker(a.op, a.vtype, json.loads(a.configs), a.repeats)
    else:
        main()
