"""Independent Red-Team E2E Reproducibility Audit for real-shift-heat-inversion.

Independently reproduces unbroken end-to-end (E2E) total wall-clock timings
(t_end - t_start covering schedule prep + zero-oracle blind assignment +
parallel/seq spilu + all K solves + aggregation + certificate) at matched P=2
(OPENBLAS_NUM_THREADS=1 per worker; SI credited with min(1t, 2t) at K=1) across
6 decisive cells with 3 interleaved repeats per (K, method).

Also records live host loadavg and RUSAGE CPU utilization (eff_cores) per cell
to quantify host CPU contention and computes exact repro/orig ratios against
v7_e2e_total_time_results.json.
"""

import os
import sys

if "--si-mt-worker" not in sys.argv:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import math
import multiprocessing as mp
import resource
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

# Read-only fork-inherited state: ONLY A and U_probes.
_SHARED = {}


def build_op(op_name):
    if op_name == "D1_2D_Stiff_60x60":
        return build_high_contrast_2d(nx=60, contrast=1e6, aniso=50.0, seed=42), 60
    if op_name == "U1_3D_Channels_16x16x16":
        return build_u1_3d_channels(nx=16, contrast=1e6, seed=101), 16
    if op_name == "U2_ScaleFree_Graph_2500":
        return build_u2_scale_free_graph(N=2500, m_attach=3, seed=202), None
    if op_name == "U3_2D_Clustered_Islands_50x50":
        return build_u3_clustered_islands(nx=50, contrast=1e5, seed=303), 50
    raise ValueError(op_name)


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
            u = make_smooth_vector(nx, rng) if op_name == "D1_2D_Stiff_60x60" else lu_exact.solve(rng.standard_normal(N))
        else:
            u = rng.standard_normal(N)
        vecs[i] = u / np.linalg.norm(u)
    return vecs[0], vecs[1:]


def _noop(x):
    return x


def blind_alt_buckets(m, P):
    return [[j for j in range(m) if j % P == p] for p in range(P)]


def blind_lpt_buckets(shifts, eps, lam_max_g, P):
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
    N_tot = 2 * N_nodes
    mu_wt = 0.1309 * N_tot / T
    h_wt = 6.0 / N_tot
    u_pts = (np.arange(N_nodes) + 0.5) * h_wt
    z_pts = mu_wt * (1.0 - u_pts ** 2 + 2.0j * u_pts)
    dz_pts = mu_wt * (-2.0 * u_pts + 2.0j)
    return z_pts, dz_pts, h_wt


# --- Worker functions (return worker CPU ms too for contention diagnostics) ---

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


def _w_real_probe(args):
    c0 = time.process_time()
    shifts, w, tols, a_val, bias_val, p0, p1 = args
    A = _SHARED["A"]
    U_sub = _SHARED["U"][p0:p1]
    K_sub = p1 - p0
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")
    acc_wy = np.zeros(K_sub, dtype=np.float64)
    post_noise = np.zeros(K_sub, dtype=np.float64)
    nc = 0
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
                nc += 1
            r = u - M @ x
            acc_wy[k] += wj * float(sj * (np.dot(u, x) + np.dot(x, r)))
            post_noise[k] += aw * float(np.dot(r, r))
    return p0, p1, a_val + acc_wy, bias_val + post_noise, nc, (time.process_time() - c0) * 1000.0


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


def _w_wt_probe(args):
    c0 = time.process_time()
    z_pts, dz_pts, h_wt, rtol, T, p0, p1 = args
    A_c = _SHARED["A"].astype(np.complex128)
    U_sub = _SHARED["U"][p0:p1]
    K_sub = p1 - p0
    N = A_c.shape[0]
    I_c = sp.eye(N, format="csc", dtype=np.complex128)
    acc = np.zeros(K_sub, dtype=np.complex128)
    nc = 0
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
                nc += 1
            acc[k] += ez_dz * np.vdot(uc, x)
    return p0, p1, np.real((h_wt / (math.pi * 1j)) * acc), nc, (time.process_time() - c0) * 1000.0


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


# --- Unbroken E2E runners ---

def run_e2e_real(A, fix_rule, mode, K, pool, strategy="shift_par", rtol_override=None):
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

    if strategy == "shift_par" or K == 1:
        buckets = blind_lpt_buckets(shifts, rule["eps"], lam_max_g, 2) if mode == "vp" else blind_alt_buckets(len(shifts), 2)
        tasks = [([shifts[j] for j in b], [w[j] for j in b], [tols[j] for j in b], K) for b in buckets if b]
        parts = pool.map(_w_real_shift, tasks)
        vals = a_val + np.sum([p[0] for p in parts], axis=0)
        certs = bias_val + np.sum([p[1] for p in parts], axis=0)
        nc = int(sum(p[2] for p in parts))
        cpu_ms = float(sum(p[3] for p in parts))
    else:
        chunks = split_probes(K, 2)
        parts = pool.map(_w_real_probe, [(shifts, w, tols, a_val, bias_val, s, e) for s, e in chunks])
        vals = np.empty(K, dtype=np.float64)
        certs = np.empty(K, dtype=np.float64)
        nc, cpu_ms = 0, 0.0
        for s, e, vs, cs, c, cm in parts:
            vals[s:e], certs[s:e] = vs, cs
            nc += c
            cpu_ms += cm
    return (time.perf_counter() - t0) * 1000.0, cpu_ms, vals, certs, nc


def run_e2e_wt(N_nodes, rtol, K, pool, strategy="shift_par", T=1.0):
    t0 = time.perf_counter()
    z_pts, dz_pts, h_wt = wt_nodes(N_nodes, T=T)
    z_list = [complex(z) for z in z_pts]
    dz_list = [complex(dz) for dz in dz_pts]
    if strategy == "shift_par" or K == 1:
        buckets = blind_alt_buckets(N_nodes, 2)
        tasks = [([z_list[j] for j in b], [dz_list[j] for j in b], rtol, K, T) for b in buckets if b]
        parts = pool.map(_w_wt_shift, tasks)
        vals = np.real((h_wt / (math.pi * 1j)) * np.sum([p[0] for p in parts], axis=0))
        nc = int(sum(p[1] for p in parts))
        cpu_ms = float(sum(p[2] for p in parts))
    else:
        chunks = split_probes(K, 2)
        parts = pool.map(_w_wt_probe, [(z_list, dz_list, h_wt, rtol, T, s, e) for s, e in chunks])
        vals = np.empty(K, dtype=np.float64)
        nc, cpu_ms = 0, 0.0
        for s, e, vs, c, cm in parts:
            vals[s:e] = vs
            nc += c
            cpu_ms += cm
    return (time.perf_counter() - t0) * 1000.0, cpu_ms, vals, nc


def run_e2e_si(k_steps, rtol, K, pool):
    t0 = time.perf_counter()
    if K == 1:
        _, _, vals, nc, cpu_ms = _w_si_probe((k_steps, rtol, 0, 1))
    else:
        chunks = split_probes(K, 2)
        parts = pool.map(_w_si_probe, [(k_steps, rtol, s, e) for s, e in chunks])
        vals = np.empty(K, dtype=np.float64)
        nc, cpu_ms = 0, 0.0
        for s, e, vs, c, cm in parts:
            vals[s:e] = vs
            nc += c
            cpu_ms += cm
    return (time.perf_counter() - t0) * 1000.0, cpu_ms, vals, nc


def run_si_mt_worker(op_name, vtype, configs, repeats):
    A, nx = build_op(op_name)
    N = A.shape[0]
    lu_exact = spla.splu((A + sp.eye(N, format="csc")).tocsc())
    u_warm, U = make_probes(op_name, A, nx, lu_exact, vtype, n_probes=1)
    u0 = U[0]
    out = {}
    for key, k_steps, rtol in configs:
        M_w = (A + sp.eye(N, format="csc")).tocsc()
        ilu_w = spla.spilu(M_w, drop_tol=1e-2, fill_factor=5)
        _si_core(M_w, spla.LinearOperator((N, N), matvec=ilu_w.solve), u_warm, k_steps, rtol)
        runs, cpus = [], []
        for _ in range(repeats):
            t0, c0 = time.perf_counter(), time.process_time()
            M_si = (A + sp.eye(N, format="csc")).tocsc()
            ilu = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
            _si_core(M_si, spla.LinearOperator((N, N), matvec=ilu.solve), u0, k_steps, rtol)
            runs.append((time.perf_counter() - t0) * 1000.0)
            cpus.append((time.process_time() - c0) * 1000.0)
        q25, q75 = np.percentile(runs, [25, 75])
        out[key] = dict(
            median_ms=float(np.median(runs)),
            iqr_ms=float(q75 - q25),
            cpu_median_ms=float(np.median(cpus)),
            all_ms=runs,
        )
    print("SI_MT_OUT:" + json.dumps(out))


def measure_si_blas2(op_name, vtype, configs, repeats=3):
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
    raise RuntimeError(res.stderr)


def stats_of(runs, cpus):
    q25, q75 = np.percentile(runs, [25, 75])
    med_w = float(np.median(runs))
    med_c = float(np.median(cpus))
    return dict(
        median_ms=med_w,
        iqr_ms=float(q75 - q25),
        mean_ms=float(np.mean(runs)),
        cpu_median_ms=med_c,
        eff_cores=float(med_c / med_w) if med_w > 0 else 0.0,
        all_ms=[float(x) for x in runs],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=str, default="0,1,2,3,4,5", help="Comma-separated cell indices")
    parser.add_argument("--merge", action="store_true", help="Merge into existing v7_e2e_repro_results.json")
    args = parser.parse_args()
    sel_indices = set(int(x) for x in args.cells.split(",") if x.strip())

    t_start = time.perf_counter()
    orig_path = BASE_DIR / "v7_e2e_total_time_results.json"
    orig_data = json.loads(orig_path.read_text())
    out_path = BASE_DIR / "v7_e2e_repro_results.json"

    fix_rules = {
        "lo": design_fixed_minimax(delta=2e-4),
        "hi": design_fixed_minimax(delta=1e-5),
    }

    cells_spec = [
        (
            "D1_2D_Stiff_60x60", "lo", "lowfreq", [1, 8, 32],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_std", "real", dict(mode="fix")),
                ("wt", "wt", dict(N_nodes=3, rtol=2e-2)),
                ("si", "si", dict(k_steps=6, rtol=2e-2)),
            ],
        ),
        (
            "D1_2D_Stiff_60x60", "lo", "white_noise", [1, 8, 32],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_std", "real", dict(mode="fix")),
                ("wt_N4_5e2", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("wt", "wt", dict(N_nodes=4, rtol=2e-2)),
                ("si", "si", dict(k_steps=8, rtol=2e-2)),
            ],
        ),
        (
            "D1_2D_Stiff_60x60", "hi", "white_noise", [1, 8, 32],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_std", "real", dict(mode="fix")),
                ("wt_N5_5e3", "wt", dict(N_nodes=5, rtol=5e-3)),
                ("si_k10_5e3", "si", dict(k_steps=10, rtol=5e-3)),
            ],
        ),
        (
            "U1_3D_Channels_16x16x16", "lo", "lowfreq", [1, 8, 32],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_std", "real", dict(mode="fix")),
                ("wt", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("si", "si", dict(k_steps=4, rtol=5e-2)),
            ],
        ),
        (
            "U2_ScaleFree_Graph_2500", "lo", "white_noise", [1, 8, 32],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_std", "real", dict(mode="fix")),
                ("fix_iso", "real", dict(mode="fix", rtol_override=math.sqrt(float(fix_rules["lo"]["eps"][0])) * 0.5)),
                ("wt", "wt", dict(N_nodes=4, rtol=2e-2)),
                ("si", "si", dict(k_steps=5, rtol=5e-2)),
            ],
        ),
        (
            "U3_2D_Clustered_Islands_50x50", "lo", "lowfreq", [1],
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_std", "real", dict(mode="fix")),
                ("wt", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("si", "si", dict(k_steps=4, rtol=5e-2)),
            ],
        ),
    ]

    if args.merge and out_path.exists():
        out = json.loads(out_path.read_text())
    else:
        out = dict(
            hardware=dict(
                os_cpu_count=os.cpu_count(),
                start_loadavg=list(os.getloadavg()),
                numpy=np.__version__,
                scipy=scipy.__version__,
            ),
            repeats=3,
            cells={},
        )

    ctx = mp.get_context("fork")
    op_cache = {}

    for idx, (op_name, tier, vtype, K_list, methods) in enumerate(cells_spec):
        if idx not in sel_indices:
            continue
        cell_key = f"{op_name}|{tier}|{vtype}"
        print(f"\n=== [{idx}] REPRO CELL: {cell_key} | loadavg={os.getloadavg()} | elapsed={time.perf_counter()-t_start:.1f}s ===", flush=True)
        if op_name not in op_cache:
            A, nx = build_op(op_name)
            N = A.shape[0]
            lu_exact = spla.splu((A + sp.eye(N, format="csc")).tocsc())
            op_cache[op_name] = (A, nx, lu_exact)
        A, nx, lu_exact = op_cache[op_name]
        max_K = max(K_list)
        u_warm, U_probes = make_probes(op_name, A, nx, lu_exact, vtype, n_probes=max_K)
        refs = np.array([exact_quadform_reference(lu_exact, U_probes[k], T=1.0, s0=1.0) for k in range(max_K)])

        _SHARED["A"] = A
        _SHARED["U"] = U_probes

        si_cfgs = [(mname, cfg["k_steps"], cfg["rtol"]) for mname, mkind, cfg in methods if mkind == "si"]
        si_blas2 = measure_si_blas2(op_name, vtype, si_cfgs, repeats=3)

        orig_cell = orig_data["cells"][cell_key]["P2"]
        pareto_orig = orig_data.get("d1_white_noise_pareto_bracket_P2_K32", {})
        fr = fix_rules[tier]
        cell_res = dict(loadavg_before=list(os.getloadavg()), P2={})

        with ctx.Pool(2) as pool:
            pool.map(_noop, [0, 1])

            for K in K_list:
                orig_k = orig_cell.get(str(K), {})
                raw_w = {mname: [] for mname, _, _ in methods}
                raw_c = {mname: [] for mname, _, _ in methods}
                meta = {}

                for rep in range(3):
                    order = methods if (rep % 2 == 0) else list(reversed(methods))
                    for mname, mkind, cfg in order:
                        orig_m = orig_k.get(mname, {})
                        if K == 1:
                            strat = "shift_par"
                        elif mkind == "si":
                            strat = "probe_par"
                        elif orig_m and orig_m.get("chosen_strategy") in ("shift_par", "probe_par"):
                            strat = orig_m["chosen_strategy"]
                        else:
                            strat = "shift_par"

                        if mkind == "real":
                            ms, cms, vals, certs, nc = run_e2e_real(
                                A, fr, cfg["mode"], K, pool, strategy=strat, rtol_override=cfg.get("rtol_override")
                            )
                        elif mkind == "wt":
                            ms, cms, vals, nc = run_e2e_wt(cfg["N_nodes"], cfg["rtol"], K, pool, strategy=strat)
                            certs = None
                        else:
                            ms, cms, vals, nc = run_e2e_si(cfg["k_steps"], cfg["rtol"], K, pool)
                            certs = None

                        raw_w[mname].append(ms)
                        raw_c[mname].append(cms)
                        if rep == 0:
                            rel_errs = np.abs(vals - refs[:K]) / refs[:K]
                            m_meta = dict(
                                strategy=strat,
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
                    if mkind == "si" and K == 1:
                        t1 = entry["median_ms"]
                        t2 = si_blas2[mname]["median_ms"]
                        entry["blas1_median_ms"] = t1
                        entry["blas2_median_ms"] = t2
                        if t2 < t1:
                            entry["median_ms"] = t2
                            entry["iqr_ms"] = si_blas2[mname]["iqr_ms"]
                            entry["cpu_median_ms"] = si_blas2[mname]["cpu_median_ms"]
                            entry["eff_cores"] = float(entry["cpu_median_ms"] / t2) if t2 > 0 else 0.0
                            entry["strategy"] = "blas2_subproc"
                        else:
                            entry["strategy"] = "blas1_inproc"

                    orig_m = orig_k.get(mname)
                    if orig_m is not None:
                        entry["orig_median_ms"] = float(orig_m["median_ms"])
                        entry["repro_over_orig"] = float(entry["median_ms"] / orig_m["median_ms"])
                        entry["orig_rel_mean"] = float(orig_m["rel_mean"])
                        entry["orig_nc"] = int(orig_m["nc"])
                    elif K == 32 and cell_key == "D1_2D_Stiff_60x60|lo|white_noise" and mname == "wt_N4_5e2":
                        p_m = pareto_orig.get("lo_K32", {}).get("wt_N4_rt5e-2")
                        if p_m:
                            entry["orig_pareto_ms"] = float(p_m["ms"])
                            entry["repro_over_orig_pareto"] = float(entry["median_ms"] / p_m["ms"])
                    elif K == 32 and cell_key == "D1_2D_Stiff_60x60|hi|white_noise":
                        map_p = {"wt_N5_5e3": "wt_N5_rt5e-3", "si_k10_5e3": "si_k10_rt5e-3"}
                        if mname in map_p:
                            p_m = pareto_orig.get("hi_K32", {}).get(map_p[mname])
                            if p_m:
                                entry["orig_pareto_ms"] = float(p_m["ms"])
                                entry["repro_over_orig_pareto"] = float(entry["median_ms"] / p_m["ms"])
                    k_out[mname] = entry

                cell_res["P2"][str(K)] = k_out
                line = " | ".join(
                    f"{mn}={k_out[mn]['median_ms']:.1f}ms(iqr={k_out[mn]['iqr_ms']:.1f},cpu={k_out[mn]['cpu_median_ms']:.1f},ec={k_out[mn]['eff_cores']:.2f},err={k_out[mn]['rel_mean']:.2e},nc={k_out[mn]['nc']}"
                    + (f",r/o={k_out[mn]['repro_over_orig']:.2f}x" if "repro_over_orig" in k_out[mn] else "")
                    + ")"
                    for mn, _, _ in methods
                )
                print(f"  K={K:2d}: {line}", flush=True)

        cell_res["loadavg_after"] = list(os.getloadavg())
        out["cells"][cell_key] = cell_res
        out["end_loadavg"] = list(os.getloadavg())
        out["last_run_wall_seconds"] = float(time.perf_counter() - t_start)
        out_path.write_text(json.dumps(out, indent=2))
        print(f"  -> Checkpointed {cell_key} to {out_path} ({time.perf_counter()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    if "--si-mt-worker" in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument("--si-mt-worker", action="store_true")
        p.add_argument("--op", required=True)
        p.add_argument("--vtype", required=True)
        p.add_argument("--configs", required=True)
        p.add_argument("--repeats", type=int, default=3)
        a = p.parse_args()
        run_si_mt_worker(a.op, a.vtype, json.loads(a.configs), a.repeats)
    else:
        main()
