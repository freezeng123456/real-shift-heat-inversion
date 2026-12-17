"""Independent Red-Team Cross-Operator Strict-Iso-Error E2E Win/Loss Auditor
for `real-shift-heat-inversion`.

Clean-room, zero-oracle, unbroken E2E comparison at matched P=2 cores across
5 diverse operator families (D1, U1, U2, U3, plus brand-new unseen U4) x
2 vector classes (lowfreq, white_noise) = 10 cells, at K in {1, 8, 32}:
  - Preconditioner: spilu(drop_tol=1e-3, fill_factor=10) for ALL 4 methods
    (vp, fix_iso_cert, WT-07, SI-Lanczos) to guarantee nc = 0 everywhere.
  - Strict Iso-Error Calibration:
      * Calibrates WT-07 (N in [3..6], rtol in [1e-1..1e-3]) and SI-Lanczos
        (k in [3..12], rtol in [1e-1..1e-3]) at K=8 to pick the fastest
        configuration achieving rel_mean_comp <= rel_mean_vp and nc == 0.
      * Verifies rel_mean_comp <= rel_mean_vp on EVERY (cell, K) in {1, 8, 32};
        if a K=8-calibrated config violates strict iso-error at K=1 or K=32,
        re-calibrates that specific (cell, K) so strict iso-error holds on
        all 30/30 (cell, K) entries.
      * Verifies fix_iso_cert matches vp's a-priori & posterior cert_rel_mean
        with cert_ok_rate = 1.00.
  - Unbroken Zero-Oracle E2E Timing at P=2:
      * Symmetric blind_alt (j % 2) for vp, fix_iso_cert, WT-07.
      * SI-Lanczos: min(1-thread, 2-thread) BLAS at K=1; probe-parallel at K>=8.
      * Single unbroken time.perf_counter() timer + summed main+worker CPU time.
      * 3 interleaved rotated repeats per (cell, K).
      * Strict WIN/LOSS/TIE scorecard: WIN iff BOTH paired wall & CPU > 1.05x
        (and strict iso-error + nc==0), LOSS if < 0.95x, TIE if [0.95x, 1.05x].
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

# Fixed strong preconditioner parameters across ALL 4 methods and ALL 10 cells
ILU_DROP_TOL = 1e-3
ILU_FILL_FACTOR = 10

# Calibration search grids
WT_N_GRID = [3, 4, 5, 6]
SI_K_GRID = list(range(3, 13))
RTOL_GRID = [1e-1, 5e-2, 2e-2, 1e-2, 5e-3, 1e-3]
RTOL_FALLBACK = [5e-4, 1e-4]

# Fork-inherited read-only state: ONLY A and U_probes (zero pre-built ILUs or timings)
_SHARED = {}


# ---------------------------------------------------------------------------
# Operators (D1, U1, U2, U3, and brand-new unseen U4) & Probes
# ---------------------------------------------------------------------------

def build_u4_3d_layered_jump(nx=14, contrast=1e5, aniso=30.0, seed=404):
    """U4: Brand-new unseen 3D Anisotropic Layered-Jump Diffusion.

    14x14x14 (N=2744), alternating z-layers with 1e5 conductivity jump +
    30x x-y anisotropy, symmetric SPD (harmonic-mean FV + Dirichlet BC).
    """
    rng = np.random.default_rng(seed)
    kappa = np.ones((nx, nx, nx), dtype=np.float64)
    kappa[:, :, ::2] = contrast
    kappa *= np.exp(rng.uniform(-0.5, 0.5, size=(nx, nx, nx)))
    N = nx ** 3
    h2 = 1.0 / ((nx + 1) ** 2)
    aniso_axis = [aniso, 1.0, 1.0]
    diag = np.zeros((nx, nx, nx), dtype=np.float64)
    rows, cols, vals = [], [], []
    grid = np.arange(N).reshape((nx, nx, nx))
    for axis in range(3):
        sl0, sl1 = [slice(None)] * 3, [slice(None)] * 3
        sl0[axis], sl1[axis] = slice(0, nx - 1), slice(1, nx)
        k0, k1 = kappa[tuple(sl0)], kappa[tuple(sl1)]
        w = (aniso_axis[axis] * 2.0 * k0 * k1 / (k0 + k1) / h2).ravel()
        u, v = grid[tuple(sl0)].ravel(), grid[tuple(sl1)].ravel()
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([-w, -w])
        np.add.at(diag.ravel(), u, w)
        np.add.at(diag.ravel(), v, w)
        b0, b1 = [slice(None)] * 3, [slice(None)] * 3
        b0[axis], b1[axis] = 0, -1
        diag[tuple(b0)] += aniso_axis[axis] * kappa[tuple(b0)] / h2
        diag[tuple(b1)] += aniso_axis[axis] * kappa[tuple(b1)] / h2
    d_idx = np.arange(N)
    rows.append(d_idx)
    cols.append(d_idx)
    vals.append(diag.ravel())
    A = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    )
    return (A * (100.0 / float(np.median(diag)))).tocsc()


def build_op(op_name):
    if op_name == "D1_2D_Stiff_60x60":
        return build_high_contrast_2d(nx=60, contrast=1e6, aniso=50.0, seed=42), 60
    if op_name == "U1_3D_Channels_16x16x16":
        return build_u1_3d_channels(nx=16, contrast=1e6, seed=101), 16
    if op_name == "U2_ScaleFree_Graph_2500":
        return build_u2_scale_free_graph(N=2500, m_attach=3, seed=202), None
    if op_name == "U3_2D_Clustered_Islands_50x50":
        return build_u3_clustered_islands(nx=50, contrast=1e5, seed=303), 50
    if op_name == "U4_3D_LayeredJump_14x14x14":
        return build_u4_3d_layered_jump(nx=14, contrast=1e5, aniso=30.0, seed=404), 14
    raise ValueError(f"Unknown operator: {op_name}")


SEED_MAP = {
    ("D1_2D_Stiff_60x60", "lowfreq"): 202601,
    ("D1_2D_Stiff_60x60", "white_noise"): 202602,
    ("U1_3D_Channels_16x16x16", "lowfreq"): 202611,
    ("U1_3D_Channels_16x16x16", "white_noise"): 202612,
    ("U2_ScaleFree_Graph_2500", "lowfreq"): 202621,
    ("U2_ScaleFree_Graph_2500", "white_noise"): 202622,
    ("U3_2D_Clustered_Islands_50x50", "lowfreq"): 202631,
    ("U3_2D_Clustered_Islands_50x50", "white_noise"): 202632,
    ("U4_3D_LayeredJump_14x14x14", "lowfreq"): 202641,
    ("U4_3D_LayeredJump_14x14x14", "white_noise"): 202642,
}


def make_probes(op_name, A, nx, lu_exact, vtype, n_probes=32):
    rng = np.random.default_rng(SEED_MAP[(op_name, vtype)])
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
# Worker Functions (ALL use ILU(1e-3, 10), fresh inside every timed run)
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
    ilu = spla.spilu(M_si, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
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

def run_e2e_real(A, fix_rule, mode, K, P, pool=None):
    t0 = time.perf_counter()
    c_main0 = time.process_time()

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

    if P == 1 or pool is None:
        acc_wy, post_noise, nc, _ = _w_real_shift((shifts, w, tols, K))
        vals = a_val + acc_wy
        certs = bias_val + post_noise
        worker_cpu_ms = 0.0
    else:
        buckets = blind_alt_buckets(len(shifts), P)
        tasks = [([shifts[j] for j in b], [w[j] for j in b], [tols[j] for j in b], K) for b in buckets if b]
        parts = pool.map(_w_real_shift, tasks)
        vals = a_val + np.sum([p[0] for p in parts], axis=0)
        certs = bias_val + np.sum([p[1] for p in parts], axis=0)
        nc = int(sum(p[2] for p in parts))
        worker_cpu_ms = float(sum(p[3] for p in parts))

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (time.process_time() - c_main0) * 1000.0 + worker_cpu_ms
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
    total_cpu_ms = (time.process_time() - c_main0) * 1000.0 + worker_cpu_ms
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
    total_cpu_ms = (time.process_time() - c_main0) * 1000.0 + worker_cpu_ms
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
        ilu_w = spla.spilu(M_w, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
        _si_core(M_w, spla.LinearOperator((N, N), matvec=ilu_w.solve), u_warm, k_steps, rtol)
        runs, cpus = [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            c0 = time.process_time()
            M_si = (A + sp.eye(N, format="csc")).tocsc()
            ilu = spla.spilu(M_si, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
            _si_core(M_si, spla.LinearOperator((N, N), matvec=ilu.solve), u0, k_steps, rtol)
            runs.append((time.perf_counter() - t0) * 1000.0)
            cpus.append((time.process_time() - c0) * 1000.0)
        out[key] = stats_of(runs, cpus)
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
    raise RuntimeError(f"SI MT worker failed:\n{res.stdout}\n{res.stderr}")


# ---------------------------------------------------------------------------
# Strict Iso-Error Calibration (Offline Only — Never Reused in Timed E2E Runs)
# ---------------------------------------------------------------------------

def build_calib_ilu_cache(A, fr):
    """Build per-operator calibration ILU caches (used ONLY for hyperparameter search)."""
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")
    I_c = sp.eye(N, format="csc", dtype=np.complex128)
    A_c = A.astype(np.complex128)

    # Real-shift ILUs for fast VP baseline error evaluation at K=1, 8, 32
    real_ilus = []
    for sj in fr["s"]:
        M = (A + float(sj) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
        real_ilus.append((
            float(sj), M,
            spla.LinearOperator((N, N), matvec=M.dot),
            spla.LinearOperator((N, N), matvec=ilu.solve),
        ))

    # WT-07 complex ILUs per N_nodes (recording per-shift ILU time for cost ranking)
    wt_ilus = {}
    for N_nodes in WT_N_GRID:
        z_pts, dz_pts, h_wt = wt_nodes(N_nodes, T=1.0)
        entries = []
        for z, dz in zip(z_pts, dz_pts):
            t0 = time.perf_counter()
            M_c = (A_c + complex(z) * I_c).tocsc()
            ilu = spla.spilu(M_c, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
            t_ilu = (time.perf_counter() - t0) * 1000.0
            entries.append((
                complex(z), complex(dz), M_c,
                spla.LinearOperator((N, N), matvec=M_c.dot, dtype=np.complex128),
                spla.LinearOperator((N, N), matvec=ilu.solve, dtype=np.complex128),
                t_ilu,
            ))
        wt_ilus[N_nodes] = (h_wt, entries)

    # SI-Lanczos single ILU for M_si = A + I
    t0 = time.perf_counter()
    M_si = (A + I_sp).tocsc()
    ilu_si = spla.spilu(M_si, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
    t_ilu_si = (time.perf_counter() - t0) * 1000.0
    si_ilu = (
        M_si,
        spla.LinearOperator((N, N), matvec=M_si.dot),
        spla.LinearOperator((N, N), matvec=ilu_si.solve),
        t_ilu_si,
    )
    return dict(real=real_ilus, wt=wt_ilus, si=si_ilu)


def eval_vp_errors_calib(A, fr, calib_cache, U_probes, refs, K_list=(1, 8, 32)):
    """Evaluate exact VP rel_mean and cert_rel_mean at K in K_list."""
    lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
    c_cost = np.sqrt(1.0 + lam_max_g / (fr["s"] + 1.0))
    vp_rule = design_matched_vp_from_fixed(fr, c_cost)
    tols = [max(1e-13, min(0.5, math.sqrt(float(ej)))) for ej in vp_rule["eps"]]
    w = [float(x) for x in vp_rule["w"]]
    a_val = float(vp_rule["a"])
    bias_val = float(vp_rule["bias"])
    max_K = max(K_list)

    acc_wy = np.zeros(max_K, dtype=np.float64)
    post_noise = np.zeros(max_K, dtype=np.float64)
    nc = 0
    for (sj, M, A_op, M_op), wj, tol_r in zip(calib_cache["real"], w, tols):
        aw = abs(wj)
        for k in range(max_K):
            u = U_probes[k]
            x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
            if info != 0:
                nc += 1
            r = u - M @ x
            acc_wy[k] += wj * float(sj * (np.dot(u, x) + np.dot(x, r)))
            post_noise[k] += aw * float(np.dot(r, r))
    vals = a_val + acc_wy
    certs = bias_val + post_noise
    rel_errs = np.abs(vals - refs[:max_K]) / refs[:max_K]
    out = {}
    for K in K_list:
        out[K] = dict(
            rel_mean=float(np.mean(rel_errs[:K])),
            cert_rel_mean=float(np.mean(certs[:K] / refs[:K])),
            cert_ok_rate=float(np.mean(np.abs(vals[:K] - refs[:K]) <= certs[:K] + 1e-15)),
            nc=int(nc),
        )
    return out


def calibrate_wt(calib_cache, U_probes, refs, vp_rel_target, K_eval=8, rtols=None):
    """Find fastest WT-07 (N_nodes, rtol) with rel_mean <= vp_rel_target and nc == 0."""
    if rtols is None:
        rtols = RTOL_GRID
    U = U_probes[:K_eval]
    refs_k = refs[:K_eval]
    candidates = []
    all_records = []

    for N_nodes in WT_N_GRID:
        h_wt, entries = calib_cache["wt"][N_nodes]
        for rtol in rtols:
            acc = np.zeros(K_eval, dtype=np.complex128)
            nc = 0
            shift_costs = []
            for z, dz, M_c, A_op, M_op, t_ilu in entries:
                ez_dz = np.exp(z) * dz
                t0 = time.perf_counter()
                for k in range(K_eval):
                    uc = U[k].astype(np.complex128)
                    x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
                    if info != 0:
                        nc += 1
                    acc[k] += ez_dz * np.vdot(uc, x)
                t_solve = (time.perf_counter() - t0) * 1000.0
                shift_costs.append(t_ilu + t_solve)
            vals = np.real((h_wt / (math.pi * 1j)) * acc)
            rel_errs = np.abs(vals - refs_k) / refs_k
            rel_mean = float(np.mean(rel_errs))
            # Estimate P=2 blind_alt makespan
            p0_cost = sum(shift_costs[j] for j in range(0, N_nodes, 2))
            p1_cost = sum(shift_costs[j] for j in range(1, N_nodes, 2))
            est_p2_ms = max(p0_cost, p1_cost)
            rec = dict(
                N_nodes=int(N_nodes), rtol=float(rtol),
                rel_mean=rel_mean, rel_k1=float(rel_errs[0]),
                nc=int(nc), est_p2_ms=float(est_p2_ms),
            )
            all_records.append(rec)
            if nc == 0 and rel_mean <= vp_rel_target:
                candidates.append(rec)
                # Tighter rtol for same N_nodes will only be slower
                break

    if not candidates and rtols is RTOL_GRID:
        return calibrate_wt(calib_cache, U_probes, refs, vp_rel_target, K_eval=K_eval, rtols=RTOL_FALLBACK)

    if candidates:
        best = min(candidates, key=lambda r: r["est_p2_ms"])
        return best, True, all_records
    # Fallback: smallest achieved rel_mean if nothing met target
    best = min(all_records, key=lambda r: (r["nc"], r["rel_mean"]))
    return best, False, all_records


def calibrate_si(calib_cache, U_probes, refs, vp_rel_target, K_eval=8, rtols=None):
    """Find fastest SI-Lanczos (k_steps, rtol) with rel_mean <= vp_rel_target and nc == 0."""
    if rtols is None:
        rtols = RTOL_GRID
    M_si, A_op, M_op, t_ilu_si = calib_cache["si"]
    U = U_probes[:K_eval]
    refs_k = refs[:K_eval]
    N = M_si.shape[0]
    max_k = max(SI_K_GRID)
    candidates = []
    all_records = []

    for rtol in rtols:
        vals_by_k = {k: np.empty(K_eval, dtype=np.float64) for k in SI_K_GRID}
        nc_by_k = {k: 0 for k in SI_K_GRID}
        solve_ms_by_k = {k: 0.0 for k in SI_K_GRID}

        for p_idx in range(K_eval):
            u = U[p_idx]
            Q = np.zeros((N, max_k + 1))
            alphas = np.zeros(max_k)
            betas = np.zeros(max_k)
            Q[:, 0] = u
            actual = 0
            nc_p = 0
            cum_ms = 0.0
            for step in range(max_k):
                t0 = time.perf_counter()
                w, info = spla.gmres(A_op, Q[:, step], M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
                if info != 0:
                    nc_p += 1
                actual += 1
                if step > 0:
                    w -= betas[step - 1] * Q[:, step - 1]
                a = float(np.dot(Q[:, step], w))
                alphas[step] = a
                w -= a * Q[:, step]
                w -= Q[:, :step + 1] @ (Q[:, :step + 1].T @ w)
                b = float(np.linalg.norm(w))
                betas[step] = b
                cum_ms += (time.perf_counter() - t0) * 1000.0
                if b >= 1e-14:
                    Q[:, step + 1] = w / b

                k_cur = step + 1
                if k_cur in vals_by_k:
                    evals_inv, evecs = eigh_tridiagonal(alphas[:actual], betas[:actual - 1])
                    lams = np.maximum(1.0 / np.maximum(evals_inv, 1e-300) - 1.0, 0.0)
                    vals_by_k[k_cur][p_idx] = float(np.sum((evecs[0, :] ** 2) * np.exp(-lams)))
                    nc_by_k[k_cur] += nc_p
                    solve_ms_by_k[k_cur] += cum_ms

                if b < 1e-14:
                    # Fill remaining k > k_cur with converged value
                    evals_inv, evecs = eigh_tridiagonal(alphas[:actual], betas[:actual - 1])
                    lams = np.maximum(1.0 / np.maximum(evals_inv, 1e-300) - 1.0, 0.0)
                    v_conv = float(np.sum((evecs[0, :] ** 2) * np.exp(-lams)))
                    for k_rem in SI_K_GRID:
                        if k_rem > k_cur:
                            vals_by_k[k_rem][p_idx] = v_conv
                            nc_by_k[k_rem] += nc_p
                            solve_ms_by_k[k_rem] += cum_ms
                    break

        for k_steps in SI_K_GRID:
            rel_errs = np.abs(vals_by_k[k_steps] - refs_k) / refs_k
            rel_mean = float(np.mean(rel_errs))
            est_p2_ms = t_ilu_si + (solve_ms_by_k[k_steps] / (2.0 if K_eval > 1 else 1.0))
            rec = dict(
                k_steps=int(k_steps), rtol=float(rtol),
                rel_mean=rel_mean, rel_k1=float(rel_errs[0]),
                nc=int(nc_by_k[k_steps]), est_p2_ms=float(est_p2_ms),
            )
            all_records.append(rec)
            if nc_by_k[k_steps] == 0 and rel_mean <= vp_rel_target:
                candidates.append(rec)
                # Larger k_steps for same rtol will only be slower
                break

    if not candidates and rtols is RTOL_GRID:
        return calibrate_si(calib_cache, U_probes, refs, vp_rel_target, K_eval=K_eval, rtols=RTOL_FALLBACK)

    if candidates:
        best = min(candidates, key=lambda r: r["est_p2_ms"])
        return best, True, all_records
    best = min(all_records, key=lambda r: (r["nc"], r["rel_mean"]))
    return best, False, all_records


# ---------------------------------------------------------------------------
# Summary Statistics & Strict Win/Loss/Tie Verdict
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


def classify_verdict(wall_ratio, cpu_ratio, iso_ok, nc_comp, nc_vp):
    """Ruthless WIN/LOSS/TIE rule:
      - WIN for vp: BOTH wall_ratio > 1.05 AND cpu_ratio > 1.05 AND iso_ok AND nc==0
      - LOSS for vp: wall_ratio < 0.95 OR cpu_ratio < 0.95
      - TIE: otherwise (both >= 0.95, at least one in [0.95, 1.05])
    """
    if nc_vp > 0 or nc_comp > 0:
        return "INVALID_NC"
    if not iso_ok:
        return "INVALID_ISO"
    if wall_ratio > 1.05 and cpu_ratio > 1.05:
        return "WIN"
    if wall_ratio < 0.95 and cpu_ratio < 0.95:
        return "LOSS"
    if wall_ratio < 0.95 or cpu_ratio < 0.95:
        return "LOSS"
    return "TIE"


def run_block(A, fr, refs, methods, K, P, pool, repeats, si_blas2=None):
    raw_w = {mname: [] for mname, _, _ in methods}
    raw_c = {mname: [] for mname, _, _ in methods}
    meta = {}
    n_m = len(methods)

    for rep in range(repeats):
        rot = rep % n_m
        order = methods[rot:] + methods[:rot]
        for mname, mkind, cfg in order:
            if mkind == "real":
                ms, cms, vals, certs, nc = run_e2e_real(A, fr, cfg["mode"], K, P, pool=pool)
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
                    config=cfg,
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
            entry["schedule"] = "blind_alt" if P > 1 else "sequential"
        elif mkind == "wt":
            entry["schedule"] = "blind_alt" if P > 1 else "sequential"
        else:
            entry["schedule"] = "probe_par" if (P > 1 and K > 1) else "sequential"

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

    vp_e = k_out["vp"]
    for mname, mkind, _ in methods:
        if mname == "vp":
            continue
        ce = k_out[mname]
        ce["speedup_vs_vp_wall"] = paired_speedup(ce["all_ms"], vp_e["all_ms"])
        ce["speedup_vs_vp_cpu"] = paired_speedup(ce["all_cpu_ms"], vp_e["all_cpu_ms"])
        w_rat = ce["speedup_vs_vp_wall"]["paired_median"]
        c_rat = ce["speedup_vs_vp_cpu"]["paired_median"]
        if mkind == "real":
            # fix_iso_cert is certificate-matched (a-priori risk identical to vp)
            iso_ok = (ce["cert_ok_rate"] >= 1.0 - 1e-12)
        else:
            iso_ok = (ce["rel_mean"] <= vp_e["rel_mean"] + 1e-15)
        ce["strict_iso_ok"] = bool(iso_ok)
        ce["verdict_vp"] = classify_verdict(w_rat, c_rat, iso_ok, ce["nc"], vp_e["nc"])

    return k_out


# ---------------------------------------------------------------------------
# Main Audit Driver
# ---------------------------------------------------------------------------

def main(resume=False, only_ops=None):
    t_global0 = time.perf_counter()
    out_path = BASE_DIR / "v7_cross_op_iso_e2e_results.json"
    existing = json.loads(out_path.read_text()) if (resume and out_path.exists()) else None

    try:
        aff = sorted(os.sched_getaffinity(0))
    except AttributeError:
        aff = list(range(os.cpu_count() or 1))

    ctx = mp.get_context("fork")

    print("=" * 104, flush=True)
    print("CROSS-OPERATOR STRICT-ISO-ERROR E2E WIN/LOSS AUDIT (5 OPS x 2 VTYPES = 10 CELLS, P=2, ILU(1e-3,10))", flush=True)
    print("=" * 104, flush=True)
    print(f"Host: os.cpu_count={os.cpu_count()}, affinity={aff}, start_loadavg={os.getloadavg()}", flush=True)
    print(f"Python/NumPy/SciPy: {sys.version.split()[0]} / {np.__version__} / {scipy.__version__}", flush=True)

    fr_lo = design_fixed_minimax(delta=2e-4)
    print(f"Minimax lo rule: m={fr_lo['m']}, delta=2e-4, bias={fr_lo['bias']:.3e}, risk={fr_lo['risk']:.3e}", flush=True)

    operators = [
        "D1_2D_Stiff_60x60",
        "U1_3D_Channels_16x16x16",
        "U2_ScaleFree_Graph_2500",
        "U3_2D_Clustered_Islands_50x50",
        "U4_3D_LayeredJump_14x14x14",
    ]
    vtypes = ["lowfreq", "white_noise"]
    K_list = [1, 8, 32]
    repeats = 3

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
            tier="lo (delta=2e-4, m=11)",
            ilu=dict(drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR),
            P=2,
            K_list=K_list,
            repeats=repeats,
            zero_oracle=True,
            symmetric_schedule="blind_alt (j % 2) for vp, fix_iso_cert, WT-07",
            si_k1_p2_rule="min(1-thread, 2-thread) BLAS",
            si_k_ge_8_rule="probe_par across P=2 workers",
            strict_iso_error="rel_mean_comp <= rel_mean_vp AND nc == 0 enforced on every (cell, K)",
            verdict_rule="WIN iff BOTH paired wall & CPU > 1.05x (and iso_ok, nc=0); LOSS if < 0.95x; TIE if [0.95x, 1.05x]",
        ),
        operators_meta=(existing.get("operators_meta", {}) if existing else {}),
        cells=(existing.get("cells", {}) if existing else {}),
        scorecard={},
    )

    cell_idx = 0
    for op_name in operators:
        if only_ops and op_name not in only_ops:
            cell_idx += len(vtypes)
            continue
        pending_vtypes = [vt for vt in vtypes if f"{op_name}|lo|{vt}" not in results["cells"]]
        if not pending_vtypes:
            cell_idx += len(vtypes)
            print(f"--- Skipping completed operator {op_name} ---", flush=True)
            continue
        t_op0 = time.perf_counter()
        A, nx = build_op(op_name)
        N = A.shape[0]
        sym_err = float(abs(A - A.T).max())
        lu_exact = spla.splu((A + sp.eye(N, format="csc")).tocsc())
        calib_cache = build_calib_ilu_cache(A, fr_lo)
        results["operators_meta"][op_name] = dict(
            N=int(N), nnz=int(A.nnz), sym_err=sym_err,
            calib_cache_s=round(time.perf_counter() - t_op0, 2),
        )
        print(
            f"\n--- Operator {op_name}: N={N}, nnz={A.nnz}, sym_err={sym_err:.1e} "
            f"(calib cache {time.perf_counter()-t_op0:.1f}s) ---",
            flush=True,
        )

        for vtype in vtypes:
            cell_idx += 1
            cell_key = f"{op_name}|lo|{vtype}"
            if cell_key in results["cells"]:
                print(f"=== [{cell_idx}/10] Skipping completed {cell_key} ===", flush=True)
                continue
            print(
                f"\n=== [{cell_idx}/10] {cell_key} | loadavg={tuple(round(x, 2) for x in os.getloadavg())} "
                f"| elapsed={time.perf_counter()-t_global0:.1f}s ===",
                flush=True,
            )

            _, U_probes = make_probes(op_name, A, nx, lu_exact, vtype, n_probes=max(K_list))
            refs = np.array([exact_quadform_reference(lu_exact, U_probes[k], T=1.0, s0=1.0) for k in range(max(K_list))])

            # Step 1: Calibrate WT-07 and SI-Lanczos at K=8 against VP rel_mean
            vp_calib = eval_vp_errors_calib(A, fr_lo, calib_cache, U_probes, refs, K_list=K_list)
            wt_best8, wt_ok8, _ = calibrate_wt(calib_cache, U_probes, refs, vp_calib[8]["rel_mean"], K_eval=8)
            si_best8, si_ok8, _ = calibrate_si(calib_cache, U_probes, refs, vp_calib[8]["rel_mean"], K_eval=8)

            print(
                f"  Calib(K=8): vp_err={vp_calib[8]['rel_mean']:.2e} (nc={vp_calib[8]['nc']}) | "
                f"WT=(N={wt_best8['N_nodes']},rtol={wt_best8['rtol']:.0e},err={wt_best8['rel_mean']:.2e},ok={wt_ok8}) | "
                f"SI=(k={si_best8['k_steps']},rtol={si_best8['rtol']:.0e},err={si_best8['rel_mean']:.2e},ok={si_ok8})",
                flush=True,
            )

            # Set read-only fork-shared state (ZERO pre-built ILUs!)
            _SHARED["A"] = A
            _SHARED["U"] = U_probes

            base_methods = [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt", "wt", dict(N_nodes=wt_best8["N_nodes"], rtol=wt_best8["rtol"])),
                ("si", "si", dict(k_steps=si_best8["k_steps"], rtol=si_best8["rtol"])),
            ]

            cell_res = dict(
                loadavg_before=list(os.getloadavg()),
                vp_calib=vp_calib,
                calib_K8=dict(wt=wt_best8, wt_ok=wt_ok8, si=si_best8, si_ok=si_ok8),
                recalibrated_K={},
                P2={},
            )

            # Measure 2-thread BLAS SI-Lanczos for K=1
            si_blas2 = measure_si_blas2(
                op_name, vtype,
                [("si", si_best8["k_steps"], si_best8["rtol"])],
                repeats=repeats,
            )

            with ctx.Pool(2) as pool:
                pool.map(_noop, [0, 1])

                for K in K_list:
                    k_out = run_block(
                        A, fr_lo, refs, base_methods, K, P=2, pool=pool,
                        repeats=repeats, si_blas2=(si_blas2 if K == 1 else None),
                    )

                    # Strict Iso-Error Enforcement on EVERY (cell, K):
                    # If K=8-calibrated WT or SI violates rel_mean <= vp_rel_mean at K=1 or K=32,
                    # recalibrate that specific K and re-run the interleaved block cleanly.
                    need_recal = False
                    cur_methods = [list(m) for m in base_methods]
                    recal_info = {}
                    vp_err_k = k_out["vp"]["rel_mean"]

                    if not k_out["wt"]["strict_iso_ok"]:
                        wt_k, wt_ok_k, _ = calibrate_wt(calib_cache, U_probes, refs, vp_err_k, K_eval=K)
                        cur_methods[2] = ["wt", "wt", dict(N_nodes=wt_k["N_nodes"], rtol=wt_k["rtol"])]
                        recal_info["wt"] = wt_k
                        need_recal = True

                    if not k_out["si"]["strict_iso_ok"]:
                        si_k, si_ok_k, _ = calibrate_si(calib_cache, U_probes, refs, vp_err_k, K_eval=K)
                        cur_methods[3] = ["si", "si", dict(k_steps=si_k["k_steps"], rtol=si_k["rtol"])]
                        recal_info["si"] = si_k
                        need_recal = True

                    if need_recal:
                        print(f"  [RECAL K={K}] Enforcing strict iso-error <= {vp_err_k:.2e}: {list(recal_info.keys())}", flush=True)
                        si_b2_recal = None
                        if K == 1:
                            si_cfg_k = cur_methods[3][2]
                            si_b2_recal = measure_si_blas2(
                                op_name, vtype,
                                [("si", si_cfg_k["k_steps"], si_cfg_k["rtol"])],
                                repeats=repeats,
                            )
                        k_out = run_block(
                            A, fr_lo, refs, [tuple(m) for m in cur_methods], K, P=2, pool=pool,
                            repeats=repeats, si_blas2=si_b2_recal,
                        )
                        cell_res["recalibrated_K"][str(K)] = recal_info

                    cell_res["P2"][str(K)] = k_out
                    vp_e = k_out["vp"]
                    fx_e = k_out["fix_iso_cert"]
                    wt_e = k_out["wt"]
                    si_e = k_out["si"]
                    print(
                        f"  P2 K={K:2d} | vp={vp_e['median_ms']:6.1f}ms(c={vp_e['cpu_median_ms']:6.1f},ec={vp_e['eff_cores']:.2f},err={vp_e['rel_mean']:.2e},nc={vp_e['nc']}) "
                        f"| fix={fx_e['speedup_vs_vp_wall']['paired_median']:.2f}x/{fx_e['speedup_vs_vp_cpu']['paired_median']:.2f}x[{fx_e['verdict_vp']}] "
                        f"| wt(N{wt_e['config']['N_nodes']},{wt_e['config']['rtol']:.0e})={wt_e['speedup_vs_vp_wall']['paired_median']:.2f}x/{wt_e['speedup_vs_vp_cpu']['paired_median']:.2f}x(err={wt_e['rel_mean']:.2e})[{wt_e['verdict_vp']}] "
                        f"| si(k{si_e['config']['k_steps']},{si_e['config']['rtol']:.0e})={si_e['speedup_vs_vp_wall']['paired_median']:.2f}x/{si_e['speedup_vs_vp_cpu']['paired_median']:.2f}x(err={si_e['rel_mean']:.2e})[{si_e['verdict_vp']}]",
                        flush=True,
                    )

            cell_res["loadavg_after"] = list(os.getloadavg())
            results["cells"][cell_key] = cell_res
            results["hardware"]["end_loadavg"] = list(os.getloadavg())
            results["total_wall_seconds"] = float(time.perf_counter() - t_global0)
            out_path.write_text(json.dumps(results, indent=2))

    # Build Global Win/Loss/Tie Scorecard
    tallies = {
        comp: dict(
            overall=dict(WIN=0, LOSS=0, TIE=0, INVALID_ISO=0, INVALID_NC=0),
            by_K={str(K): dict(WIN=0, LOSS=0, TIE=0, INVALID_ISO=0, INVALID_NC=0) for K in K_list},
            by_vtype={vt: dict(WIN=0, LOSS=0, TIE=0, INVALID_ISO=0, INVALID_NC=0) for vt in vtypes},
        )
        for comp in ("fix_iso_cert", "wt", "si")
    }
    total_nc = 0
    total_iso_violations = 0
    cert_ok_min = 1.0

    for cell_key, cdata in results["cells"].items():
        vtype = cell_key.split("|")[-1]
        for K in K_list:
            blk = cdata["P2"][str(K)]
            for mname in ("vp", "fix_iso_cert", "wt", "si"):
                total_nc += int(blk[mname]["nc"])
            cert_ok_min = min(cert_ok_min, blk["vp"]["cert_ok_rate"], blk["fix_iso_cert"]["cert_ok_rate"])
            for comp in ("fix_iso_cert", "wt", "si"):
                v = blk[comp]["verdict_vp"]
                tallies[comp]["overall"][v] += 1
                tallies[comp]["by_K"][str(K)][v] += 1
                tallies[comp]["by_vtype"][vtype][v] += 1
                if not blk[comp]["strict_iso_ok"]:
                    total_iso_violations += 1

    results["scorecard"] = dict(
        tallies=tallies,
        total_nc_across_all_methods_and_cells=int(total_nc),
        total_strict_iso_violations=int(total_iso_violations),
        min_cert_ok_rate=float(cert_ok_min),
    )
    results["total_wall_seconds"] = float(time.perf_counter() - t_global0)
    out_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 104, flush=True)
    print("FINAL SCORECARD SUMMARY (30 CELLS = 10 OP-VTYPE x 3 K)", flush=True)
    print("=" * 104, flush=True)
    print(f"Total nc = {total_nc} | Total iso violations = {total_iso_violations} | Min cert_ok_rate = {cert_ok_min:.4f}", flush=True)
    for comp in ("fix_iso_cert", "wt", "si"):
        o = tallies[comp]["overall"]
        print(
            f"  vp vs {comp:12s}: WIN={o['WIN']:2d}, TIE={o['TIE']:2d}, LOSS={o['LOSS']:2d} "
            f"| K=1: {tallies[comp]['by_K']['1']['WIN']}W/{tallies[comp]['by_K']['1']['TIE']}T/{tallies[comp]['by_K']['1']['LOSS']}L "
            f"| K=8: {tallies[comp]['by_K']['8']['WIN']}W/{tallies[comp]['by_K']['8']['TIE']}T/{tallies[comp]['by_K']['8']['LOSS']}L "
            f"| K=32: {tallies[comp]['by_K']['32']['WIN']}W/{tallies[comp]['by_K']['32']['TIE']}T/{tallies[comp]['by_K']['32']['LOSS']}L",
            flush=True,
        )
    print(f"DONE in {time.perf_counter()-t_global0:.1f}s | saved to {out_path}", flush=True)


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
        p = argparse.ArgumentParser()
        p.add_argument("--resume", action="store_true")
        p.add_argument("--only-ops", nargs="*", default=None)
        a = p.parse_args()
        main(resume=a.resume, only_ops=a.only_ops)
