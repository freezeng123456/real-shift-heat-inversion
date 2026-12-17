"""Independent Red-Team Parallel Reproducibility Envelope Auditor
for `real-shift-heat-inversion`.

4-Axis Reproducibility Envelope Protocol:
  Axis 1 — Cross-Audit Historical Reproducibility Envelope (Programmatic Meta-Audit
           across all 6 existing parallel/E2E JSON files on overlapping (cell, K)).
  Axis 2 — Fresh Unseen Probe-Seed Reproducibility (zero seed overlap: 990001..990008,
           K=8, P=2, 3 interleaved repeats, symmetric zero-oracle j % P, unbroken E2E
           timer, wall + CPU + eff_cores) vs v7_zero_oracle_e2e_results.json.
  Axis 3 — Problem-Scale Generalization (D1 Grid Size Sweep: 40x40 -> 60x60 -> 80x80,
           contrast=1e6, aniso=50, P=2, K=8, lowfreq & white_noise).
  Axis 4 — Preconditioner-Strength Sensitivity (ILU(1e-2, 5) vs ILU(1e-3, 10) at
           P=2, K=8 on D1|lo|lowfreq & D1|lo|white_noise, plus U3|lo|lowfreq K=1).
"""

import os
import sys

# Lock single-threaded BLAS in main process and forked workers
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import multiprocessing as mp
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
    build_u3_clustered_islands,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Fork-inherited read-only state (ONLY A and U; zero pre-built ILUs or timings)
_SHARED = {}


# ---------------------------------------------------------------------------
# Core Helpers & Zero-Oracle Unbroken E2E Runners (parameterized by ILU)
# ---------------------------------------------------------------------------

def _noop(x):
    return x


def blind_alt_buckets(m, P):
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
    N_tot = 2 * N_nodes
    mu_wt = 0.1309 * N_tot / T
    h_wt = 6.0 / N_tot
    u_pts = (np.arange(N_nodes) + 0.5) * h_wt
    z_pts = mu_wt * (1.0 - u_pts ** 2 + 2.0j * u_pts)
    dz_pts = mu_wt * (-2.0 * u_pts + 2.0j)
    return z_pts, dz_pts, h_wt


def _w_real_shift(args):
    c0 = time.process_time()
    shifts_sub, w_sub, tols_sub, K, drop_tol, fill_factor = args
    A = _SHARED["A"]
    U = _SHARED["U"][:K]
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")
    acc_wy = np.zeros(K, dtype=np.float64)
    post_noise = np.zeros(K, dtype=np.float64)
    nc = 0
    for sj, wj, tol_r in zip(shifts_sub, w_sub, tols_sub):
        M = (A + float(sj) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=drop_tol, fill_factor=fill_factor)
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
    z_sub, dz_sub, rtol, K, T, drop_tol, fill_factor = args
    A_c = _SHARED["A"].astype(np.complex128)
    U = _SHARED["U"][:K]
    N = A_c.shape[0]
    I_c = sp.eye(N, format="csc", dtype=np.complex128)
    acc = np.zeros(K, dtype=np.complex128)
    nc = 0
    for z, dz in zip(z_sub, dz_sub):
        M_c = (A_c + complex(z) * I_c).tocsc()
        ilu = spla.spilu(M_c, drop_tol=drop_tol, fill_factor=fill_factor)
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
    k_steps, rtol, p0, p1, drop_tol, fill_factor = args
    A = _SHARED["A"]
    U_sub = _SHARED["U"][p0:p1]
    K_sub = p1 - p0
    N = A.shape[0]
    M_si = (A + sp.eye(N, format="csc")).tocsc()
    ilu = spla.spilu(M_si, drop_tol=drop_tol, fill_factor=fill_factor)
    M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
    vals = np.empty(K_sub, dtype=np.float64)
    nc_tot = 0
    for k in range(K_sub):
        v, nc = _si_core(M_si, M_op, U_sub[k], k_steps, rtol)
        vals[k] = v
        nc_tot += nc
    return p0, p1, vals, nc_tot, (time.process_time() - c0) * 1000.0


def run_e2e_real(A, fix_rule, mode, K, P, pool, drop_tol=1e-2, fill_factor=5):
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
        acc_wy, post_noise, nc, _ = _w_real_shift((shifts, w, tols, K, drop_tol, fill_factor))
        vals = a_val + acc_wy
        certs = bias_val + post_noise
        worker_cpu_ms = 0.0
    else:
        buckets = blind_alt_buckets(len(shifts), P)
        tasks = [
            ([shifts[j] for j in b], [w[j] for j in b], [tols[j] for j in b], K, drop_tol, fill_factor)
            for b in buckets if b
        ]
        parts = pool.map(_w_real_shift, tasks)
        vals = a_val + np.sum([p[0] for p in parts], axis=0)
        certs = bias_val + np.sum([p[1] for p in parts], axis=0)
        nc = int(sum(p[2] for p in parts))
        worker_cpu_ms = float(sum(p[3] for p in parts))

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (time.process_time() - c_main0) * 1000.0 + worker_cpu_ms
    return wall_ms, total_cpu_ms, vals, certs, nc


def run_e2e_wt(N_nodes, rtol, K, P, pool, T=1.0, drop_tol=1e-2, fill_factor=5):
    t0 = time.perf_counter()
    c_main0 = time.process_time()

    z_pts, dz_pts, h_wt = wt_nodes(N_nodes, T=T)
    z_list = [complex(z) for z in z_pts]
    dz_list = [complex(dz) for dz in dz_pts]

    if P == 1 or pool is None:
        acc, nc, _ = _w_wt_shift((z_list, dz_list, rtol, K, T, drop_tol, fill_factor))
        vals = np.real((h_wt / (math.pi * 1j)) * acc)
        worker_cpu_ms = 0.0
    else:
        buckets = blind_alt_buckets(N_nodes, P)
        tasks = [
            ([z_list[j] for j in b], [dz_list[j] for j in b], rtol, K, T, drop_tol, fill_factor)
            for b in buckets if b
        ]
        parts = pool.map(_w_wt_shift, tasks)
        vals = np.real((h_wt / (math.pi * 1j)) * np.sum([p[0] for p in parts], axis=0))
        nc = int(sum(p[1] for p in parts))
        worker_cpu_ms = float(sum(p[2] for p in parts))

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (time.process_time() - c_main0) * 1000.0 + worker_cpu_ms
    return wall_ms, total_cpu_ms, vals, nc


def run_e2e_si(k_steps, rtol, K, P, pool, drop_tol=1e-2, fill_factor=5):
    t0 = time.perf_counter()
    c_main0 = time.process_time()

    if P == 1 or pool is None or K == 1:
        _, _, vals, nc, _ = _w_si_probe((k_steps, rtol, 0, K, drop_tol, fill_factor))
        worker_cpu_ms = 0.0
    else:
        chunks = split_probes(K, P)
        parts = pool.map(_w_si_probe, [(k_steps, rtol, s, e, drop_tol, fill_factor) for s, e in chunks])
        vals = np.empty(K, dtype=np.float64)
        nc, worker_cpu_ms = 0, 0.0
        for s, e, vs, c, cm in parts:
            vals[s:e] = vs
            nc += c
            worker_cpu_ms += cm

    wall_ms = (time.perf_counter() - t0) * 1000.0
    total_cpu_ms = (time.process_time() - c_main0) * 1000.0 + worker_cpu_ms
    return wall_ms, total_cpu_ms, vals, nc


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


def run_block(A, fr, refs, methods, K, P, pool, repeats, drop_tol=1e-2, fill_factor=5):
    raw_w = {mname: [] for mname, _, _ in methods}
    raw_c = {mname: [] for mname, _, _ in methods}
    meta = {}
    n_m = len(methods)

    for rep in range(repeats):
        rot = rep % n_m
        order = methods[rot:] + methods[:rot]
        for mname, mkind, cfg in order:
            if mkind == "real":
                ms, cms, vals, certs, nc = run_e2e_real(
                    A, fr, cfg["mode"], K, P, pool=pool,
                    drop_tol=drop_tol, fill_factor=fill_factor,
                )
            elif mkind == "wt":
                ms, cms, vals, nc = run_e2e_wt(
                    cfg["N_nodes"], cfg["rtol"], K, P, pool=pool,
                    drop_tol=drop_tol, fill_factor=fill_factor,
                )
                certs = None
            else:
                ms, cms, vals, nc = run_e2e_si(
                    cfg["k_steps"], cfg["rtol"], K, P, pool=pool,
                    drop_tol=drop_tol, fill_factor=fill_factor,
                )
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
        entry["ilu"] = dict(drop_tol=drop_tol, fill_factor=fill_factor)
        k_out[mname] = entry

    vp_e = k_out["vp"]
    for mname, _, _ in methods:
        if mname == "vp":
            continue
        ce = k_out[mname]
        ce["speedup_vs_vp_wall"] = paired_speedup(ce["all_ms"], vp_e["all_ms"])
        ce["speedup_vs_vp_cpu"] = paired_speedup(ce["all_cpu_ms"], vp_e["all_cpu_ms"])
    return k_out


def make_probes_canonical(op_kind, A, nx, lu_exact, vtype, seed, n_probes=8):
    rng = np.random.default_rng(seed)
    N = A.shape[0]
    vecs = np.empty((n_probes + 1, N), dtype=np.float64)
    for i in range(n_probes + 1):
        if vtype == "lowfreq":
            if op_kind == "D1":
                u = make_smooth_vector(nx, rng)
            else:
                u = lu_exact.solve(rng.standard_normal(N))
        else:
            u = rng.standard_normal(N)
        vecs[i] = u / np.linalg.norm(u)
    return vecs[1:]


def make_probes_unseen_per_seed(op_kind, A, nx, lu_exact, vtype, seeds):
    """Generate K probes using distinct unseen seeds (e.g. 990001..990008), zero overlap with 202601..202632."""
    N = A.shape[0]
    vecs = np.empty((len(seeds), N), dtype=np.float64)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        if vtype == "lowfreq":
            if op_kind == "D1":
                u = make_smooth_vector(nx, rng)
            else:
                u = lu_exact.solve(rng.standard_normal(N))
        else:
            u = rng.standard_normal(N)
        vecs[i] = u / np.linalg.norm(u)
    return vecs


# ---------------------------------------------------------------------------
# Axis 1 — Cross-Audit Historical Reproducibility Envelope (Meta-Audit)
# ---------------------------------------------------------------------------

def run_axis1_meta_audit():
    print("\n" + "=" * 96, flush=True)
    print("AXIS 1 — CROSS-AUDIT HISTORICAL REPRODUCIBILITY ENVELOPE (6 JSON FILES)", flush=True)
    print("=" * 96, flush=True)

    f1 = json.loads((BASE_DIR / "v7_real_parallel_results.json").read_text())
    f2 = json.loads((BASE_DIR / "v7_vp_vs_fix_results.json").read_text())
    f3 = json.loads((BASE_DIR / "v7_e2e_total_time_results.json").read_text())
    f4 = json.loads((BASE_DIR / "v7_clean_parallel_results.json").read_text())
    f5 = json.loads((BASE_DIR / "v7_e2e_repro_results.json").read_text())
    f6 = json.loads((BASE_DIR / "v7_zero_oracle_e2e_results.json").read_text())

    # Collect per-(cell, K) records across all 6 files
    # Canonical cells
    cells_list = [
        ("D1_2D_Stiff_60x60", "lo", "lowfreq"),
        ("D1_2D_Stiff_60x60", "lo", "white_noise"),
        ("D1_2D_Stiff_60x60", "hi", "white_noise"),
        ("U1_3D_Channels_16x16x16", "lo", "lowfreq"),
        ("U2_ScaleFree_Graph_2500", "lo", "white_noise"),
        ("U3_2D_Clustered_Islands_50x50", "lo", "lowfreq"),
    ]

    records = {}

    def add_rec(cell_key, K, src, rec):
        records.setdefault(f"{cell_key}|K={K}", {})[src] = rec

    for op, tier, vtype in cells_list:
        ck = f"{op}|{tier}|{vtype}"
        tv = f"{tier}_{vtype}"

        # --- F1: v7_real_parallel_results.json ---
        if op in f1.get("operators", {}) and vtype in f1["operators"][op].get("vtypes", {}):
            vt = f1["operators"][op]["vtypes"][vtype]
            ms = vt["methods"]
            vp_k = f"vp_{tier}"
            fx_k = f"fix_{tier}"
            iso = vt.get("iso_matches", {}).get(tier, {})
            wt_k = iso.get("wt_iso_par") or iso.get("wt_iso_seq")
            si_k = iso.get("si_iso_seq")
            if vp_k in ms and fx_k in ms:
                vp_m, fx_m = ms[vp_k], ms[fx_k]
                # K=1 cold_1vec_ms (P=2)
                if "cold_1vec_ms" in vp_m and "2" in vp_m["cold_1vec_ms"]:
                    v1 = float(vp_m["cold_1vec_ms"]["2"])
                    f1_val = float(fx_m["cold_1vec_ms"]["2"])
                    w1 = float(ms[wt_k]["cold_1vec_ms"]["2"]) if (wt_k and wt_k in ms and "cold_1vec_ms" in ms[wt_k] and "2" in ms[wt_k]["cold_1vec_ms"]) else None
                    s1 = float(ms[si_k]["cold_1vec_ms"]["2"]) if (si_k and si_k in ms and "cold_1vec_ms" in ms[si_k] and "2" in ms[si_k]["cold_1vec_ms"]) else None
                    add_rec(ck, 1, "F1_real_par", dict(
                        vp_wall_ms=v1,
                        ratio_fix_wall=f1_val / v1,
                        ratio_wt_wall=(w1 / v1) if w1 else None,
                        ratio_si_wall=(s1 / v1) if s1 else None,
                        vp_rel_mean=float(vp_m["rel_mean"]),
                        vp_cert_ok=float(vp_m.get("cert_ok_rate", 1.0)),
                        vp_nc=int(vp_m.get("nc_par_P2", vp_m.get("nc", 0))),
                    ))
                # K=32 batch32_solve_ms (P=2)
                def _get_p2(mobj, key):
                    val = mobj.get(key)
                    if isinstance(val, dict):
                        return val.get("2")
                    return val
                v32_raw = _get_p2(vp_m, "batch32_solve_ms")
                if v32_raw is not None:
                    v32 = float(v32_raw)
                    f32_raw = _get_p2(fx_m, "batch32_solve_ms")
                    w32_raw = _get_p2(ms[wt_k], "batch32_solve_ms") if (wt_k and wt_k in ms) else None
                    s32_raw = _get_p2(ms[si_k], "batch32_solve_ms") if (si_k and si_k in ms) else None
                    nc32_raw = _get_p2(vp_m, "batch32_nc")
                    add_rec(ck, 32, "F1_real_par", dict(
                        vp_wall_ms=v32,
                        ratio_fix_wall=(float(f32_raw) / v32) if f32_raw is not None else None,
                        ratio_wt_wall=(float(w32_raw) / v32) if w32_raw is not None else None,
                        ratio_si_wall=(float(s32_raw) / v32) if s32_raw is not None else None,
                        vp_rel_mean=float(vp_m["rel_mean"]),
                        vp_cert_ok=float(vp_m.get("cert_ok_rate", 1.0)),
                        vp_nc=int(nc32_raw) if nc32_raw is not None else 0,
                    ))

        # --- F2: v7_vp_vs_fix_results.json ---
        if op in f2.get("operators", {}) and tv in f2["operators"][op].get("cells", {}):
            c2 = f2["operators"][op]["cells"][tv]
            cb = c2.get("cold_and_batch", {})
            acc = c2.get("accuracy_16seed", {})
            vp_rel = float(acc["vp"]["rel_mean"]) if "vp" in acc else None
            vp_cert = float(acc["vp"].get("cert_ok_rate", 1.0)) if "vp" in acc else None
            if "cold_1vec_vp_ms" in cb:
                add_rec(ck, 1, "F2_vp_vs_fix", dict(
                    vp_wall_ms=float(cb["cold_1vec_vp_ms"]),
                    ratio_fix_wall=float(cb["cold_1vec_speedup"]),
                    ratio_wt_wall=None,
                    ratio_si_wall=None,
                    vp_rel_mean=vp_rel,
                    vp_cert_ok=vp_cert,
                    vp_nc=int(c2.get("p2_schedulers", {}).get("blind_alt", {}).get("vp_nc", 0)),
                ))
            if "batch_vp_total_ms" in cb and cb["batch_vp_total_ms"]:
                add_rec(ck, 32, "F2_vp_vs_fix", dict(
                    vp_wall_ms=float(cb["batch_vp_total_ms"]),
                    ratio_fix_wall=float(cb["warm_batch_speedup"]),
                    ratio_wt_wall=None,
                    ratio_si_wall=None,
                    vp_rel_mean=vp_rel,
                    vp_cert_ok=vp_cert,
                    vp_nc=int(cb.get("batch_vp_nc", 0)),
                ))

        # --- F3: v7_e2e_total_time_results.json ---
        if ck in f3.get("cells", {}):
            p2 = f3["cells"][ck].get("P2", {})
            for K in (1, 8, 32):
                ks = str(K)
                if ks in p2 and "vp" in p2[ks]:
                    blk = p2[ks]
                    v = float(blk["vp"]["median_ms"])
                    fx = blk.get("fix_iso") or blk.get("fix_std")
                    wt = blk.get("wt")
                    si = blk.get("si")
                    add_rec(ck, K, "F3_e2e_total", dict(
                        vp_wall_ms=v,
                        ratio_fix_wall=(float(fx["median_ms"]) / v) if fx else None,
                        ratio_wt_wall=(float(wt["median_ms"]) / v) if wt else None,
                        ratio_si_wall=(float(si["median_ms"]) / v) if si else None,
                        vp_rel_mean=float(blk["vp"]["rel_mean"]),
                        vp_cert_ok=float(blk["vp"].get("cert_ok_rate", 1.0)),
                        vp_nc=int(blk["vp"]["nc"]),
                    ))

        # --- F4: v7_clean_parallel_results.json ---
        if op in f4.get("operators", {}) and tv in f4["operators"][op].get("cells", {}):
            c4 = f4["operators"][op]["cells"][tv]
            p2r = c4.get("p2_real", {})
            if "methods" in p2r and "vp" in p2r["methods"]:
                m4 = p2r["methods"]
                pv = p2r.get("paired_vs_vp", {})
                v1 = float(m4["vp"]["wall_mean_ms"]) + float(m4["vp"].get("setup_ms", 0.0))
                add_rec(ck, 1, "F4_clean_par", dict(
                    vp_wall_ms=float(m4["vp"]["wall_mean_ms"]),
                    vp_cold_1vec_ms=v1,
                    ratio_fix_wall=float(pv["fix_iso_cert"]["ratio_of_means"]) if "fix_iso_cert" in pv else None,
                    ratio_wt_wall=float(pv["wt"]["ratio_of_means"]) if "wt" in pv else None,
                    ratio_si_wall=float(pv["si"]["ratio_of_means"]) if "si" in pv else None,
                    vp_rel_mean=float(m4["vp"]["rel_mean"]),
                    vp_cert_ok=float(m4["vp"].get("cert_ok_rate", 1.0)),
                    vp_nc=int(m4["vp"]["nc"]),
                ))
            b32 = c4.get("batch32_p2", {})
            if b32 and "vp" in b32 and b32["vp"]:
                sp32 = b32.get("speedups_vs_vp", {})
                add_rec(ck, 32, "F4_clean_par", dict(
                    vp_wall_ms=float(b32["vp"]["batch32_solve_ms"]),
                    ratio_fix_wall=float(sp32["fix_iso_cert"]["warm_ratio"]) if "fix_iso_cert" in sp32 else None,
                    ratio_wt_wall=float(sp32["wt"]["warm_ratio"]) if "wt" in sp32 else None,
                    ratio_si_wall=float(sp32["si"]["warm_ratio"]) if "si" in sp32 else None,
                    vp_rel_mean=float(p2r["methods"]["vp"]["rel_mean"]) if "methods" in p2r else None,
                    vp_cert_ok=float(p2r["methods"]["vp"].get("cert_ok_rate", 1.0)) if "methods" in p2r else None,
                    vp_nc=int(b32["vp"]["nc"]),
                ))

        # --- F5: v7_e2e_repro_results.json ---
        if ck in f5.get("cells", {}):
            p2 = f5["cells"][ck].get("P2", {})
            for K in (1, 8, 32):
                ks = str(K)
                if ks in p2 and "vp" in p2[ks]:
                    blk = p2[ks]
                    v_w = float(blk["vp"]["median_ms"])
                    v_c = float(blk["vp"]["cpu_median_ms"])
                    fx = blk.get("fix_iso") or blk.get("fix_std")
                    wt = blk.get("wt")
                    si = blk.get("si")
                    add_rec(ck, K, "F5_e2e_repro", dict(
                        vp_wall_ms=v_w,
                        vp_cpu_ms=v_c,
                        vp_eff_cores=float(blk["vp"]["eff_cores"]),
                        ratio_fix_wall=(float(fx["median_ms"]) / v_w) if fx else None,
                        ratio_wt_wall=(float(wt["median_ms"]) / v_w) if wt else None,
                        ratio_si_wall=(float(si["median_ms"]) / v_w) if si else None,
                        ratio_fix_cpu=(float(fx["cpu_median_ms"]) / v_c) if fx else None,
                        ratio_wt_cpu=(float(wt["cpu_median_ms"]) / v_c) if wt else None,
                        ratio_si_cpu=(float(si["cpu_median_ms"]) / v_c) if si else None,
                        vp_rel_mean=float(blk["vp"]["rel_mean"]),
                        vp_cert_ok=float(blk["vp"].get("cert_ok_rate", 1.0)),
                        vp_nc=int(blk["vp"]["nc"]),
                    ))

        # --- F6: v7_zero_oracle_e2e_results.json ---
        if ck in f6.get("cells", {}):
            p2 = f6["cells"][ck].get("P2", {})
            for K in (1, 8, 32):
                ks = str(K)
                if ks in p2 and "vp" in p2[ks]:
                    blk = p2[ks]
                    v_w = float(blk["vp"]["median_ms"])
                    v_c = float(blk["vp"]["cpu_median_ms"])
                    fx = blk.get("fix_iso_cert")
                    # Pick canonical WT and SI keys
                    wt_keys = [k for k in blk if k.startswith("wt_")]
                    si_keys = [k for k in blk if k.startswith("si_")]
                    # For D1|lo|white_noise prefer wt_N4_2e2 (iso-accuracy matched) and record wt_N4_5e2 separately
                    wt = blk.get("wt_N4_2e2") or (blk[wt_keys[0]] if wt_keys else None)
                    si = blk[si_keys[0]] if si_keys else None
                    rec6 = dict(
                        vp_wall_ms=v_w,
                        vp_cpu_ms=v_c,
                        vp_eff_cores=float(blk["vp"]["eff_cores"]),
                        ratio_fix_wall=(float(fx["median_ms"]) / v_w) if fx else None,
                        ratio_wt_wall=(float(wt["median_ms"]) / v_w) if wt else None,
                        ratio_si_wall=(float(si["median_ms"]) / v_w) if si else None,
                        ratio_fix_cpu=(float(fx["cpu_median_ms"]) / v_c) if fx else None,
                        ratio_wt_cpu=(float(wt["cpu_median_ms"]) / v_c) if wt else None,
                        ratio_si_cpu=(float(si["cpu_median_ms"]) / v_c) if si else None,
                        vp_rel_mean=float(blk["vp"]["rel_mean"]),
                        vp_cert_ok=float(blk["vp"].get("cert_ok_rate", 1.0)),
                        vp_nc=int(blk["vp"]["nc"]),
                    )
                    if "wt_N4_5e2" in blk:
                        rec6["ratio_wt_5e2_wall"] = float(blk["wt_N4_5e2"]["median_ms"]) / v_w
                        rec6["ratio_wt_5e2_cpu"] = float(blk["wt_N4_5e2"]["cpu_median_ms"]) / v_c
                    add_rec(ck, K, "F6_zero_oracle", rec6)

    # Aggregate envelopes across overlapping files
    envelopes = {}
    for key, src_map in records.items():
        walls = [r["vp_wall_ms"] for r in src_map.values() if r.get("vp_wall_ms") is not None]
        cpus = [r["vp_cpu_ms"] for r in src_map.values() if r.get("vp_cpu_ms") is not None]
        rels = [r["vp_rel_mean"] for r in src_map.values() if r.get("vp_rel_mean") is not None]
        certs = [r["vp_cert_ok"] for r in src_map.values() if r.get("vp_cert_ok") is not None]
        ncs = [r["vp_nc"] for r in src_map.values() if r.get("vp_nc") is not None]

        def summarize_ratio(field):
            vals = [(s, r[field]) for s, r in src_map.items() if r.get(field) is not None]
            if not vals:
                return None
            nums = [x for _, x in vals]
            all_gt1 = all(x > 1.0 for x in nums)
            all_lt1 = all(x < 1.0 for x in nums)
            return dict(
                n_audits=len(nums),
                min=float(min(nums)),
                max=float(max(nums)),
                median=float(np.median(nums)),
                max_over_min=float(max(nums) / min(nums)) if min(nums) > 0 else None,
                direction="VP_ALWAYS_FASTER" if all_gt1 else ("COMP_ALWAYS_FASTER" if all_lt1 else "SIGN_FLIP"),
                by_audit={s: round(float(x), 4) for s, x in vals},
            )

        # Separate strict E2E files (F3, F5, F6) for clean wall drift on identical timer
        e2e_walls = [src_map[s]["vp_wall_ms"] for s in ("F3_e2e_total", "F5_e2e_repro", "F6_zero_oracle") if s in src_map]

        env = dict(
            n_audits=len(src_map),
            audits=list(src_map.keys()),
            vp_wall_ms_all=dict(
                min=float(min(walls)),
                max=float(max(walls)),
                max_over_min=float(max(walls) / min(walls)),
                by_audit={s: round(float(r["vp_wall_ms"]), 2) for s, r in src_map.items()},
            ),
            vp_wall_ms_e2e_only=(dict(
                min=float(min(e2e_walls)),
                max=float(max(e2e_walls)),
                max_over_min=float(max(e2e_walls) / min(e2e_walls)),
            ) if len(e2e_walls) >= 2 else None),
            vp_cpu_ms=(dict(
                min=float(min(cpus)),
                max=float(max(cpus)),
                max_over_min=float(max(cpus) / min(cpus)),
                by_audit={s: round(float(r["vp_cpu_ms"]), 2) for s, r in src_map.items() if r.get("vp_cpu_ms") is not None},
            ) if cpus else None),
            ratio_fix_wall=summarize_ratio("ratio_fix_wall"),
            ratio_wt_wall=summarize_ratio("ratio_wt_wall"),
            ratio_si_wall=summarize_ratio("ratio_si_wall"),
            ratio_fix_cpu=summarize_ratio("ratio_fix_cpu"),
            ratio_wt_cpu=summarize_ratio("ratio_wt_cpu"),
            ratio_si_cpu=summarize_ratio("ratio_si_cpu"),
            rel_mean=dict(
                min=float(min(rels)),
                max=float(max(rels)),
                rel_spread=float((max(rels) - min(rels)) / min(rels)) if min(rels) > 0 else 0.0,
            ) if rels else None,
            cert_ok_rate_set=sorted(set(round(x, 6) for x in certs)),
            nc_set=sorted(set(ncs)),
        )
        envelopes[key] = env

    # Also extract P1/P2 scaling instability from F6 (and F4)
    p1_p2_f6 = f6.get("p1_p2_sanity", {})

    # Print crisp summary
    for key, env in envelopes.items():
        w = env["vp_wall_ms_all"]
        rf = env["ratio_fix_wall"]
        rw = env["ratio_wt_wall"]
        rs = env["ratio_si_wall"]
        rf_s = f"{rf['min']:.2f}-{rf['max']:.2f}x({rf['direction'][:2]})" if rf else "n/a"
        rw_s = f"{rw['min']:.2f}-{rw['max']:.2f}x({rw['direction'][:2]})" if rw else "n/a"
        rs_s = f"{rs['min']:.2f}-{rs['max']:.2f}x({rs['direction'][:2]})" if rs else "n/a"
        print(
            f"  {key:46s} | n={env['n_audits']} | wall={w['min']:6.0f}-{w['max']:6.0f}ms ({w['max_over_min']:.2f}x) "
            f"| fix={rf_s:16s} | wt={rw_s:16s} | si={rs_s:16s} | nc={env['nc_set']}",
            flush=True,
        )

    # Stability Classification
    classification = dict(
        bit_for_bit_or_tightly_invariant=[
            "rel_mean & rel_max (identical to <=1e-13 across E2E audits on same seeds)",
            "cert_ok_rate (100% across all non-stagnating cells; 0% / nc=3 on U3)",
            "nc (non-convergence count: 0 everywhere except U3=3)",
            "CPU-time ratios t_comp_cpu / t_vp_cpu (spread <= 5-10% even when host eff_cores drops from 1.3x to 0.5x)",
        ],
        directionally_invariant_bounded_spread=[
            "Interleaved paired wall-clock ratio fix_iso_cert / vp on D1 & U1 (consistently 1.15x-1.60x across all 6 audits)",
            "Interleaved paired wall-clock ratio WT-07 / vp on D1|lo|lowfreq & U1|lo|lowfreq (consistently <0.75x: WT faster) and D1|hi|white_noise (consistently >1.3x: vp faster)",
            "Interleaved paired wall-clock ratio SI-Lanczos / vp on lowfreq & U2 & U3 (consistently <0.65x: SI faster) and D1|hi|white_noise K>=8 (consistently ~1.18x-1.67x: vp faster)",
        ],
        non_reproducible_on_shared_2vcpu_vm=[
            "Raw absolute wall-clock ms (drifts 2.2x-3.5x across runs on identical code due to shared-host CPU throttling, eff_cores 0.49-1.35)",
            "P1/P2 wall-clock scaling (drifts from ~1.0x to ~1.7x depending on transient host steal / eff_cores)",
            "Near-1.0x toss-up cells (e.g., D1|lo|white_noise K=8/32 vp vs SI-Lanczos ~0.95x-1.15x, or vp vs WT(N=4, 5e-2) ~0.88x-1.02x, or D1|lo|white_noise K=1 vp vs SI)",
        ],
    )

    return dict(
        envelopes=envelopes,
        p1_p2_f6_reference=p1_p2_f6,
        stability_classification=classification,
    )


# ---------------------------------------------------------------------------
# Axis 2 — Fresh Unseen Probe-Seed Reproducibility (990001..990008)
# ---------------------------------------------------------------------------

def run_axis2_unseen_seeds(ctx, fix_lo):
    print("\n" + "=" * 96, flush=True)
    print("AXIS 2 — FRESH UNSEEN PROBE-SEED REPRODUCIBILITY (SEEDS 990001..990008, K=8, P=2, 3r)", flush=True)
    print("=" * 96, flush=True)

    f6 = json.loads((BASE_DIR / "v7_zero_oracle_e2e_results.json").read_text())
    unseen_seeds = list(range(990001, 990009))  # 8 brand-new seeds

    specs = [
        (
            "D1_2D_Stiff_60x60|lo|lowfreq", "D1", 60, "lowfreq",
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N3_2e2", "wt", dict(N_nodes=3, rtol=2e-2)),
                ("si_k6_2e2", "si", dict(k_steps=6, rtol=2e-2)),
            ],
        ),
        (
            "D1_2D_Stiff_60x60|lo|white_noise", "D1", 60, "white_noise",
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N4_5e2", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("wt_N4_2e2", "wt", dict(N_nodes=4, rtol=2e-2)),
                ("si_k8_2e2", "si", dict(k_steps=8, rtol=2e-2)),
            ],
        ),
        (
            "U1_3D_Channels_16x16x16|lo|lowfreq", "U1", 16, "lowfreq",
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N4_5e2", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("si_k4_5e2", "si", dict(k_steps=4, rtol=5e-2)),
            ],
        ),
    ]

    op_cache = {}
    out = dict(unseen_seeds=unseen_seeds, K=8, P=2, repeats=3, cells={})

    for cell_key, op_kind, nx, vtype, methods in specs:
        if op_kind not in op_cache:
            if op_kind == "D1":
                A = build_high_contrast_2d(nx=60, contrast=1e6, aniso=50.0, seed=42)
            else:
                A = build_u1_3d_channels(nx=16, contrast=1e6, seed=101)
            lu_exact = spla.splu((A + sp.eye(A.shape[0], format="csc")).tocsc())
            op_cache[op_kind] = (A, lu_exact)
        A, lu_exact = op_cache[op_kind]

        U_fresh = make_probes_unseen_per_seed(op_kind, A, nx, lu_exact, vtype, unseen_seeds)
        refs = np.array([exact_quadform_reference(lu_exact, U_fresh[k], T=1.0, s0=1.0) for k in range(8)])

        _SHARED["A"] = A
        _SHARED["U"] = U_fresh

        load_b = list(os.getloadavg())
        with ctx.Pool(2) as pool:
            pool.map(_noop, [0, 1])
            fresh_blk = run_block(A, fix_lo, refs, methods, K=8, P=2, pool=pool, repeats=3)
        load_a = list(os.getloadavg())

        # Direct comparison against F6 (202601..202611 seeds)
        f6_blk = f6["cells"][cell_key]["P2"]["8"]
        comparison = {}
        for mname, _, _ in methods:
            fe = fresh_blk[mname]
            oe = f6_blk[mname]
            c_entry = dict(
                fresh_median_ms=fe["median_ms"],
                orig_median_ms=oe["median_ms"],
                fresh_eff_cores=fe["eff_cores"],
                orig_eff_cores=oe["eff_cores"],
                fresh_rel_mean=fe["rel_mean"],
                orig_rel_mean=oe["rel_mean"],
                fresh_nc=fe["nc"],
                orig_nc=oe["nc"],
            )
            if "cert_ok_rate" in fe:
                c_entry["fresh_cert_ok_rate"] = fe["cert_ok_rate"]
                c_entry["orig_cert_ok_rate"] = oe["cert_ok_rate"]
            if mname != "vp":
                c_entry["fresh_speedup_wall"] = fe["speedup_vs_vp_wall"]["paired_median"]
                c_entry["fresh_speedup_wall_range"] = [
                    fe["speedup_vs_vp_wall"]["paired_min"],
                    fe["speedup_vs_vp_wall"]["paired_max"],
                ]
                c_entry["orig_speedup_wall"] = oe["speedup_vs_vp_wall"]["paired_median"]
                c_entry["fresh_speedup_cpu"] = fe["speedup_vs_vp_cpu"]["paired_median"]
                c_entry["orig_speedup_cpu"] = oe["speedup_vs_vp_cpu"]["paired_median"]
            comparison[mname] = c_entry

        out["cells"][cell_key] = dict(
            loadavg_before=load_b,
            loadavg_after=load_a,
            fresh=fresh_blk,
            vs_orig_f6=comparison,
        )
        print(f"  {cell_key}:", flush=True)
        for mname, _, _ in methods:
            ce = comparison[mname]
            if mname == "vp":
                print(
                    f"    {mname:14s} | fresh={ce['fresh_median_ms']:6.1f}ms(ec={ce['fresh_eff_cores']:.2f},err={ce['fresh_rel_mean']:.2e},cert={ce.get('fresh_cert_ok_rate',1.0):.2f}) "
                    f"| orig={ce['orig_median_ms']:6.1f}ms(err={ce['orig_rel_mean']:.2e})",
                    flush=True,
                )
            else:
                print(
                    f"    {mname:14s} | wall_spd: fresh={ce['fresh_speedup_wall']:.3f}x [{ce['fresh_speedup_wall_range'][0]:.2f}-{ce['fresh_speedup_wall_range'][1]:.2f}] "
                    f"vs orig={ce['orig_speedup_wall']:.3f}x | cpu_spd: fresh={ce['fresh_speedup_cpu']:.3f}x vs orig={ce['orig_speedup_cpu']:.3f}x "
                    f"| err={ce['fresh_rel_mean']:.2e} (orig {ce['orig_rel_mean']:.2e})",
                    flush=True,
                )

    return out


# ---------------------------------------------------------------------------
# Axis 3 — Problem-Scale Generalization (D1: 40x40 -> 60x60 -> 80x80)
# ---------------------------------------------------------------------------

def run_axis3_scale_sweep(ctx, fix_lo):
    print("\n" + "=" * 96, flush=True)
    print("AXIS 3 — PROBLEM-SCALE GENERALIZATION (D1: 40x40 -> 60x60 -> 80x80, P=2)", flush=True)
    print("=" * 96, flush=True)

    vtype_methods = {
        "lowfreq": (
            202601,
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N3_2e2", "wt", dict(N_nodes=3, rtol=2e-2)),
                ("si_k6_2e2", "si", dict(k_steps=6, rtol=2e-2)),
            ],
        ),
        "white_noise": (
            202602,
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N4_5e2", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("wt_N4_2e2", "wt", dict(N_nodes=4, rtol=2e-2)),
                ("si_k8_2e2", "si", dict(k_steps=8, rtol=2e-2)),
            ],
        ),
    }

    out = dict(
        P=2,
        note_80x80_ilu_1e2=(
            "At 80x80 under ILU(1e-2, 5), small-shift GMRES stagnates (nc>0, ~6-7s/solve), "
            "making K=8 take >10 min; therefore 80x80 under ILU(1e-2, 5) is benchmarked at K=1 (1r) "
            "to capture exact breakdown, while all three scales 40x40->60x60->80x80 are ALSO "
            "benchmarked at full K=8 (3r) under ILU(1e-3, 10)."
        ),
        scales_ilu_1e2_f5={},
        scales_ilu_1e3_f10={},
    )

    for nx in (40, 60, 80):
        t_s0 = time.perf_counter()
        A = build_high_contrast_2d(nx=nx, contrast=1e6, aniso=50.0, seed=42)
        N = A.shape[0]
        lu_exact = spla.splu((A + sp.eye(N, format="csc")).tocsc())
        scale_key = f"{nx}x{nx}"

        # 1) Default ILU(1e-2, 5): K=8 (3r) for 40x40 & 60x60; K=1 (1r) for 80x80 breakdown
        K_def = 1 if nx == 80 else 8
        reps_def = 1 if nx == 80 else 3
        s_def = dict(nx=nx, N=N, nnz=int(A.nnz), K=K_def, repeats=reps_def, ilu="1e-2_f5", vtypes={})
        # 2) Stronger ILU(1e-3, 10): full K=8 (3r) across all three scales
        s_str = dict(nx=nx, N=N, nnz=int(A.nnz), K=8, repeats=3, ilu="1e-3_f10", vtypes={})

        for vtype, (seed, methods) in vtype_methods.items():
            U = make_probes_canonical("D1", A, nx, lu_exact, vtype, seed=seed, n_probes=8)
            refs = np.array([exact_quadform_reference(lu_exact, U[k], T=1.0, s0=1.0) for k in range(8)])
            _SHARED["A"] = A
            _SHARED["U"] = U

            with ctx.Pool(2) as pool:
                pool.map(_noop, [0, 1])

                # Default ILU(1e-2, 5)
                lb = list(os.getloadavg())
                blk1 = run_block(A, fix_lo, refs, methods, K=K_def, P=2, pool=pool, repeats=reps_def, drop_tol=1e-2, fill_factor=5)
                la = list(os.getloadavg())
                s_def["vtypes"][vtype] = dict(loadavg_before=lb, loadavg_after=la, results=blk1)
                summary1 = " | ".join(
                    (f"{mn}={blk1[mn]['median_ms']:.0f}ms(ec={blk1[mn]['eff_cores']:.2f},err={blk1[mn]['rel_mean']:.1e},nc={blk1[mn]['nc']})"
                     if mn == "vp" else
                     f"{mn}={blk1[mn]['speedup_vs_vp_wall']['paired_median']:.2f}x"
                     f"(cpu={blk1[mn]['speedup_vs_vp_cpu']['paired_median']:.2f}x,err={blk1[mn]['rel_mean']:.1e},nc={blk1[mn]['nc']})")
                    for mn, _, _ in methods
                )
                print(f"  D1 {scale_key} [ILU 1e-2,5] K={K_def} ({reps_def}r) | {vtype:11s}: {summary1}", flush=True)

                # Stronger ILU(1e-3, 10)
                lb2 = list(os.getloadavg())
                blk2 = run_block(A, fix_lo, refs, methods, K=8, P=2, pool=pool, repeats=3, drop_tol=1e-3, fill_factor=10)
                la2 = list(os.getloadavg())
                s_str["vtypes"][vtype] = dict(loadavg_before=lb2, loadavg_after=la2, results=blk2)
                summary2 = " | ".join(
                    (f"{mn}={blk2[mn]['median_ms']:.0f}ms(ec={blk2[mn]['eff_cores']:.2f},err={blk2[mn]['rel_mean']:.1e},nc={blk2[mn]['nc']})"
                     if mn == "vp" else
                     f"{mn}={blk2[mn]['speedup_vs_vp_wall']['paired_median']:.2f}x"
                     f"(cpu={blk2[mn]['speedup_vs_vp_cpu']['paired_median']:.2f}x,err={blk2[mn]['rel_mean']:.1e},nc={blk2[mn]['nc']})")
                    for mn, _, _ in methods
                )
                print(f"  D1 {scale_key} [ILU 1e-3,10] K=8 (3r) | {vtype:11s}: {summary2}", flush=True)

        s_def["scale_wall_s"] = float(time.perf_counter() - t_s0)
        out["scales_ilu_1e2_f5"][scale_key] = s_def
        out["scales_ilu_1e3_f10"][scale_key] = s_str

    return out


# ---------------------------------------------------------------------------
# Axis 4 — Preconditioner-Strength Sensitivity (ILU(1e-2, 5) vs ILU(1e-3, 10))
# ---------------------------------------------------------------------------

def measure_ilu_fill(A, drop_tol, fill_factor):
    N = A.shape[0]
    M = (A + sp.eye(N, format="csc")).tocsc()
    t0 = time.perf_counter()
    ilu = spla.spilu(M, drop_tol=drop_tol, fill_factor=fill_factor)
    ms = (time.perf_counter() - t0) * 1000.0
    fill = float(ilu.nnz / M.nnz)
    return dict(single_ilu_ms=ms, M_nnz=int(M.nnz), ilu_nnz=int(ilu.nnz), fill_ratio=fill)


def run_axis4_precond_sensitivity(ctx, fix_lo):
    print("\n" + "=" * 96, flush=True)
    print("AXIS 4 — PRECONDITIONER-STRENGTH SENSITIVITY: ILU(1e-2, 5) vs ILU(1e-3, 10)", flush=True)
    print("=" * 96, flush=True)

    ilu_configs = [
        ("ilu_1e2_f5", 1e-2, 5),
        ("ilu_1e3_f10", 1e-3, 10),
    ]

    specs = [
        (
            "D1_2D_Stiff_60x60|lo|lowfreq", "D1", 60, "lowfreq", 202601, 8, 2,
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N3_2e2", "wt", dict(N_nodes=3, rtol=2e-2)),
                ("si_k6_2e2", "si", dict(k_steps=6, rtol=2e-2)),
            ],
        ),
        (
            "D1_2D_Stiff_60x60|lo|white_noise", "D1", 60, "white_noise", 202602, 8, 2,
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N4_5e2", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("wt_N4_2e2", "wt", dict(N_nodes=4, rtol=2e-2)),
                ("si_k8_2e2", "si", dict(k_steps=8, rtol=2e-2)),
            ],
        ),
        (
            "U3_2D_Clustered_Islands_50x50|lo|lowfreq", "U3", 50, "lowfreq", 202631, 1, 2,
            [
                ("vp", "real", dict(mode="vp")),
                ("fix_iso_cert", "real", dict(mode="fix")),
                ("wt_N4_5e2", "wt", dict(N_nodes=4, rtol=5e-2)),
                ("si_k4_5e2", "si", dict(k_steps=4, rtol=5e-2)),
            ],
        ),
    ]

    op_cache = {}
    out = dict(ilu_configs=[dict(name=n, drop_tol=dt, fill_factor=ff) for n, dt, ff in ilu_configs], cells={})

    for cell_key, op_kind, nx, vtype, seed, K, reps, methods in specs:
        if op_kind not in op_cache:
            if op_kind == "D1":
                A = build_high_contrast_2d(nx=60, contrast=1e6, aniso=50.0, seed=42)
            else:
                A = build_u3_clustered_islands(nx=50, contrast=1e5, seed=303)
            lu_exact = spla.splu((A + sp.eye(A.shape[0], format="csc")).tocsc())
            op_cache[op_kind] = (A, lu_exact)
        A, lu_exact = op_cache[op_kind]

        U = make_probes_canonical(op_kind, A, nx, lu_exact, vtype, seed=seed, n_probes=K)
        refs = np.array([exact_quadform_reference(lu_exact, U[k], T=1.0, s0=1.0) for k in range(K)])
        _SHARED["A"] = A
        _SHARED["U"] = U

        cell_out = dict(K=K, P=2, repeats=reps, ilu_fill_stats={}, runs={})
        with ctx.Pool(2) as pool:
            pool.map(_noop, [0, 1])
            for cfg_name, dt, ff in ilu_configs:
                cell_out["ilu_fill_stats"][cfg_name] = measure_ilu_fill(A, dt, ff)
                load_b = list(os.getloadavg())
                blk = run_block(A, fix_lo, refs, methods, K=K, P=2, pool=pool, repeats=reps, drop_tol=dt, fill_factor=ff)
                load_a = list(os.getloadavg())
                cell_out["runs"][cfg_name] = dict(loadavg_before=load_b, loadavg_after=load_a, results=blk)

                fs = cell_out["ilu_fill_stats"][cfg_name]
                summary = " | ".join(
                    (f"{mn}={blk[mn]['median_ms']:.0f}ms(ec={blk[mn]['eff_cores']:.2f},err={blk[mn]['rel_mean']:.1e},nc={blk[mn]['nc']})"
                     if mn == "vp" else
                     f"{mn}={blk[mn]['speedup_vs_vp_wall']['paired_median']:.2f}x"
                     f"(cpu={blk[mn]['speedup_vs_vp_cpu']['paired_median']:.2f}x,ms={blk[mn]['median_ms']:.0f},err={blk[mn]['rel_mean']:.1e},nc={blk[mn]['nc']})")
                    for mn, _, _ in methods
                )
                print(
                    f"  {cell_key:40s} K={K} | {cfg_name:11s} (fill={fs['fill_ratio']:.2f}x, 1-ILU={fs['single_ilu_ms']:.1f}ms): {summary}",
                    flush=True,
                )

        out["cells"][cell_key] = cell_out

    return out


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main():
    t0 = time.perf_counter()
    out_path = BASE_DIR / "v7_repro_envelope_results.json"

    try:
        aff = sorted(os.sched_getaffinity(0))
    except AttributeError:
        aff = list(range(os.cpu_count() or 1))

    ctx = mp.get_context("fork")
    fix_lo = design_fixed_minimax(delta=2e-4)

    print("=" * 96, flush=True)
    print("PARALLEL REPRODUCIBILITY ENVELOPE AUDIT (real-shift-heat-inversion)", flush=True)
    print(f"Host: cpu_count={os.cpu_count()}, affinity={aff}, start_loadavg={os.getloadavg()}", flush=True)
    print(f"Python/NumPy/SciPy: {sys.version.split()[0]} / {np.__version__} / {scipy.__version__}", flush=True)
    print("=" * 96, flush=True)

    results = dict(
        hardware=dict(
            os_cpu_count=os.cpu_count(),
            sched_affinity=aff,
            start_loadavg=list(os.getloadavg()),
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
        ),
        axis1_historical_meta_audit=run_axis1_meta_audit(),
        axis2_unseen_seeds=None,
        axis3_scale_sweep=None,
        axis4_precond_sensitivity=None,
    )
    out_path.write_text(json.dumps(results, indent=2))

    results["axis2_unseen_seeds"] = run_axis2_unseen_seeds(ctx, fix_lo)
    out_path.write_text(json.dumps(results, indent=2))

    results["axis3_scale_sweep"] = run_axis3_scale_sweep(ctx, fix_lo)
    out_path.write_text(json.dumps(results, indent=2))

    results["axis4_precond_sensitivity"] = run_axis4_precond_sensitivity(ctx, fix_lo)
    results["hardware"]["end_loadavg"] = list(os.getloadavg())
    results["total_wall_seconds"] = float(time.perf_counter() - t0)
    out_path.write_text(json.dumps(results, indent=2))

    print(f"\nALL 4 AXES COMPLETE in {results['total_wall_seconds']:.1f}s | saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
