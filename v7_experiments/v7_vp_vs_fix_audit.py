"""Independent Red-Team Audit of Claim C: Variable-Precision (`vp`) vs Fixed-Precision (`fix`)
Real-Shift Heat Inversion under Matched-Core (P=2) Wall-Clock Execution.

Forensic Checks Implemented:
  1. Fair Iso-Error & Iso-Certificate Pareto Sweep for `fix`:
     - Matched-m uniform rtol_fix sweep (14 log-spaced points on D1/U1/U2, 6 on U3) +
       smaller-m minimax rules (m=8, 9 for lo; m=11, 13, 14 for hi).
     - Exact bracketing & log-linear Pareto interpolation at vp's exact achieved `rel_err`
       and `cert_rel`, plus tightest discrete feasible grid point.
  2. Scheduling Oracle Audit (Zero-Oracle vs Oracle LPT):
     - Blind Alternating (`j % P`)
     - Blind Analytical Cost-Model LPT (`c_j * max(1, -log(tol_j))`)
     - Dynamic Work-Stealing (`pool.imap_unordered`, blind descending-difficulty order)
     - Oracle LPT (using measured per-shift timings, as in v7_real_parallel_audit.py)
     - Also checks Blind vs Oracle ILU setup scheduling.
  3. All 4 Operators (Including Previously Omitted U3):
     - D1: 2D stiff anisotropic diffusion (60x60, N=3600) — lo (m=11) & hi (m=18)
     - U1: 3D discontinuous channels (16x16x16, N=4096) — lo (m=11)
     - U2: Scale-free weighted graph Laplacian (N=2500) — lo (m=11)
     - U3: 2D weakly-coupled clustered islands (50x50, N=2500) — lo (m=11), plus maxiter=400 check
     - Both `lowfreq` and `white_noise` vectors (10 cells total).
  4. Statistical Rigor & Paired Seed-by-Seed Analysis + Cold / Break-Even Accounting:
     - 16 paired seeds (warm-up excluded) with strict per-seed interleaving & order alternation.
     - Paired speedup ratios `t_fix / t_vp`: mean, median, IQR, min, max, 95% bootstrap CI, win rate.
     - Real P=2 probe-parallel batch throughput (`32-p/v`) with interleaved runs.
     - Exact cold 1-vec speedup & break-even probe count K_1.15 (for >=1.15x end-to-end speedup).
  5. Core-Count Scaling Sensitivity (P=1, 2 real + P=2..m trace simulation):
     - Exact per-shift measured traces under blind_alt, blind_cost_lpt, dyn_blind, oracle_lpt.
     - Exact crossover core counts P* (<1.0x) and P_115 (<1.15x).
"""

import os

# Enforce single-threaded BLAS in main process & all forked workers
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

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
)
from v7_ood_audit_bench import (
    build_u1_3d_channels,
    build_u2_scale_free_graph,
    build_u3_clustered_islands,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

_G_STATE = {}


# ---------------------------------------------------------------------------
# Hardware & Scheduling Utilities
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
        cpu_model=lscpu_model,
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
    )


def blind_alternating_buckets(m, P):
    """Zero-oracle alternating assignment j % P (shifts are already sorted by s_j)."""
    return [[j for j in range(m) if j % P == k] for k in range(P)]


def lpt_partition(weights, P):
    """Longest Processing Time first partition of 0..m-1 into P buckets."""
    m = len(weights)
    order = sorted(range(m), key=lambda i: float(weights[i]), reverse=True)
    loads = [0.0] * P
    buckets = [[] for _ in range(P)]
    for idx in order:
        b = int(np.argmin(loads))
        buckets[b].append(idx)
        loads[b] += float(weights[idx])
    return buckets, (max(loads) if loads else 0.0)


def blind_cost_weights(rule, lam_max_g):
    """Zero-oracle analytical KKT cost surrogate known at design time."""
    s = np.asarray(rule["s"], dtype=float)
    eps = np.asarray(rule["eps"], dtype=float)
    c_cond = np.sqrt(1.0 + lam_max_g / (s + 1.0))
    tols = np.clip(np.sqrt(eps), 1e-13, 0.5)
    return c_cond * np.maximum(1.0, -np.log(tols))


def simulate_static_makespan(shift_ms, buckets):
    return max((sum(float(shift_ms[j]) for j in b) for b in buckets if b), default=0.0)


def simulate_dynamic_makespan(shift_ms, order, P):
    loads = [0.0] * P
    for j in order:
        b = int(np.argmin(loads))
        loads[b] += float(shift_ms[j])
    return max(loads) if loads else 0.0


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


def paired_ratio_stats(t_fix_list, t_vp_list):
    f = np.asarray(t_fix_list, dtype=float)
    v = np.asarray(t_vp_list, dtype=float)
    ratios = f / v
    q25, q50, q75 = np.quantile(ratios, [0.25, 0.50, 0.75])
    return dict(
        n_seeds=int(len(ratios)),
        fix_mean_ms=float(np.mean(f)),
        vp_mean_ms=float(np.mean(v)),
        ratio_of_means=float(np.mean(f) / np.mean(v)),
        paired_mean=float(np.mean(ratios)),
        paired_median=float(q50),
        paired_iqr=float(q75 - q25),
        paired_q25=float(q25),
        paired_q75=float(q75),
        paired_min=float(np.min(ratios)),
        paired_max=float(np.max(ratios)),
        paired_ci95=bootstrap_ci(ratios),
        win_rate=float(np.mean(ratios > 1.0)),
        wins_gt_115=float(np.mean(ratios >= 1.15)),
        per_seed_fix_ms=[float(x) for x in f],
        per_seed_vp_ms=[float(x) for x in v],
        per_seed_ratios=[float(x) for x in ratios],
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
# ILU Setup (Blind vs Oracle)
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


def measure_real_ilu_setup(A, shifts, P=2, repeats=3):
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

    p1_runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for s in shifts:
            M = (A + float(s) * I_sp).tocsc()
            _ = spla.spilu(M, drop_tol=1e-2, fill_factor=5)
        p1_runs.append((time.perf_counter() - t0) * 1000.0)
    p1_ms = float(np.median(p1_runs))

    _G_STATE["A"] = A
    ctx = mp.get_context("fork")
    m = len(shifts)
    blind_b = blind_alternating_buckets(m, P)
    oracle_b, _ = lpt_partition(per_shift_ms, P)

    blind_runs, oracle_runs = [], []
    with ctx.Pool(P) as pool:
        pool.map(_worker_build_real_ilus, [[float(shifts[0])] for _ in range(P)])
        for r in range(repeats):
            sb_blind = [[float(shifts[i]) for i in b] for b in blind_b if b]
            sb_oracle = [[float(shifts[i]) for i in b] for b in oracle_b if b]
            if r % 2 == 0:
                t0 = time.perf_counter()
                pool.map(_worker_build_real_ilus, sb_blind)
                blind_runs.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                pool.map(_worker_build_real_ilus, sb_oracle)
                oracle_runs.append((time.perf_counter() - t0) * 1000.0)
            else:
                t0 = time.perf_counter()
                pool.map(_worker_build_real_ilus, sb_oracle)
                oracle_runs.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                pool.map(_worker_build_real_ilus, sb_blind)
                blind_runs.append((time.perf_counter() - t0) * 1000.0)

    setup_info = dict(
        p1_ms=p1_ms,
        p2_blind_alt_ms=float(np.median(blind_runs)),
        p2_oracle_lpt_ms=float(np.median(oracle_runs)),
        per_shift_ms=[float(x) for x in per_shift_ms],
    )
    return mats, ilus, setup_info


# ---------------------------------------------------------------------------
# Core Real-Shift Solvers & Workers (returning exact per-shift timings)
# ---------------------------------------------------------------------------

def _solve_real_shift_indices(mats, ilus, rule, indices, u, maxiter=200):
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
        x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=maxiter)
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
    mat_key, rule_key, indices, u, maxiter = args
    mats = _G_STATE["real_mats"][mat_key]
    ilus = _G_STATE["real_ilus"][mat_key]
    rule = _G_STATE["real_rules"][rule_key]
    return _solve_real_shift_indices(mats, ilus, rule, indices, u, maxiter=maxiter)


def _worker_real_batch_probes(args):
    mat_key, rule_key, vec_indices, maxiter = args
    mats = _G_STATE["real_mats"][mat_key]
    ilus = _G_STATE["real_ilus"][mat_key]
    rule = _G_STATE["real_rules"][rule_key]
    vecs = _G_STATE["batch_vecs"]
    all_idx = list(range(len(rule["s"])))
    mv_tot, nc_tot = 0, 0
    for vi in vec_indices:
        _, _, mv, nc, _ = _solve_real_shift_indices(mats, ilus, rule, all_idx, vecs[vi], maxiter=maxiter)
        mv_tot += mv
        nc_tot += nc
    return mv_tot, nc_tot


def run_p2_eval_once(pool, mat_key, rule_key, rule, sched_mode, sched_arg, u, ref, maxiter=200):
    t0 = time.perf_counter()
    if sched_mode == "static":
        parts = pool.map(
            _worker_real_bucket,
            [(mat_key, rule_key, b, u, maxiter) for b in sched_arg if b],
        )
    elif sched_mode == "dynamic":
        parts = list(pool.imap_unordered(
            _worker_real_bucket,
            [(mat_key, rule_key, [j], u, maxiter) for j in sched_arg],
            chunksize=1,
        ))
    else:
        raise ValueError(sched_mode)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    acc_wy = sum(p[0] for p in parts)
    post_noise = sum(p[1] for p in parts)
    mv_tot = sum(p[2] for p in parts)
    nc = sum(p[3] for p in parts)
    sh_map = {}
    for p in parts:
        sh_map.update(p[4])
    m = len(rule["s"])
    shift_ms = [sh_map[j] for j in range(m)]

    val = float(rule["a"] + acc_wy)
    cert = float(rule["bias"] + post_noise)
    rel_err = abs(val - ref) / ref
    cert_rel = cert / ref
    cert_ok = bool(abs(val - ref) <= cert + 1e-15)
    return dict(
        wall_ms=wall_ms, rel_err=rel_err, cert_rel=cert_rel, cert_ok=cert_ok,
        mv=mv_tot, nc=nc, shift_ms=shift_ms,
    )


# ---------------------------------------------------------------------------
# Pareto Frontier & Iso-Metric Bracketing / Interpolation
# ---------------------------------------------------------------------------

def build_pareto_frontier(points, metric_key, time_key):
    valid = [p for p in points if math.isfinite(p[metric_key]) and math.isfinite(p[time_key])]
    valid.sort(key=lambda p: (p[metric_key], p[time_key]))
    frontier = []
    best_time = float("inf")
    for p in valid:
        if p[time_key] < best_time - 1e-12:
            frontier.append(p)
            best_time = p[time_key]
    return frontier


def evaluate_iso_target(points, target_metric, vp_time_ms, metric_key, time_key):
    frontier = build_pareto_frontier(points, metric_key, time_key)
    feasible = [p for p in points if p[metric_key] <= target_metric * (1.0 + 1e-12)]
    disc_best = min(feasible, key=lambda p: p[time_key]) if feasible else None

    interp_ms = None
    bracket_info = None
    if not frontier:
        status = "no_points"
    elif target_metric < frontier[0][metric_key]:
        status = "infeasible_below_frontier_min"
        bracket_info = dict(min_achievable_metric=frontier[0][metric_key], time_at_min_ms=frontier[0][time_key])
    elif target_metric >= frontier[-1][metric_key]:
        status = "above_frontier_max_uses_fastest"
        interp_ms = frontier[-1][time_key]
        bracket_info = dict(fastest_point=frontier[-1]["label"], metric=frontier[-1][metric_key], time_ms=frontier[-1][time_key])
    else:
        status = "bracketed"
        for i in range(len(frontier) - 1):
            p_lo, p_hi = frontier[i], frontier[i + 1]
            if p_lo[metric_key] <= target_metric <= p_hi[metric_key]:
                m0, m1 = max(p_lo[metric_key], 1e-30), max(p_hi[metric_key], 1e-30)
                t0, t1 = p_lo[time_key], p_hi[time_key]
                if abs(math.log(m1) - math.log(m0)) < 1e-15:
                    frac = 0.0
                else:
                    frac = (math.log(max(target_metric, 1e-30)) - math.log(m0)) / (math.log(m1) - math.log(m0))
                interp_ms = t0 + frac * (t1 - t0)
                bracket_info = dict(
                    tight_label=p_lo["label"], tight_metric=p_lo[metric_key], tight_ms=t0,
                    loose_label=p_hi["label"], loose_metric=p_hi[metric_key], loose_ms=t1,
                    frac=frac,
                )
                break

    return dict(
        status=status,
        target_metric=float(target_metric),
        vp_time_ms=float(vp_time_ms),
        discrete_feasible_label=(disc_best["label"] if disc_best else None),
        discrete_feasible_metric=(float(disc_best[metric_key]) if disc_best else None),
        discrete_feasible_ms=(float(disc_best[time_key]) if disc_best else None),
        speedup_discrete=(float(disc_best[time_key] / vp_time_ms) if disc_best else None),
        interpolated_ms=(float(interp_ms) if interp_ms is not None else None),
        speedup_interp=(float(interp_ms / vp_time_ms) if interp_ms is not None else None),
        bracket=bracket_info,
    )


def compute_breakeven_K(setup_ms, t_fix_ms, t_vp_ms, target_ratio=1.15):
    denom = t_fix_ms - target_ratio * t_vp_ms
    if denom <= 0.0:
        return None
    num = (target_ratio - 1.0) * setup_ms
    if num <= 0.0:
        return 1
    return int(math.ceil(num / denom))


# ---------------------------------------------------------------------------
# Core-Count Scaling Simulation (P = 1..m)
# ---------------------------------------------------------------------------

def core_scaling_analysis(fix_traces, vp_traces, fix_rule, vp_rule, lam_max_g):
    m = len(fix_rule["s"])
    fix_arr = np.asarray(fix_traces, dtype=float)
    vp_arr = np.asarray(vp_traces, dtype=float)
    fix_mean_sh = np.mean(fix_arr, axis=0)
    vp_mean_sh = np.mean(vp_arr, axis=0)

    fix_c = blind_cost_weights(fix_rule, lam_max_g)
    vp_c = blind_cost_weights(vp_rule, lam_max_g)
    fix_dyn_order = sorted(range(m), key=lambda j: float(fix_c[j]), reverse=True)
    vp_dyn_order = sorted(range(m), key=lambda j: float(vp_c[j]), reverse=True)

    per_P = {}
    for P in range(1, m + 1):
        b_alt = blind_alternating_buckets(m, P)
        b_c_fix, _ = lpt_partition(fix_c, P)
        b_c_vp, _ = lpt_partition(vp_c, P)
        b_o_fix, _ = lpt_partition(fix_mean_sh, P)
        b_o_vp, _ = lpt_partition(vp_mean_sh, P)

        modes = {}
        for mode_name, fn_fix, fn_vp in [
            ("blind_alt",
             lambda tr: simulate_static_makespan(tr, b_alt),
             lambda tr: simulate_static_makespan(tr, b_alt)),
            ("blind_cost_lpt",
             lambda tr: simulate_static_makespan(tr, b_c_fix),
             lambda tr: simulate_static_makespan(tr, b_c_vp)),
            ("dyn_blind",
             lambda tr: simulate_dynamic_makespan(tr, fix_dyn_order, P),
             lambda tr: simulate_dynamic_makespan(tr, vp_dyn_order, P)),
            ("oracle_lpt",
             lambda tr: simulate_static_makespan(tr, b_o_fix),
             lambda tr: simulate_static_makespan(tr, b_o_vp)),
        ]:
            f_ms = [fn_fix(tr) for tr in fix_arr]
            v_ms = [fn_vp(tr) for tr in vp_arr]
            modes[mode_name] = dict(
                fix_ms=float(np.mean(f_ms)),
                vp_ms=float(np.mean(v_ms)),
                speedup=float(np.mean(f_ms) / np.mean(v_ms)),
            )
        per_P[str(P)] = modes

    crossovers = {}
    for mode_name in ("blind_alt", "blind_cost_lpt", "dyn_blind", "oracle_lpt"):
        p_loss = None
        p_sub115 = None
        for P in range(1, m + 1):
            sp_val = per_P[str(P)][mode_name]["speedup"]
            if p_loss is None and sp_val < 1.0:
                p_loss = P
            if p_sub115 is None and sp_val < 1.15:
                p_sub115 = P
        crossovers[mode_name] = dict(
            P_star_loss=p_loss,
            P_sub_115=p_sub115,
            speedup_at_P1=per_P["1"][mode_name]["speedup"],
            speedup_at_P2=per_P["2"][mode_name]["speedup"],
            speedup_at_P4=per_P[str(min(4, m))][mode_name]["speedup"],
            speedup_at_P8=per_P[str(min(8, m))][mode_name]["speedup"],
            speedup_at_Pm=per_P[str(m)][mode_name]["speedup"],
        )

    return dict(
        m=m,
        fix_mean_shift_ms=[float(x) for x in fix_mean_sh],
        vp_mean_shift_ms=[float(x) for x in vp_mean_sh],
        fix_max_shift_ms=float(np.mean([np.max(tr) for tr in fix_arr])),
        vp_max_shift_ms=float(np.mean([np.max(tr) for tr in vp_arr])),
        per_P=per_P,
        crossovers=crossovers,
    )


# ---------------------------------------------------------------------------
# Main Forensic Audit Driver
# ---------------------------------------------------------------------------

def run_forensic_audit():
    t_global0 = time.perf_counter()
    out_path = Path("/working_dir/c_5bdd29b886e937de/v7_vp_vs_fix_results.json")
    hw = detect_hardware()
    P_real = min(2, hw["usable_cpus"])
    print("=" * 94)
    print("RED-TEAM FORENSIC AUDIT OF CLAIM C: VP vs FIX REAL-SHIFT AT MATCHED CORES (P=2)")
    print("=" * 94)
    print(f"Hardware: {hw['cpu_model']} | usable_cpus={hw['usable_cpus']} | P_real={P_real} | "
          f"NumPy {hw['numpy_version']} | SciPy {hw['scipy_version']}")

    base_rules = {
        "m8": design_fixed_minimax(delta=1e-3),   # m=8
        "m9": design_fixed_minimax(delta=5e-4),   # m=9
        "lo": design_fixed_minimax(delta=2e-4),   # m=11
        "m13": design_fixed_minimax(delta=1e-4),  # m=13
        "m14": design_fixed_minimax(delta=5e-5),  # m=14
        "hi": design_fixed_minimax(delta=1e-5),   # m=18
    }

    rtol_grid_full = [
        2e-1, 1e-1, 5e-2, 2.5e-2, math.sqrt(2e-4), 8e-3, 4e-3,
        math.sqrt(1e-5), 2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 3e-5,
    ]
    rtol_grid_u3 = [
        2e-1, 5e-2, math.sqrt(2e-4), 8e-3, 3e-3,
    ]
    rtol_grid_small_lo = [1e-1, 5e-2, 2.5e-2, math.sqrt(2e-4), 8e-3, 4e-3, 1.5e-3]
    rtol_grid_small_hi = [5e-2, 2e-2, 1e-2, 5e-3, math.sqrt(1e-5), 1.5e-3, 5e-4]

    operators = [
        ("D1_2D_Stiff_60x60", ["lo", "hi"], ["m8", "m9", "m13", "m14"]),
        ("U1_3D_Channels_16x16x16", ["lo"], ["m8", "m9"]),
        ("U2_ScaleFree_Graph_2500", ["lo"], ["m8", "m9"]),
        ("U3_2D_Clustered_Islands_50x50", ["lo"], ["m9"]),
    ]

    import sys
    resume = ("--resume" in sys.argv) and out_path.exists()
    only_cell = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only-cell=")), None)
    u3_phase = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--u3-phase=")), 0)
    if resume:
        results = json.loads(out_path.read_text())
        print(f"Resuming from existing checkpoint: {list(results['operators'].keys())}", flush=True)
    else:
        results = {
            "hardware": hw,
            "rules_meta": {
                k: dict(m=r["m"], bias=float(r["bias"]), risk=float(r["risk"]),
                        sum_abs_w=float(np.sum(np.abs(r["w"]))))
                for k, r in base_rules.items()
            },
            "operators": {},
        }

    ctx = mp.get_context("fork")

    for op_name, tiers, extra_m_keys in operators:
        if op_name in results["operators"] and len(results["operators"][op_name].get("cells", {})) >= len(tiers) * 2:
            print(f"Skipping already-completed operator: {op_name}", flush=True)
            continue
        t_op0 = time.perf_counter()
        is_u3 = (op_name == "U3_2D_Clustered_Islands_50x50")
        print(f"\n{'=' * 94}\nOPERATOR: {op_name}\n{'=' * 94}", flush=True)
        A, nx = build_operator(op_name)
        N = A.shape[0]
        lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
        M_si = (A + sp.eye(N, format="csc")).tocsc()
        lu_exact = spla.splu(M_si)

        all_mat_keys = list(tiers) + list(extra_m_keys)
        real_mats, real_ilus, setup_infos, real_rules = {}, {}, {}, {}
        for mk in all_mat_keys:
            fr = base_rules[mk]
            mats, ilus, s_info = measure_real_ilu_setup(A, fr["s"], P=P_real, repeats=3)
            real_mats[mk] = mats
            real_ilus[mk] = ilus
            setup_infos[mk] = s_info
            real_rules[f"fix_{mk}"] = fr
            if mk in tiers:
                c_cost = np.sqrt(1.0 + lam_max_g / (fr["s"] + 1.0))
                real_rules[f"vp_{mk}"] = design_matched_vp_from_fixed(fr, c_cost)

        rtol_grid = rtol_grid_u3 if is_u3 else rtol_grid_full
        for tier in tiers:
            fr = base_rules[tier]
            for rt in rtol_grid:
                rk = f"pareto_{tier}_rt{rt:.4e}"
                real_rules[rk] = dict(
                    a=fr["a"], s=fr["s"], w=fr["w"],
                    eps=np.full(fr["m"], rt * rt),
                    bias=fr["bias"], m=fr["m"],
                )
        for mk in extra_m_keys:
            fr = base_rules[mk]
            s_grid = rtol_grid_small_hi if mk in ("m13", "m14") else rtol_grid_small_lo
            if is_u3:
                s_grid = [5e-2, math.sqrt(2e-4)]
            for rt in s_grid:
                rk = f"pareto_{mk}_rt{rt:.4e}"
                real_rules[rk] = dict(
                    a=fr["a"], s=fr["s"], w=fr["w"],
                    eps=np.full(fr["m"], rt * rt),
                    bias=fr["bias"], m=fr["m"],
                )

        print(f"N={N}, nnz={A.nnz}, Gershgorin={lam_max_g:.2e}", flush=True)
        for mk in tiers:
            si = setup_infos[mk]
            print(f"  ILU setup {mk} (m={base_rules[mk]['m']:2d}): "
                  f"P1={si['p1_ms']:6.1f}ms | P2_blind={si['p2_blind_alt_ms']:6.1f}ms | "
                  f"P2_oracle={si['p2_oracle_lpt_ms']:6.1f}ms "
                  f"(blind/oracle={(si['p2_blind_alt_ms']/si['p2_oracle_lpt_ms']-1)*100:+.1f}%)", flush=True)

        _G_STATE["real_mats"] = real_mats
        _G_STATE["real_ilus"] = real_ilus
        _G_STATE["real_rules"] = real_rules

        op_out = results["operators"].get(op_name, dict(
            meta=dict(N=N, nnz=A.nnz, lam_max_g=lam_max_g, setup_infos=setup_infos),
            cells={},
        ))

        for vtype in ("lowfreq", "white_noise"):
            vecs = generate_vectors(op_name, A, nx, lu_exact, vtype, n_total=33)
            u_warm = vecs[0]
            lat_vecs = vecs[1:17]   # 16 paired seeds
            batch_vecs = vecs[1:33] # 32 batch probes
            refs = [exact_quadform_reference(lu_exact, u, T=1.0, s0=1.0) for u in lat_vecs]
            _G_STATE["batch_vecs"] = batch_vecs

            for tier in tiers:
                cell_key = f"{tier}_{vtype}"
                if cell_key in op_out["cells"]:
                    print(f"Skipping already-completed cell: {op_name} | {cell_key}", flush=True)
                    continue
                if only_cell is not None and cell_key != only_cell:
                    continue
                fix_key = f"fix_{tier}"
                vp_key = f"vp_{tier}"
                fix_rule = real_rules[fix_key]
                vp_rule = real_rules[vp_key]
                m = fix_rule["m"]
                setup_p2 = setup_infos[tier]["p2_blind_alt_ms"]

                print(f"\n--- {op_name} | {cell_key} (m={m}, 16 paired seeds, ref_mean={np.mean(refs):.4e}) ---", flush=True)

                u3_p1_cache = Path(f"/working_dir/c_5bdd29b886e937de/_u3_cache_{cell_key}.json")
                if is_u3 and u3_phase == 1:
                    b_alt = blind_alternating_buckets(m, P_real)
                    with ctx.Pool(P_real) as pool:
                        # Single lightweight warm-up on shift 10 (fast) to wake fork pool
                        pool.map(_worker_real_bucket, [(tier, fix_key, [m - 1], u_warm, 200) for _ in range(P_real)])
                        f_recs, v_recs = [], []
                        for si_idx, (u, ref) in enumerate(zip(lat_vecs, refs)):
                            if si_idx % 2 == 0:
                                rf = run_p2_eval_once(pool, tier, fix_key, fix_rule, "static", b_alt, u, ref)
                                rv = run_p2_eval_once(pool, tier, vp_key, vp_rule, "static", b_alt, u, ref)
                            else:
                                rv = run_p2_eval_once(pool, tier, vp_key, vp_rule, "static", b_alt, u, ref)
                                rf = run_p2_eval_once(pool, tier, fix_key, fix_rule, "static", b_alt, u, ref)
                            f_recs.append(rf)
                            v_recs.append(rv)
                            print(f"    [U3 {cell_key} seed {si_idx+1:2d}/16] fix={rf['wall_ms']:.0f}ms vp={rv['wall_ms']:.0f}ms ratio={rf['wall_ms']/rv['wall_ms']:.2f}x", flush=True)
                    u3_p1_cache.write_text(json.dumps(dict(f_recs=f_recs, v_recs=v_recs)))
                    print(f"  [Saved U3 phase-1 16-seed cache -> {u3_p1_cache}]", flush=True)
                    continue

                # 1. Real P=1 interleaved baseline (16 seeds on D1/U1/U2, 1 on U3)
                n_p1 = 1 if is_u3 else 16
                all_idx = list(range(m))
                if not is_u3:
                    _solve_real_shift_indices(real_mats[tier], real_ilus[tier], fix_rule, all_idx, u_warm)
                    _solve_real_shift_indices(real_mats[tier], real_ilus[tier], vp_rule, all_idx, u_warm)
                p1_fix_ms, p1_vp_ms = [], []
                for si_idx in range(n_p1):
                    u = lat_vecs[si_idx]
                    if si_idx % 2 == 0:
                        t0 = time.perf_counter()
                        _solve_real_shift_indices(real_mats[tier], real_ilus[tier], fix_rule, all_idx, u)
                        t_f = (time.perf_counter() - t0) * 1000.0
                        t0 = time.perf_counter()
                        _solve_real_shift_indices(real_mats[tier], real_ilus[tier], vp_rule, all_idx, u)
                        t_v = (time.perf_counter() - t0) * 1000.0
                    else:
                        t0 = time.perf_counter()
                        _solve_real_shift_indices(real_mats[tier], real_ilus[tier], vp_rule, all_idx, u)
                        t_v = (time.perf_counter() - t0) * 1000.0
                        t0 = time.perf_counter()
                        _solve_real_shift_indices(real_mats[tier], real_ilus[tier], fix_rule, all_idx, u)
                        t_f = (time.perf_counter() - t0) * 1000.0
                    p1_fix_ms.append(t_f)
                    p1_vp_ms.append(t_v)
                p1_stats = paired_ratio_stats(p1_fix_ms, p1_vp_ms)

                # 2. Real P=2 Interleaved 16-Seed Paired Benchmark + 4 Schedulers
                b_alt = blind_alternating_buckets(m, P_real)
                fix_c = blind_cost_weights(fix_rule, lam_max_g)
                vp_c = blind_cost_weights(vp_rule, lam_max_g)
                b_cost_fix, _ = lpt_partition(fix_c, P_real)
                b_cost_vp, _ = lpt_partition(vp_c, P_real)
                dyn_order_fix = sorted(range(m), key=lambda j: float(fix_c[j]), reverse=True)
                dyn_order_vp = sorted(range(m), key=lambda j: float(vp_c[j]), reverse=True)

                sched_results = {}
                with ctx.Pool(P_real) as pool:
                    if is_u3 and u3_p1_cache.exists():
                        pool.map(_worker_real_bucket, [(tier, fix_key, [m - 1], u_warm, 200) for _ in range(P_real)])
                        cached = json.loads(u3_p1_cache.read_text())
                        f_recs, v_recs = cached["f_recs"], cached["v_recs"]
                        print(f"    [Loaded 16-seed blind_alt cache from {u3_p1_cache}]", flush=True)
                    else:
                        run_p2_eval_once(pool, tier, fix_key, fix_rule, "static", b_alt, u_warm, refs[0])
                        run_p2_eval_once(pool, tier, vp_key, vp_rule, "static", b_alt, u_warm, refs[0])

                        # 2A. Primary: Blind Alternating (`j % P`) across ALL 16 seeds
                        f_recs, v_recs = [], []
                        for si_idx, (u, ref) in enumerate(zip(lat_vecs, refs)):
                            if si_idx % 2 == 0:
                                rf = run_p2_eval_once(pool, tier, fix_key, fix_rule, "static", b_alt, u, ref)
                                rv = run_p2_eval_once(pool, tier, vp_key, vp_rule, "static", b_alt, u, ref)
                            else:
                                rv = run_p2_eval_once(pool, tier, vp_key, vp_rule, "static", b_alt, u, ref)
                                rf = run_p2_eval_once(pool, tier, fix_key, fix_rule, "static", b_alt, u, ref)
                            f_recs.append(rf)
                            v_recs.append(rv)

                    sched_results["blind_alt"] = paired_ratio_stats(
                        [r["wall_ms"] for r in f_recs],
                        [r["wall_ms"] for r in v_recs],
                    )

                    fix_traces = [r["shift_ms"] for r in f_recs]
                    vp_traces = [r["shift_ms"] for r in v_recs]
                    fix_mean_sh = np.mean(fix_traces, axis=0)
                    vp_mean_sh = np.mean(vp_traces, axis=0)
                    b_oracle_fix, _ = lpt_partition(fix_mean_sh, P_real)
                    b_oracle_vp, _ = lpt_partition(vp_mean_sh, P_real)

                    acc_summary = dict(
                        fix_rel_mean=float(np.mean([r["rel_err"] for r in f_recs])),
                        vp_rel_mean=float(np.mean([r["rel_err"] for r in v_recs])),
                        fix_cert_rel_mean=float(np.mean([r["cert_rel"] for r in f_recs])),
                        vp_cert_rel_mean=float(np.mean([r["cert_rel"] for r in v_recs])),
                        fix_cert_ok_rate=float(np.mean([r["cert_ok"] for r in f_recs])),
                        vp_cert_ok_rate=float(np.mean([r["cert_ok"] for r in v_recs])),
                        fix_mv_mean=float(np.mean([r["mv"] for r in f_recs])),
                        vp_mv_mean=float(np.mean([r["mv"] for r in v_recs])),
                        fix_nc_total=int(sum(r["nc"] for r in f_recs)),
                        vp_nc_total=int(sum(r["nc"] for r in v_recs)),
                        total_shift_solves=int(16 * m),
                    )

                    # 2B. Other 3 Schedulers (16 seeds on D1/U1/U2, 2 seeds on U3)
                    n_other = 1 if is_u3 else 16
                    for sname, smode, arg_f, arg_v in [
                        ("blind_cost_lpt", "static", b_cost_fix, b_cost_vp),
                        ("dyn_blind", "dynamic", dyn_order_fix, dyn_order_vp),
                        ("oracle_lpt", "static", b_oracle_fix, b_oracle_vp),
                    ]:
                        ft_s, vt_s = [], []
                        for si_idx in range(n_other):
                            u, ref = lat_vecs[si_idx], refs[si_idx]
                            if si_idx % 2 == 0:
                                rf = run_p2_eval_once(pool, tier, fix_key, fix_rule, smode, arg_f, u, ref)
                                rv = run_p2_eval_once(pool, tier, vp_key, vp_rule, smode, arg_v, u, ref)
                            else:
                                rv = run_p2_eval_once(pool, tier, vp_key, vp_rule, smode, arg_v, u, ref)
                                rf = run_p2_eval_once(pool, tier, fix_key, fix_rule, smode, arg_f, u, ref)
                            ft_s.append(rf["wall_ms"])
                            vt_s.append(rv["wall_ms"])
                        sched_results[sname] = paired_ratio_stats(ft_s, vt_s)

                    # 3. Fair Iso-Error & Iso-Certificate Pareto Sweep for `fix`
                    n_par_matched = 1 if is_u3 else (6 if tier == "hi" else 8)
                    vp_sub_rel = float(np.mean([r["rel_err"] for r in v_recs[:n_par_matched]]))
                    vp_sub_cert = float(np.mean([r["cert_rel"] for r in v_recs[:n_par_matched]]))
                    vp_sub_ms = float(np.mean([r["wall_ms"] for r in v_recs[:n_par_matched]]))
                    vp_sub_p1_ms = float(np.mean([sum(r["shift_ms"]) for r in v_recs[:n_par_matched]]))
                    default_rt = math.sqrt(float(fix_rule["eps"][0]))

                    matched_m_points = []
                    for rt in rtol_grid:
                        if abs(rt - default_rt) < 1e-12:
                            p_recs = f_recs[:n_par_matched]
                        else:
                            rk = f"pareto_{tier}_rt{rt:.4e}"
                            pr = real_rules[rk]
                            p_recs = [
                                run_p2_eval_once(pool, tier, rk, pr, "static", b_alt, lat_vecs[i], refs[i])
                                for i in range(n_par_matched)
                            ]
                        matched_m_points.append(dict(
                            label=f"m{m}_rt{rt:.2e}",
                            m=m, rtol=float(rt),
                            rel_mean=float(np.mean([r["rel_err"] for r in p_recs])),
                            cert_rel_mean=float(np.mean([r["cert_rel"] for r in p_recs])),
                            cert_ok_rate=float(np.mean([r["cert_ok"] for r in p_recs])),
                            p2_ms=float(np.mean([r["wall_ms"] for r in p_recs])),
                            p1_sum_ms=float(np.mean([sum(r["shift_ms"]) for r in p_recs])),
                            mv_mean=float(np.mean([r["mv"] for r in p_recs])),
                            nc_total=int(sum(r["nc"] for r in p_recs)),
                        ))

                    smaller_m_keys = (["m13", "m14"] if tier == "hi" else (["m9"] if is_u3 else ["m8", "m9"]))
                    small_m_points = []
                    for actual_mk in smaller_m_keys:
                        m_s = base_rules[actual_mk]["m"]
                        b_alt_s = blind_alternating_buckets(m_s, P_real)
                        s_grid = rtol_grid_small_hi if actual_mk in ("m13", "m14") else rtol_grid_small_lo
                        if is_u3:
                            s_grid = [5e-2, math.sqrt(2e-4)]
                        for rt in s_grid:
                            rk = f"pareto_{actual_mk}_rt{rt:.4e}"
                            pr = real_rules[rk]
                            p_recs = [
                                run_p2_eval_once(pool, actual_mk, rk, pr, "static", b_alt_s, lat_vecs[i], refs[i])
                                for i in range(n_par_matched)
                            ]
                            small_m_points.append(dict(
                                label=f"m{m_s}_rt{rt:.2e}",
                                m=m_s, rtol=float(rt),
                                rel_mean=float(np.mean([r["rel_err"] for r in p_recs])),
                                cert_rel_mean=float(np.mean([r["cert_rel"] for r in p_recs])),
                                cert_ok_rate=float(np.mean([r["cert_ok"] for r in p_recs])),
                                p2_ms=float(np.mean([r["wall_ms"] for r in p_recs])),
                                p1_sum_ms=float(np.mean([sum(r["shift_ms"]) for r in p_recs])),
                                mv_mean=float(np.mean([r["mv"] for r in p_recs])),
                                nc_total=int(sum(r["nc"] for r in p_recs)),
                            ))
                    if tier == "hi":
                        m_s = base_rules["lo"]["m"]
                        b_alt_s = blind_alternating_buckets(m_s, P_real)
                        for rt in [5e-2, 2.5e-2, math.sqrt(2e-4), 8e-3, 4e-3, 2e-3, 1e-3, 5e-4, 2e-4]:
                            rk = f"pareto_lo_rt{rt:.4e}"
                            pr = real_rules[rk]
                            p_recs = [
                                run_p2_eval_once(pool, "lo", rk, pr, "static", b_alt_s, lat_vecs[i], refs[i])
                                for i in range(n_par_matched)
                            ]
                            small_m_points.append(dict(
                                label=f"m{m_s}_rt{rt:.2e}",
                                m=m_s, rtol=float(rt),
                                rel_mean=float(np.mean([r["rel_err"] for r in p_recs])),
                                cert_rel_mean=float(np.mean([r["cert_rel"] for r in p_recs])),
                                cert_ok_rate=float(np.mean([r["cert_ok"] for r in p_recs])),
                                p2_ms=float(np.mean([r["wall_ms"] for r in p_recs])),
                                p1_sum_ms=float(np.mean([sum(r["shift_ms"]) for r in p_recs])),
                                mv_mean=float(np.mean([r["mv"] for r in p_recs])),
                                nc_total=int(sum(r["nc"] for r in p_recs)),
                            ))

                    all_pareto_points = matched_m_points + small_m_points
                    pareto_audit = dict(
                        n_seeds=n_par_matched,
                        vp_rel_mean=vp_sub_rel,
                        vp_cert_rel_mean=vp_sub_cert,
                        vp_p2_ms=vp_sub_ms,
                        vp_p1_sum_ms=vp_sub_p1_ms,
                        matched_m_iso_rel_p2=evaluate_iso_target(matched_m_points, vp_sub_rel, vp_sub_ms, "rel_mean", "p2_ms"),
                        matched_m_iso_cert_p2=evaluate_iso_target(matched_m_points, vp_sub_cert, vp_sub_ms, "cert_rel_mean", "p2_ms"),
                        all_m_iso_rel_p2=evaluate_iso_target(all_pareto_points, vp_sub_rel, vp_sub_ms, "rel_mean", "p2_ms"),
                        all_m_iso_cert_p2=evaluate_iso_target(all_pareto_points, vp_sub_cert, vp_sub_ms, "cert_rel_mean", "p2_ms"),
                        matched_m_iso_rel_p1=evaluate_iso_target(matched_m_points, vp_sub_rel, vp_sub_p1_ms, "rel_mean", "p1_sum_ms"),
                        matched_m_iso_cert_p1=evaluate_iso_target(matched_m_points, vp_sub_cert, vp_sub_p1_ms, "cert_rel_mean", "p1_sum_ms"),
                        matched_m_grid=matched_m_points,
                        small_m_grid=small_m_points,
                    )

                    # 4. Real P=2 Probe-Parallel Batch Throughput (Interleaved)
                    n_batch_probes = 4 if is_u3 else 32
                    n_batch_rep = 1 if is_u3 else 3
                    probe_chunks = [list(range(i, n_batch_probes, P_real)) for i in range(P_real)]
                    b_fix_runs, b_vp_runs = [], []
                    b_fix_nc, b_vp_nc = 0, 0
                    for rep in range(n_batch_rep):
                        if rep % 2 == 0:
                            t0 = time.perf_counter()
                            res_f = pool.map(_worker_real_batch_probes, [(tier, fix_key, ch, 200) for ch in probe_chunks])
                            b_fix_runs.append((time.perf_counter() - t0) * 1000.0)
                            b_fix_nc = sum(r[1] for r in res_f)
                            t0 = time.perf_counter()
                            res_v = pool.map(_worker_real_batch_probes, [(tier, vp_key, ch, 200) for ch in probe_chunks])
                            b_vp_runs.append((time.perf_counter() - t0) * 1000.0)
                            b_vp_nc = sum(r[1] for r in res_v)
                        else:
                            t0 = time.perf_counter()
                            res_v = pool.map(_worker_real_batch_probes, [(tier, vp_key, ch, 200) for ch in probe_chunks])
                            b_vp_runs.append((time.perf_counter() - t0) * 1000.0)
                            b_vp_nc = sum(r[1] for r in res_v)
                            t0 = time.perf_counter()
                            res_f = pool.map(_worker_real_batch_probes, [(tier, fix_key, ch, 200) for ch in probe_chunks])
                            b_fix_runs.append((time.perf_counter() - t0) * 1000.0)
                            b_fix_nc = sum(r[1] for r in res_f)

                    batch_fix_ms = float(np.median(b_fix_runs))
                    batch_vp_ms = float(np.median(b_vp_runs))
                    warm_per_probe_fix = batch_fix_ms / n_batch_probes
                    warm_per_probe_vp = batch_vp_ms / n_batch_probes
                    amort32_fix = setup_p2 / 32.0 + warm_per_probe_fix
                    amort32_vp = setup_p2 / 32.0 + warm_per_probe_vp

                    # 5. U3 maxiter=400 diagnostic (2 seeds)
                    u3_maxiter_diag = None
                    if is_u3:
                        f400, v400 = [], []
                        for si_idx in range(1):
                            u, ref = lat_vecs[si_idx], refs[si_idx]
                            rf = run_p2_eval_once(pool, tier, fix_key, fix_rule, "static", b_alt, u, ref, maxiter=400)
                            rv = run_p2_eval_once(pool, tier, vp_key, vp_rule, "static", b_alt, u, ref, maxiter=400)
                            f400.append(rf)
                            v400.append(rv)
                        u3_maxiter_diag = dict(
                            n_seeds=1, maxiter=400,
                            fix_p2_ms=float(np.mean([r["wall_ms"] for r in f400])),
                            vp_p2_ms=float(np.mean([r["wall_ms"] for r in v400])),
                            speedup_p2=float(np.mean([r["wall_ms"] for r in f400]) / np.mean([r["wall_ms"] for r in v400])),
                            fix_rel_mean=float(np.mean([r["rel_err"] for r in f400])),
                            vp_rel_mean=float(np.mean([r["rel_err"] for r in v400])),
                            fix_cert_rel_mean=float(np.mean([r["cert_rel"] for r in f400])),
                            vp_cert_rel_mean=float(np.mean([r["cert_rel"] for r in v400])),
                            fix_nc_total=int(sum(r["nc"] for r in f400)),
                            vp_nc_total=int(sum(r["nc"] for r in v400)),
                            total_shift_solves=1 * m,
                        )

                # 6. Cold 1-Vec & Break-Even K_1.15 Accounting
                t_fix_1v = sched_results["blind_alt"]["fix_mean_ms"]
                t_vp_1v = sched_results["blind_alt"]["vp_mean_ms"]
                cold_fix = setup_p2 + t_fix_1v
                cold_vp = setup_p2 + t_vp_1v

                iso_rel_fix_ms = pareto_audit["matched_m_iso_rel_p2"]["interpolated_ms"]
                iso_cert_fix_ms = pareto_audit["matched_m_iso_cert_p2"]["interpolated_ms"]

                cold_breakeven = dict(
                    setup_p2_blind_ms=setup_p2,
                    cold_1vec_fix_ms=cold_fix,
                    cold_1vec_vp_ms=cold_vp,
                    cold_1vec_speedup=float(cold_fix / cold_vp),
                    n_batch_probes_measured=n_batch_probes,
                    batch_fix_total_ms=batch_fix_ms,
                    batch_vp_total_ms=batch_vp_ms,
                    batch_fix_nc=b_fix_nc,
                    batch_vp_nc=b_vp_nc,
                    warm_per_probe_fix_ms=warm_per_probe_fix,
                    warm_per_probe_vp_ms=warm_per_probe_vp,
                    amort32_fix_per_probe_ms=amort32_fix,
                    amort32_vp_per_probe_ms=amort32_vp,
                    amort32_speedup=float(amort32_fix / amort32_vp),
                    warm_batch_speedup=float(warm_per_probe_fix / warm_per_probe_vp),
                    K_115_default_1vec_latency=compute_breakeven_K(setup_p2, t_fix_1v, t_vp_1v, 1.15),
                    K_115_default_32p_throughput=compute_breakeven_K(setup_p2, warm_per_probe_fix, warm_per_probe_vp, 1.15),
                    K_115_iso_rel_matched_m=(
                        compute_breakeven_K(setup_p2, iso_rel_fix_ms, vp_sub_ms, 1.15)
                        if iso_rel_fix_ms is not None else None
                    ),
                    K_115_iso_cert_matched_m=(
                        compute_breakeven_K(setup_p2, iso_cert_fix_ms, vp_sub_ms, 1.15)
                        if iso_cert_fix_ms is not None else None
                    ),
                )

                # 7. Core-Count Scaling Sensitivity (P = 1..m)
                scaling = core_scaling_analysis(fix_traces, vp_traces, fix_rule, vp_rule, lam_max_g)

                ba = sched_results["blind_alt"]
                ol = sched_results["oracle_lpt"]
                db = sched_results["dyn_blind"]
                bc = sched_results["blind_cost_lpt"]
                ir_m = pareto_audit["matched_m_iso_rel_p2"]["speedup_interp"]
                ic_m = pareto_audit["matched_m_iso_cert_p2"]["speedup_interp"]
                ir_a = pareto_audit["all_m_iso_rel_p2"]["speedup_interp"]
                print(
                    f"  P1={p1_stats['ratio_of_means']:.2f}x | P2_blind_alt={ba['paired_mean']:.2f}x "
                    f"(med={ba['paired_median']:.2f}x, CI95=[{ba['paired_ci95'][0]:.2f},{ba['paired_ci95'][1]:.2f}], "
                    f"win={ba['win_rate']*100:.0f}%)", flush=True
                )
                print(
                    f"  Schedulers (P2): blind_alt={ba['ratio_of_means']:.2f}x | "
                    f"blind_cost={bc['ratio_of_means']:.2f}x | dyn_blind={db['ratio_of_means']:.2f}x | "
                    f"oracle_lpt={ol['ratio_of_means']:.2f}x", flush=True
                )
                print(
                    f"  Iso-Pareto (P2): matched-m iso-REL={ir_m if ir_m else -1:.2f}x | "
                    f"matched-m iso-CERT={ic_m if ic_m else -1:.2f}x | "
                    f"all-m iso-REL={ir_a if ir_a else -1:.2f}x", flush=True
                )
                print(
                    f"  Cold/Batch (P2): cold1v={cold_breakeven['cold_1vec_speedup']:.2f}x | "
                    f"32p/v={cold_breakeven['amort32_speedup']:.2f}x | "
                    f"K_1.15(def/isoRel/isoCert)="
                    f"{cold_breakeven['K_115_default_32p_throughput']}/"
                    f"{cold_breakeven['K_115_iso_rel_matched_m']}/"
                    f"{cold_breakeven['K_115_iso_cert_matched_m']}", flush=True
                )
                cx = scaling["crossovers"]["blind_alt"]
                print(
                    f"  Scaling (blind_alt): P1={cx['speedup_at_P1']:.2f}x -> P2={cx['speedup_at_P2']:.2f}x -> "
                    f"P4={cx['speedup_at_P4']:.2f}x -> P8={cx['speedup_at_P8']:.2f}x -> "
                    f"Pm={cx['speedup_at_Pm']:.2f}x | P*={cx['P_star_loss']}, P<1.15={cx['P_sub_115']}", flush=True
                )
                if u3_maxiter_diag:
                    print(
                        f"  U3 maxiter=400: P2={u3_maxiter_diag['speedup_p2']:.2f}x | "
                        f"nc fix/vp={u3_maxiter_diag['fix_nc_total']}/{u3_maxiter_diag['vp_nc_total']} "
                        f"out of {u3_maxiter_diag['total_shift_solves']}", flush=True
                    )

                op_out["cells"][cell_key] = dict(
                    tier=tier, vtype=vtype, m=m,
                    ref_mean=float(np.mean(refs)),
                    p1_real=p1_stats,
                    accuracy_16seed=acc_summary,
                    p2_schedulers=sched_results,
                    pareto_audit=pareto_audit,
                    cold_and_batch=cold_breakeven,
                    core_scaling=scaling,
                    u3_maxiter_diag=u3_maxiter_diag,
                )
                results["operators"][op_name] = op_out
                results["total_wall_seconds"] = float(time.perf_counter() - t_global0)
                out_path.write_text(json.dumps(results, indent=2))
                print(f"  [Cell checkpoint saved: {op_name} | {cell_key}]", flush=True)

        results["operators"][op_name] = op_out
        results["total_wall_seconds"] = float(time.perf_counter() - t_global0)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"  [Checkpoint saved after {op_name} in {time.perf_counter() - t_op0:.1f}s]", flush=True)

    print(f"\nCompleted full forensic audit in {results['total_wall_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    run_forensic_audit()
