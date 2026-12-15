"""
Benchmark (v3) for 04_real-shift-heat-inversion:
  1. High-precision scalar minimax regression check at delta in {7.5e-4, 3e-6, 2e-8}
     verified on 20,001-point grid v in [-25, 10] + {-inf, +inf} vs repository lower bounds.
  2. v3 Auto Pareto Cost-Aware Rule (1D bisection on hard shift floor u_min) at relative
     error budgets {1.01x, 1.05x, 1.15x}, strictly compared against equal-cost Pareto rules
     and v2 manual penalty tiers (medium & strong over-regularization failure case).
  3. Large-scale 2D Dirichlet Laplacian benchmarks under forced OPENBLAS_NUM_THREADS=1 on:
       - 156x156 (N = 24,336, kappa ~ 1.00e4)
       - 256x256 (N = 65,536, kappa ~ 2.68e4)
     Strictly comparing 4 solvers (median wall-clock time):
       (a) Independent CG (v2 NumPy)
       (b) Independent CG (in-place BLAS, apples-to-apples fairness baseline)
       (c) v2 Shifted-CG (fancy-indexed NumPy)
       (d) v3 Vectorized Block-Matrix Active-Set Shifted-CG (F-contiguous BLAS + deflation)
     Across MatVec counts, real wall-clock time, active-set deflation stats, worst-case
     adversarial error, and spectrum-aligned Gaussian L2 RMSE.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.fft import dstn, idstn

from improved_algo import (
    cg_solve_blas,
    cg_solve_with_iters,
    evaluate_true_adversarial_error,
    make_validation_grid,
    shifted_cg_solve,
    shifted_cg_solve_v3,
    solve_auto_cost_aware_minimax,
    solve_cost_aware_minimax_lp,
    solve_stochastic_l2_weights,
)


def build_2d_elliptic_operator(nx=156, ny=156, scale=12.5):
    """
    2D Dirichlet Laplacian on an nx x ny grid scaled by `scale`.
    For nx = ny = 156, scale = 12.5: kappa = 9989.20 (~1.00e4).
    For nx = ny = 256, scale = 12.5: kappa = 26766.77 (~2.68e4).
    """
    ex = np.ones(nx)
    ey = np.ones(ny)
    Tx = sp.diags([-ex, 2.0 * ex, -ex], [-1, 0, 1], shape=(nx, nx), format="csr")
    Ty = sp.diags([-ey, 2.0 * ey, -ey], [-1, 0, 1], shape=(ny, ny), format="csr")
    A = scale * (
        sp.kron(sp.eye(ny, format="csr"), Tx, format="csr")
        + sp.kron(Ty, sp.eye(nx, format="csr"), format="csr")
    )
    kx = np.arange(1, nx + 1)
    ky = np.arange(1, ny + 1)
    lx = 4.0 * np.sin(kx * np.pi / (2.0 * (nx + 1))) ** 2
    ly = 4.0 * np.sin(ky * np.pi / (2.0 * (ny + 1))) ** 2
    eigs_2d = scale * (lx[None, :] + ly[:, None])
    return A.tocsr(), eigs_2d


def exact_readings_and_heat(u_hat_sq, eigs_2d, shifts):
    """Exact heat response u^T exp(-A) u and exact readings s_k u^T (A + s_k I)^{-1} u."""
    true_heat = float(np.sum(u_hat_sq * np.exp(-eigs_2d)))
    readings = np.array(
        [float(np.sum(u_hat_sq * (s / (s + eigs_2d)))) for s in shifts],
        dtype=np.float64,
    )
    return true_heat, readings


def evaluate_rule_on_spectra(
    shifts, a_mm, w_mm, a_l2, w_l2, a_ridge, w_ridge, delta_eval, eigs_2d, test_spectra, noise_draws
):
    """Evaluate exact adversarial error, analytical Gaussian RMSE, and MC RMSE."""
    sigma = float(delta_eval)
    out = {}

    def _eval_single(u_hat_sq):
        true_h, rds = exact_readings_and_heat(u_hat_sq, eigs_2d, shifts)
        adv_err, bias_mm, _ = evaluate_true_adversarial_error(
            rds, true_h, a_mm, w_mm, delta_eval
        )
        bias_l2 = (a_l2 + float(w_l2 @ rds)) - true_h
        bias_ridge = (a_ridge + float(w_ridge @ rds)) - true_h

        rmse_mm_exact = float(np.sqrt(bias_mm**2 + (sigma**2) * float(w_mm @ w_mm)))
        rmse_l2_exact = float(np.sqrt(bias_l2**2 + (sigma**2) * float(w_l2 @ w_l2)))
        rmse_ridge_exact = float(
            np.sqrt(bias_ridge**2 + (sigma**2) * float(w_ridge @ w_ridge))
        )

        noisy = rds[None, :] + noise_draws
        err_mm_mc = (a_mm + noisy @ w_mm) - true_h
        err_l2_mc = (a_l2 + noisy @ w_l2) - true_h
        rmse_mm_mc = float(np.sqrt(np.mean(err_mm_mc**2)))
        rmse_l2_mc = float(np.sqrt(np.mean(err_l2_mc**2)))

        return {
            "adv_err": adv_err,
            "bias_mm": bias_mm,
            "gauss_rmse_mm_exact": rmse_mm_exact,
            "gauss_rmse_l2_exact": rmse_l2_exact,
            "gauss_rmse_ridge_exact": rmse_ridge_exact,
            "gauss_rmse_mm_mc": rmse_mm_mc,
            "gauss_rmse_l2_mc": rmse_l2_mc,
        }

    for name in ("v_min", "smooth_Ainv_u", "mid_freq"):
        m_res = _eval_single(test_spectra[name]["u_hat_sq"])
        out[name] = {k: round(v, 8) for k, v in m_res.items()}

    rand_metrics = [_eval_single(uh2) for uh2 in test_spectra["random_20_u_hat_sq"]]
    out["random_20"] = {
        "adv_err_mean": round(float(np.mean([x["adv_err"] for x in rand_metrics])), 8),
        "adv_err_max": round(float(np.max([x["adv_err"] for x in rand_metrics])), 8),
        "gauss_rmse_mm_mean": round(
            float(np.mean([x["gauss_rmse_mm_exact"] for x in rand_metrics])), 8
        ),
        "gauss_rmse_l2_mean": round(
            float(np.mean([x["gauss_rmse_l2_exact"] for x in rand_metrics])), 8
        ),
        "gauss_rmse_ridge_mean": round(
            float(np.mean([x["gauss_rmse_ridge_exact"] for x in rand_metrics])), 8
        ),
        "gauss_rmse_mm_mc_mean": round(
            float(np.mean([x["gauss_rmse_mm_mc"] for x in rand_metrics])), 8
        ),
        "gauss_rmse_l2_mc_mean": round(
            float(np.mean([x["gauss_rmse_l2_mc"] for x in rand_metrics])), 8
        ),
    }

    e_flat = eigs_2d.ravel()
    g_e = np.exp(-e_flat)
    K_e = shifts[None, :] / (shifts[None, :] + e_flat[:, None])
    max_b_mm = float(np.max(np.abs(g_e - a_mm - K_e @ w_mm)))
    max_b_l2 = float(np.max(np.abs(g_e - a_l2 - K_e @ w_l2)))
    max_b_ridge = float(np.max(np.abs(g_e - a_ridge - K_e @ w_ridge)))

    full_adv = max_b_mm + delta_eval * float(np.sum(np.abs(w_mm)))
    full_rmse_mm = float(np.sqrt(max_b_mm**2 + (sigma**2) * float(w_mm @ w_mm)))
    full_rmse_l2 = float(np.sqrt(max_b_l2**2 + (sigma**2) * float(w_l2 @ w_l2)))
    full_rmse_ridge = float(
        np.sqrt(max_b_ridge**2 + (sigma**2) * float(w_ridge @ w_ridge))
    )

    assert full_rmse_l2 <= full_rmse_mm + 1e-12, (
        f"L2 worst RMSE ({full_rmse_l2}) exceeded Minimax RMSE ({full_rmse_mm})!"
    )

    out["full_spectrum_worst"] = {
        "adv_err": round(full_adv, 8),
        "max_bias_mm": round(max_b_mm, 8),
        "gauss_rmse_mm_exact": round(full_rmse_mm, 8),
        "gauss_rmse_l2_exact": round(full_rmse_l2, 8),
        "gauss_rmse_ridge_exact": round(full_rmse_ridge, 8),
        "l2_vs_mm_ratio": round(full_rmse_l2 / full_rmse_mm, 4),
    }
    return out


def _time_median(fn, n_reps=3):
    """Run `fn()` n_reps times and return (last_result, median_ms)."""
    times = []
    res = None
    for _ in range(n_reps):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return res, float(np.median(times))


def benchmark_grid(nx, rules_built, delta_eval, n_reps_rand=3, n_reps_smooth=2):
    """Run full multi-spectrum + 4-solver CG benchmark on an nx x nx 2D Laplacian."""
    print(f"\n=== Grid {nx}x{nx} (N={nx*nx}) Benchmark (OPENBLAS_NUM_THREADS=1) ===", flush=True)
    A, eigs_2d = build_2d_elliptic_operator(nx=nx, ny=nx, scale=12.5)
    n = A.shape[0]
    lam_min = float(np.min(eigs_2d))
    lam_max = float(np.max(eigs_2d))
    kappa = lam_max / lam_min
    lam_min_eigsh = float(spla.eigsh(A, k=1, which="SA", return_eigenvectors=False)[0])
    lam_max_eigsh = float(spla.eigsh(A, k=1, which="LA", return_eigenvectors=False)[0])
    print(
        f"  lam_min={lam_min:.6f} (eigsh={lam_min_eigsh:.6f}), "
        f"lam_max={lam_max:.6f} (eigsh={lam_max_eigsh:.6f}), kappa={kappa:.2f}",
        flush=True,
    )

    rng = np.random.default_rng(2026)

    hat_vmin = np.zeros((nx, nx))
    hat_vmin[0, 0] = 1.0
    vec_vmin = idstn(hat_vmin, type=1, norm="ortho").ravel()

    u_raw = rng.standard_normal((nx, nx))
    hat_smooth = dstn(u_raw, type=1, norm="ortho") / eigs_2d
    hat_smooth /= np.linalg.norm(hat_smooth)
    vec_smooth = idstn(hat_smooth, type=1, norm="ortho").ravel()

    idx_mid = np.unravel_index(np.argmin(np.abs(eigs_2d - 1.0)), eigs_2d.shape)
    hat_mid = np.zeros((nx, nx))
    hat_mid[idx_mid] = 1.0
    vec_mid = idstn(hat_mid, type=1, norm="ortho").ravel()

    rand_u_hat_sq = []
    vec_rand0 = None
    for idx_r in range(20):
        ur = rng.standard_normal((nx, nx))
        ur /= np.linalg.norm(ur)
        if idx_r == 0:
            vec_rand0 = ur.ravel()
        uh = dstn(ur, type=1, norm="ortho")
        rand_u_hat_sq.append(uh**2)

    test_spectra = {
        "v_min": {"u_hat_sq": hat_vmin**2, "vec": vec_vmin},
        "smooth_Ainv_u": {"u_hat_sq": hat_smooth**2, "vec": vec_smooth},
        "mid_freq": {
            "u_hat_sq": hat_mid**2,
            "vec": vec_mid,
            "lambda": float(eigs_2d[idx_mid]),
        },
        "random_20_u_hat_sq": rand_u_hat_sq,
    }

    # Quick BLAS/SpMV warmup to stabilize CPU clock before timed trials
    _ = A @ vec_rand0

    n_mc_trials = 400
    rows = []
    for item in rules_built:
        label = item["rule"]
        sol = item["sol"]
        shifts = sol["shifts"]
        a_mm, w_mm = sol["a"], sol["w"]

        a_l2, w_l2 = solve_stochastic_l2_weights(
            shifts, sigma=delta_eval, lam_min=lam_min, lam_max=lam_max, mode="minimax"
        )
        a_ridge, w_ridge = solve_stochastic_l2_weights(
            shifts, sigma=delta_eval, lam_min=lam_min, lam_max=lam_max, mode="ridge"
        )
        noise_draws = rng.normal(0.0, delta_eval, size=(n_mc_trials, len(shifts)))
        spec_eval = evaluate_rule_on_spectra(
            shifts, a_mm, w_mm, a_l2, w_l2, a_ridge, w_ridge,
            delta_eval, eigs_2d, test_spectra, noise_draws,
        )

        cg_bench = {}
        for vec_name, rhs_vec, n_reps in [
            ("random_vec", vec_rand0, n_reps_rand),
            ("smooth_Ainv_u", vec_smooth, n_reps_smooth),
        ]:
            # (a) Independent CG (v2 NumPy)
            def _run_ind_v2():
                mv = 0
                rds = np.zeros(len(shifts))
                mres = 0.0
                for k, s in enumerate(shifts):
                    xk, mvk, resk = cg_solve_with_iters(A, rhs_vec, shift=float(s), rtol=1e-10)
                    mv += mvk
                    rds[k] = float(s * (rhs_vec @ xk))
                    mres = max(mres, resk)
                return mv, rds, mres

            (ind_mv, ind_rds, ind_max_res), ind_ms = _time_median(_run_ind_v2, n_reps=n_reps)

            # (b) Independent CG (in-place BLAS fairness baseline)
            def _run_ind_blas():
                mv = 0
                rds = np.zeros(len(shifts))
                mres = 0.0
                for k, s in enumerate(shifts):
                    xk, mvk, resk = cg_solve_blas(A, rhs_vec, shift=float(s), rtol=1e-10)
                    mv += mvk
                    rds[k] = float(s * (rhs_vec @ xk))
                    mres = max(mres, resk)
                return mv, rds, mres

            (ind_blas_mv, ind_blas_rds, ind_blas_res), ind_blas_ms = _time_median(
                _run_ind_blas, n_reps=n_reps
            )

            # (c) v2 Shifted-CG (fancy-indexed NumPy)
            (X_v2, v2_mv, v2_iters, v2_max_res), v2_ms = _time_median(
                lambda: shifted_cg_solve(A, rhs_vec, shifts, rtol=1e-10),
                n_reps=n_reps,
            )
            v2_rds = np.array([float(s * (rhs_vec @ X_v2[k])) for k, s in enumerate(shifts)])
            v2_rd_diff = float(np.max(np.abs(v2_rds - ind_rds)))

            # (d) v3 Vectorized Block-Matrix Active-Set Shifted-CG
            (X_v3, v3_mv, v3_iters, v3_max_res, v3_stats), v3_ms = _time_median(
                lambda: shifted_cg_solve_v3(A, rhs_vec, shifts, rtol=1e-10),
                n_reps=n_reps,
            )
            v3_rds = np.array([float(s * (rhs_vec @ X_v3[k])) for k, s in enumerate(shifts)])
            v3_rd_diff = float(np.max(np.abs(v3_rds - ind_rds)))

            assert v3_max_res <= 1e-9, f"v3 residual {v3_max_res} too large on {label}!"
            assert v3_rd_diff <= 1e-13, f"v3 reading diff {v3_rd_diff} too large on {label}!"
            assert v3_mv == v2_mv, f"v3 MatVec {v3_mv} != v2 MatVec {v2_mv} on {label}!"

            cg_bench[vec_name] = {
                "indep_cg_matvecs": int(ind_mv),
                "indep_cg_ms": round(ind_ms, 2),
                "indep_cg_blas_ms": round(ind_blas_ms, 2),
                "indep_cg_max_res": float(f"{ind_max_res:.2e}"),
                "v2_shifted_cg_matvecs": int(v2_mv),
                "v2_shifted_cg_ms": round(v2_ms, 2),
                "v2_shifted_cg_max_res": float(f"{v2_max_res:.2e}"),
                "v2_max_reading_diff": float(f"{v2_rd_diff:.2e}"),
                "v3_shifted_cg_matvecs": int(v3_mv),
                "v3_shifted_cg_ms": round(v3_ms, 2),
                "v3_shifted_cg_max_res": float(f"{v3_max_res:.2e}"),
                "v3_max_reading_diff": float(f"{v3_rd_diff:.2e}"),
                "v3_mean_active_shifts": v3_stats["mean_active_shifts"],
                "v3_deflation_savings_pct": v3_stats["deflation_savings_pct"],
                "v3_conv_iters": [int(x) for x in v3_iters],
                "matvec_speedup": round(ind_mv / max(v3_mv, 1), 2),
                "v2_wall_speedup": round(ind_ms / max(v2_ms, 1e-6), 2),
                "v3_wall_speedup": round(ind_ms / max(v3_ms, 1e-6), 2),
                "v3_vs_blas_ind_wall_speedup": round(ind_blas_ms / max(v3_ms, 1e-6), 2),
                "v3_vs_v2_wall_speedup": round(v2_ms / max(v3_ms, 1e-6), 2),
            }

        s_min = float(np.min(shifts))
        cond_s = (lam_max + s_min) / (lam_min + s_min)
        row = {
            "rule": label,
            "family": item["family"],
            "delta_design": item["delta_design"],
            "cost_penalty": item["cost_penalty"],
            "budget_ratio": item["budget_ratio"],
            "n_shifts": int(sol["n_shifts"]),
            "min_shift": round(s_min, 6),
            "max_shift": round(float(np.max(shifts)), 4),
            "sqrt_cond_shifted": round(float(np.sqrt(cond_s)), 2),
            "global_worst_err": round(float(sol["worst_err"]), 8),
            "l1_w_mm": round(float(np.sum(np.abs(w_mm))), 4),
            "l2_w_mm": round(float(np.linalg.norm(w_mm)), 4),
            "l2_w_minimax_gauss": round(float(np.linalg.norm(w_l2)), 4),
            "cg_benchmark": cg_bench,
            "spectra": spec_eval,
        }
        rows.append(row)

        rv = cg_bench["random_vec"]
        fs = spec_eval["full_spectrum_worst"]
        print(
            f"  {label:22s}: m={row['n_shifts']:2d} s_min={row['min_shift']:.4f} | "
            f"IndCG={rv['indep_cg_matvecs']:4d}mv ({rv['indep_cg_ms']:6.1f}ms, BLAS {rv['indep_cg_blas_ms']:6.1f}ms) | "
            f"v2={rv['v2_shifted_cg_ms']:6.1f}ms ({rv['v2_wall_speedup']:.2f}x) | "
            f"v3={rv['v3_shifted_cg_matvecs']:3d}mv {rv['v3_shifted_cg_ms']:5.1f}ms "
            f"({rv['matvec_speedup']:.2f}x mv, {rv['v3_wall_speedup']:.2f}x wall, "
            f"{rv['v3_vs_blas_ind_wall_speedup']:.2f}x vs BLAS, {rv['v3_vs_v2_wall_speedup']:.2f}x vs v2, "
            f"act={rv['v3_mean_active_shifts']:.1f}/{row['n_shifts']}) | "
            f"FullAdv={fs['adv_err']:.3e} L2={fs['gauss_rmse_l2_exact']:.3e}",
            flush=True,
        )

    return {
        "operator": {
            "grid": f"{nx}x{nx}",
            "n_dof": int(n),
            "lam_min": round(lam_min, 8),
            "lam_max": round(lam_max, 8),
            "kappa": round(kappa, 2),
            "lam_min_eigsh_check": round(lam_min_eigsh, 8),
            "lam_max_eigsh_check": round(lam_max_eigsh, 8),
        },
        "rules": rows,
    }


def run_benchmarks():
    v_val = make_validation_grid(-25.0, 10.0, 20001)
    results = {
        "version": "v3",
        "env": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "validation_grid": {
            "v_min": -25.0,
            "v_max": 10.0,
            "n_points": int(len(v_val)),
            "includes_endpoints": ["-inf", "+inf"],
            "lambda_range": [float(np.exp(-25.0)), float(np.exp(10.0))],
        },
        "scalar_minimax": [],
        "auto_cost_aware_summary": [],
        "pde_benchmarks": {},
    }

    # =========================================================================
    # 1. High-Precision Scalar Minimax Regression Check
    # =========================================================================
    print("=== 1. Scalar Minimax Regression Check (v in [-25, 10], 20,001 pts + +/-inf) ===", flush=True)
    repo_lbs = [
        (7.5e-4, 0.00961350154),
        (3.0e-6, 0.000468476546),
        (2.0e-8, 0.0000326935485),
    ]
    u_grid_scalar = np.linspace(-18.0, 9.0, 240)
    for delta, lb in repo_lbs:
        sol = solve_cost_aware_minimax_lp(
            delta,
            u_candidates=u_grid_scalar,
            cost_weights=None,
            cost_penalty=0.0,
            v_grid=v_val,
            refine_continuous=True,
            slp_max_iters=12,
        )
        excess_pct = (sol["worst_err"] / lb - 1.0) * 100.0
        assert excess_pct < 0.5, f"Excess {excess_pct:.4f}% >= 0.5% at delta={delta}"
        row = {
            "delta": delta,
            "repo_lower_bound": lb,
            "our_worst_err": round(sol["worst_err"], 10),
            "excess_pct": round(excess_pct, 4),
            "n_shifts": sol["n_shifts"],
            "solve_ms": round(sol["solve_ms"], 2),
        }
        results["scalar_minimax"].append(row)
        print(
            f"  delta={delta:.1e}: LB={lb:.10f} | v3={sol['worst_err']:.10f} "
            f"({excess_pct:+.4f}%) | m={sol['n_shifts']} ({sol['solve_ms']/1000:.2f}s)",
            flush=True,
        )

    # =========================================================================
    # 2. Construct Rule Suite (Equal-Cost + v2 Manual Tiers + v3 Auto Pareto)
    # =========================================================================
    print("\n=== 2. Building Rule Suite at delta_eval = 1e-4 ===", flush=True)
    delta_eval = 1e-4
    u_cand_pde = np.linspace(-7.0, 6.0, 220)
    s_cand_pde = np.exp(u_cand_pde)
    # v2 cg_model (computed on 156x156 reference spectrum as in v2)
    lam_min_ref, lam_max_ref = 0.010010, 99.989990
    cg_model_v2 = np.sqrt((lam_max_ref + s_cand_pde) / (lam_min_ref + s_cand_pde))
    cg_model_v2 /= np.min(cg_model_v2)

    rules_built = []
    ref_sol_1e4 = None

    # (a) Equal-cost minimax Pareto rules
    for label, d_des in [
        ("equal_cost_d1e-4", 1e-4),
        ("equal_cost_d3e-4", 3e-4),
        ("equal_cost_d1e-3", 1e-3),
    ]:
        sol = solve_cost_aware_minimax_lp(
            d_des,
            u_candidates=u_cand_pde,
            cost_weights=None,
            cost_penalty=0.0,
            v_grid=v_val,
            refine_continuous=True,
            slp_max_iters=30,
        )
        if label == "equal_cost_d1e-4":
            ref_sol_1e4 = sol
        rules_built.append({
            "rule": label,
            "family": "equal_cost_pareto",
            "delta_design": d_des,
            "cost_penalty": 0.0,
            "budget_ratio": None,
            "sol": sol,
        })
        print(
            f"  {label:22s}: m={sol['n_shifts']:2d} s_min={np.min(sol['shifts']):.5f} "
            f"global_err={sol['worst_err']:.6e}",
            flush=True,
        )

    # (b) v2 manual cost-aware tiers (medium & strong failure case)
    for label, c_pen in [
        ("v2_cost_aware_medium", 5.0e-5),
        ("v2_cost_aware_strong", 1.5e-4),
    ]:
        sol = solve_cost_aware_minimax_lp(
            delta_eval,
            u_candidates=u_cand_pde,
            cost_weights=cg_model_v2,
            cost_penalty=c_pen,
            v_grid=v_val,
            refine_continuous=False,
            slp_max_iters=0,
        )
        rules_built.append({
            "rule": label,
            "family": "v2_manual_cost_aware",
            "delta_design": delta_eval,
            "cost_penalty": c_pen,
            "budget_ratio": None,
            "sol": sol,
        })
        print(
            f"  {label:22s}: m={sol['n_shifts']:2d} s_min={np.min(sol['shifts']):.5f} "
            f"global_err={sol['worst_err']:.6e} ({sol['worst_err']/ref_sol_1e4['worst_err']:.4f}x)",
            flush=True,
        )

    # (c) v3 Auto Pareto Cost-Aware Rule (1D bisection, zero manual penalty weights)
    prev_s_min = 0.0
    for budget in (1.01, 1.05, 1.15):
        label = f"v3_auto_budget_{budget:.2f}x"
        sol = solve_auto_cost_aware_minimax(
            delta_eval,
            budget_ratio=budget,
            v_grid=v_val,
            u_low=-7.0,
            u_high=1.5,
            u_max=6.0,
            bisect_iters=10,
            slp_max_iters=25,
            ref_worst_err=ref_sol_1e4["worst_err"],
            lam_min=lam_min_ref,
            lam_max=lam_max_ref,
        )
        assert sol["actual_error_ratio"] <= budget + 1e-6, (
            f"{label} violated budget: {sol['actual_error_ratio']} > {budget}"
        )
        s_min_cur = float(np.min(sol["shifts"]))
        assert s_min_cur >= prev_s_min - 1e-9, (
            f"Auto rule non-monotonic s_min: {s_min_cur} < {prev_s_min}"
        )
        prev_s_min = s_min_cur

        rules_built.append({
            "rule": label,
            "family": "v3_auto_cost_aware",
            "delta_design": delta_eval,
            "cost_penalty": None,
            "budget_ratio": budget,
            "sol": sol,
        })
        results["auto_cost_aware_summary"].append({
            "rule": label,
            "budget_ratio": budget,
            "actual_error_ratio": round(sol["actual_error_ratio"], 5),
            "global_worst_err": round(sol["worst_err"], 8),
            "u_min_floor": round(sol["u_min_floor"], 4),
            "s_min": round(s_min_cur, 5),
            "n_shifts": sol["n_shifts"],
            "solve_ms": round(sol["solve_ms"], 1),
        })
        print(
            f"  {label:22s}: m={sol['n_shifts']:2d} s_min={s_min_cur:.5f} "
            f"global_err={sol['worst_err']:.6e} ({sol['actual_error_ratio']:.4f}x <= {budget:.2f}x) "
            f"[{sol['solve_ms']/1000:.2f}s]",
            flush=True,
        )

    # =========================================================================
    # 3 & 4. Large-Scale 2D Dirichlet Laplacian Benchmarks (156x156 & 256x256)
    # =========================================================================
    results["pde_benchmarks"]["156x156"] = benchmark_grid(
        nx=156, rules_built=rules_built, delta_eval=delta_eval,
        n_reps_rand=3, n_reps_smooth=1,
    )
    results["pde_benchmarks"]["256x256"] = benchmark_grid(
        nx=256, rules_built=rules_built, delta_eval=delta_eval,
        n_reps_rand=2, n_reps_smooth=1,
    )

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nAll v3 assertions PASSED. Saved results.json.", flush=True)


if __name__ == "__main__":
    run_benchmarks()
