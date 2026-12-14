"""
Benchmark (v2) for 04_real-shift-heat-inversion:
  1. High-precision scalar minimax benchmark at delta in {7.5e-4, 3e-6, 2e-8}
     verified on 20,001-point grid v in [-25, 10] + {-inf, +inf} vs repository lower bounds.
  2. Real kappa ~ 1e4 2D Dirichlet elliptic PDE operator (156x156, N = 24,336,
     lam_min = 0.010010, lam_max = 99.989990, kappa = 9989.20).
  3. Multi-spectrum evaluation across:
       (i)   lowest eigenvector v_min
       (ii)  smooth low-frequency A^{-1} u / ||A^{-1} u||
       (iii) mid-frequency eigenmode (lambda ~ 1.0)
       (iv)  20 random Gaussian unit vectors (mean & max)
       (v)   full-spectrum worst-case over all 24,336 eigenvalues
  4. Fair baseline comparison:
       (a) Equal-cost minimax Pareto curve (varying design delta, all evaluated at delta_eval = 1e-4)
       (b) Condition-number cost-aware shift selection
       (c) Shifted-CG (single shared Krylov subspace) vs Independent CG sum
     Plus strict verification of adversarial error (abs(bias) + delta*||w||_1) and
     spectrum-aligned Gaussian L2 weights vs minimax weights under identical Gaussian noise.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.fft import dstn, idstn

from improved_algo import (
    cg_solve_with_iters,
    evaluate_true_adversarial_error,
    make_validation_grid,
    shifted_cg_solve,
    solve_cost_aware_minimax_lp,
    solve_stochastic_l2_weights,
)


def build_2d_elliptic_operator(nx=156, ny=156, scale=12.5):
    """
    2D Dirichlet Laplacian on an nx x ny grid scaled by `scale`.
    For nx = ny = 156, scale = 12.5:
        lam_min = 0.010010, lam_max = 99.989990, kappa = 9989.20 (~1e4).
    Returns sparse CSR matrix A and exact 2D eigenvalue array eigs_2d.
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
    """
    Evaluate a rule across all 4 test spectra + full-spectrum worst-case under:
      - Exact adversarial error: |bias| + delta_eval * ||w||_1 (strictly no sign cancellation)
      - Analytical Gaussian RMSE: sqrt(bias^2 + sigma^2 * ||w||_2^2)
      - Empirical Monte Carlo Gaussian RMSE on identical noise_draws (n_trials, m)
    """
    sigma = float(delta_eval)
    out = {}

    def _eval_single(u_hat_sq):
        true_h, rds = exact_readings_and_heat(u_hat_sq, eigs_2d, shifts)
        adv_err, bias_mm, _ = evaluate_true_adversarial_error(
            rds, true_h, a_mm, w_mm, delta_eval
        )
        bias_l2 = (a_l2 + float(w_l2 @ rds)) - true_h
        bias_ridge = (a_ridge + float(w_ridge @ rds)) - true_h

        # Analytical Gaussian RMSE
        rmse_mm_exact = float(np.sqrt(bias_mm**2 + (sigma**2) * float(w_mm @ w_mm)))
        rmse_l2_exact = float(np.sqrt(bias_l2**2 + (sigma**2) * float(w_l2 @ w_l2)))
        rmse_ridge_exact = float(
            np.sqrt(bias_ridge**2 + (sigma**2) * float(w_ridge @ w_ridge))
        )

        # Empirical Monte Carlo RMSE on identical noise realizations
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

    # 20 random vectors: report mean and max across vectors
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

    # Exact full-spectrum worst-case over ALL 24,336 eigenvalues of A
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

    # Mandatory P0 assertion: spectrum-aligned Minimax-Gaussian L2 worst-case RMSE <= Minimax-L1 RMSE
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


def run_benchmarks():
    v_val = make_validation_grid(-25.0, 10.0, 20001)
    results = {
        "validation_grid": {
            "v_min": -25.0,
            "v_max": 10.0,
            "n_points": int(len(v_val)),
            "includes_endpoints": ["-inf", "+inf"],
            "lambda_range": [float(np.exp(-25.0)), float(np.exp(10.0))],
        },
        "scalar_minimax": [],
        "pde_operator": {},
        "pde_pareto_and_cg": [],
    }

    # =========================================================================
    # 1. High-Precision Scalar Minimax Benchmark (LP coarse + continuous SLP)
    # =========================================================================
    print("=== 1. Scalar Minimax Benchmark (v in [-25, 10], 20,001 pts + +/-inf) ===", flush=True)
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
            slp_max_iters=60,
        )
        lp_excess_pct = (sol["lp_coarse_worst_err"] / lb - 1.0) * 100.0
        excess_pct = (sol["worst_err"] / lb - 1.0) * 100.0
        assert excess_pct < 0.5, f"Excess {excess_pct:.4f}% >= 0.5% at delta={delta}"
        row = {
            "delta": delta,
            "repo_lower_bound": lb,
            "lp_coarse_worst_err": round(sol["lp_coarse_worst_err"], 10),
            "lp_coarse_excess_pct": round(lp_excess_pct, 4),
            "our_worst_err": round(sol["worst_err"], 10),
            "excess_pct": round(excess_pct, 4),
            "sup_err": round(sol["sup_err"], 10),
            "l1_w": round(sol["l1_w"], 4),
            "v_argmax": round(sol["v_argmax"], 4) if np.isfinite(sol["v_argmax"]) else str(sol["v_argmax"]),
            "n_shifts": sol["n_shifts"],
            "cutting_plane_iters": sol["cutting_plane_iters"],
            "slp_iters": sol["slp_iters"],
            "solve_ms": round(sol["solve_ms"], 2),
        }
        results["scalar_minimax"].append(row)
        print(
            f"  delta={delta:.1e}: LB={lb:.10f} | LP_coarse={sol['lp_coarse_worst_err']:.10f} "
            f"({lp_excess_pct:+.4f}%) | SLP={sol['worst_err']:.10f} ({excess_pct:+.4f}%) | "
            f"m={sol['n_shifts']} cuts={sol['cutting_plane_iters']} slp={sol['slp_iters']} "
            f"v_max={row['v_argmax']} ({sol['solve_ms']/1000:.2f}s)",
            flush=True,
        )

    # =========================================================================
    # 2. Real kappa ~ 1e4 2D Elliptic PDE Operator
    # =========================================================================
    print("\n=== 2. Real kappa ~ 1e4 2D Elliptic PDE Operator ===", flush=True)
    nx = ny = 156
    A, eigs_2d = build_2d_elliptic_operator(nx=nx, ny=ny, scale=12.5)
    n = A.shape[0]
    lam_min = float(np.min(eigs_2d))
    lam_max = float(np.max(eigs_2d))
    kappa = lam_max / lam_min
    # Independent eigsh cross-check
    lam_min_eigsh = float(spla.eigsh(A, k=1, which="SA", return_eigenvectors=False)[0])
    lam_max_eigsh = float(spla.eigsh(A, k=1, which="LA", return_eigenvectors=False)[0])
    results["pde_operator"] = {
        "grid": f"{nx}x{ny}",
        "n_dof": int(n),
        "lam_min": round(lam_min, 8),
        "lam_max": round(lam_max, 8),
        "kappa": round(kappa, 2),
        "lam_min_eigsh_check": round(lam_min_eigsh, 8),
        "lam_max_eigsh_check": round(lam_max_eigsh, 8),
    }
    print(
        f"  2D Dirichlet Laplacian {nx}x{ny} (N={n}): "
        f"lam_min={lam_min:.6f}, lam_max={lam_max:.6f}, kappa={kappa:.2f}",
        flush=True,
    )

    # Build the 4 test spectra + physical vectors for real CG / Shifted-CG runs
    rng = np.random.default_rng(2026)

    # (i) Lowest eigenvector v_min
    hat_vmin = np.zeros((ny, nx))
    hat_vmin[0, 0] = 1.0
    vec_vmin = idstn(hat_vmin, type=1, norm="ortho").ravel()

    # (ii) Smooth low-frequency A^{-1} u / ||A^{-1} u||
    u_raw = rng.standard_normal((ny, nx))
    hat_smooth = dstn(u_raw, type=1, norm="ortho") / eigs_2d
    hat_smooth /= np.linalg.norm(hat_smooth)
    vec_smooth = idstn(hat_smooth, type=1, norm="ortho").ravel()

    # (iii) Mid-frequency eigenmode (lambda closest to sqrt(lam_min * lam_max) ~ 1.0)
    idx_mid = np.unravel_index(np.argmin(np.abs(eigs_2d - 1.0)), eigs_2d.shape)
    hat_mid = np.zeros((ny, nx))
    hat_mid[idx_mid] = 1.0
    vec_mid = idstn(hat_mid, type=1, norm="ortho").ravel()

    # (iv) 20 random unit vectors (first one also used for real sparse CG / Shifted-CG timing)
    rand_u_hat_sq = []
    vec_rand0 = None
    for idx_r in range(20):
        ur = rng.standard_normal((ny, nx))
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

    # =========================================================================
    # 3. Pareto Curve (Equal-Cost varying delta_design) + Cost-Aware + Shifted-CG
    # =========================================================================
    print("\n=== 3. PDE Multi-Spectrum, Gaussian L2, Pareto & Shifted-CG Benchmark ===", flush=True)
    delta_eval = 1e-4
    u_cand_pde = np.linspace(-7.0, 6.0, 220)
    s_cand_pde = np.exp(u_cand_pde)
    cg_model = np.sqrt((lam_max + s_cand_pde) / (lam_min + s_cand_pde))
    cg_model /= np.min(cg_model)

    # Rules to compare fairly at the same operating noise delta_eval = 1e-4:
    #   (a) Equal-cost minimax Pareto curve: delta_design in {5e-5, 1e-4, 3e-4, 1e-3}
    #   (b) Cost-aware shift selection at delta_design = 1e-4 with c_pen in {1.5e-5, 5e-5, 1.5e-4}
    rule_specs = [
        ("equal_cost_d5e-5", "equal_cost_pareto", 5e-5, 0.0),
        ("equal_cost_d1e-4", "equal_cost_pareto", 1e-4, 0.0),
        ("equal_cost_d3e-4", "equal_cost_pareto", 3e-4, 0.0),
        ("equal_cost_d1e-3", "equal_cost_pareto", 1e-3, 0.0),
        ("cost_aware_light", "cost_aware", 1e-4, 1.5e-5),
        ("cost_aware_medium", "cost_aware", 1e-4, 5.0e-5),
        ("cost_aware_strong", "cost_aware", 1e-4, 1.5e-4),
    ]

    n_mc_trials = 400
    for label, family, d_design, c_pen in rule_specs:
        sol = solve_cost_aware_minimax_lp(
            d_design,
            u_candidates=u_cand_pde,
            cost_weights=cg_model if c_pen > 0 else None,
            cost_penalty=c_pen,
            v_grid=v_val,
            refine_continuous=(c_pen == 0.0),
            slp_max_iters=30,
        )
        shifts = sol["shifts"]
        a_mm, w_mm = sol["a"], sol["w"]

        # Spectrum-aligned Gaussian L2 weights (Minimax-Gaussian + Ridge)
        a_l2, w_l2 = solve_stochastic_l2_weights(
            shifts, sigma=delta_eval, lam_min=lam_min, lam_max=lam_max, mode="minimax"
        )
        a_ridge, w_ridge = solve_stochastic_l2_weights(
            shifts, sigma=delta_eval, lam_min=lam_min, lam_max=lam_max, mode="ridge"
        )

        # Shared Gaussian noise draws for fair Monte Carlo comparison
        noise_draws = rng.normal(0.0, delta_eval, size=(n_mc_trials, len(shifts)))
        spec_eval = evaluate_rule_on_spectra(
            shifts,
            a_mm,
            w_mm,
            a_l2,
            w_l2,
            a_ridge,
            w_ridge,
            delta_eval,
            eigs_2d,
            test_spectra,
            noise_draws,
        )

        # Real sparse PDE linear solves: Independent CG vs Shifted-CG on random vector u
        # (plus smooth_Ainv_u to show spectrum dependence of CG counts)
        cg_bench = {}
        for vec_name, rhs_vec in [("random_vec", vec_rand0), ("smooth_Ainv_u", vec_smooth)]:
            # Independent CG across all shifts
            t_i0 = time.perf_counter()
            ind_mv = 0
            ind_readings = np.zeros(len(shifts))
            ind_max_res = 0.0
            for k, s in enumerate(shifts):
                xk, mvk, resk = cg_solve_with_iters(A, rhs_vec, shift=float(s), rtol=1e-10)
                ind_mv += mvk
                ind_readings[k] = float(s * (rhs_vec @ xk))
                ind_max_res = max(ind_max_res, resk)
            ind_ms = (time.perf_counter() - t_i0) * 1000.0

            # Shifted-CG (single shared Krylov subspace)
            t_s0 = time.perf_counter()
            X_scg, scg_mv, scg_iters, scg_max_res = shifted_cg_solve(
                A, rhs_vec, shifts, rtol=1e-10
            )
            scg_ms = (time.perf_counter() - t_s0) * 1000.0
            scg_readings = np.array(
                [float(s * (rhs_vec @ X_scg[k])) for k, s in enumerate(shifts)]
            )
            max_rd_diff = float(np.max(np.abs(scg_readings - ind_readings)))

            cg_bench[vec_name] = {
                "indep_cg_matvecs": int(ind_mv),
                "indep_cg_ms": round(ind_ms, 2),
                "indep_cg_max_res": float(f"{ind_max_res:.2e}"),
                "shifted_cg_matvecs": int(scg_mv),
                "shifted_cg_ms": round(scg_ms, 2),
                "shifted_cg_max_res": float(f"{scg_max_res:.2e}"),
                "max_reading_diff": float(f"{max_rd_diff:.2e}"),
                "matvec_speedup": round(ind_mv / max(scg_mv, 1), 2),
                "wall_speedup": round(ind_ms / max(scg_ms, 1e-6), 2),
            }

        row = {
            "rule": label,
            "family": family,
            "delta_design": d_design,
            "cost_penalty": c_pen,
            "n_shifts": int(sol["n_shifts"]),
            "min_shift": round(float(np.min(shifts)), 6),
            "max_shift": round(float(np.max(shifts)), 4),
            "l1_w_mm": round(float(np.sum(np.abs(w_mm))), 4),
            "l2_w_mm": round(float(np.linalg.norm(w_mm)), 4),
            "l2_w_minimax_gauss": round(float(np.linalg.norm(w_l2)), 4),
            "cg_benchmark": cg_bench,
            "spectra": spec_eval,
        }
        results["pde_pareto_and_cg"].append(row)

        rv = cg_bench["random_vec"]
        fs = spec_eval["full_spectrum_worst"]
        print(
            f"  {label:18s}: m={row['n_shifts']:2d} s_min={row['min_shift']:.4f} | "
            f"IndCG={rv['indep_cg_matvecs']:4d} mv ({rv['indep_cg_ms']:6.1f}ms) | "
            f"ShiftedCG={rv['shifted_cg_matvecs']:3d} mv ({rv['shifted_cg_ms']:5.1f}ms, "
            f"{rv['matvec_speedup']:.2f}x mv) | "
            f"FullAdv={fs['adv_err']:.3e} | FullGauss MM={fs['gauss_rmse_mm_exact']:.3e} "
            f"L2={fs['gauss_rmse_l2_exact']:.3e} ({fs['l2_vs_mm_ratio']:.3f}x)",
            flush=True,
        )

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nAll assertions PASSED. Saved results.json.", flush=True)


if __name__ == "__main__":
    run_benchmarks()
