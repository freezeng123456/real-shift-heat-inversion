"""Red-Team Counterexample Tests & End-to-End Benchmark vs v3 for Project 04 (v4.1)."""
from __future__ import annotations

import json, os, platform, time
from pathlib import Path
from typing import Any, Dict
import numpy as np
import scipy

from improved_algo import (
    apply_exact_heat_dst, block_shifted_cg_v4, build_2d_laplacian, build_approx_grid,
    compute_shift_adaptive_tols, estimate_spectral_bounds, get_exact_eigenmode_2d,
    independent_cg_solve, optimize_poles_log_slp, select_poles_convex_hull_elasticity,
    shifted_cg_solve_v3, shifted_cg_solve_v4, solve_weights_lp,
)


def make_v3_reference_poles(lmax: float = 100.0, s_min: float = 0.1554, m: int = 9) -> Dict[str, Any]:
    res = optimize_poles_log_slp(lmin_hat=0.0, lmax_hat=lmax, m=m, t=1.0, s_floor=s_min, min_log_gap=0.14, w_bound=5e4)
    s_anchor = np.geomspace(s_min, 16.0, m)
    z = build_approx_grid(0.0, lmax, n_pts=400)
    w_anchor, err_anchor = solve_weights_lp(z, np.exp(-z), s_anchor, w_bound=5e4)
    return {"shifts_v3_anchor": s_anchor, "weights_v3_anchor": w_anchor, "linf_err_v3_anchor": float(err_anchor), "slp_m9": res}


def run_red_team_1(delta_eval: float = 1e-4) -> Dict[str, Any]:
    n = 156
    A, lam_2d, lmin_true, lmax_true = build_2d_laplacian(n, lmax_target=100.0)
    u_low = 0.95 * get_exact_eigenmode_2d(n, 1, 1) + 0.05 * get_exact_eigenmode_2d(n, 1, 2)
    u_low /= np.linalg.norm(u_low)
    y_exact = apply_exact_heat_dst(u_low, lam_2d, t=1.0)
    y_norm = float(np.linalg.norm(y_exact))

    spec_unfixed = estimate_spectral_bounds(A, k_lanczos=20, safety_factor=1.05, use_unfixed_lanczos_lmin=True, rng=np.random.default_rng(7))
    poles_unfixed = optimize_poles_log_slp(lmin_hat=spec_unfixed["lmin_hat"], lmax_hat=spec_unfixed["lmax_hat"], m=10, t=1.0, s_floor=0.15, min_log_gap=0.14, w_bound=5e4)
    y_unfixed, _ = shifted_cg_solve_v4(A, u_low, poles_unfixed["shifts"], weights=poles_unfixed["weights"], tols=1e-10)
    err_unfixed = float(np.linalg.norm(y_unfixed - y_exact) / y_norm)

    spec_v4 = estimate_spectral_bounds(A, k_lanczos=20, safety_factor=1.05, poincare_lower_bound=0.0, use_unfixed_lanczos_lmin=False, rng=np.random.default_rng(7))
    poles_v4 = optimize_poles_log_slp(lmin_hat=spec_v4["lmin_hat"], lmax_hat=spec_v4["lmax_hat"], m=10, t=1.0, s_floor=0.15, min_log_gap=0.14, w_bound=5e4)
    tols_v4 = compute_shift_adaptive_tols(poles_v4["shifts"], poles_v4["weights"], delta_eval=delta_eval, lmin_bound=0.0, u_norm=1.0)
    y_v4, info_v4 = shifted_cg_solve_v4(A, u_low, poles_v4["shifts"], weights=poles_v4["weights"], tols=tols_v4)
    err_v4 = float(np.linalg.norm(y_v4 - y_exact) / y_norm)

    lam_extreme = 1e-5
    err_extreme_unfixed = abs(float(np.sum(poles_unfixed["weights"] / (lam_extreme + poles_unfixed["shifts"]))) - float(np.exp(-lam_extreme)))
    err_extreme_v4 = abs(float(np.sum(poles_v4["weights"] / (lam_extreme + poles_v4["shifts"]))) - float(np.exp(-lam_extreme)))

    passed = spec_v4["lmin_hat"] == 0.0 and err_unfixed > 1e-1 and err_v4 <= delta_eval and err_extreme_v4 <= delta_eval
    assert passed, f"Red-Team 1 failed: err_unfixed={err_unfixed:.3e}, err_v4={err_v4:.3e}, err_extreme_v4={err_extreme_v4:.3e}"
    return {
        "passed": passed, "grid": f"{n}x{n}", "lmin_true": lmin_true, "lmax_true": lmax_true,
        "unfixed_lanczos_lmin_hat": spec_unfixed["lmin_hat"], "v4_forced_lmin_hat": spec_v4["lmin_hat"],
        "unfixed_low_mode_rel_err": err_unfixed, "v4_low_mode_rel_err": err_v4,
        "extreme_lambda": lam_extreme, "unfixed_extreme_err": err_extreme_unfixed,
        "v4_extreme_err": err_extreme_v4, "v4_matvecs": info_v4["matvecs"], "delta_eval": delta_eval,
    }


def run_red_team_2(delta_eval: float = 1e-4) -> Dict[str, Any]:
    n = 64
    A, _, _, _ = build_2d_laplacian(n, lmax_target=100.0)
    shifts = np.array([0.2, 0.8, 2.5, 8.0, 20.0], dtype=np.float64)
    tols = compute_shift_adaptive_tols(shifts, weights=None, delta_eval=delta_eval, lmin_bound=0.0, u_norm=1.0, c_factor=0.1)

    rng = np.random.default_rng(2026)
    v_eig = get_exact_eigenmode_2d(n, 3, 5)
    u_rand1 = rng.standard_normal(n * n); u_rand1 /= np.linalg.norm(u_rand1)
    u_rand2 = rng.standard_normal(n * n); u_rand2 /= np.linalg.norm(u_rand2)

    cases = {
        "case_a_eig_plus_rand_2rhs": np.column_stack([v_eig, u_rand1]),
        "case_b_eig_plus_2rand_3rhs": np.column_stack([v_eig, u_rand1, u_rand2]),
        "case_c_nearly_collinear_2rhs": np.column_stack([u_rand1, u_rand1 + 1e-9 * u_rand2]),
    }

    case_results: Dict[str, Any] = {}
    all_passed = True
    for name, B in cases.items():
        X, info = block_shifted_cg_v4(A, B, shifts, tols=tols, maxiter=800, kappa_thresh=1e8)
        has_nan = bool(not np.all(np.isfinite(X)))
        b_norms = np.linalg.norm(B, axis=0)
        max_rel_res_ratio, max_rel_res = 0.0, 0.0
        for j, s in enumerate(shifts):
            rel_res = np.linalg.norm(B - (A @ X[j] + s * X[j]), axis=0) / b_norms
            max_rel_res = max(max_rel_res, float(np.max(rel_res)))
            max_rel_res_ratio = max(max_rel_res_ratio, float(np.max(rel_res / tols[j])))

        case_pass = (not has_nan) and info["fallback_triggered"] and (max_rel_res_ratio <= 1.5)
        all_passed = all_passed and case_pass
        case_results[name] = {
            "passed": case_pass, "rhs_cols": int(B.shape[1]), "has_nan_or_inf": has_nan,
            "fallback_triggered": info["fallback_triggered"], "fallback_mode": info["fallback_mode"],
            "trigger_reason": info["trigger_reason"], "trigger_iter": info["trigger_iter"],
            "matvecs": info["matvecs"], "max_true_rel_res": max_rel_res,
            "max_res_over_tol_ratio": max_rel_res_ratio, "elapsed_ms": info["elapsed_s"] * 1000.0,
        }

    assert all_passed, f"Red-Team 2 failed: {json.dumps(case_results, indent=2)}"
    return {"passed": all_passed, "grid": f"{n}x{n}", "shifts": shifts.tolist(), "shift_adaptive_tols": tols.tolist(), "cases": case_results}


def run_red_team_3(delta_eval: float = 1e-4) -> Dict[str, Any]:
    min_log_gap_req = 0.14
    res = select_poles_convex_hull_elasticity(
        lmin_hat=0.0, lmax_hat=105.0, delta_eval=delta_eval, t=1.0,
        m_candidates=(6, 7, 8, 9, 10, 11, 12), s_floor=0.15, min_log_gap=min_log_gap_req, w_bound=5e4, elasticity_thresh=0.08,
    )
    cands, hull_idx = res["candidates"], res["hull_err_indices"]
    min_gap_all = min(c["min_log_gap"] for c in cands)
    slp_monotone = all(all(h[i + 1] <= h[i] + 1e-12 for i in range(len(h) - 1)) for c in cands for h in [c["err_history"]])
    hull_errs = [cands[i]["linf_err"] for i in hull_idx]
    hull_monotone = all(hull_errs[i + 1] <= hull_errs[i] for i in range(len(hull_errs) - 1))
    sel = res["selected"]
    passed = min_gap_all >= min_log_gap_req - 1e-7 and slp_monotone and hull_monotone and sel["linf_err"] <= delta_eval
    assert passed, f"Red-Team 3 failed: min_gap_all={min_gap_all:.4f}, slp_monotone={slp_monotone}, hull_monotone={hull_monotone}, sel_err={sel['linf_err']:.3e}"

    summary_rows = [
        {"m": c["m"], "linf_err": c["linf_err"], "s_min": c["s_min"], "s_max": c["s_max"],
         "min_log_gap": c["min_log_gap"], "cg_cost_proxy": c["cg_cost_proxy"], "feasible": c["feasible"],
         "accepted_steps": c["accepted_steps"], "on_err_hull": (idx in hull_idx)}
        for idx, c in enumerate(cands)
    ]
    return {
        "passed": passed, "min_log_gap_required": min_log_gap_req, "min_log_gap_observed": min_gap_all,
        "slp_histories_monotone": slp_monotone, "pareto_hull_monotone": hull_monotone,
        "selected_m": sel["m"], "selected_s_min": sel["s_min"], "selected_linf_err": sel["linf_err"],
        "selected_shifts": sel["shifts"].tolist(), "selected_weights": sel["weights"].tolist(),
        "hull_err_m_values": [cands[i]["m"] for i in hull_idx], "candidates": summary_rows, "elapsed_s": res["elapsed_s"],
    }


def run_v3_comparison_benchmark(delta_eval: float = 1e-4, rtol: float = 1e-10, repeats: int = 3) -> Dict[str, Any]:
    v3_ref = make_v3_reference_poles(lmax=100.0, s_min=0.1554, m=9)
    shifts_v3, weights_v3 = v3_ref["shifts_v3_anchor"], v3_ref["weights_v3_anchor"]

    pole_sel = select_poles_convex_hull_elasticity(
        lmin_hat=0.0, lmax_hat=105.0, delta_eval=delta_eval, t=1.0,
        m_candidates=(6, 7, 8, 9, 10, 11, 12), s_floor=0.15, min_log_gap=0.14, w_bound=5e4, elasticity_thresh=0.08,
    )
    sel = pole_sel["selected"]
    shifts_v4, weights_v4 = sel["shifts"], sel["weights"]
    grid_results: Dict[str, Any] = {}

    for n in [156, 256]:
        A, lam_2d, lmin_true, lmax_true = build_2d_laplacian(n, lmax_target=100.0)
        rng = np.random.default_rng(42)
        u_rand = rng.standard_normal(n * n); u_rand /= np.linalg.norm(u_rand)
        u = 0.3 * get_exact_eigenmode_2d(n, 1, 1) + 0.7 * u_rand
        u /= np.linalg.norm(u)
        y_exact = apply_exact_heat_dst(u, lam_2d, t=1.0)
        y_norm = float(np.linalg.norm(y_exact))

        def bench_median(fn):
            times, out_last, info_last = [], None, None
            for _ in range(repeats):
                t0 = time.perf_counter()
                out_last, info_last = fn()
                times.append((time.perf_counter() - t0) * 1000.0)
            return out_last, info_last, float(np.median(times))

        X_ind, info_ind, ms_ind = bench_median(lambda: independent_cg_solve(A, u, shifts_v3, tols=rtol, maxiter=2000))
        err_ind = float(np.linalg.norm(X_ind @ weights_v3 - y_exact) / y_norm)

        X_v3, info_v3, ms_v3 = bench_median(lambda: shifted_cg_solve_v3(A, u, shifts_v3, rtol=rtol, maxiter=2000))
        y_v3 = X_v3 @ weights_v3
        err_v3 = float(np.linalg.norm(y_v3 - y_exact) / y_norm)

        y_v4_fix, info_v4_fix, ms_v4_fix = bench_median(lambda: shifted_cg_solve_v4(A, u, shifts_v3, weights=weights_v3, tols=rtol, maxiter=2000))
        err_v4_fix = float(np.linalg.norm(y_v4_fix - y_exact) / y_norm)
        diff_v4_vs_v3 = float(np.linalg.norm(y_v4_fix - y_v3) / y_norm)

        tols_v3_adap = compute_shift_adaptive_tols(shifts_v3, weights_v3, delta_eval=delta_eval, lmin_bound=0.0, u_norm=1.0)
        y_v4_adap, info_v4_adap, ms_v4_adap = bench_median(lambda: shifted_cg_solve_v4(A, u, shifts_v3, weights=weights_v3, tols=tols_v3_adap, maxiter=2000))
        err_v4_adap = float(np.linalg.norm(y_v4_adap - y_exact) / y_norm)

        spec_v4 = estimate_spectral_bounds(A, k_lanczos=20, safety_factor=1.05, poincare_lower_bound=0.0)
        tols_v4_e2e = compute_shift_adaptive_tols(shifts_v4, weights_v4, delta_eval=delta_eval, lmin_bound=0.0, u_norm=1.0)
        y_v4_e2e, info_v4_e2e, ms_v4_e2e = bench_median(lambda: shifted_cg_solve_v4(A, u, shifts_v4, weights=weights_v4, tols=tols_v4_e2e, maxiter=2000))
        err_v4_e2e = float(np.linalg.norm(y_v4_e2e - y_exact) / y_norm)

        assert diff_v4_vs_v3 < 1e-11, f"Fused v4.1 diverged from v3: {diff_v4_vs_v3:.3e}"
        assert err_v4_e2e <= delta_eval, f"v4.1 end-to-end error {err_v4_e2e:.3e} > {delta_eval}"

        grid_results[f"{n}x{n}"] = {
            "n": n, "dof": n * n, "lmin_true": lmin_true, "lmax_true": lmax_true, "kappa": lmax_true / lmin_true,
            "v3_shifts_m": len(shifts_v3), "v3_shifts_s_min": float(shifts_v3[0]), "v4_slp_m": int(sel["m"]), "v4_slp_s_min": float(sel["s_min"]),
            "independent_cg": {"matvecs": info_ind["matvecs"], "median_ms": ms_ind, "rel_err_vs_exact": err_ind},
            "v3_active_set_rtol1e10": {"matvecs": info_v3["matvecs"], "median_ms": ms_v3, "rel_err_vs_exact": err_v3, "speedup_vs_ind_cg": ms_ind / ms_v3},
            "v4_fused_rtol1e10_same_shifts": {"matvecs": info_v4_fix["matvecs"], "median_ms": ms_v4_fix, "rel_err_vs_exact": err_v4_fix, "rel_diff_vs_v3": diff_v4_vs_v3, "speedup_vs_v3": ms_v3 / ms_v4_fix, "speedup_vs_ind_cg": ms_ind / ms_v4_fix},
            "v4_adaptive_same_shifts": {"matvecs": info_v4_adap["matvecs"], "median_ms": ms_v4_adap, "rel_err_vs_exact": err_v4_adap, "speedup_vs_v3": ms_v3 / ms_v4_adap, "speedup_vs_ind_cg": ms_ind / ms_v4_adap},
            "v4_e2e_slp_adaptive": {"matvecs": info_v4_e2e["matvecs"], "solve_median_ms": ms_v4_e2e, "spec_est_ms": spec_v4["elapsed_s"] * 1000.0, "rel_err_vs_exact": err_v4_e2e, "speedup_vs_v3": ms_v3 / ms_v4_e2e, "speedup_vs_ind_cg": ms_ind / ms_v4_e2e},
        }
    return {"delta_eval": delta_eval, "rtol_fixed": rtol, "repeats": repeats, "v4_slp_offline_pole_opt_s": pole_sel["elapsed_s"], "grids": grid_results}


def main() -> None:
    t_start = time.perf_counter()
    env_threads = {k: os.environ.get(k, "UNSET") for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]}
    print("=== v4.1 Red-Team & Benchmark Suite ===")
    print("Thread env:", env_threads)

    rt1 = run_red_team_1(delta_eval=1e-4)
    print(f"[PASS] Red-Team 1: unfixed err={rt1['unfixed_low_mode_rel_err']:.3e} (lmin_hat={rt1['unfixed_lanczos_lmin_hat']:.3f}) -> v4.1 err={rt1['v4_low_mode_rel_err']:.3e} (lmin_hat=0.0)")

    rt2 = run_red_team_2(delta_eval=1e-4)
    for cname, cdata in rt2["cases"].items():
        print(f"[PASS] Red-Team 2 ({cname}): fallback={cdata['fallback_mode']}, nan={cdata['has_nan_or_inf']}, max_res/tol={cdata['max_res_over_tol_ratio']:.3f}")

    rt3 = run_red_team_3(delta_eval=1e-4)
    print(f"[PASS] Red-Team 3: min_log_gap={rt3['min_log_gap_observed']:.4f}, selected m={rt3['selected_m']}, s_min={rt3['selected_s_min']:.4f}, linf_err={rt3['selected_linf_err']:.3e}")

    bench = run_v3_comparison_benchmark(delta_eval=1e-4, rtol=1e-10, repeats=3)
    for gname, g in bench["grids"].items():
        print(
            f"[BENCH {gname}] Ind-CG: {g['independent_cg']['matvecs']} mv / {g['independent_cg']['median_ms']:.1f} ms | "
            f"v3: {g['v3_active_set_rtol1e10']['matvecs']} mv / {g['v3_active_set_rtol1e10']['median_ms']:.1f} ms | "
            f"v4.1(rtol=1e-10): {g['v4_fused_rtol1e10_same_shifts']['matvecs']} mv / {g['v4_fused_rtol1e10_same_shifts']['median_ms']:.1f} ms ({g['v4_fused_rtol1e10_same_shifts']['speedup_vs_v3']:.2f}x vs v3) | "
            f"v4.1(e2e SLP+adap): {g['v4_e2e_slp_adaptive']['matvecs']} mv / {g['v4_e2e_slp_adaptive']['solve_median_ms']:.1f} ms ({g['v4_e2e_slp_adaptive']['speedup_vs_v3']:.2f}x vs v3, err={g['v4_e2e_slp_adaptive']['rel_err_vs_exact']:.2e})"
        )

    total_elapsed = time.perf_counter() - t_start
    results = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(), "thread_env": env_threads},
        "total_runtime_s": total_elapsed,
        "red_team_1_low_eigenvalue": rt1,
        "red_team_2_ill_conditioned_block": rt2,
        "red_team_3_log_slp_convex_hull": rt3,
        "benchmark_vs_v3": bench,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path} in {total_elapsed:.2f}s.")


if __name__ == "__main__":
    main()
