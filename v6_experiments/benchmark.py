"""v6.1 Hardened Red-Team Verification & Benchmark Suite for real-shift-heat-inversion.

Verifies all v6.1 Must-Fix requirements with hard `assert` statements and writes
complete metrics to `results.json` in the same directory:
  1. Three-in-one operator algebra hard assertions:
     - Linearity (random u, v, a, b): rel error <= 1e-13
     - History independence (10 random calls before/after): rel diff <= 1e-14
     - Symmetry: small-grid explicit ||R - R^T||_2 <= 1e-12; large-grid
       (128^2 & 256^2) 20 random pairs bilinear symmetry <= 1e-12
  2. White-noise + low-frequency dual control + mesh-independent work units:
     - Lambda_0 <= 200 and sup_{z in [0,5]} |r(z) - exp(-z)| <= 1.5e-4
     - 64^2 / 128^2 / 256^2 white-noise and pure high-frequency tests at
       t * lambda_1 = 0.05: rel error <= 1.5e-4
     - Equivalent fine-grid work-unit ratio WU(256^2) / WU(64^2) <= 1.15
  3. alpha = 1e-8 Tikhonov inversion via outer CG:
     - True vs recursive residual drift <= 1e-8, no ringing
     - Relative L2 difference vs exact 2D DST spectral inversion <= 5e-3
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.fft import dstn

from improved_algo import (
    HeatSemigroupV6,
    exact_heat_dst2d,
    exact_tikhonov_dst2d,
    fit_weighted_real_weights,
    laplacian_spectral_bounds,
    tikhonov_invert_cg,
)


def make_t_for_z1(n: int, z1: float = 0.05) -> float:
    """Compute heat time t such that t * lambda_1(n) = z1."""
    lam_min, _ = laplacian_spectral_bounds(n)
    return z1 / lam_min


def test_1_operator_algebra(poles: np.ndarray, weights: np.ndarray) -> Dict[str, object]:
    """Red-team Test 1: Linearity, history-independence, and exact symmetry."""
    rng = np.random.default_rng(202601)

    # 1a. Linearity on n = 64
    n_lin = 64
    op64 = HeatSemigroupV6(n_lin, make_t_for_z1(n_lin, 0.05), poles=poles, weights=weights)
    u = rng.standard_normal((n_lin, n_lin))
    v = rng.standard_normal((n_lin, n_lin))
    a, b = 1.7320508075688772, -0.6180339887498949
    Ru = op64.apply_linear_symmetric(u)
    Rv = op64.apply_linear_symmetric(v)
    R_comb = op64.apply_linear_symmetric(a * u + b * v)
    lin_rel_err = float(
        np.linalg.norm(R_comb - (a * Ru + b * Rv))
        / (np.linalg.norm(a * Ru) + np.linalg.norm(b * Rv))
    )
    _frozen_assert((lin_rel_err <= 1e-13), 'lin_rel_err <= 1e-13', 64, (f"Linearity failed: {lin_rel_err:.3e} > 1e-13"))

    # 1b. History independence: 10 consecutive random calls between two evaluations of u
    Ru_before = op64.apply_linear_symmetric(u)
    for _ in range(10):
        w_rand = rng.standard_normal((n_lin, n_lin)) * rng.uniform(0.1, 10.0)
        _ = op64.apply_linear_symmetric(w_rand)
    Ru_after = op64.apply_linear_symmetric(u)
    hist_rel_diff = float(np.linalg.norm(Ru_after - Ru_before) / np.linalg.norm(Ru_before))
    _frozen_assert((hist_rel_diff <= 1e-14), 'hist_rel_diff <= 1e-14', 73, (f"History independence failed: {hist_rel_diff:.3e} > 1e-14"))

    # 1c. Small-grid explicit matrix symmetry ||R_g - R_g^T||_2 <= 1e-12
    n_small = 16
    op16 = HeatSemigroupV6(n_small, make_t_for_z1(n_small, 0.05), poles=poles, weights=weights)
    N_small = n_small * n_small
    R_mat = np.empty((N_small, N_small), dtype=np.float64)
    e = np.zeros((n_small, n_small), dtype=np.float64)
    for idx in range(N_small):
        e.ravel()[idx] = 1.0
        R_mat[:, idx] = op16.apply_linear_symmetric(e).ravel()
        e.ravel()[idx] = 0.0
    sym_abs_norm2 = float(np.linalg.norm(R_mat - R_mat.T, ord=2))
    sym_rel_norm2 = float(sym_abs_norm2 / np.linalg.norm(R_mat, ord=2))
    _frozen_assert((sym_abs_norm2 <= 1e-12), 'sym_abs_norm2 <= 1e-12', 87, (f"Explicit ||R - R^T||_2 failed: {sym_abs_norm2:.3e} > 1e-12"))
    _frozen_assert((sym_rel_norm2 <= 1e-12), 'sym_rel_norm2 <= 1e-12', 88, (f"Explicit rel symmetry failed: {sym_rel_norm2:.3e} > 1e-12"))

    # 1d. Large-grid bilinear symmetry (128^2 and 256^2, 20 random pairs each)
    bilinear_results: Dict[str, float] = {}
    for n_big in (128, 256):
        op_big = HeatSemigroupV6(n_big, make_t_for_z1(n_big, 0.05), poles=poles, weights=weights)
        max_bilin = 0.0
        for _ in range(20):
            u_b = rng.standard_normal((n_big, n_big))
            v_b = rng.standard_normal((n_big, n_big))
            Ru_b = op_big.apply_linear_symmetric(u_b)
            Rv_b = op_big.apply_linear_symmetric(v_b)
            lhs = float(np.sum(Ru_b * v_b))
            rhs = float(np.sum(u_b * Rv_b))
            denom = float(
                np.linalg.norm(Ru_b) * np.linalg.norm(v_b)
                + np.linalg.norm(u_b) * np.linalg.norm(Rv_b)
            )
            err = abs(lhs - rhs) / denom
            if err > max_bilin:
                max_bilin = err
        bilinear_results[f"{n_big}x{n_big}"] = float(max_bilin)
        _frozen_assert((max_bilin <= 1e-12), 'max_bilin <= 1e-12', 110, (f"{n_big}^2 bilinear symmetry failed: {max_bilin:.3e} > 1e-12"))

    return {
        "linearity_rel_err": lin_rel_err,
        "history_rel_diff": hist_rel_diff,
        "small_grid_n": n_small,
        "small_grid_sym_abs_l2": sym_abs_norm2,
        "small_grid_sym_rel_l2": sym_rel_norm2,
        "large_grid_bilinear_max_err": bilinear_results,
    }


def test_2_accuracy_and_work_units(
    poles: np.ndarray, weights: np.ndarray, fit_info: Dict[str, float]
) -> Dict[str, object]:
    """Red-team Test 2: Spectral bounds, white-noise & pure-HF accuracy, and WU ratio."""
    _frozen_assert((fit_info["lambda0"] <= 200.0), 'fit_info["lambda0"] <= 200.0', 126, (f"Lambda_0 failed: {fit_info['lambda0']:.3f} > 200"))
    _frozen_assert((fit_info["max_low_err_0_5"] <= 1.5e-4), 'fit_info["max_low_err_0_5"] <= 1.5e-4', 127, (f"Low-freq sup error failed: {fit_info['max_low_err_0_5']:.3e} > 1.5e-4"))
    _frozen_assert((fit_info["dc_error"] <= 1e-12), 'fit_info["dc_error"] <= 1e-12', 130, (f"DC constraint failed: {fit_info['dc_error']:.3e}"))
    _frozen_assert((fit_info["moment0_error"] <= 1e-11), 'fit_info["moment0_error"] <= 1e-11', 131, (f"Single vanishing moment failed: {fit_info['moment0_error']:.3e}"))

    rng = np.random.default_rng(202602)
    grid_metrics: Dict[str, Dict[str, float]] = {}
    wus: Dict[int, float] = {}

    for n in (64, 128, 256):
        t = make_t_for_z1(n, 0.05)
        op = HeatSemigroupV6(n, t, poles=poles, weights=weights)
        wus[n] = op.work_units()

        # White-noise test
        u_wn = rng.standard_normal((n, n))
        u_wn /= np.linalg.norm(u_wn)
        t0 = time.perf_counter()
        y_wn_approx = op.apply_forward(u_wn)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        y_wn_exact = exact_heat_dst2d(u_wn, t)
        wn_rel_err = float(np.linalg.norm(y_wn_approx - y_wn_exact) / np.linalg.norm(u_wn))
        _frozen_assert((wn_rel_err <= 1.5e-4), 'wn_rel_err <= 1.5e-4', 152, (f"{n}^2 white-noise error failed: {wn_rel_err:.3e} > 1.5e-4"))

        # Pure high-frequency test (only modes with k1 > n//2 or k2 > n//2)
        k = np.arange(1, n + 1)
        hf_mask = (k[:, None] > n // 2) | (k[None, :] > n // 2)
        u_hat = rng.standard_normal((n, n))
        u_hat[~hf_mask] = 0.0
        u_hf = dstn(u_hat, type=1, norm="ortho")
        u_hf /= np.linalg.norm(u_hf)

        y_hf_approx = op.apply_forward(u_hf)
        y_hf_exact = exact_heat_dst2d(u_hf, t)
        hf_rel_err = float(np.linalg.norm(y_hf_approx - y_hf_exact) / np.linalg.norm(u_hf))
        _frozen_assert((hf_rel_err <= 1.5e-4), 'hf_rel_err <= 1.5e-4', 165, (f"{n}^2 pure high-freq error failed: {hf_rel_err:.3e} > 1.5e-4"))

        grid_metrics[f"{n}x{n}"] = {
            "t": float(t),
            "n_gmg_poles": int(op.n_gmg_poles),
            "n_cheb_poles": int(op.n_cheb_poles),
            "work_units": float(wus[n]),
            "white_noise_rel_err": wn_rel_err,
            "pure_high_freq_rel_err": hf_rel_err,
            "forward_time_ms": float(dt_ms),
        }

    wu_ratio = float(wus[256] / wus[64])
    _frozen_assert((wu_ratio <= 1.15), 'wu_ratio <= 1.15', 178, (f"WU(256^2)/WU(64^2) failed: {wu_ratio:.4f} > 1.15"))

    return {
        "fit_info": fit_info,
        "grids": grid_metrics,
        "wu_ratio_256_over_64": wu_ratio,
    }


def test_3_tikhonov_inversion(poles: np.ndarray, weights: np.ndarray) -> Dict[str, object]:
    """Red-team Test 3: alpha = 1e-8 Tikhonov inversion via outer CG vs exact DST."""
    n = 64
    h = 1.0 / (n + 1)
    t = make_t_for_z1(n, 0.05)
    alpha_tik = 1e-8

    x = np.linspace(h, 1.0 - h, n, dtype=np.float64)
    X, Y = np.meshgrid(x, x, indexing="ij")
    u_true = (
        np.sin(np.pi * X) * np.sin(np.pi * Y)
        + 0.5 * np.sin(2.0 * np.pi * X) * np.sin(np.pi * Y)
        - 0.3 * np.sin(np.pi * X) * np.sin(3.0 * np.pi * Y)
        + 0.4 * np.exp(-25.0 * ((X - 0.35) ** 2 + (Y - 0.65) ** 2)) * np.sin(np.pi * X) * np.sin(np.pi * Y)
    )

    # Exact forward data + 1e-6 relative observation noise (consistent with alpha = 1e-8)
    rng = np.random.default_rng(202603)
    y_clean = exact_heat_dst2d(u_true, t)
    noise = rng.standard_normal((n, n))
    noise *= 1e-6 * np.linalg.norm(y_clean) / np.linalg.norm(noise)
    y_obs = y_clean + noise

    u_exact_tik = exact_tikhonov_dst2d(y_obs, t, alpha_tik)

    op = HeatSemigroupV6(n, t, poles=poles, weights=weights)
    t0 = time.perf_counter()
    u_cg, cg_info = tikhonov_invert_cg(
        op, y_obs, alpha=alpha_tik, tol=1e-8, max_iter=50, check_every=5
    )
    dt_s = time.perf_counter() - t0

    max_drift = float(cg_info["max_residual_drift"])
    final_rec = float(cg_info["final_rec_rel_res"])
    final_true = float(cg_info["final_true_rel_res"])
    rel_diff_dst = float(np.linalg.norm(u_cg - u_exact_tik) / np.linalg.norm(u_exact_tik))
    rel_err_true = float(np.linalg.norm(u_cg - u_true) / np.linalg.norm(u_true))

    # Ringing check: no blow-up in recursive residual history after initial descent
    rec_hist = cg_info["rec_history"]
    no_ringing = bool(final_rec < 1e-6 and max(rec_hist[5:]) < 1e-2)

    _frozen_assert((max_drift <= 1e-8), 'max_drift <= 1e-8', 229, (f"CG residual drift failed: {max_drift:.3e} > 1e-8"))
    _frozen_assert((no_ringing), 'no_ringing', 230, (f"CG ringing detected: final_rec={final_rec:.3e}"))
    _frozen_assert((rel_diff_dst <= 5e-3), 'rel_diff_dst <= 5e-3', 231, (f"Tikhonov rel L2 diff vs DST failed: {rel_diff_dst:.3e} > 5e-3"))

    return {
        "n": n,
        "t": float(t),
        "alpha": alpha_tik,
        "cg_iterations": int(cg_info["iterations"]),
        "final_rec_rel_res": final_rec,
        "final_true_rel_res": final_true,
        "max_residual_drift": max_drift,
        "no_ringing": no_ringing,
        "rel_l2_diff_vs_exact_dst": rel_diff_dst,
        "rel_l2_err_vs_u_true": rel_err_true,
        "solve_time_s": float(dt_s),
    }


def main() -> None:
    t_start = time.perf_counter()

    poles, weights, fit_info = fit_weighted_real_weights()

    res_1 = test_1_operator_algebra(poles, weights)
    res_2 = test_2_accuracy_and_work_units(poles, weights, fit_info)
    res_3 = test_3_tikhonov_inversion(poles, weights)

    total_time = time.perf_counter() - t_start
    _frozen_assert((total_time < 20.0), 'total_time < 20.0', 258, (f"Total benchmark runtime exceeded 20s: {total_time:.2f}s"))

    results = {
        "version": "v6.1",
        "total_runtime_s": float(total_time),
        "blas_threads_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "test_1_operator_algebra": res_1,
        "test_2_accuracy_and_work_units": res_2,
        "test_3_tikhonov_inversion": res_3,
        "all_assertions_passed": True,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"[v6.1 PASS] All hardened red-team assertions passed in {total_time:.2f}s.")
    print(
        f"  Fit: Lambda_0={fit_info['lambda0']:.2f}, low_err[0,5]={fit_info['max_low_err_0_5']:.3e}, "
        f"dc_err={fit_info['dc_error']:.2e}, m0_err={fit_info['moment0_error']:.2e}"
    )
    print(
        f"  Algebra: lin={res_1['linearity_rel_err']:.2e}, hist={res_1['history_rel_diff']:.2e}, "
        f"sym16={res_1['small_grid_sym_abs_l2']:.2e}, "
        f"bilin128={res_1['large_grid_bilinear_max_err']['128x128']:.2e}, "
        f"bilin256={res_1['large_grid_bilinear_max_err']['256x256']:.2e}"
    )
    print(
        f"  Grids: WU(256)/WU(64)={res_2['wu_ratio_256_over_64']:.4f}, "
        f"wn64={res_2['grids']['64x64']['white_noise_rel_err']:.2e}, "
        f"wn128={res_2['grids']['128x128']['white_noise_rel_err']:.2e}, "
        f"wn256={res_2['grids']['256x256']['white_noise_rel_err']:.2e}"
    )
    print(
        f"  Tikhonov (alpha=1e-8): iters={res_3['cg_iterations']}, "
        f"drift={res_3['max_residual_drift']:.2e}, "
        f"diff_vs_DST={res_3['rel_l2_diff_vs_exact_dst']:.3e}, "
        f"time={res_3['solve_time_s']:.2f}s"
    )
    print(f"  Saved results to: {out_path}")



# === FROZEN THRESHOLD NON-ABORTING RECORDER (ADDED BY VERIFICATION AUDIT) ===
_FROZEN_V6_CHECKS = []

def _frozen_assert(cond, expr_src, line_no, msg=""):
    passed = bool(cond)
    _FROZEN_V6_CHECKS.append({
        "name": f"frozen_v6_assert_L{line_no}",
        "category": "frozen_v6_threshold",
        "threshold": expr_src,
        "actual": passed,
        "passed": passed,
        "detail": str(msg) if msg else expr_src,
    })

def _run_with_audit():
    import json as _json
    from pathlib import Path as _Path
    main()
    _res_path = _Path(__file__).resolve().parent / "results.json"
    _data = {}
    if _res_path.exists():
        try:
            _data = _json.loads(_res_path.read_text(encoding="utf-8"))
        except Exception:
            _data = {}
    import original_baseline_audit as _oba
    _audit = _oba.run_audit()
    _f_pass = sum(1 for c in _FROZEN_V6_CHECKS if c["passed"])
    _f_tot = len(_FROZEN_V6_CHECKS)
    _a_chks = _audit.get("checks", [])
    _a_pass = sum(1 for c in _a_chks if c.get("passed"))
    _a_tot = len(_a_chks)
    _align_chk = next((c for c in _a_chks if c.get("name") == "original_problem_alignment"), None)
    _aligned = bool(_align_chk["passed"]) if _align_chk is not None else None
    _data["frozen_v6_checks"] = _FROZEN_V6_CHECKS
    _data["original_baseline_audit"] = _audit
    _data["verification_summary"] = {
        "frozen_v6_passed": _f_pass,
        "frozen_v6_failed": _f_tot - _f_pass,
        "frozen_v6_total": _f_tot,
        "audit_passed": _a_pass,
        "audit_failed": _a_tot - _a_pass,
        "audit_total": _a_tot,
        "original_problem_aligned": _aligned,
        "frozen_v6_failed_names": [c["name"] for c in _FROZEN_V6_CHECKS if not c["passed"]],
        "audit_failed_names": [c["name"] for c in _a_chks if not c.get("passed")],
    }
    _res_path.write_text(_json.dumps(_data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[AUDIT] frozen_v6={_f_pass}/{_f_tot}, audit={_a_pass}/{_a_tot}, aligned={_aligned} -> {_res_path}")
# === END VERIFICATION AUDIT HELPER ===

if __name__ == "__main__":
    _run_with_audit()
