"""
04_real-shift-heat-inversion (v5.1) reproducible benchmark & red-team suite.
"""

from __future__ import annotations

import json
import time

import numpy as np
from scipy.fft import dstn, idstn

from improved_algo import (
    build_2d_laplacian,
    build_dense_rg_pole_table,
    lookup_poles_with_fallback,
    shifted_complex_minres_v51,
    single_pass_shifted_cg_v51,
)


def apply_exact_heat_dst(u: np.ndarray, lam_2d: np.ndarray, t: float = 1.0) -> np.ndarray:
    n = lam_2d.shape[0]
    u_hat = dstn(u.reshape(n, n), type=1, norm="ortho")
    return idstn(np.exp(-t * lam_2d) * u_hat, type=1, norm="ortho").ravel()


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202605)
    results = {"red_team_v5": {}, "benchmarks": {}}

    # Build dense R_g lookup table (4-5 pts/decade)
    table = build_dense_rg_pole_table(delta_eval=1e-4, m_base=8)
    results["red_team_v5"]["rg_table_entries"] = {
        str(k): {"m": v["m"], "linf_err": v["linf_err"], "fallback_used": v["fallback_used"]}
        for k, v in table.items()
    }

    # Red-Team 1: Complex-pole Shifted-MINRES residual accuracy on 64x64 SPD Laplacian
    A64, _, _, _ = build_2d_laplacian(64, lmax_target=100.0)
    b64 = rng.standard_normal(64 * 64)
    b64 /= np.linalg.norm(b64)
    c_shifts = np.array([1.5 + 2.5j, 4.0 - 6.0j, 12.0 + 8.0j], dtype=np.complex128)
    Xc, info_c = shifted_complex_minres_v51(A64, b64, c_shifts, rtol=1e-8)
    max_res_c = max(
        float(np.linalg.norm((A64 @ Xc[:, j] + c_shifts[j] * Xc[:, j]) - b64) / np.linalg.norm(b64))
        for j in range(len(c_shifts))
    )
    assert max_res_c < 1e-7, f"Complex Shifted-MINRES residual failed: {max_res_c}"
    results["red_team_v5"]["complex_shifted_minres_64x64"] = {
        "max_rel_residual": max_res_c,
        **info_c,
    }

    # Benchmark: End-to-end Single-Pass Shifted-CG on 128x128 and 256x256
    for n in (128, 256):
        A, lam_2d, lmin, lmax = build_2d_laplacian(n, lmax_target=100.0)
        u = rng.standard_normal(n * n)
        u /= np.linalg.norm(u)
        y_ex = apply_exact_heat_dst(u, lam_2d, t=1.0)

        sel = lookup_poles_with_fallback(table, t_lmax=lmax * 1.05, t=1.0)
        tols = np.clip(0.15 * 1e-4 * sel["shifts"] / (len(sel["shifts"]) * np.maximum(np.abs(sel["weights"]), 1e-12)), 1e-10, 1e-2)
        y_v51, info = single_pass_shifted_cg_v51(A, u, sel["shifts"], sel["weights"], tols)
        op_err = float(np.linalg.norm(y_v51 - y_ex) / np.linalg.norm(u))
        rel_err = float(np.linalg.norm(y_v51 - y_ex) / np.linalg.norm(y_ex))
        assert op_err < 1.5e-4, f"Heat eval operator error failed at {n}x{n}: {op_err}"
        results["benchmarks"][f"heat_{n}x{n}"] = {
            "op_err": op_err,
            "rel_err": rel_err,
            "m_poles": sel["m"],
            "matvecs": info["matvecs"],
            "time_ms": round(info["elapsed_s"] * 1000.0, 2),
        }

    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
