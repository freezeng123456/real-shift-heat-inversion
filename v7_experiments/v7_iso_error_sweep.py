"""Iso-Error Sweep Addendum (closes the coarse WT-07 gap + measures shift-parallel wall-clock)."""

import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from v7_iter4_bench import (
    build_high_contrast_2d,
    design_fixed_minimax,
    design_matched_vp_from_fixed,
    exact_quadform_reference,
    make_smooth_vector,
    prebuild_real_shift_ilus,
    prebuild_wt_complex_ilus_FIXED,
    si_lanczos_with_precond,
)


def eval_real_shift_detailed(mats, ops, rule, u):
    """Returns val, cert, mv_tot, seq_ms, max_shift_ms, nonconv."""
    N = len(u)
    ys, mv_tot, post_noise, nonconv = [], 0, 0.0, 0
    shift_ms = []
    for M, M_op, sj, ej, wj in zip(mats, ops, rule["s"], rule["eps"], rule["w"]):
        t0 = time.perf_counter()
        tol_r = max(1e-13, min(0.5, math.sqrt(float(ej))))
        mv = [0]
        def mvc(v, M_loc=M):
            mv[0] += 1
            return M_loc @ v
        A_op = spla.LinearOperator((N, N), matvec=mvc)
        x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
        if info != 0:
            nonconv += 1
        r = u - M @ x
        mv[0] += 1
        rnrm = float(np.linalg.norm(r))
        mv_tot += mv[0]
        ys.append(float(sj * (np.dot(u, x) + np.dot(x, r))))
        post_noise += abs(float(wj)) * (rnrm ** 2)
        shift_ms.append((time.perf_counter() - t0) * 1000.0)
    val = float(rule["a"] + np.dot(rule["w"], ys))
    cert = float(rule["bias"] + post_noise)
    return val, cert, mv_tot, float(sum(shift_ms)), float(max(shift_ms)), nonconv


def eval_wt_detailed(z_pts, dz_pts, h_wt, mats, ops, u, T=1.0, rtol=1e-2):
    """Returns val, mv_tot, seq_ms, max_shift_ms, nonconv."""
    N = len(u)
    uc = u.astype(np.complex128)
    mv_tot, acc, nonconv = 0, 0.0 + 0.0j, 0
    shift_ms = []
    for z, dz, M_c, M_op in zip(z_pts, dz_pts, mats, ops):
        t0 = time.perf_counter()
        mv = [0]
        def mvc(v, M_loc=M_c):
            mv[0] += 1
            return M_loc @ v
        A_op = spla.LinearOperator((N, N), matvec=mvc, dtype=np.complex128)
        x, info = spla.gmres(A_op, uc, M=M_op, rtol=rtol, atol=0.0, restart=30, maxiter=200)
        if info != 0:
            nonconv += 1
        mv_tot += mv[0]
        acc += np.exp(z * T) * np.vdot(uc, x) * dz
        shift_ms.append((time.perf_counter() - t0) * 1000.0)
    val = float(np.real((h_wt / (math.pi * 1j)) * acc))
    return val, mv_tot, float(sum(shift_ms)), float(max(shift_ms)), nonconv


def run_iso_sweep():
    nx = 60
    A = build_high_contrast_2d(nx=nx, contrast=1e6, aniso=50.0, seed=42)
    N = A.shape[0]
    lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
    s0 = 1.0
    M_si = (A + s0 * sp.eye(N, format="csc")).tocsc()
    lu_exact = spla.splu(M_si)

    t0 = time.perf_counter()
    ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
    si_ilu_ms = (time.perf_counter() - t0) * 1000.0
    M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)

    # Real-shift rules across 3 deltas to build a smooth Pareto curve
    real_cfgs = {}
    for tag, delta in (("hi", 1e-5), ("mid", 5e-5), ("lo", 2e-4)):
        fr = design_fixed_minimax(delta=delta)
        vr = design_matched_vp_from_fixed(fr, np.sqrt(1.0 + lam_max_g / (fr["s"] + 1.0)))
        mats, ops, ilu_ms = prebuild_real_shift_ilus(A, fr["s"])
        real_cfgs[tag] = (fr, vr, mats, ops, ilu_ms)

    # WT-07 across N=3, 4, 6 with coarse & fine tolerances (closing the coarse gap!)
    wt_cfgs = {}
    for N_nodes in (3, 4, 6):
        wt_cfgs[N_nodes] = prebuild_wt_complex_ilus_FIXED(A, T=1.0, N_nodes=N_nodes)

    rng = np.random.default_rng(2026)
    n_seeds = 10
    out = {}

    for vtype in ("smooth_lowfreq", "white_noise"):
        vecs, refs = [], []
        for _ in range(n_seeds):
            u = make_smooth_vector(nx, rng) if vtype == "smooth_lowfreq" else rng.standard_normal(N)
            u = u / np.linalg.norm(u)
            vecs.append(u)
            refs.append(exact_quadform_reference(lu_exact, u, T=1.0, s0=s0))

        rows = {}

        def rec_add(name, rel, mv, ilu_ms, seq_ms, par_ms, nc, cert_rel=None):
            rows.setdefault(name, []).append(
                dict(rel=rel, mv=mv, ilu_ms=ilu_ms, seq_ms=seq_ms, par_ms=par_ms, nc=nc, cert_rel=cert_rel)
            )

        for u, ref in zip(vecs, refs):
            for tag in ("hi", "mid", "lo"):
                fr, vr, mats, ops, ilu_ms = real_cfgs[tag]
                for prefix, rule in (("fix", fr), ("vp", vr)):
                    val, cert, mv, seq_ms, par_ms, nc = eval_real_shift_detailed(mats, ops, rule, u)
                    rec_add(f"{prefix}_{tag}(m={rule['m']})", abs(val - ref) / ref, mv, ilu_ms,
                            seq_ms, par_ms, nc, cert / ref)

            for nm, k_si, rt_si in (
                ("si_k6_rt5e2", 6, 5e-2), ("si_k8_rt5e2", 8, 5e-2),
                ("si_k8_rt2e2", 8, 2e-2), ("si_k8_rt1e3", 8, 1e-3),
                ("si_k12_rt1e4", 12, 1e-4),
            ):
                val, mv, seq_ms, nc = si_lanczos_with_precond(M_si, M_si_op, u, k_steps=k_si, inner_rtol=rt_si)
                rec_add(nm, abs(val - ref) / ref, mv, si_ilu_ms, seq_ms, seq_ms, nc)

            for N_nodes, rtol in (
                (3, 5e-2), (3, 2e-2), (3, 1e-2),
                (4, 1e-1), (4, 5e-2), (4, 2e-2), (4, 1e-2), (4, 1e-3),
                (6, 1e-2), (6, 1e-3),
            ):
                z_p, dz_p, h_w, m_w, o_w, ims = wt_cfgs[N_nodes]
                val, mv, seq_ms, par_ms, nc = eval_wt_detailed(z_p, dz_p, h_w, m_w, o_w, u, rtol=rtol)
                rec_add(f"wt_N{N_nodes}_rt{rtol:.0e}", abs(val - ref) / ref, mv, ims, seq_ms, par_ms, nc)

        summary = {}
        print(f"\n=== ISO-ERROR SWEEP: {vtype} (10 seeds, ref mean={np.mean(refs):.4e}) ===")
        print(f"{'Method':18s} | {'rel_mean':>9s} | {'mv':>6s} | {'ILU':>5s} | {'1-vec':>6s} | {'32-p/v':>6s} | {'par_ms':>6s} | {'nc':>2s}")
        for nm, recs in rows.items():
            ilu = recs[0]["ilu_ms"]
            seq = float(np.mean([r["seq_ms"] for r in recs]))
            par = float(np.mean([r["par_ms"] for r in recs]))
            rel = float(np.mean([r["rel"] for r in recs]))
            mv = float(np.mean([r["mv"] for r in recs]))
            nc = int(sum(r["nc"] for r in recs))
            c_rel = float(np.mean([r["cert_rel"] for r in recs])) if recs[0]["cert_rel"] is not None else None
            summary[nm] = dict(
                rel_mean=rel, mv_mean=mv, ilu_ms=ilu, solve_ms=seq,
                total_1vec_ms=ilu + seq, total_32p_ms=ilu / 32.0 + seq,
                par_solve_ms=par, nc=nc, cert_rel=c_rel,
            )
            print(
                f"{nm:18s} | {rel:9.3e} | {mv:6.1f} | {ilu:5.1f} | {ilu+seq:6.1f} | "
                f"{ilu/32.0+seq:6.1f} | {par:6.1f} | {nc:2d}"
            )
        out[vtype] = summary

    Path("/working_dir/c_5bdd29b886e937de/v7_iso_error_results.json").write_text(json.dumps(out, indent=2))
    print("\nSaved iso-error sweep to v7_iso_error_results.json")


if __name__ == "__main__":
    run_iso_sweep()
