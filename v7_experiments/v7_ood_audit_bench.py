"""v7 Out-of-Distribution (OOD) Unseen Matrices & Unseen Noise Stress-Test.

Tests ALL claimed advantages of Real-Shift KKT-VP (`vp_var`) on 3 NEVER-BEFORE-SEEN
SPD matrix families and 3 unseen noise regimes:
  U1: 3D High-Contrast Discontinuous-Channel Diffusion (16x16x16, N=4096, contrast 1e6)
  U2: Scale-Free Weighted Random Graph Laplacian (N=2500, power-law hub weights, non-grid!)
  U3: 2D Clustered-Small-Eigenvalue Stiff Diffusion (50x50, N=2500, 1e5 contrast + weak-bridge islands)

Noise regimes:
  N1: Deterministic inexact GMRES (tests KKT-VP vs Fix-MM vs SI-Lanczos on 1-vec, 32-p/v, par_solve_ms)
  N2: Adversarial sign-aligned scalar oracle noise eta_j = sign(w_j)*eps_j vs random uniform noise
  N3: Perturbed/noisy inner solver (1e-2 relative noise injected into inner solve output w) comparing
      inexact SI-Lanczos degradation vs vp_var zero-prior posterior certificate validity.
"""

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from v7_iter4_bench import (
    design_fixed_minimax,
    design_matched_vp_from_fixed,
    exact_quadform_reference,
    prebuild_real_shift_ilus,
    si_lanczos_with_precond,
)
from v7_iso_error_sweep import eval_real_shift_detailed

warnings.filterwarnings("ignore", category=RuntimeWarning)


def build_u1_3d_channels(nx=16, contrast=1e6, seed=101):
    """U1: 3D discontinuous high-contrast channels (16x16x16, N=4096)."""
    rng = np.random.default_rng(seed)
    kappa = np.ones((nx, nx, nx))
    # Discontinuous high-conductivity pipes + low-conductivity blocks
    kappa[2:6, :, 2:6] = contrast
    kappa[:, 9:13, 10:14] = contrast
    kappa[6:10, 4:12, 6:10] = 1e-2
    kappa *= np.exp(rng.uniform(-1.0, 1.0, size=(nx, nx, nx)))
    N = nx ** 3
    h2 = 1.0 / ((nx + 1) ** 2)
    diag = np.zeros((nx, nx, nx))
    rows, cols, vals = [], [], []
    for axis in range(3):
        sl0, sl1 = [slice(None)] * 3, [slice(None)] * 3
        sl0[axis], sl1[axis] = slice(0, nx - 1), slice(1, nx)
        k0, k1 = kappa[tuple(sl0)], kappa[tuple(sl1)]
        w = (2.0 * k0 * k1 / (k0 + k1) / h2).ravel()
        grid = np.arange(N).reshape((nx, nx, nx))
        u, v = grid[tuple(sl0)].ravel(), grid[tuple(sl1)].ravel()
        rows.extend([u, v]); cols.extend([v, u]); vals.extend([-w, -w])
        np.add.at(diag.ravel(), u, w); np.add.at(diag.ravel(), v, w)
        b0, b1 = [slice(None)] * 3, [slice(None)] * 3
        b0[axis], b1[axis] = 0, -1
        diag[tuple(b0)] += kappa[tuple(b0)] / h2
        diag[tuple(b1)] += kappa[tuple(b1)] / h2
    d_idx = np.arange(N)
    rows.append(d_idx); cols.append(d_idx); vals.append(diag.ravel())
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    return (A * (100.0 / float(np.median(diag)))).tocsc()


def build_u2_scale_free_graph(N=2500, m_attach=3, seed=202):
    """U2: Non-geometric Barabasi-Albert-like weighted graph Laplacian + small grounding."""
    rng = np.random.default_rng(seed)
    deg = np.zeros(N, dtype=float)
    rows, cols, vals = [], [], []
    # Initial clique
    for i in range(m_attach + 1):
        for j in range(i + 1, m_attach + 1):
            w = float(np.exp(rng.uniform(0.0, 9.0)))
            rows.extend([i, j]); cols.extend([j, i]); vals.extend([-w, -w])
            deg[i] += w; deg[j] += w
    counts = np.ones(N)
    for i in range(m_attach + 1, N):
        probs = counts[:i] / np.sum(counts[:i])
        targets = rng.choice(i, size=m_attach, replace=False, p=probs)
        for t in targets:
            # Heavy-tailed edge weights spanning ~1e5
            w = float(np.exp(rng.uniform(0.0, 11.5)))
            rows.extend([i, int(t)]); cols.extend([int(t), i]); vals.extend([-w, -w])
            deg[i] += w; deg[int(t)] += w
            counts[i] += 1; counts[int(t)] += 1
    # Small Dirichlet grounding on 2% of nodes so A > 0 with small eigenvalues
    ground = np.zeros(N)
    ground[rng.choice(N, size=max(5, N // 50), replace=False)] = 1.0
    d_idx = np.arange(N)
    r_all = np.concatenate([np.array(rows, dtype=int), d_idx])
    c_all = np.concatenate([np.array(cols, dtype=int), d_idx])
    v_all = np.concatenate([np.array(vals, dtype=float), deg + ground])
    A = sp.csc_matrix((v_all, (r_all, c_all)), shape=(N, N))
    return (A * (100.0 / float(np.median(deg + ground)))).tocsc()


def build_u3_clustered_islands(nx=50, contrast=1e5, seed=303):
    """U3: 2D weakly-coupled islands (creates clustered small eigenvalues in [0.01, 1.0])."""
    rng = np.random.default_rng(seed)
    kappa = np.full((nx, nx), 1.0)
    # 4 high-contrast islands separated by thin low-conductivity barriers (1e-3)
    kappa[nx // 2 - 1:nx // 2 + 1, :] = 1e-3
    kappa[:, nx // 2 - 1:nx // 2 + 1] = 1e-3
    kappa[5:20, 5:20] = contrast
    kappa[30:45, 30:45] = contrast
    kappa *= np.exp(rng.uniform(-0.5, 0.5, size=(nx, nx)))
    N = nx * nx
    h2 = 1.0 / ((nx + 1) ** 2)
    kx_e = 2.0 * kappa[:, :-1] * kappa[:, 1:] / (kappa[:, :-1] + kappa[:, 1:])
    ky_n = 2.0 * kappa[:-1, :] * kappa[1:, :] / (kappa[:-1, :] + kappa[1:, :])
    diag = np.zeros((nx, nx))
    rows, cols, vals = [], [], []
    i_e, j_e = np.meshgrid(np.arange(nx), np.arange(nx - 1), indexing="ij")
    u_e, v_e = (i_e * nx + j_e).ravel(), (i_e * nx + (j_e + 1)).ravel()
    w_e = (kx_e / h2).ravel()
    rows.extend([u_e, v_e]); cols.extend([v_e, u_e]); vals.extend([-w_e, -w_e])
    np.add.at(diag.ravel(), u_e, w_e); np.add.at(diag.ravel(), v_e, w_e)
    i_n, j_n = np.meshgrid(np.arange(nx - 1), np.arange(nx), indexing="ij")
    u_n, v_n = (i_n * nx + j_n).ravel(), ((i_n + 1) * nx + j_n).ravel()
    w_n = (ky_n / h2).ravel()
    rows.extend([u_n, v_n]); cols.extend([v_n, u_n]); vals.extend([-w_n, -w_n])
    np.add.at(diag.ravel(), u_n, w_n); np.add.at(diag.ravel(), v_n, w_n)
    # Weak Robin boundary so lowest eigenvalues cluster near 0.05..1
    diag[:, 0] += 0.05; diag[:, -1] += 0.05; diag[0, :] += 0.05; diag[-1, :] += 0.05
    d_idx = np.arange(N)
    rows.append(d_idx); cols.append(d_idx); vals.append(diag.ravel())
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    return (A * (100.0 / float(np.median(diag)))).tocsc()


def si_lanczos_noisy_inner(M_si, M_si_op, u, noise_lvl, rng, T=1.0, s0=1.0, k_steps=8, inner_rtol=1e-3):
    """SI-Lanczos where each inner solve suffers random perturbation ||e_k|| = noise_lvl * ||w_k||."""
    N = len(u)
    A_op = spla.LinearOperator((N, N), matvec=lambda v: M_si @ v)
    Q = np.zeros((N, k_steps + 1))
    alphas, betas = np.zeros(k_steps), np.zeros(k_steps)
    Q[:, 0] = u
    actual = 0
    for k in range(k_steps):
        w, _ = spla.gmres(A_op, Q[:, k], M=M_si_op, rtol=inner_rtol, atol=0.0, restart=30, maxiter=200)
        # Inject stochastic inner-solver noise (e.g. mixed-precision/noisy hardware/MC)
        e = rng.standard_normal(N)
        e *= (noise_lvl * float(np.linalg.norm(w))) / max(float(np.linalg.norm(e)), 1e-30)
        w = w + e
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
    evals_inv, evecs = sp.linalg.eigsh(sp.diags([betas[:actual - 1], alphas[:actual], betas[:actual - 1]], [-1, 0, 1]), k=actual - 1) if False else (None, None)
    from scipy.linalg import eigh_tridiagonal
    evals_inv, evecs = eigh_tridiagonal(alphas[:actual], betas[:actual - 1])
    lams = np.maximum(1.0 / np.maximum(evals_inv, 1e-300) - s0, 0.0)
    return float(np.sum((evecs[0, :] ** 2) * np.exp(-T * lams)))


def real_shift_noisy_inner(mats, ops, rule, u, noise_lvl, rng):
    """Real-shift var_raw under the EXACT SAME noisy inner solve perturbation!
    Crucially, var_raw recomputes residual r = u - M @ x_noisy, so the posterior bound
    |H_mu(s) - y_j| <= ||r||^2 STILL HOLDS RIGOROUSLY with ZERO priors!
    """
    N = len(u)
    ys, post_noise = [], 0.0
    for M, M_op, sj, ej, wj in zip(mats, ops, rule["s"], rule["eps"], rule["w"]):
        tol_r = max(1e-13, min(0.5, math.sqrt(float(ej))))
        A_op = spla.LinearOperator((N, N), matvec=lambda v, M_loc=M: M_loc @ v)
        x, _ = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
        e = rng.standard_normal(N)
        e *= (noise_lvl * float(np.linalg.norm(x))) / max(float(np.linalg.norm(e)), 1e-30)
        x_noisy = x + e
        r = u - M @ x_noisy
        rnrm = float(np.linalg.norm(r))
        ys.append(float(sj * (np.dot(u, x_noisy) + np.dot(x_noisy, r))))
        post_noise += abs(float(wj)) * (rnrm ** 2)
    val = float(rule["a"] + np.dot(rule["w"], ys))
    cert = float(rule["bias"] + post_noise)
    return val, cert


def run_ood():
    matrices = [
        ("U1_3D_Channels_16x16x16", build_u1_3d_channels()),
        ("U2_ScaleFree_Graph_2500", build_u2_scale_free_graph()),
        ("U3_2D_Clustered_Islands_50x50", build_u3_clustered_islands()),
    ]
    rng = np.random.default_rng(777)
    n_seeds = 5
    all_out = {}

    for mname, A in matrices:
        N = A.shape[0]
        lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
        print(f"\n================ {mname} (N={N}, nnz={A.nnz}, Gershgorin={lam_max_g:.2e}) ================")
        M_si = (A + sp.eye(N, format="csc")).tocsc()
        lu_exact = spla.splu(M_si)

        t0 = time.perf_counter()
        ilu_si = spla.spilu(M_si, drop_tol=1e-2, fill_factor=5)
        si_ilu_ms = (time.perf_counter() - t0) * 1000.0
        M_si_op = spla.LinearOperator((N, N), matvec=ilu_si.solve)

        fix_lo = design_fixed_minimax(delta=2e-4)
        vp_lo = design_matched_vp_from_fixed(fix_lo, np.sqrt(1.0 + lam_max_g / (fix_lo["s"] + 1.0)))
        mats_lo, ops_lo, lo_ilu_ms = prebuild_real_shift_ilus(A, fix_lo["s"])

        # Prepare 5 white_noise + 5 low-frequency (smoothed by (I+A)^{-1}) vectors
        m_res = {"meta": dict(N=N, nnz=A.nnz, lam_max_g=lam_max_g, si_ilu_ms=si_ilu_ms, lo_ilu_ms=lo_ilu_ms)}
        for vtype in ("lowfreq", "white_noise"):
            vecs, refs = [], []
            for _ in range(n_seeds):
                u = rng.standard_normal(N)
                if vtype == "lowfreq":
                    u = lu_exact.solve(u)
                u = u / np.linalg.norm(u)
                vecs.append(u)
                refs.append(exact_quadform_reference(lu_exact, u, T=1.0, s0=1.0))

            # --- N1: Deterministic Inexact GMRES ---
            n1 = {k: [] for k in ("fix_lo", "vp_lo", "si_k8_rt2e2", "si_k8_rt1e3")}
            for u, ref in zip(vecs, refs):
                for key, rule in (("fix_lo", fix_lo), ("vp_lo", vp_lo)):
                    val, cert, mv, seq_ms, par_ms, nc = eval_real_shift_detailed(mats_lo, ops_lo, rule, u)
                    n1[key].append(dict(abs_err=abs(val - ref), rel_err=abs(val - ref) / ref,
                                        cert_rel=cert / ref, cert_ok=(abs(val - ref) <= cert + 1e-15),
                                        mv=mv, seq_ms=seq_ms, par_ms=par_ms, nc=nc))
                for key, rt in (("si_k8_rt2e2", 2e-2), ("si_k8_rt1e3", 1e-3)):
                    val, mv, seq_ms, nc = si_lanczos_with_precond(M_si, M_si_op, u, k_steps=8, inner_rtol=rt)
                    n1[key].append(dict(abs_err=abs(val - ref), rel_err=abs(val - ref) / ref,
                                        mv=mv, seq_ms=seq_ms, par_ms=seq_ms, nc=nc))

            n1_sum = {}
            for k, recs in n1.items():
                ilu = lo_ilu_ms if "lo" in k else si_ilu_ms
                seq = float(np.mean([r["seq_ms"] for r in recs]))
                par = float(np.mean([r["par_ms"] for r in recs]))
                n1_sum[k] = dict(
                    rel_mean=float(np.mean([r["rel_err"] for r in recs])),
                    mv_mean=float(np.mean([r["mv"] for r in recs])),
                    total_1vec=ilu + seq, total_32p=ilu / 32.0 + seq,
                    par_ms=par, nc=int(sum(r["nc"] for r in recs)),
                    cert_ok_rate=(float(np.mean([r["cert_ok"] for r in recs])) if "cert_ok" in recs[0] else None),
                    cert_rel_mean=(float(np.mean([r["cert_rel"] for r in recs])) if "cert_rel" in recs[0] else None),
                )

            # --- N2: Unseen Scalar Oracle Noise (Adversarial Sign-Aligned vs Random Uniform) ---
            # Exact H_mu(s_j) via exact LU on each shift
            exact_lus = [spla.splu((A + float(sj) * sp.eye(N, format="csc")).tocsc()) for sj in fix_lo["s"]]
            adv_fix, adv_vp, unif_fix, unif_vp = [], [], [], []
            for u, ref in zip(vecs, refs):
                y_exact = np.array([float(sj * np.dot(u, lu.solve(u))) for sj, lu in zip(fix_lo["s"], exact_lus)])
                # Adversarial worst-case sign-aligned noise |eta_j| = eps_j
                f_adv_fix = float(fix_lo["a"] + np.dot(fix_lo["w"], y_exact + np.sign(fix_lo["w"]) * fix_lo["eps"]))
                f_adv_vp = float(vp_lo["a"] + np.dot(vp_lo["w"], y_exact + np.sign(vp_lo["w"]) * vp_lo["eps"]))
                adv_fix.append(abs(f_adv_fix - ref) <= fix_lo["risk"] + 1e-15)
                adv_vp.append(abs(f_adv_vp - ref) <= vp_lo["risk"] + 1e-15)
                # Random uniform noise in [-eps_j, +eps_j]
                eta_f = rng.uniform(-1.0, 1.0, size=len(fix_lo["s"])) * fix_lo["eps"]
                eta_v = rng.uniform(-1.0, 1.0, size=len(vp_lo["s"])) * vp_lo["eps"]
                unif_fix.append(abs(float(fix_lo["a"] + np.dot(fix_lo["w"], y_exact + eta_f)) - ref) / ref)
                unif_vp.append(abs(float(vp_lo["a"] + np.dot(vp_lo["w"], y_exact + eta_v)) - ref) / ref)

            # --- N3: Perturbed Inner Solve Noise (noise_lvl = 1e-3 and 1e-2) ---
            n3_sum = {}
            for nl in (1e-3, 1e-2):
                si_errs, vp_errs, vp_ok, vp_certs = [], [], [], []
                for u, ref in zip(vecs, refs):
                    fsi = si_lanczos_noisy_inner(M_si, M_si_op, u, nl, rng, k_steps=8, inner_rtol=1e-3)
                    fvp, cvp = real_shift_noisy_inner(mats_lo, ops_lo, vp_lo, u, nl, rng)
                    si_errs.append(abs(fsi - ref) / ref)
                    vp_errs.append(abs(fvp - ref) / ref)
                    vp_ok.append(abs(fvp - ref) <= cvp + 1e-15)
                    vp_certs.append(cvp / ref)
                n3_sum[f"noise_{nl:.0e}"] = dict(
                    si_rel_mean=float(np.mean(si_errs)), si_rel_max=float(np.max(si_errs)),
                    vp_rel_mean=float(np.mean(vp_errs)), vp_rel_max=float(np.max(vp_errs)),
                    vp_cert_ok_rate=float(np.mean(vp_ok)), vp_cert_rel_mean=float(np.mean(vp_certs)),
                )

            m_res[vtype] = dict(ref_mean=float(np.mean(refs)), N1_det=n1_sum,
                                N2_oracle=dict(adv_fix_ok=float(np.mean(adv_fix)), adv_vp_ok=float(np.mean(adv_vp)),
                                               unif_fix_rel=float(np.mean(unif_fix)), unif_vp_rel=float(np.mean(unif_vp))),
                                N3_noisy_inner=n3_sum)

            print(f"  [{vtype}, ref={np.mean(refs):.3e}]")
            print(f"    N1 fix_lo: rel={n1_sum['fix_lo']['rel_mean']:.2e}, mv={n1_sum['fix_lo']['mv_mean']:5.1f}, 32p={n1_sum['fix_lo']['total_32p']:5.1f}ms, par={n1_sum['fix_lo']['par_ms']:5.1f}ms, cert_ok={n1_sum['fix_lo']['cert_ok_rate']*100:.0f}%")
            print(f"    N1 vp_lo : rel={n1_sum['vp_lo']['rel_mean']:.2e}, mv={n1_sum['vp_lo']['mv_mean']:5.1f}, 32p={n1_sum['vp_lo']['total_32p']:5.1f}ms, par={n1_sum['vp_lo']['par_ms']:5.1f}ms, cert_ok={n1_sum['vp_lo']['cert_ok_rate']*100:.0f}%")
            print(f"    N1 si_2e2: rel={n1_sum['si_k8_rt2e2']['rel_mean']:.2e}, mv={n1_sum['si_k8_rt2e2']['mv_mean']:5.1f}, 32p={n1_sum['si_k8_rt2e2']['total_32p']:5.1f}ms, par={n1_sum['si_k8_rt2e2']['par_ms']:5.1f}ms")
            print(f"    N2 oracle: adv_ok(fix/vp)={np.mean(adv_fix)*100:.0f}%/{np.mean(adv_vp)*100:.0f}%, unif_rel(fix/vp)={np.mean(unif_fix):.2e}/{np.mean(unif_vp):.2e}")
            for nk, nv in n3_sum.items():
                print(f"    N3 {nk}: SI_rel={nv['si_rel_mean']:.2e} (max={nv['si_rel_max']:.2e}) | VP_rel={nv['vp_rel_mean']:.2e} (cert_ok={nv['vp_cert_ok_rate']*100:.0f}%, cert_rel={nv['vp_cert_rel_mean']:.2e})")

        all_out[mname] = m_res

    Path("/working_dir/c_5bdd29b886e937de/v7_ood_results.json").write_text(json.dumps(all_out, indent=2))
    print("\nSaved OOD results to v7_ood_results.json")


if __name__ == "__main__":
    run_ood()
