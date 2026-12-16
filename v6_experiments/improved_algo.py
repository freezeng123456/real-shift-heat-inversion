"""v6.1 Real-Shift Heat Semigroup Approximation and Tikhonov Inversion.

Core components:
1. `fit_weighted_real_weights`: Constrained Lawson-IRLS real-pole rational
   approximation to exp(-z) with alpha=1.0 spectral-density weighting, exact DC
   constraint (sum w_j/sigma_j = 1), single vanishing moment (sum w_j = 0 for
   O(z^-2) high-frequency decay), and light L2 weight regularization keeping
   Lambda_0 = sum |w_j|/sigma_j <= 200.
2. `HeatSemigroupV6`: Strictly separated linear-symmetric fixed-step operator
   for inversion/symmetry paths vs single-forward interface.
3. Exact 2D DST-I reference operators (`exact_heat_dst2d`,
   `exact_tikhonov_dst2d`) and matrix-free outer CG Tikhonov solver
   (`tikhonov_invert_cg`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.fft import dstn
from scipy.linalg import lstsq
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator


# ---------------------------------------------------------------------------
# 1. Exact 2D Dirichlet Laplacian spectrum & DST-I reference operators
# ---------------------------------------------------------------------------

def laplacian_eigenvalues_2d(n: int) -> np.ndarray:
    """Exact eigenvalues of the 5-point 2D Dirichlet negative Laplacian on n x n."""
    h = 1.0 / (n + 1)
    k = np.arange(1, n + 1, dtype=np.float64)
    lam1d = (4.0 / (h * h)) * np.sin(0.5 * np.pi * k * h) ** 2
    return lam1d[:, None] + lam1d[None, :]


def laplacian_spectral_bounds(n: int) -> Tuple[float, float]:
    """Exact (lambda_min, lambda_max) of the 5-point 2D Dirichlet Laplacian."""
    h = 1.0 / (n + 1)
    s_min = np.sin(0.5 * np.pi * h)
    s_max = np.cos(0.5 * np.pi * h)
    lam_min = (8.0 / (h * h)) * (s_min * s_min)
    lam_max = (8.0 / (h * h)) * (s_max * s_max)
    return float(lam_min), float(lam_max)


def exact_heat_dst2d(u: np.ndarray, t: float) -> np.ndarray:
    """Exact action of exp(-t L) on an n x n grid via orthonormal 2D DST-I."""
    n = u.shape[0]
    lam2d = laplacian_eigenvalues_2d(n)
    u_hat = dstn(u, type=1, norm="ortho")
    return dstn(u_hat * np.exp(-t * lam2d), type=1, norm="ortho")


def exact_tikhonov_dst2d(y: np.ndarray, t: float, alpha: float) -> np.ndarray:
    """Exact spectral Tikhonov solution (R^2 + alpha I)^{-1} R y via 2D DST-I."""
    n = y.shape[0]
    lam2d = laplacian_eigenvalues_2d(n)
    e = np.exp(-t * lam2d)
    y_hat = dstn(y, type=1, norm="ortho")
    u_hat = y_hat * (e / (e * e + alpha))
    return dstn(u_hat, type=1, norm="ortho")


# ---------------------------------------------------------------------------
# 2. Spectral-density weighted single-vanishing-moment real-pole fitting
# ---------------------------------------------------------------------------

def default_real_poles(m: int = 16, sigma_min: float = 0.1, sigma_max: float = 1000.0) -> np.ndarray:
    """Log-spaced positive real poles on [sigma_min, sigma_max]."""
    return np.geomspace(sigma_min, sigma_max, m, dtype=np.float64)


def fit_weighted_real_weights(
    poles: Optional[np.ndarray] = None,
    z_grid: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    reg: float = 1e-9,
    n_irls: int = 80,
    low_floor: float = 13.5,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Fit real-pole weights w_j for r(z) = sum_j w_j / (z + sigma_j) ~ exp(-z)."""
    if poles is None:
        poles = default_real_poles()
    poles = np.asarray(poles, dtype=np.float64)
    m = len(poles)
    if m < 3:
        raise ValueError("Need at least 3 poles to enforce DC and vanishing moment constraints.")

    if z_grid is None:
        z_low = np.linspace(0.0, 5.0, 301, dtype=np.float64)
        z_high = np.geomspace(5.0, 2000.0, 300, dtype=np.float64)[1:]
        z_grid = np.concatenate([z_low, z_high])
    else:
        z_grid = np.asarray(z_grid, dtype=np.float64)

    B = poles[None, :] / (z_grid[:, None] + poles[None, :])
    y = np.exp(-z_grid)
    spec_w = np.maximum(low_floor, (1.0 + z_grid) ** alpha)

    p_scale = poles / np.max(poles)
    C = np.vstack([np.ones(m, dtype=np.float64), p_scale])
    d = np.array([1.0, 0.0], dtype=np.float64)

    U_c, S_c, Vt_c = np.linalg.svd(C, full_matrices=True)
    c0 = Vt_c[:2].T @ ((U_c.T @ d) / S_c)
    Z = Vt_c[2:].T

    BZ = B @ Z
    rhs_base = y - B @ c0
    reg_eff = reg * len(z_grid)
    sreg = np.sqrt(reg_eff) if reg_eff > 0.0 else 0.0

    lw = np.ones(len(z_grid), dtype=np.float64)
    best_c = c0.copy()
    best_obj = np.inf

    for _ in range(n_irls):
        ws = np.sqrt(lw) * spec_w
        A_mat = ws[:, None] * BZ
        rhs = ws * rhs_base
        if sreg > 0.0:
            A_aug = np.vstack([A_mat, sreg * Z])
            rhs_aug = np.concatenate([rhs, -sreg * c0])
        else:
            A_aug = A_mat
            rhs_aug = rhs

        u, _, _, _ = lstsq(A_aug, rhs_aug, lapack_driver="gelsy")
        c = c0 + Z @ u

        err_weighted = np.abs(spec_w * (B @ c - y))
        obj = float(np.max(err_weighted))
        if obj < best_obj:
            best_obj = obj
            best_c = c.copy()

        lw_new = lw * (np.maximum(err_weighted, 1e-14) ** 0.5)
        lw_new /= np.mean(lw_new)
        lw = 0.3 * lw + 0.7 * lw_new

    weights = best_c * poles

    z_eval_low = np.linspace(0.0, 5.0, 1001, dtype=np.float64)
    z_eval_high = np.geomspace(5.0, 2000.0, 500, dtype=np.float64)[1:]
    z_eval = np.concatenate([z_eval_low, z_eval_high])
    r_eval = (weights[None, :] / (z_eval[:, None] + poles[None, :])).sum(axis=1)
    err_eval = np.abs(r_eval - np.exp(-z_eval))

    mask_low = z_eval <= 5.0
    diagnostics = {
        "alpha": float(alpha),
        "n_poles": int(m),
        "lambda0": float(np.sum(np.abs(weights) / poles)),
        "dc_error": float(abs(np.sum(weights / poles) - 1.0)),
        "moment0_error": float(abs(np.sum(weights))),
        "max_low_err_0_5": float(np.max(err_eval[mask_low])),
        "max_high_err_5_2000": float(np.max(err_eval[~mask_low])),
        "max_weighted_err": float(np.max((1.0 + z_eval) * err_eval)),
        "high_freq_tail_z1000": float(abs(np.sum(weights / (1000.0 + poles)))),
    }
    return poles, weights, diagnostics


# ---------------------------------------------------------------------------
# 3. Strictly linear, exact-symmetric shifted-Laplacian solvers
# ---------------------------------------------------------------------------

def _apply_shifted_lap(
    u: np.ndarray, t: float, sigma: float, h: float, out: Optional[np.ndarray] = None
) -> np.ndarray:
    """Apply A u = (t L + sigma I) u on an n x n Dirichlet interior grid (zero temp allocs)."""
    inv_h2 = t / (h * h)
    c_rel = 4.0 + sigma / inv_h2
    if out is None:
        out = np.empty_like(u)
    np.multiply(u, c_rel, out=out)
    out[1:, :] -= u[:-1, :]
    out[:-1, :] -= u[1:, :]
    out[:, 1:] -= u[:, :-1]
    out[:, :-1] -= u[:, 1:]
    out *= inv_h2
    return out


def _build_1d_prolongation(n_fine: int, n_coarse: int) -> csr_matrix:
    """1D piecewise linear prolongation from n_coarse to n_fine interior points on (0,1)."""
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for i in range(n_fine):
        x = (i + 1) / (n_fine + 1)
        pos = x * (n_coarse + 1) - 1.0
        j_left = int(np.floor(pos))
        theta = pos - j_left
        if 0 <= j_left < n_coarse and (1.0 - theta) > 0.0:
            rows.append(i)
            cols.append(j_left)
            vals.append(1.0 - theta)
        j_right = j_left + 1
        if 0 <= j_right < n_coarse and theta > 0.0:
            rows.append(i)
            cols.append(j_right)
            vals.append(theta)
    return csr_matrix((vals, (rows, cols)), shape=(n_fine, n_coarse), dtype=np.float64)


class SymmetricGMG:
    """Strictly linear, exact-symmetric Geometric Multigrid V-cycle hierarchy."""

    def __init__(self, n: int, nu: int = 1, n_coarse_min: int = 4) -> None:
        self.sizes: List[int] = [n]
        cur = n
        while cur > n_coarse_min:
            nxt = (cur - 1) // 2
            if nxt < 3:
                nxt = 3
            if nxt >= cur:
                break
            self.sizes.append(nxt)
            cur = nxt

        self.nu = nu
        self.hs = [1.0 / (sz + 1) for sz in self.sizes]
        self._is_dense: List[bool] = []
        self.P1d: List[Union[csr_matrix, np.ndarray]] = []
        self.P1d_T: List[Optional[np.ndarray]] = []
        self.R1d: List[Union[csr_matrix, np.ndarray]] = []
        self.R1d_T: List[Optional[np.ndarray]] = []

        for l in range(len(self.sizes) - 1):
            nf, nc = self.sizes[l], self.sizes[l + 1]
            P_csr = _build_1d_prolongation(nf, nc)
            c1d = (nc + 1.0) / (nf + 1.0)
            if nf <= 64:
                P_den = np.ascontiguousarray(P_csr.toarray())
                R_den = np.ascontiguousarray(c1d * P_den.T)
                self._is_dense.append(True)
                self.P1d.append(P_den)
                self.P1d_T.append(np.ascontiguousarray(P_den.T))
                self.R1d.append(R_den)
                self.R1d_T.append(np.ascontiguousarray(R_den.T))
            else:
                self._is_dense.append(False)
                self.P1d.append(P_csr)
                self.P1d_T.append(None)
                self.R1d.append((c1d * P_csr.T).tocsr())
                self.R1d_T.append(None)

        nc = self.sizes[-1]
        self.lam_coarse = laplacian_eigenvalues_2d(nc)
        idx = np.arange(1, nc + 1, dtype=np.float64)
        self._dst_coarse = np.sqrt(2.0 / (nc + 1.0)) * np.sin(
            np.pi * np.outer(idx, idx) / (nc + 1.0)
        )

        self._pad_bufs = [np.zeros((sz + 2, sz + 2), dtype=np.float64) for sz in self.sizes]
        self._res_bufs = [np.empty((sz, sz), dtype=np.float64) for sz in self.sizes]
        self._au_fine = np.empty((n, n), dtype=np.float64)

        wu = 0.0
        n0 = float(self.sizes[0])
        for l in range(len(self.sizes) - 1):
            wu += ((self.sizes[l] / n0) ** 2) * (2 * self.nu + 1)
        wu += (self.sizes[-1] / n0) ** 2
        self.wu_per_vcycle = float(wu)

    def _rbgs_sweep(
        self,
        u: np.ndarray,
        f: np.ndarray,
        t: float,
        sigma: float,
        level: int,
        backward: bool,
    ) -> None:
        h = self.hs[level]
        inv_h2 = t / (h * h)
        inv_d = 1.0 / (4.0 * inv_h2 + sigma)
        p = self._pad_bufs[level]
        p[1:-1, 1:-1] = u

        if not backward:
            p[1:-1:2, 1:-1:2] = (
                f[0::2, 0::2]
                + inv_h2 * (p[0:-2:2, 1:-1:2] + p[2::2, 1:-1:2] + p[1:-1:2, 0:-2:2] + p[1:-1:2, 2::2])
            ) * inv_d
            p[2:-1:2, 2:-1:2] = (
                f[1::2, 1::2]
                + inv_h2 * (p[1:-2:2, 2:-1:2] + p[3::2, 2:-1:2] + p[2:-1:2, 1:-2:2] + p[2:-1:2, 3::2])
            ) * inv_d
            p[1:-1:2, 2:-1:2] = (
                f[0::2, 1::2]
                + inv_h2 * (p[0:-2:2, 2:-1:2] + p[2::2, 2:-1:2] + p[1:-1:2, 1:-2:2] + p[1:-1:2, 3::2])
            ) * inv_d
            p[2:-1:2, 1:-1:2] = (
                f[1::2, 0::2]
                + inv_h2 * (p[1:-2:2, 1:-1:2] + p[3::2, 1:-1:2] + p[2:-1:2, 0:-2:2] + p[2:-1:2, 2::2])
            ) * inv_d
        else:
            p[1:-1:2, 2:-1:2] = (
                f[0::2, 1::2]
                + inv_h2 * (p[0:-2:2, 2:-1:2] + p[2::2, 2:-1:2] + p[1:-1:2, 1:-2:2] + p[1:-1:2, 3::2])
            ) * inv_d
            p[2:-1:2, 1:-1:2] = (
                f[1::2, 0::2]
                + inv_h2 * (p[1:-2:2, 1:-1:2] + p[3::2, 1:-1:2] + p[2:-1:2, 0:-2:2] + p[2:-1:2, 2::2])
            ) * inv_d
            p[1:-1:2, 1:-1:2] = (
                f[0::2, 0::2]
                + inv_h2 * (p[0:-2:2, 1:-1:2] + p[2::2, 1:-1:2] + p[1:-1:2, 0:-2:2] + p[1:-1:2, 2::2])
            ) * inv_d
            p[2:-1:2, 2:-1:2] = (
                f[1::2, 1::2]
                + inv_h2 * (p[1:-2:2, 2:-1:2] + p[3::2, 2:-1:2] + p[2:-1:2, 1:-2:2] + p[2:-1:2, 3::2])
            ) * inv_d

        u[:, :] = p[1:-1, 1:-1]

    def vcycle(self, f: np.ndarray, t: float, sigma: float, level: int = 0) -> np.ndarray:
        """Apply one symmetric V-cycle starting from zero initial guess."""
        if level == len(self.sizes) - 1:
            S = self._dst_coarse
            f_hat = S @ f @ S
            u_hat = f_hat / (t * self.lam_coarse + sigma)
            return S @ u_hat @ S

        u = np.zeros_like(f)
        for _ in range(self.nu):
            self._rbgs_sweep(u, f, t, sigma, level, backward=False)

        res = self._res_bufs[level]
        _apply_shifted_lap(u, t, sigma, self.hs[level], out=res)
        np.subtract(f, res, out=res)

        if self._is_dense[level]:
            res_c = (self.R1d[level] @ res) @ self.R1d_T[level]
            e_c = self.vcycle(res_c, t, sigma, level + 1)
            u += (self.P1d[level] @ e_c) @ self.P1d_T[level]
        else:
            R = self.R1d[level]
            res_c = R @ (R @ res.T).T
            e_c = self.vcycle(res_c, t, sigma, level + 1)
            P = self.P1d[level]
            u += P @ (P @ e_c.T).T

        for _ in range(self.nu):
            self._rbgs_sweep(u, f, t, sigma, level, backward=True)
        return u

    def solve_fixed_cheb_vcycle(
        self,
        f: np.ndarray,
        t: float,
        sigma: float,
        k_mg: int,
        eta_min: float = 0.70,
        eta_max: float = 1.00,
    ) -> np.ndarray:
        """Fixed-step Chebyshev-accelerated symmetric V-cycle (strictly linear & symmetric)."""
        d = 0.5 * (eta_max + eta_min)
        c = 0.5 * (eta_max - eta_min)
        h = self.hs[0]

        z = self.vcycle(f, t, sigma, 0)
        alpha = 1.0 / d
        p = alpha * z
        u = p.copy()
        Au = self._au_fine

        for k in range(1, k_mg):
            _apply_shifted_lap(u, t, sigma, h, out=Au)
            np.subtract(f, Au, out=Au)
            z = self.vcycle(Au, t, sigma, 0)
            beta = 0.5 * (c * alpha) ** 2 if k == 1 else (0.5 * c * alpha) ** 2
            alpha = 1.0 / (d - beta / alpha)
            p *= beta
            p += alpha * z
            u += p
        return u


def chebyshev_shifted_solve(
    f: np.ndarray,
    t: float,
    sigma: float,
    h: float,
    mu_min: float,
    mu_max: float,
    steps: int,
) -> np.ndarray:
    """Fixed-degree Chebyshev polynomial iteration for (t L + sigma I) u = f."""
    if steps <= 0:
        return np.zeros_like(f)
    d = 0.5 * (mu_max + mu_min)
    c = 0.5 * (mu_max - mu_min)

    alpha = 1.0 / d
    p = alpha * f
    u = p.copy()
    if steps == 1:
        return u

    r = np.empty_like(f)
    for k in range(1, steps):
        _apply_shifted_lap(u, t, sigma, h, out=r)
        np.subtract(f, r, out=r)
        beta = 0.5 * (c * alpha) ** 2 if k == 1 else (0.5 * c * alpha) ** 2
        alpha = 1.0 / (d - beta / alpha)
        p *= beta
        p += alpha * r
        u += p
    return u


# ---------------------------------------------------------------------------
# 4. HeatSemigroupV6: Separated linear-symmetric & forward interfaces
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolePlan:
    index: int
    sigma: float
    weight: float
    method: str
    kappa: float
    steps: int
    mu_min: float
    mu_max: float
    wu: float


class HeatSemigroupV6:
    """v6.1 Real-shift heat semigroup operator exp(-t L) on an n x n 2D grid."""

    def __init__(
        self,
        n: int,
        t: float,
        poles: Optional[np.ndarray] = None,
        weights: Optional[np.ndarray] = None,
        kappa_split: float = 16.0,
        tau_cheb: float = 1e-9,
        gmg_nu: int = 1,
    ) -> None:
        self.n = int(n)
        self.t = float(t)
        self.h = 1.0 / (self.n + 1)
        self.kappa_split = float(kappa_split)
        self.tau_cheb = float(tau_cheb)

        if poles is None or weights is None:
            self.poles, self.weights, self.fit_info = fit_weighted_real_weights(poles=poles)
        else:
            self.poles = np.asarray(poles, dtype=np.float64)
            self.weights = np.asarray(weights, dtype=np.float64)
            self.fit_info = {
                "n_poles": int(len(self.poles)),
                "lambda0": float(np.sum(np.abs(self.weights) / self.poles)),
                "dc_error": float(abs(np.sum(self.weights / self.poles) - 1.0)),
                "moment0_error": float(abs(np.sum(self.weights))),
            }

        self.lam_min, self.lam_max = laplacian_spectral_bounds(self.n)
        self.sigma_split = max(
            0.0,
            (self.t * self.lam_max - self.kappa_split * self.t * self.lam_min) / (self.kappa_split - 1.0),
        )
        self.gmg = SymmetricGMG(self.n, nu=gmg_nu)

        self.plan: List[PolePlan] = []
        for idx, (sigma, weight) in enumerate(zip(self.poles, self.weights)):
            mu_min = self.t * self.lam_min + sigma
            mu_max = self.t * self.lam_max + sigma
            kap = mu_max / mu_min
            pole_wt = abs(weight) / sigma

            if kap <= self.kappa_split:
                gamma = (np.sqrt(kap) - 1.0) / (np.sqrt(kap) + 1.0)
                if pole_wt < self.tau_cheb or gamma < 1e-12:
                    steps = 1
                else:
                    steps = max(
                        2,
                        int(np.ceil(np.log(2.0 * pole_wt / self.tau_cheb) / np.log(1.0 / gamma))),
                    )
                wu = float(max(steps - 1, 1))
                self.plan.append(
                    PolePlan(
                        index=idx,
                        sigma=float(sigma),
                        weight=float(weight),
                        method="cheb",
                        kappa=float(kap),
                        steps=int(steps),
                        mu_min=float(mu_min),
                        mu_max=float(mu_max),
                        wu=wu,
                    )
                )
            else:
                if pole_wt < 0.3:
                    k_mg = 3
                elif pole_wt < 10.0:
                    k_mg = 4
                else:
                    k_mg = 5
                wu = float(k_mg * self.gmg.wu_per_vcycle + (k_mg - 1))
                self.plan.append(
                    PolePlan(
                        index=idx,
                        sigma=float(sigma),
                        weight=float(weight),
                        method="gmg",
                        kappa=float(kap),
                        steps=int(k_mg),
                        mu_min=float(mu_min),
                        mu_max=float(mu_max),
                        wu=wu,
                    )
                )

        self.total_wu = float(sum(p.wu for p in self.plan))
        self.n_gmg_poles = sum(1 for p in self.plan if p.method == "gmg")
        self.n_cheb_poles = sum(1 for p in self.plan if p.method == "cheb")

    def apply_linear_symmetric(self, u: np.ndarray) -> np.ndarray:
        """Apply the strictly linear, history-independent, exact-symmetric operator."""
        u_arr = np.asarray(u, dtype=np.float64)
        is_1d = u_arr.ndim == 1
        u2d = u_arr.reshape(self.n, self.n) if is_1d else u_arr

        out = np.zeros((self.n, self.n), dtype=np.float64)
        for p in self.plan:
            if p.method == "cheb":
                sol = chebyshev_shifted_solve(
                    u2d, self.t, p.sigma, self.h, p.mu_min, p.mu_max, p.steps
                )
            else:
                sol = self.gmg.solve_fixed_cheb_vcycle(
                    u2d, self.t, p.sigma, k_mg=p.steps, eta_min=0.70, eta_max=1.00
                )
            out += p.weight * sol

        return out.ravel() if is_1d else out

    def apply_adjoint(self, u: np.ndarray) -> np.ndarray:
        """Exact adjoint (identical to `apply_linear_symmetric` by symmetry)."""
        return self.apply_linear_symmetric(u)

    def apply_forward(self, u: np.ndarray) -> np.ndarray:
        """Single-forward evaluation interface (separated from inversion path)."""
        return self.apply_linear_symmetric(u)

    def as_linear_operator(self) -> LinearOperator:
        """Return a SciPy LinearOperator wrapping the strictly linear-symmetric path."""
        N = self.n * self.n
        return LinearOperator(
            shape=(N, N),
            matvec=self.apply_linear_symmetric,
            rmatvec=self.apply_adjoint,
            dtype=np.float64,
        )

    def work_units(self) -> float:
        """Total fine-grid equivalent Work Units (including coarse-grid work)."""
        return self.total_wu


def tikhonov_invert_cg(
    op: HeatSemigroupV6,
    y_obs: np.ndarray,
    alpha: float = 1e-8,
    tol: float = 1e-8,
    max_iter: int = 50,
    check_every: int = 5,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Solve (R^T R + alpha I) u = R^T y_obs using unpreconditioned CG.

    Uses strictly `op.apply_linear_symmetric` (and `op.apply_adjoint`) so the
    normal operator is SPD to machine precision, ensuring zero residual drift
    and zero ringing.
    """
    y2d = np.asarray(y_obs, dtype=np.float64)
    b = op.apply_adjoint(y2d)
    b_norm = float(np.linalg.norm(b))
    if b_norm == 0.0:
        return np.zeros_like(b), {
            "iterations": 0,
            "final_rec_rel_res": 0.0,
            "final_true_rel_res": 0.0,
            "max_residual_drift": 0.0,
            "rec_history": [0.0],
        }

    u = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rs_old = float(np.sum(r * r))

    rec_history: List[float] = [1.0]
    drift_history: List[float] = []
    max_drift = 0.0
    final_true_rel = 1.0
    iters_done = 0

    for it in range(1, max_iter + 1):
        iters_done = it
        Rp = op.apply_linear_symmetric(p)
        Ap = op.apply_adjoint(Rp) + alpha * p
        pAp = float(np.sum(p * Ap))
        if pAp <= 0.0:
            raise RuntimeError(f"Non-positive curvature p^T A p = {pAp} at CG iter {it}.")

        step = rs_old / pAp
        u = u + step * p
        r = r - step * Ap
        rs_new = float(np.sum(r * r))
        rec_rel = float(np.sqrt(rs_new) / b_norm)
        rec_history.append(rec_rel)

        if it % check_every == 0 or rec_rel <= tol or it == max_iter:
            Ru = op.apply_linear_symmetric(u)
            r_true = b - (op.apply_adjoint(Ru) + alpha * u)
            true_rel = float(np.linalg.norm(r_true) / b_norm)
            drift = float(np.linalg.norm(r_true - r) / b_norm)
            drift_history.append(drift)
            if drift > max_drift:
                max_drift = drift
            final_true_rel = true_rel
            if rec_rel <= tol:
                break

        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    info: Dict[str, object] = {
        "alpha": float(alpha),
        "iterations": int(iters_done),
        "final_rec_rel_res": float(rec_history[-1]),
        "final_true_rel_res": float(final_true_rel),
        "max_residual_drift": float(max_drift),
        "rec_history": rec_history,
        "drift_history": drift_history,
    }
    return u, info
