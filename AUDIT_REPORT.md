# Code & Mathematical Proof Audit — `real-shift-heat-inversion`

**Audit Date:** 2026-12-13  
**Target Journals Assessed:** *Inverse Problems* / SINUM / SISC (Not JCP)  
**Overall Verdict:** **Strong Theoretical Paper for *Inverse Problems* or *SINUM*; SISC Moderate (Needs PDE Application); JCP Low**

## 1. Automated Integrity & Verification Checks
- `shasum -a 256 -c RESEARCH.sha256`: **PASS**
- Python syntax (`py_compile`, 35 files): **PASS**
- `python3 verify_results.py`: **PASS** — reproduces all 6 upper-vs-lower bound excesses (`0.225%–0.250%` at $N=9$, `0.0026%–0.0037%` at $N=22$, `0.0028%–0.0159%` at $N=35$).

## 2. Mathematical Proof Audit (`outputs/Renewal/mass.md`)
- **Strengths:** The joint minimax error $(1+o(1))\sqrt{\delta/L}$ and shift-count $(2/\pi^2 + o(1)) L\log L$ ($L=\log(1/\delta)$) for normalized real Laplace readings of bounded positive spectral measures is an elegant, sharp information-complexity result. Duality between affine weights (1) and total-variation-bounded signed measures on $[0, \infty]$ is clean and well-posed.
- **Key Gaps & Referee Risks:**
  1. **Scalar Oracle Model vs. Real PDE Cost:** Charging 1 unit per real shift ignores that solving $(sI+A)^{-1}u$ has vastly different conditioning across $s \in (0, \infty)$ (small $s$ is ill-conditioned when $A$ has near-zero eigenvalues).
  2. **Deterministic Adversarial Error vs. Statistical Noise:** The bound assumes deterministic $|e(s)| \le \delta$ fixed before randomization; stochastic/independent Gaussian measurement noise changes both rates and estimators.
  3. **Literature Priority Check Required:** Must carefully differentiate from classical real-axis Laplace inversion (Mellin/Airapetyan–Ramm, Epstein–Schotland 2008 *SIAM Review*, Carvalho Corso 2026, Deniskin–Poloni 2025).

## 3. Code & Numerical Experiment Audit
- The product optimizer hit its iteration limit twice in the 3 held-out runs, and the independent rule beat it in all 3 cases—indicating the cosine-product optimization is not yet numerically robust.
- No PDE-level numerical experiment is included here (only 1D spectral measure optimization).

## 4. Actionable Recommendations
1. Target *Inverse Problems* or *SIAM Journal on Numerical Analysis (SINUM)* rather than JCP.
2. Pair with a realistic PDE resolvent benchmark accounting for shift-dependent linear-solver cost (condition number / Krylov iterations) if targeting SISC.
