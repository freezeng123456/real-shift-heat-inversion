# Paper #1 Consolidation & v7 Research Charter (`real-shift-heat-inversion`)

- **Repository**: `~/Developer/research-11/real-shift-heat-inversion` (base HEAD `b52c3cb`, `verify_results.py` green)
- **Date Locked**: 2026-12-16
- **Target Venue (Paper #1)**: *Foundations of Computational Mathematics (FoCM)* or *SIAM Journal on Numerical Analysis (SINUM)* (backup: *Mathematics of Computation*)
- **Execution Window**: 6 weeks (2026-12-16 to 2027-01-27)

## 1. Locked-In Single Main Thread (Paper #1)

**Sharp Information-Based Complexity of Real-Shift Heat Inversion: Fixed-Precision Query Counts, Variable-Precision Bit Costs, and Certified Finite Rules.**

Estimate $f(T) = \int_0^\infty e^{-T\lambda}\,d\mu(\lambda)$ for an unknown nonnegative spectral measure $\mu$ of total mass at most $1$, given noisy positive real normalized Laplace readings $Y(s) = \int_0^\infty \frac{s}{s+\lambda}\,d\mu(\lambda) + e(s)$ with deterministic absolute error $|e(s)| \le \delta$ (fixed record prior to any randomization).

- **Fixed-precision sharp constants** (`outputs/Renewal/mass.md`): minimax error $(1+o(1))\sqrt{\delta/L}$ and necessary/sufficient real-shift count $(2/\pi^2 + o(1)) L\log L$, where $L = \log(1/\delta)$.
- **Variable-precision sharp constant** (`work/replication/variable_precision.md`): paying cost $b$ for tolerance $e^{-b}$ yields $-\log E(B)/\sqrt{B} \to \sqrt{\log\sqrt{2}}$, i.e., total bit cost $(1/(2\log 2) + o(1)) L^2$, strictly beating fixed-precision $O(L^2\log L)$ by concentrating precision near the central frequency.
- **Certified finite-noise rules** (`outputs/Renewal/mass-results.md`): interval-certified minimax rules within $0.25\%$ of the all-frequency lower bound at $\delta \in \{7.5\times 10^{-4}, 3\times 10^{-6}, 2\times 10^{-8}\}$.

## 2. 2025–2026 Literature Differentiation & Unique Moat

1. **Carvalho Corso (2026)**, *A generalized three lines lemma in Hardy-like spaces* (Complex Anal. Oper. Theory 20(6)): provides sharp strip inequalities in Hardy-like spaces, but does not resolve joint query-count complexity, randomized fixed-record lower bounds, or variable-precision bit cost for real-axis heat inversion.
2. **Deniskin & Poloni (Oct 2025, arXiv:2510.14799)**, *Error analysis of Abate–Whitt methods for Inverse Laplace Transforms*: links Abate–Whitt inversion to rational approximation (AAA) with complex poles/residues for queuing/fluid models, rather than positive real-axis minimax query complexity under deterministic noise.
3. **Weighted Laplace Spaces & Rational Approximation (Sep 2026, arXiv:2609.06243v1)** & **Optimal Stochastic Krylov Trace Estimation (Jun 2026, arXiv:2606.07004v1)**: focus on randomized matrix-function trace estimation and Krylov/rational error bounds, without sharp positive-real information-theoretic lower bounds or variable-precision bit complexity.
4. **Lattice QCD Real-Axis Quadrature (Mar 2026, arXiv:2603.00764v1)** & **Smeared Spectral Function Minimax Bounds (Nov 2026, Phys. Rev. / APS)**: motivate real-axis noisy Laplace inversion in physics, but do not establish matching asymptotic query-count or variable-precision constants.

**Unique Moat**: Exact matching leading constants ($1$, $2/\pi^2$, $1/(2\log 2)$) across deterministic and randomized adaptive real-shift algorithms, paired with rigorous interval-arithmetic finite-$\delta$ certificates and an explicit structural boundary showing when spectral density constraints break the unrestricted lower bound.

## 3. Pruning & Isolation Decision

- **Keep & Freeze for Paper #1**:
  - `outputs/Renewal/mass.md`, `outputs/Renewal/mass-results.md`
  - `work/replication/variable_precision.md`, `path_scalar_count.md`, `fresh_scalar_critique.md`, `sharp_lower_audit.md`, and the verified proof chain (`bounded_inverse.md`, `sharp_schedule.md`, `sharp_count.md`, `random_sharp.md`, `product_audit.md`)
  - Frozen benchmark & interval verifier (`work/replication/mass_test/`, `mass_compare/`, `mass_rule/`, `mass_cert/`, `verify_results.py`)
- **Archive Out of Paper #1 (Do Not Mix Into Manuscript)**:
  - `v2_experiments/`–`v6_experiments/` (2D uniform-grid Dirichlet Laplacian forward heat-semigroup solver). On 2D uniform grids, DST-I and matrix-free Lanczos dominate, and rational $O(z^{-2})$ tails fail output relative error on high-frequency initial data ($2.55\times 10^6$ on $64^2$).
  - `outputs/Renewal/laplace.md` & `cone-audit.md` (mode-limited fractional Pick-matrix branch): keep as separate standalone note/future work, not mixed into Paper #1's bounded-mass main story.
- **Salvage for Paper #2 Only**:
  - Automatic $s_{\min}$ Pareto lower-bound bisection (`v3`) and shift-adaptive iterative tolerances (`v4`).

## 4. Four Core Pillars of Paper #1

1. **Pillar 1 — Sharp Fixed-Precision Minimax Complexity**:
   Consolidate `bounded_inverse.md`, `sharp_schedule.md`, `sharp_count.md`, and `random_sharp.md` into a self-contained theorem sequence with explicit Borel-record / measurability assumptions (per `fresh_scalar_critique.md`).
2. **Pillar 2 — Variable-Precision Bit Complexity**:
   Integrate `variable_precision.md` directly as Section 5 of Paper #1, proving $-\log E(B)/\sqrt{B}\to\sqrt{\log\sqrt{2}}$ and highlighting the conceptual jump from $O(L^2\log L)$ to $(1/(2\log 2)+o(1))L^2$.
3. **Pillar 3 — Certified Finite Rules & High-Precision Scaling Verification**:
   Keep the frozen 3-tier certified comparison ($\delta\in\{7.5\times 10^{-4}, 3\times 10^{-6}, 2\times 10^{-8}\}$), and add two targeted non-frozen extensions:
   - Push `mass_compare/rule.py` + `mass_cert/cert.py` to $\delta = 10^{-9}, 10^{-10}$ (removing the hard-coded $10^{-8}$ floor in a separate script) to verify finite-$\delta$ approach to $\sqrt{\delta/L}$ and $(2/\pi^2)L\log L$.
   - Add a clean numerical verification of the variable-precision design (`variable_precision.md` §2) demonstrating concrete bit-cost reduction over fixed-precision schedules at matched worst-case error.
4. **Pillar 4 — Structural Boundary Theorem (Weyl-Count Caveat)**:
   Include `path_scalar_count.md` as a concise final section ("When Spectral Structure Breaks the Unrestricted Barrier"): prove that 1D elliptic spectral density $N_\mu(X)\le C(1+\sqrt{X})$ reduces required shifts to $m\asymp L/\log L$ and error to $\delta^{1-o(1)}$, cleanly framing open problems for Paper #2.

## 5. Deferred to Paper #2

- **Track A (Algorithmic / Scientific Computing — *SISC* / *SINUM*)**:
  Shift-dependent variable-precision inexact solver minimizing worst-case error under solver work $\sum_j c(s_j)\log(1/\epsilon_j) \le B$, benchmarked on **3D high-contrast unstructured SPD diffusion (SPE10)** and **stiff matrix heat-kernel trace / quadratic-form estimation** ($\mathrm{tr}(e^{-TA})$, $u^T e^{-TA}u$) vs. SLQ and complex contours.
- **Track B (Pure / Statistical Theory — *FoCM* / *Inverse Problems*)**:
  (i) $d$-dimensional Weyl-law complexity phase transition for $N_\mu(X)\le C(1+X^{d/2})$ with matching lower bounds and polynomial-time estimators; (ii) independent stochastic noise with total sample budget $\sum_j \sigma_j^{-2} \le B$ (precision $O(1/\sqrt{N_j})$) and adaptive vs. non-adaptive separation.

## 6. 6-Week Execution Contract (2026-12-16 to 2027-01-27)

- **Week 1 (12/16–12/22)**: Freeze charter; create clean `paper1/` LaTeX skeleton and verification manifest; audit Borel measurability & notation consistency across `mass.md`, `variable_precision.md`, and `path_scalar_count.md`.
- **Week 2 (12/23–12/29)**: Draft Sections 1–4 (Introduction with 2025–2026 literature comparison, Fixed-Precision Accuracy & Sufficiency, Deterministic & Randomized Necessity).
- **Week 3 (12/30–01/05)**: Draft Section 5 (Variable-Precision Complexity) and Section 6 (Weyl-Count Boundary Theorem).
- **Week 4 (01/06–01/12)**: Run Pillar 3 numerical extensions ($\delta=10^{-9}, 10^{-10}$ certified scaling + variable-precision vs. fixed-precision bit-budget experiment) without modifying frozen `work/replication/mass_test/` hashes.
- **Week 5 (01/13–01/19)**: End-to-end proof audit, figure/table polishing, and clean artifact packaging (`verify_results.py` + Paper #1 reproducibility script).
- **Week 6 (01/20–01/27)**: arXiv preprint release and submission to *FoCM* / *SINUM*; kick off Paper #2 Track A/B scoping.
