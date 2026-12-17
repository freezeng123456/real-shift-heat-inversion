# Paper #1 Notation & Consistency Audit (`paper1/NOTATION_AUDIT.md`)

Audit of notation, assumptions, and proof-file mappings across `outputs/Renewal/mass.md`,
`work/replication/variable_precision.md`, `work/replication/fresh_scalar_critique.md`,
`work/replication/sharp_lower_audit.md`, and `work/replication/path_scalar_count.md`.

## 1. Unified Notation Table

| Concept | Unified Paper #1 Symbol | Source Drift Resolved |
| :--- | :--- | :--- |
| Spectral measure class | $\mu \in \Mclass$ (nonnegative Borel, $\mu([0,\infty)) \le 1$) | `mass.md` uses mass $\le 1$ / probability; `variable_precision.md` uses probability (proven equivalent). |
| Target heat response | $f_\mu(T) = \int_0^\infty e^{-T\lambda}\,d\mu(\lambda)$ (w.l.o.g. $T=1$) | Unified across `mass.md` ($f(T)$) and `variable_precision.md` ($f_\mu$). |
| Normalized real Laplace reading | $H_\mu(s) = \int_0^\infty \frac{s}{s+\lambda}\,d\mu(\lambda)$ | Unified across `mass.md` ($Y(s), H(s)$) and `path_scalar_count.md` ($h(z)$). |
| Fixed-precision log tolerance | $L = \log(1/\delta)$, $t = L/\pi$, $\ell = \log L$ | Consistent with `mass.md` and `sharp_lower_audit.md`. |
| Minimax accuracy scale | $S_0(\delta) = \sqrt{\delta/L}$ | Avoids collision with shift set $S$ in `variable_precision.md`. |
| Interaction potential kernel | $K(z) = -\log|\tanh(z/4)|$, $\int_\R K(x)\,dx = \pi^2$ | Consistent across `sharp_count.md` and `variable_precision.md`. |
| Variable-precision budget | $B = \sum_j b_j$, $T_B = \sqrt{B}$, $\theta = \sqrt{\log\sqrt{2}}$ | Renamed $T \to T_B$ in Section 4 to avoid collision with heat time $T$! |
| Spectral counting function | $N_\mu(X) = \#\{x \in \supp(\mu) : x \le X\}$ | Matches `path_scalar_count.md`. |

## 2. Closed Referee / Measurability Gaps

1. **Borel-record measurability** (flagged in `fresh_scalar_critique.md`):
   Explicitly stated as Assumption 2.1 in Section 2 (admissible error records
   $e : (0,\infty) \to [-\delta, \delta]$ are Borel measurable and decision rules
   are measurable, or risk is interpreted via outer expectation). Since the lower
   construction uses piecewise-constant Borel records and the upper schedule is
   deterministic and finite, all constants hold identically under all three conventions.
2. **Exact-arithmetic vs. binary64 scope** (flagged in `mass-results.md`):
   Theorems 1–4 are exact-real information bounds; Section 5 explicitly reports
   both 65-digit `mpmath` / Arb interval-certified exact-evaluation risks and
   worst-case binary64 dot-product roundoff bounds ($\le 5.8\times 10^{-11}$ at $\delta=10^{-10}$).
3. **Three-regime precision clarification** (validated in `paper1_experiments/`):
   Section 4 & 5 explicitly distinguish: (a) ceiling-limited fixed precision
   ($B = mL \sim \frac{2}{\pi^2}L^2\log L$), (b) uncapped uniform precision
   ($b_j \equiv B/m$, already $O(L^2)$), and (c) non-uniform variable precision
   (achieving the sharp constant $\theta = \sqrt{\log\sqrt{2}}$).
4. **BibTeX verification reminder**:
   Three 2026 arXiv preprints (`2603.00764`, `2606.07004`, `2609.06243`) have
   `note = {Verify exact author list before final journal submission}` in
   `references.bib` so exact author names are double-checked before submission.

## 3. 1-to-1 Proof File Mapping

- Theorem 1(a) (full-axis accuracy): `work/replication/bounded_inverse.md` + `product_audit.md`
- Theorem 1(b) (sufficiency schedule): `work/replication/sharp_schedule.md` + `sharp_grid_audit.md`
- Theorem 1(c) (necessity, det. & rand.): `work/replication/sharp_count.md` + `random_sharp.md` + `sharp_lower_audit.md`
- Theorem 2 (affine minimax duality): `outputs/Renewal/mass.md` (§ "How to turn readings into a prediction")
- Theorem 3 (variable-precision bit cost): `work/replication/variable_precision.md`
- Theorem 4 (1D Weyl structural boundary): `work/replication/path_scalar_count.md` + `fresh_scalar_critique.md`
