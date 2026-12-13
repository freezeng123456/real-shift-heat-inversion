# Independent check of the sharp real-scalar theorem

I checked [the claim](../../outputs/Renewal/mass.md) against the four primary derivations below without consulting prior audits or numerical results. I found no invalid conditioning, phase error or change to either leading constant in the stated unrestricted model. The material restriction emerges on transfer to paths. A fixed interval and a positive ellipticity lower bound exclude the arbitrary low-frequency spectral populations used by the proof. [A separate recovery bound](path_scalar_count.md) shows that even the *conclusion* changes for those paths.

## Fixed-record randomization

The most plausible failure would be treating the posterior on the legal, positive, clipped prior as Gaussian. [The randomized proof](random_sharp.md) avoids that step. Conditional on the seed, every visited bin is chosen from the past. For a fresh bin subtract its prior mean and divide by \(\epsilon\) to obtain a number \(d_i\) and row \(M_i\). For any realized finite history the auxiliary posterior is proportional to
\[
 \exp\!\left[-\frac{\|Z\|^2}{2}
             -\frac{\|d-MZ\|^2}{2\delta^2}\right].
\]
To verify this even at adaptive stops, induct over fresh bins using their independent noise. The events specifying a row, repeating a bin, extending an incompatible history by dummy return, and stopping are determined by the past observations and seed. Conditional on their values these events insert no factor depending on \(Z\). No assertion about the law of \(Z\) conditional on the design **alone** would suffice.

Three attacks on the reduction did not succeed.

1. **Choosing the measure after seeing the seed.** A common \(J=O(L^2)\) support is fixed before the seed. The local signed witness only certifies a lower bound on a quadratic form for the realized posterior. The Chebyshev cardinal bound \(2\) gives \(\|b\|_2=O(L)\). Analyticity on the parameter-two ellipses gives \(O(L2^{-6L})=o(\delta)\) uniformly over real shifts, plus the discarded tail error. Thus with \(Pb=b\) and \(V=(I+\delta^{-2}M^TM)^{-1}\),
   \[
    \epsilon\|V^{1/2}Pv\|_2
    \ge \epsilon\,\frac{|v^Tb|}{(\|b\|_2^2+\delta^{-2}\|Mb\|_2^2)^{1/2}}
    \gtrsim S A_L/L^4 .
   \]
   There is no input distribution selected by this inequality.
2. **Clipping infinitely many bins.** The two infinite records need not agree globally. The target and histories through the cap still agree except with probability \(O(e^{-cL^2})\). A fresh visited bin in the auxiliary process is independent of past answers, and at most the cap many such noises have to be checked. Each nonnegative legal weight vector has total mass one. The rounding displacement costs at most \(\delta/8\) and the clipped noise at most \(\delta/2\). The resulting piecewise constant record is fixed and Borel. Cauchy–Schwarz transfers the stopped expected loss since the auxiliary target has bounded second moment and the reported output may be clipped to \([0,1]\).
3. **Abstaining on uncertain histories.** Every early-return history has the conditional standard deviation bound, hence conditional absolute loss at least its product with \(\sqrt{2/\pi}\). The legal probability of early return is \(O(L^4/A_L)+o(1)\) at uniform \(O(S)\) expected loss. Taking the cap just below \(2L\log L/\pi^2\) gives the full coefficient in expected cost. A fixed success probability \(p\) under expected cost instead incurs the factor \(p\), as stated in the primary proof.

One wording clarification is useful. Measurable decision rules alone cannot make the composition of a continuously randomized shift and every nonmeasurable error record measurable. Require Borel records, restrict to algorithms with well-defined expectations on every admissible record, or use outer risk. The lower construction uses Borel records and the upper schedule is deterministic and finite, so the constants survive all three conventions.

## Deterministic witness and inversion

In [the sparse-panel obstruction](sharp_count.md), the integral \(8\sum_{j\ {\rm odd}}j^{-2}=\pi^2\) is over the full real axis. There is no extra factor of two in the marginal cost of adding one point. Deleting both adjacent singular terms from the potential on a gap leaves a convex remainder bounded by \(L\) at its endpoints. Summing \(O(h\log(e/h))\) over \(O(L)\) gap pieces per unit interval controls the integrated negative part even for nearly colliding sites. The Poisson weight at \(i\pi/2\) is \(1/(2\pi\cosh v)\). A positive panel deficit of order \(L\) therefore contributes order \(G=Le^{-|D|}\), dominating the \(O(\log L)\) negative part on the chosen bands. Interior estimates apply to a logarithm of \(F\) because all zeros are on the lower edge. The displaced saddle's exponent correction \(O(G^2/t)\) need not be small absolutely, but is \(o(G)\), which is what the proof needs.

The jump and the orientation agree. For \(s=-\lambda+i0\), \(\Im(H(s)/s)=-\Im h(v+i\pi)/\lambda\), giving \(d\sigma=\pi^{-1}\Im h(v+i\pi)\,dv\). The upward half of the inversion contour and its conjugate with reverse orientation give \(+\pi^{-1}\Im\) of the upper integral. The local line \(z=z_*+(1+i)x\) gives a negative quadratic \(-tx^2+O(Gx^2)\) and Jacobian \(1+i\). Taking \(a=\cos\theta,\ b=2\sin\theta/\pi\) rotates the leading amplitude through the full circle without changing the saddle. This is needed even when the exponent correction is large.

## Sharp constants and the schedule

In [the full-record proof](bounded_inverse.md), the positive band uses \(A(t+u)/\delta\to-2\pi i e^{-\pi u}\) and \(e^{-iub}B(t+u)/B(t)\to e^{-\pi u/2}\). The translation by \(b=\log t\) cancels the phase slope in the low-frequency multiplier derivative as well. The real Fejér test gives the factor \(1/2\) after the higher harmonics vanish. In the reverse construction the signed difference of two Fejér kernels has mean absolute value at most one. The band-limited smoothing makes the pushforward of its translating kernel modulo the oscillation period exactly uniform. Thus the first coefficient can approach one without using excess variation. Taking \(N,R\) fixed before the small-noise limit preserves strict slack for atomic approximation.

In [the finite-grid proof](sharp_schedule.md), the coarse spacing yields \(2L\log L/\pi^2\) sites to leading order. Its horizontal contour exponent is \(-L(1+5\epsilon/8+O(\epsilon^2))\). The central oversampling costs \(O(L(\log L)^{3/4})\), and the derivative-to-node-spacing ratio tends to zero there. At the top edge the local pole is \(1/(x-v-i0)\), so the principal value and delta terms each give \(+i\pi\) at positive modulation. The residue bound is
\[
 |F(i\pi/2)|\le\frac{1/2+2\pi/(4\pi)}{4\pi/(2\sqrt2\pi)}+o(1)
 =1/\sqrt2+o(1).
\]
The inversion Jacobian has modulus \(\sqrt2\), canceling this factor. With \(t=L/\pi\) this gives \(\sqrt{\delta/L}\). These are exact-real information bounds. Neither the affine duality on the unrestricted convex class nor the randomized witness argument implies a lower bound for the nonconvex family of local path coefficients.
