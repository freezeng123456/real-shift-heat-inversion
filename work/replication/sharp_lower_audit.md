# Independent audit of the real-shift lower bound

**Verdict.** The deterministic lower bound in [sharp_count.md](sharp_count.md) and the randomized transfer in [random_sharp.md](random_sharp.md) pass for the stated pointwise absolute-error oracle. Write \(L=\log(1/\delta)\), \(t=L/\pi\), \(S_0=\sqrt{\delta/L}\). Together with the [upper bound](sharp_schedule.md), the necessary and sufficient leading coefficient of \(L\log L\) for worst expected absolute error \(O(S_0)\) is \(2/\pi^2\). The lower result allows fixed noisy records, finite atomic probabilities of unrestricted cardinality and arbitrary adaptive positive real shifts. It does not establish the same result under exact answers, smoothness restrictions on the noise, or a fixed bound on the number of atoms.

## Arbitrarily placed and repeated sites

Fix the band margin and density deficit before choosing the panel width \(W\), and fix all three before sending \(L\) to infinity. For each finite design, the allowed set is compact because the excised interval is open and only finitely many isolated shifts are added. The number of covering unit intervals can depend on the design for existence of the maximizer. The estimates after maximization are independent of that number.

A selected point pays at most \(L\) in interactions with the other points. Every unit interval therefore contains at most \(1+L/K(1)\) selected points, including at an arbitrarily distant cluster. Repetitions of actual queries need only one constraint. On a bounded gap, removing both endpoints leaves a convex function bounded by \(L\) at both ends. On an infinite gap, removing the nearest point suffices by monotonicity. Thus for cuts of gap lengths \(h_i\) in a unit interval, including cuts strictly inside long gaps,
\[
 \int (u-L)_+\le 2\sum_i\int_0^{h_i}K(w)\,dw
 \le C\sum_i h_i\log(e/h_i)\le C\log(e\,\#\{i\})=O(\log L).
\]
Here the integral on the left is over that unit interval. This estimate is insensitive to gaps of exponentially small size.

The integral of \(K\) is \(8\sum_{j\ge1,\ j\text{ odd}} j^{-2}=\pi^2\). Selected points in the sparse panel can only be actual query sites. On either exterior side the total contribution to the panel integral is at most
\[
 (1+L/K(1))\sum_{q\ge0}\int_q^\infty K(w)\,dw=O(L).
\]
This includes points on the endpoints even when the queries are concentrated there. That bound is independent of \(W\), so the panel deficit after enlarging the fixed width is \(\Omega(LW)\). Disjoint open panels suffice for counting. Rounding first and counting distinct bins also works, even with ties. For a statement in original shifts, the proposed \(4\delta\) gaps leave disjoint enlargements after adding \(\delta\) to each end.

## Harmonic extension and spectral realization

The strip Poisson kernel on the bottom has mass \(1-y/\pi\), so the constant bottom value \(L\) contributes exactly \(L-ty\). Each logarithmic factor has no interior zero or pole and has zero real logarithm on the top. To pass from bottom height \(\varepsilon\) to zero, near its real zero the negative logarithm is bounded above by \(C+|\log|x-a||\), and the distant tails decay exponentially. This argument can be applied separately to each factor at fixed design before any asymptotic estimates.

For \(G=Le^{-|D|}\), the positive contribution at bounded real coordinates is \(O_W(G+L^{-3})\), uniformly in height. Indeed it comes only from the distant panel and from \(|v|>4\log L\). At \(m=i\pi/2\) its panel contribution is at least \(c_W G\) by the kernel \((2\pi\cosh v)^{-1}\). The negative contribution throughout a fixed interior disk about \(m\) is \(O(\log L)\) by summing the unit interval estimate against exponentially decaying weights. Hence the local real logarithm has magnitude \(O(G)\), and is at least \(cG\) at \(m\). Interior harmonic estimates control derivatives through order three of a local analytic logarithm without a bound on its imaginary constant. Both \(\log L=o(G)\) and \(G=o(t)\) are uniform in the band.

For \(s=-\lambda+i0\), the upper value of \(H(s)/s\) is \(-h(v+i\pi)/\lambda\), where \(v=\log(\lambda/t)\). Its negative imaginary part divided by \(\pi\) is the Stieltjes density in \(d\lambda\), giving the claimed **positive** sign in \(dv\). The two circular contributions vanish because \(|B|\le1\) and the Gaussian dominates powers of the log radius, uniformly in angle. There is no hidden mass at zero. Taking \(s\to+\infty\) gives zero total mass by dominated convergence. The bound \(c\pi^{-1}(1+|v|+\pi)e^{\pi^2-v^2}\) permits one common log-Gaussian dominating probability. The same small fixed \(c\) ensures the \(\delta/2\) reading slack for every phase choice.

## Contour, phase and cancellation

For a fixed \(\lambda\), close the upper contour and reversed conjugate contour by a left arc of radius greater than \(2\lambda\) in the shift plane. The residue of \(e^s/(s+\lambda)\) is \(e^{-\lambda}\). Remove the arc before integrating over the spectrum. On the remaining contour \(|s/(s+\lambda)|\le\sec(\arg(s)/2)\), uniformly bounded for fixed small \(r\), and the ray decays exponentially in \(|s|\). Thus superposition is valid and the upper contour has multiplier \(\operatorname{Im}/\pi\) with \(ds/s=dz\).

On \(|z-m|=C G/t\), \(t|e^z-i|\ge CG/2\) for large \(L\), which dominates \(|A'|\) for sufficiently large fixed \(C\). The critical point therefore lies within that disk. Its phase differs from the phase at \(m\) by \(O(G^2/t)=o(G)\), which need not be \(o(1)\). The proof correctly uses the actual displaced phase to choose the rotation. On the displaced line the phase increment is
\[
 (-t+O(G))x^2+O(t|x|^3).
\]
This gives a Gaussian majorant after rescaling by \(\sqrt t\), with uniform convergence on bounded rescaled intervals. The arc has real phase derivative \(1-e^{-r}\sin y>0\) per unit \(t\), and the final ray has derivative \(-e^x\sin r<0\). At both junctions the loss per unit \(t\) is \(r^2+O(r^3)\). The two short connections cost \(O(G/t)=o(1)\) in this scale. Compact off-center contributions are therefore negligible even after allowing the bound \(e^{O(G)}\) for \(F\). Beyond a fixed \(x\) with \(e^x\sin r>\pi\), the original integrand has integrated magnitude \(O(e^{-L})\). The contour stays to the right of the negative sparse band for large \(L\).

The factor \(a+bm\) equals \(e^{i\theta}\) for \(a=\cos\theta\) and \(b=(2/\pi)\sin\theta\). This does not disturb the saddle or the uniform error. The scalar normalization is \(e^{-L+t\pi/2}\sqrt{\pi/t}/\pi=S_0\), and the remaining exponential gain is at least \(e^{cG}\).

## Adaptation, common support and randomization

For the deterministic pair, one can complete each record by prescribing the common answers at the visited shifts and that input's own exact transform elsewhere. Thus the two fixed records generate the same run, including any repeated shifts. Tail relocation and mesh rounding cost \(o(\delta)\) uniformly because the real log derivatives are bounded by \(1/4\) and \(1/e\). This preserves both slack and target gain. The same approximation for the reference probability makes each finite prefix consistent with a legal atomic input.

In the randomized proof the common support size is \(J=\lceil2L\rceil\lceil6L\rceil\). The parameter-two ellipse has imaginary radius at most \(3/8\) on each panel. Both kernels have modulus at most one there, uniformly in the shift and in the panel location. Each cardinal polynomial on its panel has norm at most \((1+2(k-1))/k<2\) by the root cosine formula. Consequently the interpolation error after integration is \(O((1+2k)2^{-k}\|\sigma\|_{\rm TV})=o(\delta)\). The tail relocation error is incurred **before** interpolation. The panel variations sum to at most the original variation, so \(\|b\|_1=O(k)=O(L)\) without a factor for the number of panels. Interpolation of the constant gives \(Pb=b\) exactly.

Conditionally on the seed and history, the fresh bin has a predictable row and an independent new Gaussian error. Repeats, stopping flags, and any dummy return based on infeasibility give no further information conditional on the readings. Completing the square gives the stated precision matrix. Testing its inverse against the witness costs \(O(L)\) in the denominator even for \(L^2\) queries. With \(\epsilon=1/(JL)\), the conditional standard deviation is at least \(cS_0 A_L/L^4\). This pointwise inequality is valid without using the design to draw the input or choosing witnesses measurably.

The legal prior clips every bin in advance. The probability of some clip anywhere on the infinite grid is one, but a discrepancy through the cap requires a clip in a visited bin of the auxiliary process or a negative weight. A union bound over fresh draws and the Gaussian coordinate bound give the stated exponentially small probability. Clip the returned estimate after the run. Cauchy–Schwarz then uses only the bounded auxiliary target second moment. The coupling error remains negligible compared with \(S_0\), and \(S_0A_L=O(1)\) by the witness variation bound.

Under the single legal prior, expected loss \(O(S_0)\) forces return by the deficient cap to have probability \(o(1)\). For uniform success probability \(p\), the normal density bound instead forces at least \(p-o(1)\) probability of going past the cap. The lower limit precedes sending the fixed deficit to zero. The expected-budget coefficient in the latter setting is \(2p/\pi^2\). As usual, a query algorithm returns an estimate, with nonreturn counted as infinite cost. The separate panel counts are necessary on the hard reference transcript or with high probability under the legal prior for the stated accuracy and budget. They are not lower bounds for every individual input.
