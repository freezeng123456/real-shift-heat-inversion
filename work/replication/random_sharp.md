# Transferring the sharp site count to randomized adaptive algorithms

Write \(L=\log(1/\delta)\), \(t=L/\pi\), \(S=\sqrt{\delta/L}\), \(B_L=L\log L\), and \(c_*=2/\pi^2\). The unknown is a probability \(\mu\) on \([0,\infty)\). At every queried shift \(s>0\), the answer comes from a single fixed record \(Y\) satisfying
\[
 |Y(s)-H_\mu(s)|\le\delta,\qquad H_\mu(s)=\int\frac{s}{s+\lambda}\,d\mu(\lambda).
\]
The output estimates \(f_\mu=\int e^{-\lambda}d\mu(\lambda)\). Both \(\mu\) and \(Y\) are fixed before the algorithm draws its seed. All decision rules are measurable. The result below applies even when \(\mu\) must be finite atomic.

## Deterministic input to the transfer

The needed premise is a *witness for each site set*, stronger than a bare statement about the worst error of a deterministic algorithm. For each fixed \(0<\gamma<c_*\), let
\[
 n_\gamma=\lfloor(c_*-\gamma)B_L\rfloor .
\]
For every set of at most \(n_\gamma\) prescribed positive shifts assume there is a real signed measure \(\sigma\) of mass zero satisfying
\[
 |H_\sigma(s)|\le C\delta\quad\text{at those shifts},\qquad
 |f_\sigma|\ge S A_L,\qquad
 A_L/L^4\longrightarrow\infty . \tag{1}
\]
Assume uniformly bounded total variation and \(o(\delta)\) total variation outside \(|\log(\lambda/t)|\le L\). A bound \(C(1+|x|)e^{-c x^2}dx\) on the variation in the variable \(x=\log(\lambda/t)\) suffices. Any \(A_L=\exp(c_\gamma L^{a_\gamma})\) with \(c_\gamma,a_\gamma>0\) works. The [deterministic site-count proof](sharp_count.md) supplies exactly these hypotheses. Its local obstruction (2) gives the Gaussian envelope and a reading bound \(\delta/2\). The panel argument below gives the required growing gain. We use its signed witness before conversion to a pair of atomic probabilities.

**Conclusion.** Every algorithm of worst expected absolute error \(O(S)\) satisfies
\[
 \liminf_{L\to\infty}
 \frac{\sup_{\mu,Y}\mathbb E N}{L\log L}\ge \frac{2}{\pi^2},
\]
where \(N\) is the query count and expectation is over the algorithm. A fixed cap below this coefficient forces expected error at least \(c S A_L/L^4\). For a fixed positive probability of achieving error \(O(S)\) on every input, the same coefficient is necessary under a fixed cap. For success probability \(p\) and an expected budget the conclusion is \(p c_*\), which allows a deliberate early failure with probability \(1-p\). The [fixed schedule upper bound](sharp_schedule.md) supplies the matching upper coefficient for worst expected absolute loss.

## Panel counting and rounding

In the notation of [the local obstruction](sharp_count.md), set \(\rho=\eta/\pi^2\), use \(a\) for its band parameter, and write \(R\) for its fixed width. Given arbitrarily small fixed \(a,\eta>0\), there is a fixed sufficiently large panel length \(R\) such that (1) holds whenever at most \((1-\eta)LR/\pi^2\) queried logs \(d=\log(s/t)\) lie in one such panel on either side of the origin in
\[
 a\log L\le |d|\le (1-a)\log L. \tag{2}
\]
Only the log distances to the panel matter for this condition. On each side pack closed panels of length \(R\) with intervening gaps \(4\delta\). Their combined count is \(2(1-2a)\log L/(R+4\delta)+O(1)\). If every panel exceeded its threshold the total count would exceed
\[
 [c_*(1-2a)(1-\eta)-o(1)] B_L .
\]
Choose \(a,\eta\) small enough that this coefficient exceeds \(c_*-\gamma\). Thus a sparse panel exists. A witness with gain \(\exp(c L e^{-|D|})\) for a panel centered at \(D\) gives \(A_L\ge\exp(c L^a)\) up to constant factors.

In the proof below all query logs are rounded to the nearest multiple of \(\delta\). The simplest procedure is to pick the sparse panel **after rounding**, directly on the realized distinct bins. This uses exactly the deterministic premise, with no boundary perturbation. If a conclusion about the original sites is desired, enlarge each packed panel by \(\delta\) on each side before counting original queries. The enlargements are disjoint, and each bin in a panel came from a query in its enlargement. The loss in effective width is \(o(1)\). The argument works also within either side separately. If an analytic lemma requires open panels, one can add another \(O(\delta)\) to the gaps or translate the packing to avoid its finitely many endpoint coincidences.

## A single legal input distribution

We give details to avoid a dependence of the input on the realized seed. The argument refines [the randomized transfer for the order bound](mass_count.md).

**Common spectral support.** There exist fixed \(J=O(L^2)\) nodes \(\lambda_i>0\) such that every witness in (1) has a coefficient vector \(b\in\mathbb R^J\) satisfying
\[
 \mathbf1^Tb=0,\quad \|b\|_2\le C' L,\qquad
 \sup_{s>0}|R(s)b-H_\sigma(s)|+|v^Tb-f_\sigma|=o(\delta),
 \quad R(s)_i=\frac{s}{s+\lambda_i},\quad v_i=e^{-\lambda_i}. \tag{3}
\]
Move the tails in the log spectral coordinate to \(x=0\), preserving total mass. Partition \([-L,L]\) into \(\lceil2L\rceil\) equal panels, assigning each endpoint to one panel. On each take \(k=\lceil6L\rceil\) Chebyshev roots in that coordinate, with spectral nodes \(t e^x\). Integrate the cardinal polynomials on their panels against the moved measure to form \(b\). They sum to one and each has sup norm at most two by the discrete cosine expansion, whose constant coefficient is \(1/k\) and other coefficients have magnitude at most \(2/k\). Thus \(\|b\|_1\le2k\|\sigma\|_{\rm TV}\). Both kernels are analytic and bounded by one for \(|\Im x|\le\pi/2\), so Chebyshev truncation through degree \(k-1\) on each panel has error \(O(2^{-k})\) by the ellipse of parameter two. Interpolation costs at most an additional factor \(1+2k\). This proves (3).

**Auxiliary experiment.** Write \(P=I-\mathbf1\mathbf1^T/J\), \(a_0=\mathbf1/J\), \(\epsilon=1/(JL)\). Independently of the seed, draw \(Z\sim N(0,I_J)\) and independent standard normals \(\xi_k\) for all \(k\in\mathbb Z\). Give the nodes weights \(a=a_0+\epsilon PZ\). In bin \(k\), where \(\log(s/t)\) rounds to \(k\delta\) with a fixed tie rule, return
\[
 Y(s)=R(t e^{k\delta})a+\epsilon\delta\,\xi_k.
\]
A repeated bin returns the same answer. Initially these weights and errors need not be legal.

Observe the algorithm up to return or a cap of \(n_\gamma\) queries. Include the return flag in the transcript. If necessary define a dummy return on histories incompatible with any legal probability on the common finite support. Compatibility uses a finite linear feasibility test for the weights, together with agreement on repeated sites. This extension never changes a run under the legal distribution below. Condition on the seed and this transcript. Let \(M\) have rows \(R(te^{k\delta})P\) for the distinct visited bins. Then the conditional covariance of \(Z\) is
\[
 V=(I+\delta^{-2}M^TM)^{-1}.
\]
At each fresh bin, after subtracting the known prior mean term and dividing by \(\epsilon\), the likelihood is that of one linear reading of \(Z\) with independent normal noise of standard deviation \(\delta\). Completing the square adds one row contribution to the precision matrix. Repeats are deterministic. Choices and the stopping decision are fixed given the past and seed, so induction establishes this formula including early returns.

The conditional law of \(v^Ta\) is normal with standard deviation \(s_T=\epsilon\sqrt{(Pv)^TV(Pv)}\). Apply (1) to the rounded sites of this transcript. By (3), \(Pb=b\), \(\|Mb\|_\infty\le(C+1)\delta\), and \(|v^Tb|\ge S A_L/2\). Cauchy–Schwarz gives
\[
 s_T\ge \epsilon\frac{|v^Tb|}{\sqrt{\|b\|_2^2+\delta^{-2}\|Mb\|_2^2}}
 \ge c S A_L/L^4. \tag{4}
\]
Here \(n_\gamma=O(L\log L)\le L^2\). The witness certifies the size of this conditional variance for each realized design. The prior is unchanged. No measurable selection of witnesses is needed.

**Legal experiment.** If any weight is negative replace all by \(a_0\). Clip each \(\xi_k\) to \([-1/(2\epsilon),1/(2\epsilon)]\). Rounding a probability's log shift costs at most \(\delta/8\) by the derivative bound \(1/4\) and the clipped noise costs at most \(\delta/2\). This produces a distribution on fixed admissible records and finite atomic probabilities, independent of the algorithm and seed.

Couple the two experiments with the same normals and seed. Their targets and transcripts through the cap agree except with probability at most
\[
 2J e^{-L^2/2}+2n_\gamma e^{-1/(8\epsilon^2)}=O(e^{-c' L^2}).
\]
Each component of \(PZ\) has variance at most one. For the noise term it suffices to count the fresh bins visited by the auxiliary process, since at each step a fresh bin's noise is independent of the past. Clip the output to \([0,1]\), which improves or preserves legal loss. The auxiliary target has bounded second moment since \(\epsilon^2\|Pv\|_2^2\le\epsilon^2 J\). Thus probability statements transfer with an exponentially small error, and the expected loss restricted to the return event transfers with error \(O(e^{-c'' L^2})\) by Cauchy–Schwarz.

## Early returns and the leading coefficient

Let \(E\) denote return by \(n_\gamma\). By (4), every returned estimate has auxiliary conditional expected absolute error at least \(\sqrt{2/\pi}\,c S A_L/L^4\), since a normal's median minimizes absolute loss. Consequently under the legal distribution
\[
 \mathbb E |\widehat f-f_\mu|
 \ge c' S A_L L^{-4}\Pr(E)-O(e^{-c'' L^2}). \tag{5}
\]
One may always replace \(A_L\) by a smaller superpolynomial gain when available. More generally (1) and bounded variation imply \(SA_L=O(1)\), so the coupling error from the probability in (5) is negligible.

For a fixed cap \(n_\gamma\) we have \(\Pr(E)=1\). For worst expected absolute loss \(O(S)\), (5) gives \(\Pr(E)=o(1)\), and hence \(\sup_{\mu,Y}\mathbb E N\ge n_\gamma(1-o(1))\). Let \(\gamma\downarrow0\) only after taking the lower limit. In particular no factor of two from a Markov truncation is needed. Conversely a worst expected budget \((c_*-2\gamma)B_L\) for fixed \(0<\gamma<c_*/2\) gives \(\Pr(E)\) bounded below by a positive constant by Markov's inequality. Thus it still forces the large loss in (5).

For any fixed \(C_0\), the auxiliary conditional probability on return of absolute error \(\le C_0 S\) is at most \(2C_0 S/(\sqrt{2\pi}s_T)=o(1)\), from the maximum of the normal density. Thus under the legal distribution the probability of both success and return by \(n_\gamma\) is \(o(1)\). Uniform success probability at least \(p>0\) forces \(\Pr(N>n_\gamma)\ge p-o(1)\). This proves the stated success-probability conclusions.

The same conditioning proof applies to the event that the algorithm returns within \(L^2\) queries and any packed panel remains sparse, provided the local witness premise covers such transcripts. The event is measurable and (4) holds on it. Thus, for worst expected loss \(O(S)\), the probability of that event is \(o(1)\) under the single legal distribution. For algorithms with worst expected budget \(O(B_L)\), exceeding \(L^2\) has probability \(o(1)\). Each side separately then needs at least \(((1-2a)(1-\eta)/\pi^2-o(1))B_L\) queries with probability tending to one, for each fixed choice of the panel parameters in (2).
