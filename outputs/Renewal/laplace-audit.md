# Independent check of normalized Laplace readings

For a positive integer \(k\), each signal is a nonnegative combination of at most \(k\) functions \(E_a(-\lambda t^a)\), with common order \(0<a\le 1\), finite \(\lambda\ge0\), and no amplitude bound. Write
\[
 K_y(v)=\frac{y}{y+v},\qquad H_f(s)=s\mathcal Lf(s)=\sum_i w_i K_{s^a}(\lambda_i).
\]
Fix a target \(t>0\). The sharp number of **prescribed distinct** positive real readings for a finite absolute worst-case error under bounded additive noise is \(2k+1\). All estimates below concern the function value. The order and rates need not be identifiable for degenerate signals.

The final section proves the same threshold for unrestricted deterministic adaptive queries. Its extra uniformity argument matters because the sites can change when a signal is scaled. No randomized expected-risk conclusion is claimed.

## Exact reduction of the upper estimate to rational interpolation

Compare two signals at orders \(a\le b\), representing both in \(y=s^b\). For \(0<d=a/b<1\) and \(\lambda>0\), the lower-order term is a positive mixture of \(K_y\), with probability density
\[
 \frac{\lambda\sin(\pi d)}{\pi}\,
 \frac{v^{d-1}}{v^{2d}+2\lambda v^d\cos(\pi d)+\lambda^2}.
\]
Indeed the keyhole Cauchy formula for \(y^{d-1}/(y^d+\lambda)\) gives its Stieltjes representation by the negative imaginary jump on the upper lip divided by \(\pi\). The two circles vanish by the powers at zero and infinity, and normalization follows by letting \(y\to+\infty\) after multiplying by \(y\). Zero rates and \(d=1\) use the corresponding point masses. This identity extends to the slit plane using principal powers.

Thus the signed difference is \(H(s)=\int K_y(v)\,d\mu(v)\), with \(\mu\) finite and its negative part supported on at most \(k\) points \(\lambda_1,\ldots,\lambda_k\). Pad this list with arbitrary nonnegative rates if needed. Put \(n=2k+1\), \(x_i=s_i^b\) and
\[
 D(v)=\prod_{i=1}^n(v+x_i),\qquad P(v)=\prod_{\ell=1}^k(v-\lambda_\ell)^2,\qquad
 d\nu=\frac{P(v)\,d\mu(v)}{M D(v)},\qquad M=\int (P/D)\,d\mu.
\]
The unnormalized measure is nonnegative. If \(M=0\), then \(\mu\) is supported on the listed sites and any probability measure serves for \(\nu\). For any fixed \(r\ge0\) define
\[
 L_i(y;r)=\frac y{x_i}\prod_{j\ne i}\frac{y-x_j}{x_i-x_j}
 \frac{x_i+r}{y+r}\prod_{\ell=1}^k\left(\frac{x_i+\lambda_\ell}{y+\lambda_\ell}\right)^2.
\]
Then for all \(y=z^b\) in the slit plane
\[
 H(z)=\sum_{i=1}^n H(s_i)\int L_i(y;r)\,d\nu(r).
\]
To check this, ordinary polynomial interpolation in \(y\) after multiplication by \((y+r)P(-y)/y\) gives
\[
 K_y(v)-\sum_i L_i(y;r)K_{x_i}(v)
 =\frac{y\prod_i(x_i-y)}{P(-y)}\,
 \frac{P(v)}{D(v)}\frac{r-v}{(y+r)(y+v)}.
\]
On integrating against \(d\mu(v)d\nu(r)\) the right side cancels by antisymmetry or vanishes on the support if \(M=0\). All kernels here are bounded in the integration variables for fixed \(y\). No determinant lower bounds, sign-block conventions or minimal distances between rates enter the proof.

### Explicit constants for the time inversion

For \(z=R e^{i\theta}\) and \(|\theta|<\pi\), define
\[
 B_i(R,\theta)=\sec^n(\theta/2)
 \max\{(R/s_i)^n,(s_i/R)^{n-1}\}
 \prod_{j\ne i}\frac{\sqrt{\log^2(R/s_j)+\theta^2}}{|\log(s_i/s_j)|}.
\]
Then \(|L_i(z^b;r)|\le B_i(R,\theta)\), uniformly in \(b,r,\lambda_\ell\). In fact the difference-of-powers quotient is a log ratio times a ratio of integrals of exponentials along a straight segment in log coordinates. Taking absolute values bounds the latter ratio by \(\max\{1,(R/s_i)^b\}\). Each spectral factor is bounded by \(\sec(b\theta/2)\max\{1,(s_i/R)^b\}\). Combining them with \((R/s_i)^b\) gives the displayed powers.

For arbitrary \(\rho>0\) and \(\pi/2<\phi<\pi\), let
\[
 C_i=\frac{1}{\pi}\left[\int_0^\phi e^{\rho\cos\theta}B_i(\rho/t,\theta)\,d\theta+
 \int_\rho^\infty e^{u\cos\phi}B_i(u/t,\phi)\,\frac{du}{u}\right].
\]
The integrals are finite. Invert \(H(z)/z\) by Bromwich on the circular arc \(|zt|=\rho\), \(|\arg z|\le\phi\) and the two rays from its ends. For the deformation use the actual signed transform, bounded on this sector by \(\|\mu\|_{\rm TV}\sec(\phi/2)\). The horizontal connectors at height \(\pm T\) vanish by the integral of \(e^{t\operatorname{Re}z}/T\). Consequently
\[
 |f(t)-g(t)|\le\sum_i C_i |H_f(s_i)-H_g(s_i)|.
\]
For noise \(\sum_i d_i|e_i|^2\le\epsilon^2\), \(d_i>0\), the midpoint of the infimum and supremum of feasible function values therefore has error at most \(\epsilon(\sum_i C_i^2/d_i)^{1/2}\). This is an information bound, with no claim that computing feasible extrema is cheap. The constants are sufficient and may be very loose. They depend only on \(k\), the weights and the dimensionless sites \(t s_i\). Uniformity for all targets requires a schedule scaled with the target or a further argument.

A sharper integrand for numerical use is available before dropping the dependence on \(b\). For \(D_0=(s_i/R)^b\), \(c=\cos(b\theta)\), a single spectral factor has exact supremum
\[
 A=\sup_{v\ge0}\frac{D_0+v}{\sqrt{1+2cv+v^2}}
 =\begin{cases}
 \max(1,D_0),&c\ge\min(D_0,D_0^{-1}),\\
 \sqrt{(1+D_0^2-2cD_0)/(1-c^2)},&\text{otherwise}.
 \end{cases}
\]
Differentiation gives the two cases. Replacing \(B_i\) with the supremum over \(0<b\le1\) of \(D_0^{-1} A^n\prod_{j\ne i}|(z^b-s_j^b)/(s_i^b-s_j^b)|\) preserves validity. Compute the quotients using complex \(\operatorname{expm1}\) and their log-ratio limits at zero. A raw grid over \(b\) would give only a lower estimate of this supremum.

## Necessity at each time, including a fixed adaptive transcript

Choose **any** lower-order signal \(f\) of order \(a<1\) having some positive weight at a positive rate. Fix any \(2k\) distinct sites \(s_i>0\) and their readings \(h_i\). For each real \(b>a\), including \(b>1\) as an auxiliary parameter, use the positive subordination measure \(\eta_b\) above with \(d=a/b\) and let \(D_b(v)=\prod_{i=1}^{2k}(v+s_i^b)\). The measure \(d\eta_b/D_b\) has moments through degree \(2k\) and infinite support. Its degree-\(k\) monic orthogonal polynomial has distinct roots \(r_j(b)\in(0,\infty)\) by the sign-change argument on the open half-line. Gaussian quadrature with weights \(\omega_j>0\) integrates all polynomials through degree \(2k-1\). This follows by polynomial division and interpolation, with positivity by applying exactness to squares of the cardinal polynomials. Thus \(w_j=\omega_jD_b(r_j)>0\) satisfies
\[
 R_b(s_i^b)=h_i,\qquad R_b(x)=\sum_{j=1}^k w_j\frac{x}{x+r_j}=\frac{p_b(x)}{q_b(x)}.
\]
For \(b\le1\) this is an admissible competing signal. The total mass \(W_b=\sum_jw_j\) is strictly less than \(f(0)\), since the Gaussian error on the monic degree-\(2k\) polynomial \(D_b\) equals the positive squared norm of the monic orthogonal polynomial. No new amplitude budget is needed.

Normalize \(q_b\) to be monic of degree \(k\), with \(\deg p_b\le k\) and \(p_b(0)=0\). The \(2k\) linear interpolation equations for these \(2k\) coefficients are nonsingular. Indeed a homogeneous variation satisfies \(\delta p\, q_b-p_b\,\delta q=0\) at the \(2k\) sites and zero, so this polynomial of degree at most \(2k\) vanishes identically. Coprimality and \(\deg\delta q<k\) force both variations to vanish. By Cramer's rule every coefficient is a quotient of finite sums of real exponentials in \(b\). Each rate and weight is real analytic locally by simplicity of the poles and the residue formula. Thus, for the specified \(t>0\),
\[
 G(b)=\sum_{j=1}^k w_j(b) E_b(-r_j(b)t^b)
\]
is real analytic on the whole interval \((a,\infty)\). The defining series is locally normally convergent for complex \(b\) near any positive real point by Stirling's estimate for \(\Gamma(1+bm)\). Extension past one only uses the series and rational fit, never a transform identity for those auxiliary orders.

The coefficient of \(x^{k-1}\) in \(q_b\) is \(\sum_j r_j\), hence every \(r_j\) grows at most exponentially as \(b\to\infty\). For any fixed \(t\), put \(u_j=r_j t^b\). The absolute ratio of successive terms of the Mittag-Leffler series is bounded by \(u_j/\Gamma(1+b)\) by log convexity of gamma. This upper bound is superexponentially small for large \(b\). The alternating series gives
\[
 0<W_b-G(b)\le f(0)\frac{\max_j u_j}{\Gamma(1+b)}
 \quad\text{for all sufficiently large }b.
\]
If \(G\) were constant \(C\) on any open interval, real analyticity would make it constant throughout. But \(W_b-C\), being a quotient of finite exponential sums, is either identically zero or asymptotic to a nonzero constant times a real exponential. Both alternatives contradict the last display. Hence for all but isolated higher orders \(b\in(a,1]\) the competing signal differs from \(f\) at this specific \(t\). The exceptional set may depend on \(t\).

The argument works with an order restriction containing any open interval. For fewer distinct queries, add arbitrary positive sites before constructing the fit. For a deterministic adaptive scheme run its noiseless transcript on the chosen \(f\) and apply the same construction to that transcript. The two signals force identical queries and answers. For a fixed prescribed schedule, scaling the two signals together proves infinite absolute error even in the absence of noise. With adaptive sites confined to a fixed compact subinterval of \((0,\infty)\), this scaling conclusion still holds. Indeed a converging subsequence of ordered site tuples admits repeated sites in its limit. Divided differences of the interpolation equations converge to the corresponding derivative constraints. The quadrature proof extends because \(D_b\) can contain repeated factors, and the nonsingularity proof counts multiplicities. For a fixed higher order chosen to disagree at the limiting tuple, the fitted rates and weights converge by simplicity and nonsingularity. Thus the normalized discrepancy cannot tend to zero along the subsequence.

## Limits of interpretation

For fixed sites a uniform absolute bound as \(t\to\infty\) already fails for one mode at order one. Rates zero and \(1/t\) differ by \(1-e^{-1}\) at time \(t\), while all their reading differences vanish. For \(t\downarrow0\), a mode at rate \(1/t\) and the zero signal give the same obstruction. No bounded condition number independent of schedule or target is asserted here.

## Unrestricted deterministic adaptive schedules

The transcript argument can be strengthened. For **one fixed unit signal** at order \(a=1/2\) and any given target \(t>0\), the supremum of its target discrepancies from admissible rivals agreeing on \(2k\) sites is bounded below by a positive number uniformly over the sites. The proof needs a separate argument when sites approach an endpoint, since the fixed-order quadrature rivals alone can converge to the true target.

Take \(f(t)=E_a(-\lambda t^a)=m\), with \(\lambda>0\) small enough that
\[
 X=\lambda m/(1-m),\qquad 1/\sqrt{2}< X\sqrt t < \sqrt\pi/2.
\]
Such a rate exists. In the expansion \(m=1-u/\Gamma(3/2)+u^2+O(u^3)\) at \(u=\lambda\sqrt t\), the quantity \(u m/(1-m)\) approaches \(\Gamma(3/2)\) with derivative \(\pi/4-1<0\).

Suppose some sequence of ordered schedules makes the supremum discrepancy tend to zero. Pass to a subsequence where the log sites \(z_i=\log s_i\) converge in the extended line. Write \(L,U\) for the counts tending to minus and plus infinity, and \(m_0=2k-L-U\) for the count of finite limits with multiplicities. For the order-\(b\) quadrature fits from above put \(Q=q_b-p_b\), \(P=p_b\), and normalize their joint coefficients to sum to one. These coefficients are nonnegative since the weight sum is at most one and
\[
 Q(x)=(1-W_b)q_b(x)+\sum_j w_j r_j q_b(x)/(x+r_j)
\]
before normalization. The exponential polynomial
\[
 F(z)=e^{az}Q(e^{bz})-\lambda P(e^{bz})
\]
vanishes at the \(2k\) sites. Its ordered coefficients and exponents, indexed from zero, are
\[
 c=(Q_0,-\lambda P_1,Q_1,\ldots,-\lambda P_k,Q_k),\quad
 \alpha=(a,b,b+a,\ldots,kb,kb+a).
\]

### Two bounds on the coefficient ratios

For strictly increasing vectors \(v,z\) of the same length define
\[
 D(v,z)=\det(e^{v_i z_j})\exp(-\sum_i v_i z_i),
 \qquad \Delta(v)=\prod_{i<j}(v_j-v_i).
\]
The function \(D\) is positive and increases weakly in each successive gap of \(v\). Indeed it is the probability that independent unit-duration Brownian bridges from \(v_i\) to \(z_i\) do not collide. To obtain the formula, antisymmetrize the Gaussian transition densities in the endpoints. Paths meeting a collision cancel under exchange of the two tails at first contact. Only the ordered endpoint assignment survives without collision. Dividing by the free transition product gives the displayed determinant. Positivity follows from a tube about the straight paths, and gap monotonicity follows by coupling the bridges with the same centered fluctuations.

Conversely, \(D/\Delta(v)\) decreases weakly in each gap. Integrate the determinant column by column to get the recursion
\[
 \frac{D(v,z)}{\Delta(v)}
 =\int_{z_i\le u_i\le z_{i+1}}
 e^{-\sum_{i<n}(v_n-v_i)(u_i-z_i)}
 \frac{D(v_{<n},u)}{\Delta(v_{<n})}\,du.
\]
This proves the assertion by induction. These two monotonicities also compare incomparable gap vectors by inserting their coordinatewise minimum and maximum.

The null vector of the evaluation matrix consists of signed maximal minors. Thus, for \(j=0,\ldots,2k-1\) and \(d_j=\alpha_{j+1}-\alpha_j\),
\[
 \left|\frac{c_{j+1}}{c_j}\right|
 = e^{-d_j z_{j+1}}
 \frac{D(\alpha\text{ with index } j+1\text{ deleted},z)}
 {D(\alpha\text{ with index } j\text{ deleted},z)}.
\]
For fixed \(b>a\) the determinant ratio is bounded above and below by positive constants independent of sites, by the two monotonicities. More particularly, as \(\delta=b-a\downarrow0\), if \(j\) is even, the two changed gaps are at least \(a\) and change by at most \(\delta\) each. The ratio is \(1+O_k(\delta/a)\) uniformly. If \(j\) is odd, it and its reciprocal are at most \((1+a/\delta)^{\binom{2k}{2}}\). These estimates follow by taking the ratio of the Vandermonde products for the maximum and minimum gap vectors.

### Limits with fixed higher order

For fixed \(b>a\), only indices \(L,\ldots,2k-U\) survive normalization. Every index there has a nonzero limit in modulus along any convergent subsequence. Repeated finite log sites give the derivative constraints by Rolle's theorem. These constraints fix the normalized coefficients uniquely. Indeed the exponential functions with the surviving distinct exponents form a Chebyshev system with multiplicities, by successive division by the first exponential and differentiation. Thus a sum of \(m_0+1\) terms with \(m_0\) prescribed zeros has a one-dimensional space of coefficients. All normalized fits therefore converge.

For each \(b\le1\), convergence of the transforms at all \(x>0\) implies convergence of the time value as well. Extract converging weights and rates on the compactified rate half-line, using total mass at most one. Rates tending to infinity make zero contribution. The finite-rate measure is determined by the rational transform, via its constant term and residues. This reasoning also applies when \(b\to a=1/2\). To see uniform decay for escaping rates in that case, use the subordination formula at order one and rescale to unit rate. The densities for orders in a compact neighborhood of \(1/2\) have a common integrable majorant near zero and infinity, so dominated convergence applies.

If the limiting transform \(P/(P+Q)\) is nonconstant, its time value cannot be identically \(m\) throughout \(a<b<1\). Here are details to justify continuation of the limiting fit. Remove the common lowest monomial from \(P,Q\). The two remaining polynomials are coprime. Any further common factor would shorten the upper end of the surviving exponent list by at least two without losing any finite zeros, since \(P+Q>0\) on the positive axis. This contradicts the same Chebyshev count. The limit by compactification of positive measures works on the **rational transform** for every \(b>a\), also for auxiliary \(b>1\). Consequently the reduced denominator has only simple strictly negative roots, from positive finite nonzero rates. There may also be a constant mode. Its degree is fixed since the extreme surviving coefficients never vanish. The coefficients obtained by Hermite interpolation in the log sites are ratios of finite sums of polynomials in \(b\) times real exponentials in \(b\), by the same minor formula with differentiated rows. Such quotients grow at most exponentially at infinity and a nonzero quotient cannot decay superexponentially. The previous continuation proof therefore applies unchanged. A nonconstant transform has at least one positive-rate term, giving the same strict large-order inequality. This contradicts an assumed vanishing discrepancy.

With no finite sites, the limiting transform is zero or one, neither equal to \(m\). Otherwise a constant is possible only if the surviving list is a single pair \((-\lambda P_l,Q_l)\) of the same degree, since any longer list would have a common factor or unequal exponent supports. Thus
\[
 L=2l-1,\qquad U=2(k-l),\qquad m_0=1.
\]
The lone interior site must tend to \(s_*\) satisfying \(s_*^a=X\), as its observed value tends to \(m\).

### The exceptional schedule and a varying competing order

Set \(T=\min(-z_{2l-1},z_{2l+1})\), treating the second entry as infinity if \(l=k\). Pass to a subsequence with
\[
 -z_{2l-1}/T\to h,\qquad z_{2l+1}/T\to j,
 \qquad h,j\in[1,\infty],\qquad \min(h,j)=1.
\]
For each fixed \(c>0\) choose the competing order \(b=a+c/T\). The coefficient bounds above eliminate every term outside
\[
 (Q_{l-1},-\lambda P_l,Q_l,-\lambda P_{l+1}),
\]
where the final term is omitted if \(l=k\). Indeed an odd-index ratio to the left of the central pair is at least \(e^{aT}\) divided by a polynomial in \(T\), and one to the right is at most \(e^{-aT}\) times such a polynomial. The even-index ratios in the tails are bounded away from zero on the left and bounded above on the right. The retained pairs satisfy in the limit
\[
 Q_{l-1}=B\lambda P_l,\qquad \lambda P_{l+1}=A Q_l,\qquad
 B=e^{-ch},\quad A=e^{-cj},
\]
with \(e^{-\infty}=0\). The interior equation \(X Q(X)=\lambda P(X)\) implies that \(P_l,Q_l\) are both strictly positive and fixes their ratio.

For the limiting transform \(H(x)=P(x)/(P(x)+Q(x))\) put
\[
 r=\frac{X B(1-A)}{1-B},\qquad d=(1-A)X+r.
\]
Direct substitution gives
\[
 \frac{\lambda H(x)}{x(1-H(x))}=\frac{A x+d}{x+r},
 \qquad H(x)=\frac{x(Ax+d)}{Ax^2+(\lambda+d)x+\lambda r}.
\]
As \(c\to\infty\), the corresponding time value at order \(a=1/2\) has the expansion
\[
 G(A,r)-m=
 \frac{\lambda}{(\lambda+X)^2}\left[
 \left(1-\frac{X\sqrt t}{\Gamma(3/2)}\right)r+
 \left(\frac{1}{\sqrt{\pi t}}-X\right)A\right]+o(A+r).
\]
For verification, the small rate is \(2\lambda r/(\lambda+d+\sqrt{(\lambda+d)^2-4A\lambda r})\) and is analytic near the origin. Its weight is analytic there by partial fractions. The large rate, when present, is \((\lambda+d+\sqrt{(\lambda+d)^2-4A\lambda r})/(2A)\). The expansion follows from the power series at the small rate and \(E_{1/2}(-v)=1/(\sqrt\pi v)+o(1/v)\) at the large rate. The latter follows by rescaling the unit-rate subordinating density. Equivalently, evaluate the two first derivatives on the axes. When \(A=0\) there is one mode of weight \((X+r)/(\lambda+X+r)\) and rate \(\lambda r/(\lambda+X+r)\). When \(r=0\) there is a constant mode of weight \((1-A)X/(\lambda+(1-A)X)\) and the complementary weight is at the large rate.

If \(h<j\), then \(A=o(r)\) and the first coefficient is strictly positive. If \(h>j\), then \(r=o(A)\) and the second coefficient is strictly negative. For \(h=j=1\), one has \(r=XA\), and the combined coefficient has the sign of \(1/\sqrt\pi-X^2 t/\Gamma(3/2)<0\). Each case yields some fixed \(c\) with a nonzero limiting discrepancy. This contradicts the assumed sequence and proves the uniform lower bound.

Finally run any deterministic adaptive policy on successively larger multiples of this fixed unit signal and choose the rival for the actual transcript, padding short transcripts as necessary. Scaling the rival by the same factor preserves the transcript and forces arbitrarily large absolute error on one member of the pair, even with zero noise. This lower bound concerns deterministic policies and does not assert an expected-risk lower bound for randomized designs.

## A dimension-only stability constant

For an explicit schedule giving at most singly exponential amplification, set
\[
 n=2k+1,\quad h=7/10,\quad c=5/4,\quad \phi=9/4,\quad
 s_i=\frac{cn}{t}\exp\left(h\cos\frac{(2i-1)\pi}{2n}\right).
\]
Then
\[
 |f(t)-g(t)|\le 17^n \max_i|H_f(s_i)-H_g(s_i)|.
\]
This bound is deliberately conservative. For its proof use \(\rho=cn\) in the sector estimate and put
\[
 J(\theta)=2e^h\sec(\theta/2)\sqrt{1+(\theta/h)^2},
 \qquad q=-\cos\phi,\quad d=1+1/(2\phi).
\]
Differentiating the monic polynomial with the chosen Chebyshev roots gives \(\prod_{j\ne i}|\log(s_i/s_j)|\ge n(h/2)^{n-1}\). Hence on the arc, \(B_i\le J(\theta)^n/(2n)\). On the rays write \(u=cn e^w\), \(w\ge0\). The increase of \(\log\sqrt{(w+h)^2+\phi^2}\) is bounded by \(w/(2\phi)\) using its derivative. Thus \(B_i\le J(\phi)^n e^{ndw}/(2n)\). The exponent \(dw-qce^w\) is maximized at \(w_*=\log(d/(qc))>0\), with second derivative at most \(-qc\) on the half-line. Bounding the remaining integral by a Gaussian gives
\[
 \sum_i C_i\le
 \frac{\phi+\sqrt{2\pi/(nqc)}}{2\pi}
 \max\left\{\sup_{0\le\theta\le\phi}e^{c\cos\theta}J(\theta),
 J(\phi)e^{d(w_*-1)}\right\}^{n}.
\]
The prefactor is below one for \(n\ge3\), and both bases are below 17. For reproducibility the latter two inequalities can be checked using rational arithmetic. Let \(C_m(x)=\sum_{i=0}^m(-1)^i x^{2i}/(2i)!\) and \(E(x)=\sum_{i=0}^{14}x^i/i!+(8/7)2^{15}/15!\). On the required domains \(C_7\le\cos\le C_8\) and \(e^x\le E(x)\) for \(|x|\le2\). Define \(V(x)=4(1+(x/h)^2)/C_7(x/2)^2\). With \(x_i=i\phi/48\), monotonicity of the two separate arc factors gives the squared upper bound
\[
 \max_{0\le i<48}V(x_{i+1})E(h+c C_8(x_i))^2<275.
\]
For the ray, \(d/(-c C_8(\phi))<\sum_{i=0}^4(9/20)^i/i!\), so \(w_*<9/20\), and \(V(\phi)E(h-11d/20)^2<258\). These finite inequalities only certify a convenient upper bound. They do not optimize the schedule or its actual risk.

## Intrinsic exponential loss with bounded per-query errors

Even access to all positive real sites cannot generally remove exponential amplification. Let \(m=2k-1\) and choose \(m+1\) distinct rates \(\lambda_j>1\) near one. With \(T_m\) the Chebyshev polynomial of the first kind, put
\[
 F(s)=\frac{(s+1)^m T_m((s-1)/(s+1))}
 {\prod_{j=1}^{m+1}(s+\lambda_j)}.
\]
The numerator is a polynomial of degree \(m\) having only positive zeros. Thus the residues at the ordered negative poles alternate in sign. Its inverse Laplace transform \(h\) is a difference of two positive order-one sums of \(k\) modes each. The normalized data satisfy \(|sF(s)|\le1\) at **every** real \(s>0\), by the Chebyshev bound on the interval.

For \(0<r<1\) put \(z=(1+ir)/(1-ir)\). The Laplace integral and \(T_m(ir)\) for odd \(m\) give
\[
 \sup_{u>0}|h(u)|\ge(\operatorname{Re}z)|F(z)|
 \longrightarrow
 \frac{1-r^2}{2\sqrt{1+r^2}}\sinh(m\operatorname{arsinh}r)
 \quad\text{as all }\lambda_j\downarrow1.
\]
The poles stay distinct in each actual example. Replacing \(h(u)\) by \(h(\gamma u)\) preserves the real-data bound by a corresponding rescaling of sites. This moves an arbitrarily near peak to any prescribed target. Under additive errors bounded by \(\epsilon\) at each query, multiply both signals by \(2\epsilon\) and answer with their midpoint at every site. The worst-case absolute error at the specified time is at least \(\epsilon\) times the displayed limit, even with unlimited adaptive real queries. Taking \(r=m/(m+1)\) gives
\[
 \Omega\!\left(\epsilon\frac{(1+\sqrt{2})^{2k-1}}{2k-1}\right).
\]
The upper and lower estimates establish exponential growth in \(k\), leaving a gap in the bases. This obstruction uses the absence of an amplitude bound and uniform per-query error. Under a fixed total Euclidean noise budget for \(n\) queries one may replace \(\epsilon\) here by \(\epsilon/\sqrt n\).

## Exact exponential rate when the entire real axis is observed

For all positive real readings, the preceding obstruction has the correct exponential base, including unknown orders. Define
\[
 \mathcal A_k(t)=\sup\{ |f(t)-g(t)|:\sup_{s>0}|H_f(s)-H_g(s)|\le1\}.
\]
Then for every \(t>0\)
\[
 \lim_{k\to\infty} \mathcal A_k(t)^{1/(2k)}=1+\sqrt2.
\]
The upper proof uses only that after the change \(y=s^b\) the difference \(J(y)=\int K_y(v)\,d\mu(v)\) has negative spectral mass at at most \(k\) sites. The continuous positive part can be arbitrary. Assume \(|J(x)|\le1\) for all \(x>0\).

On the upper half-plane define
\[
 B(y)=\prod_{\lambda_j>0}
 \frac{\sqrt y-i\sqrt{\lambda_j}}{\sqrt y+i\sqrt{\lambda_j}},
 \qquad A(y)=B(y)^2 J(y).
\]
Here the product is over the positive sites of the negative part and the square root is principal. We claim \(\operatorname{Im} A(y)\ge-1\). To verify the claim let \(c_v=B(-v+i0)^2\in[0,1]\). For each \(v\ge0\), the function
\[
 (B(y)^2-c_v)K_y(v)
\]
is bounded and analytic in the upper half-plane. The only possible pole at \(-v\) cancels for \(v>0\), and the zero-rate kernel is constant. Its imaginary boundary value vanishes on the negative axis, and on the positive axis is \(\operatorname{Im}(B(x)^2)K_x(v)\). By the Poisson formula for bounded harmonic functions, then Fubini for the bounded boundary data,
\[
 \operatorname{Im}A(y)=\frac1\pi\int_0^\infty
 \frac{\operatorname{Im}y}{|x-y|^2}\operatorname{Im}(B(x)^2)J(x)\,dx
 +\int c_v\operatorname{Im}K_y(v)\,d\mu(v).
\]
The first term is at least \(-1\), since \(|B(x)|=1\). The second is nonnegative because the negative sites have \(c_v=0\) or \(v=0\), and \(\operatorname{Im}K_y(v)\ge0\).

It follows that \(T=A/(A+4i)\) is bounded in modulus by one in the upper half-plane and by \(1/3\) on the positive boundary. The two-constants theorem applied to \(\log|T|\) gives \(|T(y)|\le 3^{-(1-\arg(y)/\pi)}\), since the harmonic measure of the positive boundary is \(1-\arg(y)/\pi\). Hence, writing \(\theta=\arg y\),
\[
 |A(y)|\le\frac4{3^{1-\theta/\pi}-1},\qquad
 |J(y)|\le\frac4{3^{1-\theta/\pi}-1}
 \tan^{2k}\left(\frac\pi4+\frac\theta4\right).
\]
The second inequality uses the maximum of each reciprocal squared factor, attained at \(\lambda_j=|y|\). The maximum equals \((1+\sin(\theta/2))/(1-\sin(\theta/2))\). The bound for the lower half-plane follows by conjugation.

In the inversion sector \(|\arg z|\le\phi=\pi/2+1/(2k)<2\pi/3\), one has \(|\arg(z^b)|\le\phi\). The logarithmic derivative of the tangent above is \(1/(2\cos(\theta/2))\le1\) on that sector. Therefore \(|J(z^b)|\le 10e(1+\sqrt2)^{2k}\). Use the previous inversion contour with \(\rho=1\). The arc costs at most \(e\phi\), and the rays cost at most \(\log(\pi k)+e^{-1}\) since \(\sin(1/(2k))\ge1/(\pi k)\). This yields
\[
 \mathcal A_k(t)\le
 \frac{10e}{\pi}\left(\frac{2\pi e}3+\log(\pi k)+e^{-1}\right)
 (1+\sqrt2)^{2k}.
\]
Taking roots and using the residue lower examples proves the stated limit. The distinction from the \(2k+1\)-site estimate matters. This argument uses a bound on every positive real reading, and does not identify the optimal exponential base for a minimal finite schedule.

## Transfer of that exponential rate to finitely many readings

A polynomial number of queries suffices for the same exponential rate. Write \(n=2k+1\), \(W=8\log n\). Partition the log-frequency interval \(-W\le u=\log(st)\le W\) into \(\lceil 2W n\rceil\) equal subintervals and take the \(n\) Chebyshev roots in each subinterval as log sites. This gives \(O(n^2\log n)\) positive queries of polynomial dynamic range. If the normalized transform difference at every query is bounded by one, then
\[
 |f(t)-g(t)|=O\big((1+\log n)^2(1+\sqrt2)^{2k}\big)
\]
uniformly over orders, signals and target. In particular, the exponential base is optimal for this larger finite budget.

First, at a real frequency between queries, apply the rational interpolation identity within the corresponding subinterval. The log-ratio estimate there bounds each coefficient by the absolute polynomial cardinal function in \(u\), multiplied by \(e^{n|u-u_i|}\le e\). Thus the continuous bound over the interval is \(M=O(1+\log n)\). To verify the elementary Chebyshev Lebesgue estimate, write the argument as \(\cos\alpha\) and the nodes as \(\cos\alpha_i\), \(\alpha_i=(2i-1)\pi/(2n)\). Each absolute cardinal function is
\[
 \frac{|\cos(n\alpha)|\sin\alpha_i}{n|\cos\alpha-\cos\alpha_i|}
 \le \pi\min\left(1,\frac1{n|\alpha-\alpha_i|}\right),
\]
with the limiting convention at coincidence. This uses the cosine difference formula, \(\sin\alpha_i\le 2\sin((\alpha+\alpha_i)/2)\) and \(|\cos(n\alpha)|\le n|\alpha-\alpha_i|\). Summation over the equally spaced angles gives the stated logarithm.

Next absorb \(t\) in the rates so that \(y=(zt)^b\), and put \(l=e^{-bW}, h=e^{bW}\). The change \(y=(l+h x)/(1+x)\) maps \(x>0\) onto the observed interval in \(y\) and preserves the required sign structure because
\[
 K_y(v)=\frac l{l+v}+
 \frac{v(h-l)}{(l+v)(h+v)}
 K_x\left(\frac{l+v}{h+v}\right).
\]
A signed constant at rate zero is harmless in the half-plane proof, since its imaginary kernel vanishes. Consequently the entire-axis bound for the transformed function applies with prefactor \(M\) and angle \(\arg x\).

On the upper part of the inversion contour let \(zt=e^{w+i\theta}\) with \(0\le w\le4\log n\), \(0\le\theta\le\phi=\pi/2+1/(2k)\). For \(x=(y-l)/(h-y)\),
\[
 \arg x\le b\theta+
 \sum_{\sigma=\pm1}\frac{\sin(b\theta)}{e^{b(W+\sigma w)}-1}.
\]
This follows by factoring \(y-l=y(1-l/y)\) and \(h-y=h(1-y/h)\) and bounding the two arctangents. When \(b\le1/2\) the sum is at most \(\theta/(2\log n)\), hence \(\arg x\le\theta\) for \(n\ge3\). When \(b\ge1/2\) it is at most \(2/(n^2-1)\). Therefore the contour bound for \(1\le |zt|\le n^4\) is \(O(M(1+\sqrt2)^{2k})\). The inverse integral over this part costs at most an additional logarithmic factor, by the preceding arc and ray estimates.

Finally for \(u=|zt|\ge n^4\) on the rays, apply the original sector bound at \(n\) Chebyshev log sites in \([-1,1]\), whose values are already bounded by \(M\). The same denominator estimate gives \(|H(z)|\le M[C u(1+\log u)]^n\) for an absolute \(C\). Since \(\sin(1/(2k))\ge1/(\pi k)\), for all sufficiently large \(k\) the tail integrand is at most \(M e^{-u/(2\pi k)}/u\) throughout this range. This proves the claimed finite-budget bound. The lower example on the entire positive axis still applies to this grid.

### Reducing the grid to \(O(k\log k)\) sites

Only the first, real-interval interpolation step needs changing. Use panels of log length at most \(1/20\), with \(m=6k+1\) Chebyshev roots per panel. The panel Lebesgue estimate above remains \(O(1+\log m)\). The proof below ensures that all spectral factors cost only a constant on each panel, despite its fixed width.

Use one panel and write \(x(v)=e^{bv}\), \(x_i=x(u_i)\). Rates have been scaled by \(t^b\). Fix the prediction coordinate \(u\) on this panel and \(y=x(u)\). In the rational averaging identity use all \(m\) sites and replace the original polynomial \(P(v)\) by \(P(v)W(v)\), where \(W\) is nonnegative on the half-line, of degree \(4k\), and \(W(-y)=1\). The same polynomial interpolation and antisymmetry proof applies. The coefficients acquire the extra factor \(W(-x_i)\). If the averaging measure vanishes, its signed input is supported on the zeros of \(PW\), which still makes the residual vanish. Dependence of \(W\) on the prediction point and on the negative sites is permitted because this is an estimate of a difference, with the grid itself fixed in advance.

Let
\[
 g_j(v)=\frac{x(v)-x_j}{v-u_j},\quad g_j(u_j)=b x_j,\qquad
 \Psi(v)=2\sum_{\ell=1}^{k}\log(x(v)+\lambda_\ell)-\sum_{j=1}^{m}\log g_j(v).
\]
Each \(g_j\) is a positive integral of exponentials with exponents in \([0,b]\), so \(0\le(\log g_j)'\le b\) and \((\log g_j)''\ge0\). It follows that
\[
 -mb\le\Psi'\le 2kb,\qquad \Psi''\le kb^2/2.
\]
Dividing the modified rational cardinal coefficient at site \(i\) by the ordinary log-coordinate cardinal polynomial gives exactly
\[
 \frac{y}{x_i}\frac{x_i+r}{y+r}\frac{g_i(u_i)}{g_i(u)}
 \exp(\Psi(u_i)-\Psi(u))\,W(-x_i),
\]
where \(r\) is the averaging variable. The first three ratios together are bounded by \(e^{3/20}\).

To control the remainder put \(p=2k\), \(\alpha=-\Psi'(u)/(bp)\in[-1,7/2]\), and
\[
 W(v)=\left[1+\alpha(-v/y-1)-8(-v/y-1)^2\right]^p.
\]
This polynomial is globally nonnegative, since \(p\) is even. For \(|q|\le1/20\) let \(F(q)=1+\alpha(e^q-1)-8(e^q-1)^2\). Here \(0.95<e^q<1.052\), \(0.79<F(q)<1.19\), and
\[
 F''(q)=e^q[\alpha-16(2e^q-1)]<-10.
\]
Consequently \((\log F)''<-8\). The function \(\Psi(v)+p\log F(b(v-u))\) is strictly concave on the whole panel and stationary at \(u\). In particular \(\exp(\Psi(u_i)-\Psi(u))W(-x_i)\le1\). This bounds every coefficient by \(e^{3/20}\) times its ordinary absolute log-cardinal value, uniformly in the averaging variable. Hence the same proof through the finite-interval transform and contour gives
\[
 |f(t)-g(t)|\le O((1+\log k)^2)(1+\sqrt 2)^{2k}\max_i |H_f(s_i)-H_g(s_i)|
\]
with at most \((6k+1)\lceil320\log(2k+1)\rceil\) prescribed sites. The large prefactor in the query count is a sufficient proof constant.
