# A finite log grid with leading query coefficient 2/π²

Let \(L=\log(1/\delta)\to\infty\) and \(t=L/\pi\). Under the [unit-mass hypotheses](bounded_inverse.md), the sharp full-record error including its leading constant is achievable with
\[
 \left(\frac{2}{\pi^2}+o(1)\right)L\log L
\]
**fixed** positive shifts. This gives an upper bound on the leading query coefficient. The proof uses feasible-interval midpoints or the equivalent optimal affine rule. Its numerical conditioning is a separate question. The [explicit finite-weight proof](mass_audit.md) also attains the sharp error, with a larger sufficient query count.

## The sites and a real-axis estimate

Use log shifts \(x=\log(s/t)\) for target time one. Put \(l=\log L,\ \epsilon=l^{-1/2},\ D=l+4\log l,\ R=\sqrt l,\ W=10\pi/\sqrt\epsilon\). Take the union of

* all \(j\pi/\omega\) in \([-D-W,D+W]\) for \(\omega=(1+\epsilon)t\),
* all Chebyshev extrema of degree \(\lceil L l^{1/4}\rceil\) in each of \(\lceil 2R\rceil\) equal panels covering \([-R,R]\).

The second group costs \(O(L l^{3/4})\), and \(D+W\sim l\). Let \(\sigma\) be a real signed spectral measure of total variation at most one, with \(|H_\sigma(s)|\le\delta\) on the sites. An atom at zero contributes a constant a. In the remaining measure use \(v=\log(\lambda/t)\), writing the pushforward as \(\nu\). In the strip \(|\Im z|<\pi\) write
\[
 h(z)=H_\sigma(te^z)=a+\int \frac{1}{1+e^{v-z}}\,d\nu(v),\qquad
 |h(z)|\le \sec(\Im z/2).
\]
Uniformly in the signed input,
\[
 |h(x)|\le C\delta\log L\quad (|x|\le D),\qquad
 |h(x)|\le(1+o(1))\delta\quad (|x|\le R).                 \tag{1}
\]

For the first assertion use Gaussian-windowed cardinal interpolation. Around x take vertical sides at the last lattice midpoints before distance W on either side, and horizontal edges at heights \(\pm b\), \(b=\pi(1-\epsilon/4)\). Integrate
\[
 \frac{h(z)e^{-A(z-x)^2}\sin(\omega x)}
 {(z-x)\sin(\omega z)},\qquad A=\epsilon L/(8\pi^2).
\]
Residues give the interpolation formula with weights \(e^{-A(x-j\pi/\omega)^2}\operatorname{sinc}(\omega x-j\pi)\), with sinc equal to \(\sin u/u\). Their absolute sum is \(O(\log L)\) by the harmonic series. The horizontal error is bounded by \(C W\epsilon^{-1}\exp(-\omega b+Ab^2)=o(\delta)\). On the sides \(|\sin(\omega z)|\ge1\) and \(A(W-2\pi/\omega)^2-Ab^2\ge 3L\) for large L. The formula at coincident nodes follows by continuity. On each central panel, the ellipse with parameter 2 has imaginary radius at most 3/8. The geometric Chebyshev expansion there approximates h to \(O(2^{-\lceil 3L\rceil})=o(\delta)\) with degree \(\lceil 3L\rceil\). In angle coordinates the trigonometric Bernstein inequality bounds the derivative by this degree times the supremum. A nearest measured angle is within \(\pi/(2\lceil L l^{1/4}\rceil)\), proving the second estimate of (1).

## An analytic window and the first harmonic

On the closed upper strip put
\[
 m=i\pi/2,\quad \alpha=1-1/l,\quad
 V(z)=\exp[-l^{-1}\cosh(\alpha(z-m))],\qquad
 F(z)=e^{L+it z}h(z).
\]
Then \(|V|\le1\), \(V\to1\) locally, and \(|V|\le e^{-2L}\) for \(|\Re z|\ge D\), for all sufficiently large L. Indeed the real part of the cosh is at least \(\sin(\pi/(2l))\cosh(\alpha\Re z)\). The first two derivatives of V are \(O(l^2)\) uniformly, by differentiating and using this same bound. By maximum modulus up to height \(\pi-1/L\), \(|VF|\le C L\) there, using (1) on the lower edge. For each integer \(j\ge2\) and every Gaussian test function \(\psi(x)=e^{-c(x-x_0)^2}\), \(c>0\),
\[
 \int_{\mathbb R} e^{L+ijt x}h(x)V(x)\psi(x)\,dx=o(1).
\]
Shift to height \(3\pi/4\). The cost of \(e^L\) is dominated by \(e^{-3jL/4}\).

It follows that every local weak-* limit of the real oscillatory data \(e^L h(x)e^{itx}\) has modulus at most \(1/2\). More precisely take simultaneous weak-* limits on compact intervals of \(e^L h(x)e^{ijt x}\) for nonnegative integers j, using (1) and a diagonal subsequence. Each limit is bounded globally by one. For \(j\ge2\) it vanishes since the preceding Gaussian identity passes to the limit. Outside \([-R,R]\) the weighted tails are \(o(1)\) by \(C\log L\) on \([-D,D]\), and \(e^{-L}\) beyond. Translates and dilations of Gaussians separate bounded functions. For every fixed nonnegative Fejér polynomial \(P_N\) of mean one, the limit of \(e^L h(x)P_N(\theta+tx)\) therefore lies in \([-1,1]\) as a distribution on compact sets. This uses (1) and the weak limit one of \(P_N(\theta+tx)\). The limit is \(g_0+2N/(N+1)\Re(e^{i\theta}g_1)\). Use countably many dense phases and let N increase to conclude \(|g_1|\le1/2\) almost everywhere.

## A strip bound at the saddle

For a smooth rapidly decreasing test weight J the upper edge has the distributional identity
\[
 \int_{\mathbb R} e^{itx}J(x)h(x+i\pi)\,dx
   =2\pi i\int e^{itv}J(v)\,d\nu(v)+O(C_J/t).              \tag{2}
\]
Here \(C_J\) can be taken as an absolute multiple of the \(L^1\) and sup norms of J and its first two derivatives. Indeed the kernel on this edge is \({\rm PV}(1-e^{-(x-v)})^{-1}+i\pi\delta_v\). Subtract a smooth even compact cutoff times \({\rm PV}(x-v)^{-1}\) to leave a bounded function with bounded derivative. In the singular part replace \(J(x)\) by \(J(v)\). The difference quotient times the cutoff has uniformly bounded derivative controlled by the first two derivative norms. Integrate the regular parts by parts and use \(\int e^{itx}{\rm PV}(1/x)\,dx=i\pi\) for positive t. Cutting off that integral costs \(O(1/t)\). All estimates are uniform in v. This also justifies taking limits from inside the strip by subtracting the simple pole before integration.

Use the outer function Q of [equation (6)](bounded_inverse.md), with \(|Q(x)|=p(x)=1/(\pi\cosh x)\), \(|Q(x+i\pi)|=d=1/(4\pi)\) and \(|Q(m)|=q=1/(2\sqrt2\pi)\). For \(\phi(z)=(e^z-i)/(e^z+i)\) and any fixed \(\eta>0\), integrate
\[
 F(z)V(z)e^{-\eta(z-m)^2}\,\frac{Q(z)}{\phi(z)}
\]
around the strip. The top-edge weight excluding F has \(C_J=O_\eta(l^2)\). To see this for Q, differentiate the exponent in its defining integral on the negative real ray. Substituting \(r=e^x u\) bounds each of its first two x derivatives by a constant times \(\int_0^\infty (1+|x|+|\log u|)(1+u)^{-2}du\). The fixed Gaussian controls this polynomial growth. Integrate first below the top, where the vertical sides vanish, then take the boundary limit for fixed L. The residue has magnitude \(4\pi q |F(m)V(m)|\). On the bottom the first-harmonic limit gives a limsup of at most \(e^{\eta\pi^2/4}/2\) since \(\int p=1\). Use (1) and the Gaussian to remove tails as above. On the top (2) gives at most \(2\pi d e^{\eta\pi^2/4}+o(1)\). Since every sequence has the stated subsequence bounds, letting \(\eta\downarrow0\) gives
\[
 |F(m)|\le 1/\sqrt2+o(1).                                  \tag{3}
\]
The same argument without Q or \(\phi\), with a Cauchy kernel \(1/(z-p_0)\) and fixed Gaussian, shows that F is uniformly bounded on compact subsets of the open strip. In detail the bottom integral is bounded by (1), the top by (2), and \(V(p_0)\) stays bounded away from zero. Cauchy's estimate gives a uniform derivative bound near m.

## Inversion

Bromwich inversion uses the upper contour in log coordinates consisting of an arc at \(\Re z=-a_0\) from angle zero to \(\pi/2-a_0\), the line \(z=m+(1+i)x\), \(|x|\le a_0\), and a ray at angle \(\pi/2+a_0\) from \(\Re z=a_0\) onward. Here \(a_0>0\) is sufficiently small and fixed. The target is the imaginary part of \(\pi^{-1}\int e^{t e^z}h(z)\,dz\) over this contour. This formula holds by superposition of the ordinary exponential kernel, since the bound by the secant on these contours permits integration. In the variables F the phase is \(t(e^z-i z)-L\). On the central segment \(e^z-i z=i+\pi/2-x^2+O(|x|^3)\), with real part at most \(\pi/2-x^2/2\). On the arc the real part increases to the initial segment value, and on the ray it decreases from the final segment value. Thus the compact pieces outside the segment are exponentially smaller, even with the bound \(O(L)\) for F. On the remaining unbounded ray use the secant bound directly, starting at a fixed log radius with \(e^x\sin a_0>\pi\). The uniform derivative bound on the segment and Gaussian rescaling now give
\[
 f_\sigma(1)=\frac{e^{-L/2}}{\pi}\sqrt{\frac{\pi}{t}}
  \Im\{(1+i)e^{it}F(m)\}+o(e^{-L/2}/\sqrt t).
\]
By (3) this is bounded in modulus by \((1+o(1))\sqrt{\delta/L}\). Apply to half-differences of feasible probabilities and take the midpoint of the feasible targets. The [full-data lower bound](bounded_inverse.md) gives the reverse inequality. The asymptotic argument concerns bounded mass, arbitrary spectral range and absolute errors on the normalized measurements.
