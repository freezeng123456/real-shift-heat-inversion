# A linear number of prescribed real readings matches the continuum up to constants

Use the assumptions and precisely the three groups of prescribed sites in `work/replication/minimal_loss.md`. Let \(S_k(t)\) be their union, \(N=2k\), \(n=N+1\), \(B=1+\sqrt2\). With absolute constants, the discrepancy modulus of `work/replication/rate_audit.md` satisfies
\[
 B^{2k}/\sqrt k\ \lesssim\ \mathcal A((0,\infty),t)
 \ \le\ \mathcal A(S_k(t),t)
 \ \lesssim\ B^{2k}/\sqrt k.
\]
The lower bound is the localized Fourier test in that audit. Here we prove the upper bound. The number of prescribed sites is \(O(k)\), with polynomial dynamic range. This does not resolve the best constant multiple of \(k\) or the sharp rate for exactly \(2k+1\) sites.

## Setup

Normalize the maximum discrepancy on the prescribed grid to one. The zero case follows by homogeneity. As in the linear-budget proof, use \(zt/n=R e^{i\phi}\), \(y=Ue^{i\theta}\) with \(U=R^b\), \(\theta=b\phi\) and the larger order \(b\). The upper contour consists of an inner arc \(R=1/2\) up to \(\pi/2\), a vertical segment extending to \(R=100\), an outer arc there up to \(2\pi/3\), and the distant ray. The integrand is bounded up to constants by \(e^{nR\cos\phi}|J(y)|\,|dz|/|z|\). The distant ray estimate in the linear-budget proof is exponentially negligible.

Write \(g(\phi)=\operatorname{artanh}(\sin(\phi/2))\). On the compact portion we have
\[
 R\cos\phi+g(\phi)\le\log B.
\]
Equality occurs only on the vertical segment, endpoints included. Indeed the derivative on the inner arc is \(1/(2\cos(\phi/2))-\sin(\phi)/2\), strictly positive with a positive minimum on the compact interval. The derivative on the outer arc is bounded above by \(1-50\sqrt3\). For \(b\le1/2\), group 2 and the finite-interval estimate in the linear-budget proof give \(|J|\lesssim(1+\log n)\exp(N g(19\phi/30))\). The strict inequality \(R\cos\phi+g(19\phi/30)<\log B\) everywhere on the compact portion gives an exponential margin. Thus we may assume \(b\ge1/2\).

## Remove the endpoint weight by one additional interpolation node

Let \(\lambda_1,\dots,\lambda_k\) list the sites supporting the negative measure, padded by zeros when needed. In the averaging identity choose \(m=n+1\) sites with \(x_i=e^{b v_i}\) and take
\[
 Q(v)=v\prod_{j=1}^k(v-\lambda_j)^2 .
\]
The degree is \(m-1=n\), and \(Q\ge0\) on the spectral half-line. The identity applies as proved in the audit. The extra ratio \((-x_i)/(-y)\) cancels the original factor \(y/x_i\), so the exact averaged coefficients become
\[
 L_i(y;r)=\frac{x_i+r}{y+r}\prod_{j\ne i}\frac{y-x_j}{x_i-x_j}
 \prod_{\ell=1}^k\left(\frac{x_i+\lambda_\ell}{y+\lambda_\ell}\right)^2.
\]
The variable \(r\) is averaged with a probability measure. We will select the nodes independently of \(r\).

Use the dominating pole \(p\), clamp \(q\in[U/100,100U]\), factor \(d\) and coordinate \(w(x)=(x-q)/(x+q)\) in the linear-budget proof. Write \(W=w(y)\). Let \(P_i\) denote the ordinary degree-\(n\) polynomial cardinal at \(w(x_i)\). Since this coordinate change contributes \(n=N+1\) factors of \((x_i+q)/(y+q)\), the new coefficient satisfies
\[
 |L_i|\le
 \left|\frac{x_i+r}{y+r}\frac{y+q}{x_i+q}\right| d^N |P_i(W)|
 \le C d^N |P_i(W)|.
\]
In fact the first factor is bounded by
\[
 \sec(\theta/2)\frac{U+q}{U+r}\max(1,r/q)
 \le 202
\]
by considering \(r\le q\) and \(r\ge q\). No power of \(n\) is lost at either endpoint.

## Remove the sum over nodes by alternation

Group 3 already norms all polynomials of degree at most \(n\) in the coordinate \(w\), with constant 2. The proof there uses angular covering radius at most \(1/(14n)\) and derivative bound \(7n\) times the supremum. The exterior estimate therefore gives \(|P(W)|\le2\rho^n\) for every such polynomial with maximum at most one on group 3, with \(\rho\) as in the linear-budget proof.

For \(\phi\ge\pi/4\), choose the \(n+1\) alternation sites of a monic discrete minimax polynomial of degree \(n\) on the transformed group 3. To see these exist, a bound on the norm on this finite set bounds coefficients by interpolation, so the minimum is attained. If the maximizing sites of a minimizer have fewer than \(n\) sign changes along the real line, a polynomial of degree at most \(n-1\) with roots in the sign-change gaps can be given matching signs on all maximizing sites. Subtracting a sufficiently small positive multiple decreases the norm, a contradiction.

Order the selected coordinates \(w_i=w(x_i)\) increasingly, and let \(P\) be the minimizer divided by its discrete norm. Then \(P(w_i)=\pm1\) with alternating signs. Put \(\Omega(z)=\prod_i(z-w_i)\). Since the derivatives \(\Omega'(w_i)\) also alternate in sign, the numbers
\[
 P(w_i)P_i(W)=\frac{P(w_i)\Omega(W)}{(W-w_i)\Omega'(w_i)}
\]
are a common complex multiple of positive multiples of \((W-w_i)^{-1}\). All the latter numbers lie in a sector of aperture at most \(\pi-\theta\). Indeed \(W\) is in the upper half-plane and
\[
 \frac{W-1}{W+1}=-\frac qy,
\]
so the angle subtended by the whole interval \([-1,1]\) is \(\pi-\theta\). Projecting onto the sector bisector gives
\[
 \sum_i |P_i(W)|\le\frac{|P(W)|}{\sin(\theta/2)}
 \le \frac{2\rho^n}{\sin(\pi/16)}
\]
because \(\theta=b\phi\ge\pi/8\). It follows that \(|J(y)|\le C(d\rho)^N\) as \(\rho\le e^{g(2\pi/3)}\).

For \(\phi<\pi/4\) on the inner arc use the maximum-Vandermonde subset of size \(n+1\) as in the linear-budget argument. Its individual cardinal bounds give \(|J(y)|\le C n(d\rho)^N\). The strictly positive exponential margin on this closed subarc absorbs the polynomial factor. In all cases where the pole has been clamped, \(d\rho<4/3\), and \(1/2+\log(4/3)<\log B\) provides another fixed exponential margin.

## Integrate the remaining growth

On the unclamped part of each arc with \(\phi\ge\pi/4\), use \(\log\rho\le g(\phi)\). The strict derivative bounds for the two arcs give total contribution \(O(B^N/N)\), since replacing \(n\) by \(N\) in the weight costs at most \(e^{1/2}\).

On the vertical segment \(\phi=\pi/2\), so \(\pi/4\le\theta\le\pi/2\). For the unclamped case retain the quantitative Jensen gap. Put \(\beta_j=\arg(y+\lambda_j)\), \(\bar\beta=k^{-1}\sum_j\beta_j=\arg(y+p)\). For every \(x>0\) the positive function
\[
 F_x(\beta)=\cos\beta+
 \frac{x-\operatorname{Re}y}{\operatorname{Im}y}\sin\beta
\]
satisfies \((\log F_x)''=-1-(F_x'/F_x)^2\le-1\) on \([0,\theta]\). Therefore the product estimate for the dominating pole has the additional multiplier
\[
 \exp\big(-\textstyle\sum_j(\beta_j-\bar\beta)^2\big)
\]
after squaring each factor. This multiplier is independent of \(x\), so it survives interpolation and averaging.

Moreover with \(\tau=(U-p)/(U+p)\),
\[
 \bar\beta-\theta/2=\arctan(\tau\tan(\theta/2)),\qquad
 \log\rho=\operatorname{artanh}\big(\sqrt{1-\tau^2}\sin(\theta/2)\big).
\]
It follows that \(g(\theta)-\log\rho\ge\tfrac12\sin(\pi/8)\tau^2\gtrsim(\bar\beta-\theta/2)^2\). Combining this with the Jensen gap and \(N=2k\) yields
\[
 |J(y)|\lesssim B^N
 \exp\big(-c\textstyle\sum_j(\beta_j-\theta/2)^2\big).
\]
The same arctangent identity for each individual site implies
\[
 |\beta_j-\theta/2|\gtrsim\min(1,|\log(U/\lambda_j)|)
\]
by \((U-\lambda_j)/(U+\lambda_j)=\tanh(\log(U/\lambda_j)/2)\), using the limit when \(\lambda_j=0\). The arithmetic-geometric mean inequality finally gives
\[
 |J(y)|\lesssim \frac{B^N}k
 \sum_{j=1}^k\exp\big(-c k\min(1,(b\log R-\log\lambda_j)^2)\big).
\]
Each summand integrates against \(d\log R\) on \([1/2,100]\) to at most \(C/\sqrt k\). This follows by the Gaussian integral, \(b\ge1/2\), and the fixed log length of the segment. A zero rate contributes \(e^{-ck}\). The same estimate bounds the integral over any unclamped subset. Reflection completes the inversion proof.

The chosen alternation sets are a proof device dependent on the compared signals and the contour point. All data sites are fixed before observations. The result concerns worst-case absolute errors in normalized real readings and does not supply a numerically stable reconstruction algorithm.

## Shorter alternative by a curved contour

The entire integration argument after the alternation step can be shortened by choosing the contour at the outset. Keep the distant ray and the radii of the arcs. Replace the vertical segment by the curve
\[
 \phi(R)=\frac\pi2+\frac{R-1/\sqrt2}{200},\qquad 1/2\le R\le100,
\]
shortening each arc at the corresponding endpoint. This curve satisfies \(\pi/4<\phi(R)<2\pi/3\), \(R\cos\phi(R)\le1/2\), and \(|dz|/|z|\le3\,dR\). The same analytic deformation applies. For fixed \(R\), let \(h_R(\phi)=R\cos\phi+g(\phi)\). On the compact interval of angles,
\[
 h_R(\pi/2)=\log B,\qquad h'_R(\pi/2)=1/\sqrt2-R,\qquad |h''_R|\le101 .
\]
Taylor's inequality gives
\[
 h_R(\phi(R))\le \log B-\frac{(R-1/\sqrt2)^2}{300},
\]
since \(1/200-101/(2\cdot200^2)>1/300\). Both shortened arcs now have a fixed exponential margin by the derivative signs. The small-order and clamped estimates retain their margins. On the remaining curve the alternation bound alone gives the integrand estimate
\[
 C B^N \exp\big(-N(R-1/\sqrt2)^2/300\big)\,dR .
\]
The Gaussian integral proves the sharp upper bound directly, without needing the quantitative Jensen gap.
