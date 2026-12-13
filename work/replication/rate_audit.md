# Audit of the real-reading exponential rate

I checked the amplification estimates in `outputs/Renewal/laplace-audit.md`, including both finite grids. No experimental data entered the check. The estimates hold. Below I give independent checks of the potentially delicate steps, followed by a sharper two-sided result.

Let \(B_*=1+\sqrt2\), \(G(\theta)=\tan(\pi/4+\theta/4)\). Write \(\mathcal A(S,t)\) for the supremum of the absolute time discrepancy of two admissible signals whose normalized transform discrepancy is at most one on \(S\). The source assumptions are essential here, including unrestricted finite amplitudes, a common order within each signal in \((0,1]\), and at most \(k\) positive-weight modes per signal.

## Checks of the existing argument

* The change to the larger order \(b\) uses the Stieltjes measure of \(y^{a/b-1}/(y^{a/b}+\lambda)\). Its density follows from the upper-lip negative imaginary part divided by \(\pi\). The end arcs vanish by the powers \(a/b-1>-1\) at zero and \(-1\) at infinity with the Cauchy kernel. Rate zero and equal orders give atoms. Thus the signed measure is finite with at most \(k\) negative sites. Scaling time by \(t\) changes the rate variable by a positive factor.
* In the interpolation step let \(Q=PW\) be an arbitrary real polynomial of degree \(m-1\) nonnegative on the spectral half-line and vanishing at the negative sites, with \(Q(-y)\ne0\). Polynomial division of \((z+r)Q(-z)/(z+v)\) leaves remainder \((r-v)Q(v)/(z+v)\). The ordinary interpolation error of \(1/(z+v)\) at \(x_i\) equals \(\prod_i(x_i-z)/[(z+v)\prod_i(x_i+v)]\). This gives precisely the stated antisymmetric residual, including when \(Q\) depends on the fixed prediction point. The averaging measure \(Q(v)d\mu(v)/D(v)\) is finite and nonnegative. If it vanishes, the residual is zero \(|\mu|\)-almost everywhere. Neither repeated rates nor extra zeros of \(W\) invalidate the identity.
* At \(m=6k+1\), the logarithm of the product of all difference quotients has the correct minus sign in \(\Psi\). The excluded index leaves \(g_i(u_i)/g_i(u)\). The log second derivative of each \(g_i\) is a variance of exponents. For the original \(\alpha\in[-1,7/2]\), \(F''\le .95(3.5-16\cdot .9)<-10\). The stated bounds on \(F\) and the stationary concavity conclusion follow. The ordinary cardinal bound follows from \(\sin \alpha_i\le2\sin((\alpha+\alpha_i)/2)\) and \(\sin(|\alpha-\alpha_i|/2)\ge |\alpha-\alpha_i|/\pi\). Coincident prediction and node positions follow by continuity. In particular, small positive \(b\) does not make an extra factor of \(1/b\) appear.
* The Poisson step admits a uniform boundedness proof. Write \(a=\sqrt y\), \(p=\sqrt v\), \(q=\sqrt\lambda>0\), \(D_q=(a-iq)/(a+iq)\), \(d_q=(p-q)/(p+q)\). Direct cancellation gives
  \[
  (D_q-d_q)K_y(v)=\frac{2qa^2}{(p+q)(a+iq)(a+ip)}.
  \]
  Its modulus is at most 2 since \(\operatorname{Im}a>0\). Telescoping the product of at most \(2k\) factors of modulus at most one bounds \(|(B^2-c_v)K_y(v)|\) by \(4k\), even for \(v=0\). This justifies Poisson and Fubini together. The residual imaginary part is nonnegative since \(\operatorname{Im}K_y(v)=v\operatorname{Im}y/|y+v|^2\) and every negative atom at positive rate has \(c_v=0\). Signed constants at zero are harmless. The subsequent bounded analytic map and the harmonic measure \(1-\arg y/\pi\) give the stated two-constants estimate.
* Put \(n=2k+1\), \(\phi=\pi/2+1/(2k)\), \(\eta=2/(n^2-1)\). The finite-interval Möbius map preserves the positive spectral factor in the source, with a possible signed constant. For \(b\le1/2\), the angular correction is bounded by \(\theta/(2\log n)\) since both \(W\pm w\ge4\log n\). For \(b\ge1/2\), each correction is at most \(1/(n^2-1)\). Thus in both cases \(\arg x\le\theta+\eta\). A minor detail for small \(k\) is that \(\phi+\eta\) can exceed \(2\pi/3\). Use \(\phi+\eta\le\pi/2+3/4<3\pi/4\), where \(4/(3^{1-\theta/\pi}-1)<13\) and \((\log G)'<4/3\). Since \(2k(\phi+\eta-\pi/2)\le3/2\), the bound on this region is \(13e^2 M B_*^{2k}\).
* The sector estimate follows by integrating each difference of powers along the straight segment of complex logarithms and taking absolute values. On the distant ray \(u\ge n^4\), use the \(n\) auxiliary log nodes in \([-1,1]\) after establishing the continuous bound \(M\). The derivative of the monic Chebyshev polynomial there has modulus at least \(n2^{1-n}\) at its roots. The source bound follows with \(C=64\). For large \(n\), \(n\log(64u(1+\log u))\le3n\log u\le u/(2\pi k)\) throughout that ray by monotonicity of \(\log(u)/u\). For smaller fixed \(n\) the same integral is finite with constants independent of the orders. Bromwich deformation uses the true finite total variation in the sector, so no amplitude-independent estimate is needed on connectors.
* For the minimal-grid \(17^n\) calculation I separately evaluated the source's finite rational inequalities using exact fractions. The squared arc upper bound is below 274.762, at index 18. The ray upper bound is below 257.733. The ratio bounding \(e^{w_*}\) is below 1.557, whereas the short exponential sum exceeds 1.568. The proof only bounds the amplification for this particular design.

## Sharper result for the continuum and a finite design

For every \(t>0\), with absolute constants and prescribed \(S_k(t)\) as below,
\[
 \frac{B_*^{2k}}{\sqrt{k}}\ \lesssim\ 
 \mathcal A((0,\infty),t)\ \le\ \mathcal A(S_k(t),t)
 \ \lesssim\ \frac{B_*^{2k}}{\sqrt{k}}.
\]
The finite design uses the same panels as in the source with \(8k+1\) nodes per panel. It has \(O(k\log k)\) sites. The argument gives no matching lower bound on the required number of sites.

### Lower bound by a localized Fourier test

Let \(m=2k-1\) and first coalesce the source's Chebyshev poles in the transform only. Write
\[
 F_0(i\omega)=\frac{T_m(w(\omega))}{1+i\omega},\qquad
 w(\omega)=\frac{i\omega-1}{i\omega+1}.
\]
Near \(\omega=1\), set \(L=w+\sqrt{w^2-1}\) with \(L(1)=iB_*\). Here \(w(1)=i\), \(w'(1)=1\), and the logarithmic derivative of \(L\) is \(w'/\sqrt{w^2-1}\). Thus
\[
 \log\frac{L(1+d)}{iB_*}=-id/\sqrt2+O(d^2)
\]
uniformly for small real \(d\). Choose a fixed smooth nonnegative nonzero function \(\chi\) supported in a sufficiently small interval about zero. Pair the transform against
\[
 \psi_m(\omega)=\chi(\sqrt m(\omega-1))e^{im(\omega-1)/\sqrt2}.
\]
On its support the linear phase cancels identically and the remaining exponent is bounded in modulus by \(C\,|\sqrt m(\omega-1)|^2\). Using \(2T_m(w)=L^m+L^{-m}\), the quantity
\[
 \frac{2(1+i)}{(iB_*)^m}e^{im(\omega-1)/\sqrt2}F_0(i\omega)
\]
has real part at least \(1/2\) there for sufficiently small fixed support and all sufficiently large \(m\). The reciprocal power is exponentially small on this neighborhood. Consequently
\[
 \left|\int_{\mathbb R} F_0(i\omega)\psi_m(\omega)\,d\omega\right|
 \gtrsim B_*^m/\sqrt m.
\]
For each fixed \(m\), choose distinct rates greater than one sufficiently close to one. Uniform convergence of the transform on the test support preserves half this lower bound. The actual rational transform \(F\) has the source's \(2k\) simple poles and alternating residues, hence its causal inverse \(h\) is an admissible signed difference. It satisfies \(|sF(s)|\le1\) for all \(s>0\). Fubini gives
\[
 \left|\int F(i\omega)\psi_m(\omega)\,d\omega\right|
 \le \|h\|_{L^\infty(0,\infty)}\,\|\widehat\psi_m\|_1
 =\|h\|_\infty\,\|\widehat\chi\|_1
\]
using \(\widehat\psi(u)=\int e^{-i\omega u}\psi(\omega)d\omega\). The equality uses frequency translation, modulation and dilation. The actual \(h\) is integrable because the rates are strictly positive. A time dilation moves an arbitrarily near peak to the prescribed target while retaining the full positive-real bound. The finitely many small \(k\) can be absorbed into the constant using, for instance, a unit constant signal versus zero.

### Uniform finite-panel bound

Use \(m=8k+1\) log Chebyshev roots on each panel \([A,D]\) of length at most \(1/20\). Use the same \(\Psi,p,\alpha\) as in the source with this new \(m\) and \(p=2k\). Then \(-1\le\alpha\le9/2\). The same quadratic factor obeys \(0.74<F<1.24\) and \(F''< -9\), so \((\log F)''< -7\). This still gives a stationary strict maximum of \(\Psi(v)+p\log F(b(v-u))\) at \(v=u\). To supply the remaining degree use a polynomial localized at the prediction position.

Put \(x(v)=e^{bv}\), \(y=x(u)\) and let \(\theta(X)\) be the arccosine of the affine coordinate mapping \([x(A),x(D)]\) increasingly onto \([-1,1]\). Write \(\theta_0=\theta(y)\) and
\[
 K_k(d)=\left(\frac{\sin((k+1)d/2)}{(k+1)\sin(d/2)}\right)^2,
 \qquad
 R(X)=\frac{K_k(\theta(X)-\theta_0)+K_k(\theta(X)+\theta_0)}
 {1+K_k(2\theta_0)}.
\]
The removable limits in this formula give \(K_k(0)=1\). The normalized squared modulus of \(\sum_{j=0}^k e^{ijd}\) gives this kernel. Adding the two shifts leaves only cosines in \(\theta(X)\), so \(R\) extends to a polynomial of degree \(k\) or less with \(R(y)=1\). Define
\[
 W(v)=\left[1+\alpha(-v/y-1)-8(-v/y-1)^2\right]^{2k}R(-v)^2 .
\]
This is globally nonnegative. Its degree is at most \(6k\). The interpolation proof works unchanged with \(\deg Q\le m-1\), since every polynomial quotient has degree at most \(m-1\). The coefficient at node \(i\) is consequently bounded by \(e^{3/20}|\ell_i(u)|R(x_i)^2\), where \(\ell_i\) is the ordinary log polynomial cardinal.

For \(\theta,\theta_0\in[0,\pi]\) the distance of \(\theta+\theta_0\) to \(2\pi\mathbb Z\) is at least \(|\theta-\theta_0|\). Therefore
\[
 |R(X)|\le2\min\{1,\pi^2/[(k+1)^2|\theta(X)-\theta_0|^2]\}.
\]
If \(v=(A+D)/2+(D-A)\cos\beta/2\), differentiation gives
\[
 \frac{d\theta(x(v))}{d\beta}
 =\frac{x'(v)\sqrt{(v-A)(D-v)}}{\sqrt{(x(v)-x(A))(x(D)-x(v))}}
 \ge e^{-1/20}
\]
by comparing the minimum and maximum derivatives of \(x\) on the panel. The transformed angles are thus separated by at least \(e^{-1/20}\pi/m\). As \(m/(k+1)\le8\), summation of the fourth-power tail shows \(\sum_i R(x_i)^2\lesssim1\). The individual cardinal bound \(|\ell_i|\le\pi\) now suffices. This proves \(M\lesssim1\) on the entire real measurement interval, uniformly as \(b\downarrow0\).

### Concentration along the inversion contour

Retain \(W=8\log n\) for the half-width of the log interval, independent of the polynomial \(W(v)\) above. On the circular arc the earlier angle bound and \((\log G)'\ge1/2\) give
\[
 |J|\le 13 M G(\phi+\eta)^{2k}e^{-k(\phi-\theta)}
 \lesssim M B_*^{2k} e^{-k(\phi-\theta)}.
\]
Thus the arc contribution is \(O(M B_*^{2k}/k)\).

On the upper ray put \(w=\log |zt|\), \(y=e^{b(w+i\phi)}\), \(l=e^{-bW}\), \(h=e^{bW}\) and \(x=(y-l)/(h-y)\). Restrict first to \(0\le w\le4\log n\). When \(b\le1/2\), for all sufficiently large \(k\) we have \(\arg x\le(1/2+1/(2\log n))\phi\le1.5<\pi/2\). The upper estimate is then exponentially smaller than \(B_*^{2k}\), even after multiplication by the interval length. When \(b\ge1/2\), write \(s_*=\sin((\phi+\eta)/2)\) and set
\[
 P_s(d)=\frac{1+s\operatorname{sech}(d/2)}{1-s\operatorname{sech}(d/2)}.
\]
For each of the \(L\le k\) positive negative-mass sites \(\lambda_j\) of the transformed measure, the actual reciprocal squared factor in the half-plane estimate is \(P_{\sin(\arg x/2)}(d_j)\le P_{s_*}(d_j)\), where \(d_j=\log|x|-\log\lambda_j\). Also \(P_{s_*}(0)=G(\phi+\eta)^2\). Uniformly in \(s_*\in[\sin(\pi/4),\sin(3\pi/8)]\),
\[
 \frac{P_{s_*}(d)}{P_{s_*}(0)}
 \le e^{-c\min(d^2,1)}
\]
for an absolute \(c>0\). Indeed the difference of the two logarithms is bounded below in the decreasing direction by \(2s_*(1-\operatorname{sech}(d/2))\), which is at least \(c\min(d^2,1)\).

When \(L<k/2\) the missing factors give exponential slack. Otherwise the arithmetic-geometric mean bound for the product of normalized factors gives
\[
 |J|\lesssim M B_*^{2k}
 \frac1L\sum_{j=1}^L e^{-cL\min(d_j^2,1)}.
\]
The phases do not affect the following change of variables since
\[
 \frac{d}{dw}\log|x|=
 b\operatorname{Re}\left(\frac{y}{y-l}+\frac{y}{h-y}\right)
 \ge b(1-2/(n^2-1))\ge3/8 .
\]
Both corrections use \(|l/y|,|y/h|\le n^{-2}\). Hence each term integrates over \(w\) to at most \(C/\sqrt L+4e^{-cL}\log n\), by changing variables on \(|d_j|\le1\). The ray's inversion weight \(e^{e^w\cos\phi}\) is at most one. The distant tail already checked above is exponentially negligible, and the lower ray follows by conjugation. This gives the asserted finite-grid upper bound. The all-real upper estimate follows immediately by monotonicity.

The bounds are information bounds on the loss with absolute per-reading errors. They do not provide a cheap feasible-set solver, prove optimality of the sample count, or control roundoff relative to unbounded amplitudes.
