# Independent audit and a sharp finite linear rule

I checked Sections 1–5 of [the bounded inverse argument](bounded_inverse.md) for additive absolute error in the *normalized* real record. I found no counterexample or missing leading factor. The most delicate points are recorded below. The second part gives a constructive strengthening. A fixed absolute multiple of \(t\log t\) real queries suffices for the sharp leading constant with an explicit linear estimator, where \(t=\pi^{-1}\log(1/\delta)\). The rule uses exact arithmetic and precomputed weights. It makes no efficiency claim about their numerical evaluation or about the least possible query count.

## Checks on the lower and upper bounds

* **Radius and mass.** At a shared record the best possible error for a pair is the half-gap. Taking the midpoint of the feasible interval of targets gives the matching upper bound, including the case of open endpoints by using the infimum and supremum. For a randomized rule, the triangle inequality at the same record gives the lower bound in worst expected absolute loss. Zero total mass and total variation at most one are enough on the lower side since the two Jordan masses are equal and at most one half. The possible atom at zero in the upper bound is a constant in both log-coordinate signals. It vanishes in frequency bands away from zero and is carried through the full low-frequency identity by \(D(0)=1\).
* **Fourier conventions.** Substituting \(r=e^{-x}\) in the derivative integrals gives \(\widehat{W'}=\Gamma(1+i\xi)\) and \(\widehat{L'}=\Gamma(1+i\xi)\Gamma(1-i\xi)\). Thus \(A=-i\pi/\sinh(\pi\xi)\), \(B=\Gamma(i\xi)\), and \(D=1/\Gamma(1-i\xi)\). Translation of the measure by \(-b\) multiplies its transform by \(e^{ib\xi}\). Evaluation at zero therefore introduces \(e^{-ib(t+u)}\) on the positive band. Its \(u\) phase cancels the leading phase of \(B(t+u)/B(t)\). The remaining factor \(e^{-\pi u/2}\) evaluates the analytic envelope at \(+i\pi/2\). The same sign gives \(+i\pi\) on the data side.
* **Real-data factor.** A real bounded waveform can have a positive first Fourier coefficient larger than \(1/2\), as witnessed by a sign cosine. This would invalidate a direct unmodulated first-coefficient estimate. Here every fixed higher harmonic vanishes asymptotically after the convolution. The Fejér inequality at opposite phases first cancels the unknown zeroth coefficient, leaving \(4c_N |G_1|\le2+o(1)\) at fixed \(N,R\). Only then is \(N\) sent to infinity. For the localized version, the error from the missing tail of the kernel is bounded by its tail mass times \((N+1)/\delta\), which vanishes on the stated interior.
* **Strip and equality.** The reflected analytic factor uses \(\overline{P(\bar z+i\pi)}\). At \(m=i\pi/2\), \(\phi'(m)=1/2\), so the magnitude of the contour integral is \(4\pi|P(m)|^2\). Each edge costs \(\|P\|_1\|P(\cdot+i\pi)\|_\infty\). Vertical edges vanish for each fixed input by uniform Fourier decay on compact imaginary shifts, or directly by convolution against a finite measure. For (6), the real boundary values of the exponent at \(e^x>0\) equal \(\log(4\operatorname{sech} x)\), and at negative arguments equal zero. They are bounded above and integrable against the center Poisson kernel. This gives \(p=\operatorname{sech}x/\pi\), \(d=1/(4\pi)\), and \(q=|Q(m)|=1/(2\sqrt2\,\pi)\). The entropy follows from \(\int_0^\pi\log(\sin v)\,dv=-\pi\log 2\), itself obtained by doubling the angle. Values at the two ends of the infinite strip are immaterial.
* **Lower construction and finite atoms.** For fixed \(y\), all nonzero circular moments of \(tx\) under \(K_R(x-y)\,dx\) vanish when \(t>R\) for the compact Fourier cutoff of Section 3. Hence the pushforward is uniform, also for the absolute value of the signed polynomial. The normalized difference of the two Fejér polynomials has first coefficient \(c_N\), mean zero and mean absolute value at most one. The total variation bound survives integration in \(y\). Every harmonic is a translated compact band because its envelope is a convolution against an integrable function of modulus \(p\). These bands are separated from zero, so no distributional integration constant is lost. Fixed \(N\) gives strict slack \((1-c_N)\delta+o(\delta)\) in the half-difference. One can place the common filler at \(\lambda=1\), move each tail of mass at most \(\delta^2\) to that same point, and round the retained log coordinates at mesh \(\delta^2\). The uniform kernel derivatives in that coordinate are bounded by \(1/4\) and \(1/e\). Both errors are \(O(\delta^2)\) without changing either probability mass. This proves the stated finite-atom conclusion, without uniform bounds on count or spectral range.
* **Remainders.** In the low-frequency Plancherel estimate, multiplication by \(e^{-ib\xi}\) subtracts \(ib\) from the logarithmic derivative on both bands. This is essential for the uniform constant. In Section 5 the zero of \(1-\chi_t\) cancels both the pole and any constant mode in the high residual. The inverse kernel is evaluated at \(-b-y\) for a reading at \(e^{b+y}\), consistent with the localization to \(|y|\le64\log t\). The gamma recurrence for imaginary shifts by integer \(n\) gives at most \((1+n+|\xi|)^n\) times the real-axis bound. The exponent \(40t\log t\) has slack after both window factors and this recurrence.

## Explicit linear estimator

Use the notation of Sections 1–3 and **the analytic windows of Section 5**. In particular
\[
 U(z)=e^{1-\cosh(z/16)},\qquad K_R(z)=c_R e^{-R^2z^2}U(z),\qquad
 k=\mathcal F^{-1}(\chi_t r D),\quad r(\xi)=1-\kappa_R(\xi-t)-\kappa_R(\xi+t).
\]
In this part \(h(x)=H_\mu(e^x)\) is the true signal, so only \(|h|\le1\) is assumed. All bounds also hold for real signed measures of total variation at most one. Use sufficiently large \(t\) and set
\[
 R^2=\frac{\log\log t}{100},\quad X=32R^2,\quad W=64\log t,\quad
 m=i\pi/2,\quad q=|Q(m)|,\qquad
 C(z)=\frac{\overline{Q(\bar z+i\pi)}}{\phi(z)} .
\]
Then \(|C(x)|=d\) and \(|C(x+i\pi)|=p(x)\). Define a phase modulo \(2\pi\) by
\[
 e^{i\beta(x)}=\eta_t\,\frac{q}{\overline{Q(m)}}\frac{C(x+i\pi)}{p(x)}.
\]

### Sampling and weights

1. Partition \([-W,W]\) into \(\lceil2W\rceil\) equal panels. On each panel with center \(a\) and half-length \(l\), use \(n=\lceil6t\rceil\), \(M=4n\), \(\theta_j=2\pi j/M\), \(0\le j<M\). Read \(Y(e^{b+a+l\cos\theta_j})\), merging duplicates. For \(y=a+l\cos\theta\) define
\[
 IY(y)=\frac1M\sum_{j=0}^{M-1}
 [2F_{2n-1}(\theta-\theta_j)-F_{n-1}(\theta-\theta_j)]
 Y(e^{b+a+l\cos\theta_j}).
\]
Here \(F_j\) is the mean-one Fejér kernel as in Section 2. At a shared endpoint choose either panel consistently.
2. Partition \([-X,X]\) into \(L=\lceil 2X e^{32R^2}\rceil\) equal cells with midpoints \(x_a\) and weights \(w_a=\int_{\text{cell }a}p(x)\,dx\). Each weight is the endpoint difference of \(2\arctan(e^x)/\pi\). For each midpoint define the real comb
\[
 y_{aj}=\frac{\beta(x_a)+j\pi}{t},\qquad j\in\mathbb Z.
\]
For \(|y_{aj}|\le2X\) read \(Z_{aj}=Y(e^{b+y_{aj}})\) directly. For \(2X<|y_{aj}|\le W\) use \(Z_{aj}=IY(y_{aj})\) from step 1. Omit the rest.
3. Return the scalar
\[
 \boxed{\displaystyle
 \int_{-W}^{W} k(-b-y) IY(y)\,dy
 -
 \frac{|B(t)|}{4\pi^2 q}\sum_{a=1}^L w_a
 \frac{\pi}{2t\delta}\!
 \sum_{j:\,|y_{aj}|\le W}(-1)^j K_R(x_a-y_{aj})Z_{aj}.}
 \tag{A}
\]
The low-term coefficients are ordinary integrals of a known kernel against the explicitly given finite interpolation basis on each panel. This formula specifies weights independently of all readings. All steps involve only real positive sites and the combined weights are real. The panels use \(O(t\log t)\) sites. Direct comb readings use
\(O(L(1+tX))=O(t(\log t)^{0.32}(1+\log\log t)^2)=o(t\log t)\)
sites. The range is contained in \([t^{-63},t^{65}]\). Virtual comb terms outside the core cost arithmetic but no new readings.

### Proof of sharpness

**Band reduction for unrestricted true signals.** Write \(S=S_t\). With the above slowly growing \(R\), Sections 1 and 5 give
\[
 f_\mu(1)=\int_{\mathbb R} k(-b-y) h(b+y)\,dy
       +2|B(t)|\operatorname{Re}\{\eta_t P(m)\}+o(S),
 \qquad \delta\|k\|_1=o(S).
 \tag{B}
\]
The tail of the first integral for \(|y|>W\) is \(o(S)\). Here \(P\) is formed from the true measure in the translated log coordinate. The decomposition uses bounds on the *measure*, so no smallness of \(h\) is needed.

For clarity, the extension from fixed \(R\) in Section 5 to this explicit sequence can be checked directly. In (10), including the first two real derivatives, \(C_R\le C e^{50R^2}\) for \(R\ge1\). The shift of the Gaussian by \(2\pi i\) costs \(e^{4\pi^2R^2}\), and normalization costs \(O(R)\). The bound for \(\ell\) is independent of \(R\). The real estimates \(|\kappa_R|\le1\), \(|\kappa'_R|\le C/R\) are unchanged. Thus the remainder and inverse norm estimates in Section 5.2 retain \(O(S/R)\) plus exponentially small terms times \(e^{50R^2}\) and polynomials in \(t\). The integer contour translation still costs less than \(e^{40t\log t}\). In the band calculation of Section 5.1, for \(|u|\le t/2\),
\[
 \left|e^{-ibu}\frac{B(t+u)}{B(t)}-e^{-\pi u/2}\right|
 \le \frac{C}{t}(1+|u|)^2 e^{-\pi u/2}.
\]
Indeed the exact modulus formula gives relative modulus error \(O((1+|u|)/t)\), and integration of the phase derivative \(\log(1+u/t)+O(1/t)\) gives the remaining error. Integration against \(|\kappa_R(u)|\) costs \(O(e^{50R^2}/t)=o(1)\) in relative scale. The complementary tails, including the smooth exclusion of \(|\xi|\le1\), are exponentially small times \(e^{50R^2}\) and polynomial factors by (10). These estimates justify (B) uniformly.

**Dual residue identity.** Replace the reflected copy of \(P\) in the strip proof by the reflected extremizer \(Q\). The latter is bounded and has continuous finite boundary values. The vertical edges again vanish since \(P\) decays there. The orientation on the top edge is reversed, giving
\[
 P(m)=\frac{\int P(x)C(x)\,dx-\int P(x+i\pi)C(x+i\pi)\,dx}{4\pi i\,\overline{Q(m)}} .
 \tag{C}
\]
The lower edge contributes at most \(2|B(t)|d/(4\pi q)=|B(t)|/(8\pi^2 q)\) to (B) because \(\|P\|_1\le1\).

For the upper edge define
\[
 G(x)=\delta^{-1}\int K_R(x-y)e^{-ity} h(b+y)\,dy.
\]
Shifting the integral down by \(2\pi i\) for each atom gives the exact formula
\[
 G(x)=-2\pi i P(x+i\pi)
 +\delta\int K_R(x-y+2\pi i)e^{-ity} h(b+y)\,dy .
 \tag{D}
\]
Indeed a positive spectral point with translated log coordinate \(v\) contributes \(L(y-v)\), with its single intervening pole at \(y=v-i\pi\) of residue one. The contour is clockwise, and \(e^{-it(v-i\pi)}=\delta e^{-itv}\). An atom at zero has no pole. The vertical sides vanish for each atom and the final real-line identities integrate against the measure by absolute bounds. The last term is uniformly \(O(\delta e^{50R^2})=o(1)\). Substituting \(P(x+i\pi)=iG(x)/(2\pi)+o(1)\) into (C), the upper-edge term of (B) becomes
\[
 -\frac{|B(t)|}{4\pi^2 q}\int p(x)\operatorname{Re}\{e^{i\beta(x)}G(x)\}\,dx +o(S).
 \tag{E}
\]
The sign and the factor of two here both affect the error constant.

**Quadrature in the center variable.** The weighted midpoint sum of (E) has error \(o(S)\). To check this, (D) permits replacing \(G\) by \(-2\pi i P(\cdot+i\pi)\) to uniform error \(o(1)\). Direct Gaussian bounds give
\(\|P(\cdot+i\pi)\|_\infty+\|P'(\cdot+i\pi)\|_\infty\le C e^{16R^2}\).
Also \(|(e^{i\beta})'(x)|\le C(1+|x|)\). For the latter bound, write the integral in (6) using \(r=e^u\). Its integrand apart from \(1/(\pi i)\) is
\[
 \left[\frac1{1-e^{z-u}}-\frac{e^{2u}}{1+e^{2u}}\right]\log(4\operatorname{sech}u).
\]
Move \(u\) to \(\mathbb R-i\pi/4\) for \(0<\operatorname{Im}z<\pi/4\), using the analytic logarithm real on the original line. No pole is crossed. The differentiated bracket at real \(z=x\) is bounded by \(Ce^{-|x-\operatorname{Re}u|}\). Thus \(|Q'(x)/Q(x)|\le C(1+|x|)\), which also proves the claimed phase bound by the elementary factors of \(C\) and \(p\). The omitted tail costs \(O(e^{16R^2-X})\) and the interior weighted quadrature error is \(O((1+X)e^{16R^2-32R^2})\) before multiplication by \(|B(t)|\).

**Comb and noise.** At each center \(x\) put \(F(y)=K_R(x-y)h(b+y)/\delta\). Poisson summation gives
\[
 \frac{\pi}{2t}\sum_{j\in\mathbb Z}(-1)^j F((\beta+j\pi)/t)
 =\tfrac12\sum_{k\ \mathrm{odd}}e^{ik\beta}\widehat F(kt)
 =\operatorname{Re}(e^{i\beta}G(x))+o(1).
 \tag{F}
\]
For \(|k|\ge3\) shift the \(y\) line by \(-i\operatorname{sgn}(k)\pi/2\). The true signal is bounded by one there, so the sum of all higher aliases is \(O(e^{50R^2-\pi t/2})\). Smoothness and rapid decay for the true signal times the kernel justify summation. Applying ordinary unsigned summation to \(K_R(x-y)\) alone shows
\[
 \frac{\pi}{2t}\sum_j K_R(x-y_j)=\tfrac12+o(1)
\]
uniformly in phase and center by (10). Nonnegativity is essential. No Fourier assumption is made about the observational error.

Outside \(|y|\le W\), the omitted absolute comb mass is \(o(\delta)\) uniformly for \(|x|\le X\). Indeed \(K_R\) decreases in the absolute real argument, and comparison with an integral beyond \(W-X-\pi/t\) gives a double exponential tail with \(e^{(W-X-\pi/t)/16}\gg t\). Outside \(|y|\le2X\), the same comparison at \(X-\pi/t\) gives \(o(1)\) mass. The interpolator of step 1 has norm at most three since both sampled Fejér kernels are nonnegative with discrete mean one. Its trigonometric multiplier equals one for \(|k|\le n\), has support \(|k|<2n\), and no alias of a degree-\(n\) polynomial in the cosine can enter this support on a \(4n\) grid. It therefore reproduces that polynomial. The ellipse argument of Section 5.3 now gives
\[
 \sup_{|y|\le W}|IY(y)-h(b+y)|\le3\delta+O(2^{-n})=(3+o(1))\delta.
\]
Consequently replacing the true readings in (F) by the specified direct and interpolated data costs at most \(1/2+o(1)\) per center. The factor three acts only on the vanishing outer comb mass. The low-term interpolation error is \(o(S)\) by (B).

Combining (B)–(F), the two leading errors are respectively the discarded bottom edge and the noise on the upper edge. Each is at most \(|B(t)|/(8\pi^2 q)+o(S)\). Since \(|B(t)|/S\to\sqrt{2\pi}\), their sum is
\[
 \frac{|B(t)|}{4\pi^2 q}+o(S)=(1+o(1))\frac{S}{\sqrt\pi}
 =(1+o(1))\sqrt{\frac{\delta}{\log(1/\delta)}} .
\]
The continuum lower bound applies to this finite schedule. In particular the constant is sharp even for unrestricted postprocessing of these readings.

The growth rates in this proof were chosen for transparent estimates. They are unsuitable as default numerical parameters at moderate noise. The large cancelling weights make coefficient accuracy and precision separate practical issues.

## One-point implementation check

[The orientation check](mass_audit_check.py) evaluates the outer-function phase and signed real comb at 85 decimal digits for a mixture of an atom at zero and an atom at translated log rate \(-0.23\). At \(t=27.125\), \(R=0.7\), \(x=0.4\), the predicted residue contribution and the comb both equal approximately \(-24.24632609344064\), with absolute difference \(1.17\times10^{-50}\). The unsigned weight sum differs from one half by less than \(2\times10^{-86}\) in this calculation. [Recorded values](mass_audit_check.json) check the signs and scaling in (D) and (F). This deliberately uses a fixed kernel width and does not test the full estimator or the asymptotic constant experimentally.
