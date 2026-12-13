# Product witnesses for real resolvent inversion

The cosine product gives a valid lower certificate. Its endpoint at infinity can be removed explicitly. There is also an asymptotically sharp choice of poles that requires no optimization.

**Theorem.** Let \(L=\log(1/\delta)\). For the normalized real observations and target in [bounded_inverse.md](bounded_inverse.md), there are two finite atomic probabilities whose observations differ by at most \(2\delta\) **at every positive real shift** and whose targets differ by
\[
 (2+o(1))\sqrt{\delta/L}.
\]
One can choose the union of their supports to have
\[
 \left(\frac{2}{\pi^2}+o(1)\right)L\log L
\]
points, all finite, with nonzero rates between \(1/(\pi\log L)\) and \(L^6\) for sufficiently large \(L\). The poles come from a one-dimensional cumulative density given below. This concerns the support size of a hard pair. It gives no lower bound on the number of observations and makes no claim that the support count is minimal.

The absolute error bound is deterministic. The observation model allows any error in \([-\delta,\delta]\) independently at each real argument. The common noiseless midpoint record is consistent with either probability. Thus half the target gap is a lower bound even for adaptive queries or randomized rules under worst expected absolute error. For measures of mass at most one the same pair remains admissible.

## 1. Finite lower certificate

Let \(0<r_1<\cdots<r_n\), \(\lambda_j=r_j^2\), and define
\[
 A(s)=\cos\left(2\sum_j\arctan(r_j/\sqrt{s})\right),\qquad
 p_j=2\prod_{k\ne j}\frac{r_j+r_k}{r_j-r_k}.
\]
For \(u=\sqrt{s}\) write \(B(u)=\prod_j(u+i r_j)/(u-i r_j)\). Then \(A=(B+B^{-1})/2\) is even in \(u\), hence rational in \(s\). Its residue in \(u\) at \(i r_j\) is \(i r_j p_j/2\). Multiplication by \(2i r_j\) gives residue \(-\lambda_jp_j\) in \(s\). Evaluation at zero and at infinity gives
\[
 A(s)=(-1)^n+\sum_j p_j\frac{s}{s+\lambda_j},\qquad
 (-1)^n+\sum_jp_j=1.
\]
The signs are \((-1)^{n-j}\) and the phase decreases strictly from \(n\pi\) to zero. Its \(n-1\) interior integer multiples of \(\pi\) give all interior extrema. They explain the candidate query sites in the implementation. Equioscillation on this side alone does not prove optimality of a numerical fit on the other side.

Set
\[
 T=2+\sum_j|p_j|,\qquad g=(-1)^n+\sum_jp_je^{-\lambda_j},\qquad
 S=\left(\frac4\pi\sum_jr_j\right)^2.
\]
At a finite \(R>\max_j\lambda_j\) put
\[
 \sigma_R=\alpha_R\left((-1)^n\delta_0+\sum_jp_j\delta_{\lambda_j}-\delta_R\right),\quad
 \alpha_R=\min\left\{\frac{\delta}{1+S/(S+R)},\frac1T\right\}.
\]
Here \(\delta_x\) denotes a point mass. The signed measure has mass zero and variation at most one. For \(s\ge S\), \(\arctan u\le u\) implies \(A(s)\ge0\), so \(|A(s)-s/(s+R)|\le1\). For smaller \(s\) the triangle inequality gives \(1+S/(S+R)\). Hence \(\|H_{\sigma_R}\|_\infty\le\delta\). Use probabilities \(2\sigma_R^+\) and \(2\sigma_R^-\), adding the same mass \(1-\alpha_RT\) at zero to each. The lower bound
\[
 \alpha_R|g-e^{-R}|
 \tag{1}
\]
is achieved as their half-gap. Replacing \(S/(S+R)\) by any larger number preserves validity.

Passing to the supremum as \(R\to\infty\) proves the lower bound \(|g|\min(\delta,T^{-1})\) used by the verifier. This argument does not prove that the limiting value is attained at finite rates. The correction for finite \(R\) matters. At every interior minimum with \(A=-1\), subtraction of \(s/(s+R)\) strictly increases the modulus. Uniform convergence of this subtraction to zero on the whole observation axis would be false.

## 2. The pole distribution

Use
\[
 t=L/\pi,\qquad b=\log t,\qquad M=\log L+\log\log L,\qquad
 \eta_t=e^{-itb}\Gamma(it)/|\Gamma(it)|.
\]
Choose \(\tau\in[0,1)\) such that \(\eta_t e^{-i\pi\tau}\) is real. On \((-M,M)\) put
\[
 \begin{aligned}
 D_M(x)&=\big[(1-e^{x-M})(1-e^{-x-M})\big]^{-1/2},\\
 C_M&=\pi\int_1^\infty\frac{du}{\sqrt{u(u-1)(u-e^{-2M})}},\\
 \rho(x)&=\frac{L+\log 8-M}{C_M} D_M(x)
       +\frac{M-x\tanh x+(\pi/2)\operatorname{sech}x}{\pi^2},
 & U(x)&=\int_0^x\rho(v)\,dv .
 \end{aligned}
 \tag{2}
\]
Keep integer \(j\) for which the full unit cell \([j+\tau-1/2,j+\tau+1/2]\) lies in \([U(-M),U(M)]\). Take \(x_j=U^{-1}(j+\tau)\), \(\lambda_j=t e^{x_j}\). In (1) take \(R=L^6\). Formula (2) is positive for large \(L\). The integral of \(D_M\) is \(2M+O(1)\), since the endpoint singularities are integrable and the excess over one decays exponentially with distance from either end. Since \(C_M=\pi^2+O(e^{-2M})\), the count is \(2ML/\pi^2+O(L+M^2)\). Also \(S\le (4n/\pi)^2 t e^M=O(L^4\log^3 L)=o(R)\).

### The potential of the leading density

Let \(k(x)=\log\coth(|x|/4)\). Then
\[
 |p_j|=2\exp\sum_{\ell\ne j}k(x_j-x_\ell).
 \tag{3}
\]
The first term of (2) has constant \(k\)-potential on the whole interval. To see this, write \(a=e^{-M}, B=e^M, s=e^x\). The derivative with respect to \(x\) of \(V(x)=\int_{-M}^M k(x-y)D_M(y)\,dy\) is
\[
 -\sqrt{sB}\,\operatorname{PV}\int_a^B
 \frac{du}{(s-u)\sqrt{(u-a)(B-u)}} .
\]
The principal value follows by differentiating the logarithmic singularity against a smooth local density at interior points. The substitution \(u=(B+a)/2+((B-a)/2)\cos\theta\), followed by the tangent half-angle, gives zero for \(a<s<B\) and \(\pi/\sqrt{(s-a)(s-B)}\) for the integral when \(s>B\). The potential is continuous at the endpoints by integrability of a logarithm against an inverse square root. Integrating in from \(x=+\infty\), where \(V\to0\), yields \(V=C_M\) on the interval. Taking \(e^{-2M}=0\) in the integrand gives \(\pi^2\), with relative error \(O(e^{-2M})\).

### The correction and its phase

Define on the whole line
\[
 r(x)=\frac{\log 8-x\tanh x+(\pi/2)\operatorname{sech}x}{\pi^2},
 \quad f(x)=\log(4\operatorname{sech}x),\quad p(x)=\operatorname{sech}x/\pi .
\]
The identities needed are
\[
 k*r=f,\qquad
 Q(x)=p(x)\exp\left(i\pi\int_0^xr(v)\,dv\right),\qquad
 Q(i\pi/2)=\frac1{2\sqrt2\,\pi},
 \tag{4}
\]
where \(Q\) extends boundedly and analytically into the strip \(0<\Im z<\pi\).

Here is a direct proof. Let \(G(0)=\log4\) and
\[
 G'(z)=-\tanh z+\frac{i}{\pi}
 (\log 8-z\tanh z+(\pi/2)\operatorname{sech}z).
\]
The apparent pole at \(i\pi/2\) is removable by cancellation of the residues. On the bottom edge, \(\Re G=f\) and \(\Im G=\pi\int_0^x r\). On the top edge \(G'\) is pure imaginary and \(\Re G\) tends to zero as \(x\to+\infty\), by integrating vertically. Indeed \(\Re G(x+iy)=(1-y/\pi)(\log8-|x|)+O((1+|x|)e^{-|x|})\) at either end, uniformly in \(y\). Thus \(Q=e^G/(4\pi)\) is bounded. Integration up the imaginary axis gives \(G(i\pi/2)=\log4-(\log8)/2\). To check the endpoint, integrate \(y\tan y\) by parts, combine the two divergent logarithms before taking the limit, and use \(\int_0^{\pi/2}\log\cos y\,dy=-(\pi/2)\log 2\).

For the convolution identity use the principal logarithm in
\[
 \Theta(z)=\log\frac{1+e^{z/2}}{1-e^{z/2}},\qquad
 W(z)=\int_{\mathbb R}\big(\Theta(z-y)-i\pi\mathbf 1_{y<0}\big)r(y)\,dy .
\]
The ratio lies in the upper half-plane in the strip. On the lower edge \(\Theta(x)=k(x)+i\pi\mathbf 1_{x>0}\) away from zero. On the upper edge its real part is zero. At either end the deviations from the limiting constants decay as \(O(e^{-|x|/2})\). Thus \(W\) is analytic with continuous boundary values by local integrability of the logarithm, and of at most quadratic growth. The imaginary part of \(W-G\) vanishes at the bottom and its real part at the top. Successive Schwarz reflections extend it to an entire function of at most quadratic growth, antiperiodic under \(2\pi i\). Such a polynomial is zero. This proves (4).

The integral of \(k\) is \(\pi^2\), by expanding the two logarithms in powers of \(e^{-|x|/2}\). Combining (2) and (4) therefore gives
\[
 \int_{-M}^M k(x-y)\rho(y)\,dy
 = L+f(x)+O(e^{-(M-|x|)/2}) .
 \tag{5}
\]
Indeed the only discrepancy is the omitted tail of \(r(y)+(M-\log 8)/\pi^2\), bounded by \(C(1+|y|-M)\) outside the interval. The bound follows from the logarithmic singularity and exponential decay of \(k\). On each fixed compact set,
\[
 \rho(x)=L/\pi^2+r(x)+o(1)
 \tag{6}
\]
because \(Le^{-M}=o(1)\). Matching the potential controls magnitudes. Matching the local density to additive \(o(1)\) controls the phase.

### Midpoint costs and the logarithmic singularity

Put \(y=U^{-1}(u)\), \(u_j=j+\tau\), and \(F_j(u)=k(x_j-y)\). On either side of \(u_j\) this function is convex for large \(L\). In fact, for \(g(y)=k(x_j-y)\),
\[
 F_j''(u)=\frac{g''(y)-g'(y)\rho'(y)/\rho(y)}{\rho(y)^2},
 \qquad \frac{g''}{|g'|}=\tfrac12\coth(|x_j-y|/2).
\]
When \(y<x_j\), \(g'>0\) and
\[
 \frac{\rho'}{\rho}\le\frac1{2(e^{M-y}-1)}+O(1/L)
 \le\frac1{2(x_j-y)}+O(1/L).
\]
This uses the nonnegative correction in (2), its bounded derivative and \(\rho\ge cL\). Since \(g''/|g'|\ge\max(1/2,1/|x_j-y|)\), the inequality is sufficient. Reflection handles \(y>x_j\).

Every other full cell therefore has integral at least its midpoint value. On the self cell, \(|y-x_j|\le |u-u_j|/(cL)\) and \(k(v)\ge\log(4/|v|)\), so its integral is at least \(\log L-O(1)\). Dropping unused end pieces only decreases the sum. Equations (3) and (5) now give
\[
 \delta |p_j|\le C L^{-1}e^{-|x_j|}\qquad\text{for all retained nodes}.
 \tag{7}
\]
Each interval of unit length contains at most \(CL\) nodes, including at the two ends, by the inverse-square-root bound on \(D_M\). Thus (7) gives uniform tightness of these weights.

For \(x_j\) in a fixed compact set one has the sharper estimate
\[
 \sum_{\ell\ne j}k(x_j-x_\ell)
 =\int_{-M}^M k(x_j-y)\rho(y)\,dy-\log(8\pi\rho(x_j))+o(1).
 \tag{8}
\]
Here are details of the constant. Put \(N=\lfloor\sqrt L\rfloor\) and \(v=u-u_j\). On \(|v|\le N+1/2\), \(\rho'\) is bounded by (2) on a slightly larger compact set and
\[
 F_j(u)=\log(4\rho(x_j)/|v|)+O((|v|+v^2)/L^2).
\]
The integrated and summed errors are \(o(1)\). The midpoint sum of this logarithm, with the singular midpoint omitted, minus the integral over the stated interval equals
\[
 -\log(4\rho(x_j))-2\log(N!)
   +2(N+1/2)(\log(N+1/2)-1)
 =-\log(8\pi\rho(x_j))+o(1)
\]
by Stirling's formula. On the other complete cells the cumulative midpoint error is \(O(1/N)\). For a differentiable convex function on a unit cell, subtraction of its midpoint tangent bounds the error by the increase of its derivative. Sum those increases on each ray. The absolute derivative at the nearest outer boundary is \(O(1/N)\) and decreases outwards since \(F_j\) decreases away from its singularity. The uncovered end pieces have length at most one in \(u\) and contribute \(O(e^{-M/2})\) on compacts. This proves (8).

By (3), (5) and (8),
\[
 \delta |p_j|=(1+o(1))\,\frac{p(x_j)}{\rho(x_j)}
 \quad\text{uniformly on each compact set}.
 \tag{9}
\]
The cell lengths in \(x\) there are \((1+o(1))/\rho(x_j)\). Riemann summation and (7) give \(\delta T\to\int p=1\). Thus \(\alpha_R/\delta\to1\) with the finite \(R=L^6\) chosen above.

### Target value

For the signed witness let \(\nu_b\) be its nonzero part pushed to the coordinate \(x=\log(\lambda/t)\). Write \(j_*\) for the largest retained index. From (6) and \(U(x_j)=j+\tau\),
\[
 (-1)^{j_*-j}e^{-itx_j}
 =(-1)^{j_*}e^{-i\pi\tau}
   \exp\left(i\pi\int_0^{x_j}r(v)\,dv\right)(1+o(1))
\]
uniformly on compact sets. By (7), (9), the signs of the residues and the \(O(\delta)\) mass at \(R\), the complex measures
\[
 e^{-itx}\,d\nu_b(x)-(-1)^{j_*}e^{-i\pi\tau}Q(x)\,dx
 \tag{10}
\]
converge weakly to zero against every bounded continuous test function.

For clarity the only existing asymptotic estimate needed here is the two-band reduction (5) and the out-of-band remainder from [Section 2 of bounded_inverse.md](bounded_inverse.md). With a fixed bandwidth \(J\ge1\), \(m=i\pi/2\), \(S_t=t^{-1/2}e^{-\pi t/2}\), and the entire approximate identity \(K_J\) of that section, it reads
\[
 f_{\sigma_R}(1)
 =2|\Gamma(it)|\Re\left\{\eta_t\int K_J(m-x)e^{-itx}\,d\nu_b(x)\right\}
   +O(S_t/J)+o_J(S_t).
\]
Its assumptions are \(\|\sigma_R\|_{\rm TV}\le1\) and \(\|H_{\sigma_R}\|_\infty\le\delta\), already proved. The constant mode at zero is included in the low-frequency remainder. The phase convention follows from evaluating the positive frequency band in the translated variable, which contributes \(e^{-ib(t+u)}\Gamma(i(t+u))\). The ratio to its value at \(u=0\) tends to \(e^{-\pi u/2}\).

Apply (10) with \(J\) fixed. By contour translation and boundedness of \(Q\),
\[
 \int K_J(m-x)Q(x)\,dx=\int K_J(-x)Q(x+m)\,dx\to Q(m)
 \qquad(J\to\infty).
\]
The phase choice makes \((-1)^{j_*}\eta_t e^{-i\pi\tau}=\pm1\). Using \(|\Gamma(it)|/S_t\to\sqrt{2\pi}\), taking absolute values, and then sending \(J\to\infty\) gives
\[
 \frac{|f_{\sigma_R}(1)|}{S_t}\to
 2\sqrt{2\pi}\,Q(m)=\frac1{\sqrt\pi}.
\]
This proves the theorem and matches the all-axis upper constant. The construction uses exact real quantiles in the proof. Rounding the prescribed locations to binary64 is a separate finite experiment.

## 3. Code and precision audit

I reviewed the following files and used synthetic examples only.

| File | SHA-256 prefix |
| --- | --- |
| [mass_rule/witness.py](mass_rule/witness.py) | 98778d8e89ad25e3 |
| [mass_rule/verify.py](mass_rule/verify.py) | b79c2865c0acb479 |
| [mass_cert/cert.py](mass_cert/cert.py) | 7405d202f9d0b371 |

**Fitting.** In the sorted log coordinate, \(\log|p_j|=\log2-\sum_{k\ne j}\log|\tanh((z_j-z_k)/4)|\). Its off-diagonal derivative with respect to \(z_k\) is \(1/(2\sinh((z_j-z_k)/2))\), with diagonal the negative row sum. This gives the code's gradients of \(g,T\). The sign convention requires sorted distinct poles. Infeasible optimizer trial points, the finite search brackets, fixed minimum spacing, subtraction in \(g\) and hard-coded stopping criteria can all invalidate a fit or waste accuracy. None enters the proof once the final arrays are certified.

**Bias certificate.** For an affine estimator \(a+\sum w_jY(s_j)\), set \(B=\sup_{x\ge0}|e^{-x}-a-\sum w_js_j/(s_j+x)|\). The limit at infinity includes \(|a|\). Thus missing mass for a subprobability may be charged the same error bound, with the same fixed intercept. In the exact real arithmetic model with distinct shifts, the supremal risk of this rule is precisely \(B+\delta\sum|w_j|\). A point mass approaching the bias supremum and independently aligned signs of the errors give the lower direction. If the supremum occurs only at infinity it need not be attained by a probability. The rule's risk lower bound is distinct from a lower bound on the minimax radius.

On \([0,h]\) the half-width is at most \(1/4\) and \(h\le\min s_j\). On dyadic blocks the center is three half-widths. These facts give the geometric coefficient bounds stated in the certifier, including \(e^{-c}r^k/k!\le3^{-k}\) on the dyadic blocks. For the last block \(v=H/x\in[0,1]\), rewrite \(-w_js_jv/(H+s_jv)=-w_j+w_jH/(H+s_jv)\). The new centered series has ratio at most \(1/3\). The omitted exponential costs at most \(e^{-K}\) wherever it is omitted. Hence the single remainder used in the code bounds the error on every original block. Composing the polynomial with an affine subinterval map preserves that uniform parent error. The absolute coefficient sum bounds its supremum. The three point values, less the same remainder, lower bound the supremum. The heap retains a covering partition, with outward Arb endpoints. I found no missing term in this proof. The independent test of cancellation in [product_audit.py](product_audit.py) uses an exactly constant approximant.

**Numerical scope.** The input numbers are the exact binary64 values after conversion. With finite admissible inputs and ordinary reusable arrays, the lower and upper operations in the wrapper are outward. The installed python-flint converts an Arb midpoint by round-to-nearest, and its lower and upper endpoints are directed exact dyadics. The extra adjacent float then gives strict slack at positive finite bounds. It follows in particular that every positive finite rounded product lower bound from that wrapper is realizable or exceeded by some finite pair in (1), even if the unrounded limiting value is only a supremum. The function `attained(z, delta, requested)` in the independent check constructs such a finite endpoint and checks the result with Arb using the original log-poles. It returns exponents \(q,k\) for \(R=2^q\) and \(\alpha=\min(\delta/(1+2^{-k}),1/T)\), or raises on failure. I verified this separately for the five positive standard-precision results in the synthetic run.

The wrapper encloses the exact affine map. It does not include rounding in floating-point evaluation of the products and sum, or a change of oracle argument due to time scaling. For an exact check of binary64 readings, convert each coefficient and reading with `Fraction.from_float`, take the rational inner product plus intercept, and charge the final conversion by its exact difference. If the oracle model bounds real readings before conversion to binary64, also charge \(\sum |w_j|\,|\Delta Y_j|\). If a shift is rounded after rescaling, the Lipschitz bound \(|\Delta H|\le|\Delta\log s|/4\) suffices. The implemented precision context is shared, so simultaneous use needs separate processes or serialization.

**Edge cases reproduced.** These do not arise for distinct, finite, reusable arrays at the tested ordinary noise levels.

* A one-shot iterator for weights is exhausted by the bias call before noise is priced. For \(a=0,s=[1],w=\texttt{iter([1.])},\delta=0.1\) the wrapper reports upper risk about 0.203632 instead of 0.303632. Materialize both arrays once at entry.
* For one observation record, repeated shifts have a common error. Combine identical shifts before claiming the exact price or a risk lower bound. For \(a=0,s=[1,1],w=[1,-1],\delta=0.1\) the reported rule lower bound is about 1.2 while the zero estimator has risk 1. The unmerged upper bound remains valid.
* Reject nonfinite log-poles, nonpositive or nonfinite noise budgets and an empty product at the wrapper boundary. The current log-poles \([1,+\infty]\) can yield NaNs and an empty list fails in the mass check. A zero-term constant estimator remains meaningful.
* Fixed 184-bit arithmetic can return a negative, hence vacuous, lower bound when the exponential sum cancels. Raise precision until the interval is useful. The verifier's assertion that the mass interval contains zero is a sanity check. The exact identity in Section 1 is what proves mass balance.

## 4. Reproduction and evidence

From the project root run

```sh
work/venv/bin/python work/replication/product_audit.py
```

[The saved JSON lines](product_audit.jsonl) contain all dyadic roots. For record fields `roots` and `denominator_bits`, use \(r_j=\texttt{roots}[j]2^{-\texttt{denominator_bits}}\). The final rate and scaling use the two exponents described above. These finite examples use \(k=80\) and a deliberately large endpoint to keep the endpoint correction below binary64 resolution. The theorem instead uses \(R=L^6\) asymptotically. Approximate quantile generation uses binary64 quadrature with the substitution \(x=M\sin\theta\), and \(C_M=2\pi K(e^{-2M})\) in the elliptic parameter convention. Each subsequent certification uses exact integer numerator and denominator products for those dyadic roots and enclosing Arb arithmetic. No accuracy property of quadrature, pole optimization or root finding is assumed.

The script also checks the product formula by exact rational arithmetic for nine products at 21 real arguments each, checks derivatives by finite differences and tests cancellation in the uniform bias certificate. The last synthetic record uses the binary64 value nearest the computed \(e^{-384}\). For 705 interior poles it certifies a lower bound exceeding \(1.9891\times10^{-85}\), or 0.94487 times \(\sqrt{\delta/\log(1/\delta)}\). Passing the nearby rounded logarithms through the 184-bit verifier gives about \(-1.83\times10^{-54}\). The root descriptions differ slightly because the log was rounded. All certified finite numbers apply to their specified pole sets. The normalized ratios use the asymptotic scale as their denominator. A finite minimax bracket would also require an upper bound. The asymptotic result follows from Section 2 independently of these finite checks.
