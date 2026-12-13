# Linear query budget with the full-axis exponential rate

Use the hypotheses of `outputs/Renewal/laplace-audit.md`, including the unknown common order of each sum and uniform per-query absolute noise. Put \(n=2k+1\), \(N=2k\), \(B=1+\sqrt2\). There is a prescribed set of \(O(n)\) positive sites depending only on \(n,t\) such that
\[
 |f(t)-g(t)|\le C n^5 B^N \max_i |H_f(s_i)-H_g(s_i)|.
\]
In particular a constant multiple of the information threshold suffices for the exact full-axis exponential base. The second part proves that the minimal count \(n\) incurs a strictly larger base.

## Fixed sites and inversion contour

Write \(v=\log(st/n)\) on the real axis. Include the following sites, discarding duplicates.

1. The \(n\) Chebyshev roots in the log interval \([-1,1]\).
2. On each of 800 equal log panels in \([-20,20]\), the \(6k+1\) Chebyshev roots.
3. Put \(D=3\log 100\), \(E(v)=\exp(-(|v|-D)_+/4)\), \(T=\int E=2D+8\). Take the \(M=\lceil 7Tn\rceil\) midpoint quantiles of the density \(E/T\).

Scale the maximum data difference to one, with zero differences treated by homogeneity. Write \(H=H_f-H_g\). For \(0<a\le b\le1\), the audit's subordination reduction gives \(H(z)=J(y)\), \(y=(zt/n)^b\), after rescaling the rates by \((t/n)^b\). The measure representing \(J\) has negative part supported at at most \(k\) sites. Write \(zt/n=R e^{i\phi}\). Invert on the following upper half-contour and its reflection.

* \(R=1/2\), \(0\le\phi\le\pi/2\).
* \(1/2\le R\le100\), \(\phi=\pi/2\).
* \(R=100\), \(\pi/2\le\phi\le 2\pi/3\).
* \(R\ge100\), \(\phi=2\pi/3\).

The deformation follows as in the audit. The first three pieces have bounded total length in \(|dz|/|z|\), independently of \(n,t\). Define
\[
 g(\phi)=\log\tan(\pi/4+\phi/4)=\operatorname{artanh}(\sin(\phi/2)).
\]
On these pieces
\[
 R\cos\phi+g(\phi)\le\log B,\qquad
 R\cos\phi+\log(4/3)\le\log B.
\]
Indeed \(g'=1/(2\cos(\phi/2))\in[1/2,1]\). The first expression increases on the first arc, is constant on the vertical piece and decreases on the outer arc. The second estimate uses \(e^{1/2}(4/3)<B\).

On the last ray, group 1 and the audit's original sector bound give
\[
 |H(z)|\le [4e R(\log R+4)]^n.
\]
Here each log numerator is at most \(\log R+4\), the denominator product is at least \(n2^{1-n}\), the secant is 2 and the power ratio is at most \((eR)^n\). The logarithm of the displayed base is at most \(R/4\) for \(R\ge100\) by comparison of value and derivative at and beyond 100. The inverse integral thus has an exponentially small tail.

## Orders at most one half

For \(b\le1/2\) use group 2. The fixed-width panel lemma in the audit bounds \(|J|\) by \(O(1+\log n)\) on \([e^{-20b},e^{20b}]\). Its finite-interval change of variables \(x=(y-e^{-20b})/(e^{20b}-y)\) preserves the required sign structure and on the compact portion of our contour gives
\[
 \arg x\le b\phi+\sum_{\pm}\frac{\sin(b\phi)}{e^{b(20\pm\log R)}-1}
 \le (1/2+2/15)\phi\le\phi.
\]
The full-axis estimate applied in \(x\) therefore gives \(|H(z)|\le C(1+\log n)e^{Ng(\phi)}\).

## Orders at least one half

Set \(U=R^b\), \(\theta=b\phi\), so \(y=Ue^{i\theta}\). Write \(x_i=e^{bv_i}\). The audit's interpolation formula for any \(n\) distinct sites has coefficients
\[
 L_i(y;r)=\frac y{x_i}\frac{x_i+r}{y+r}
 \prod_{j\ne i}\frac{y-x_j}{x_i-x_j}
 \prod_{\ell=1}^k\left(\frac{x_i+\lambda_\ell}{y+\lambda_\ell}\right)^2,
\]
averaged against a probability measure in \(r\). The selected sites may depend on the negative rates \(\lambda_\ell\) and the prediction point, but must be independent of \(r\).

**One dominating pole.** For all \(x>0\) simultaneously,
\[
 \prod_{\ell=1}^k\left(\frac{x+\lambda_\ell}{|y+\lambda_\ell|}\right)^2
 \le\left(\frac{x+p}{|y+p|}\right)^N
\]
for a single \(p\ge0\). For \(\theta>0\) put \(\beta_\ell=\arg(y+\lambda_\ell)\) and choose \(p\) so that \(\arg(y+p)\) is their arithmetic mean. Indeed each factor before squaring equals
\[
 F_x(\beta_\ell)=\cos\beta_\ell+
 \frac{x-\operatorname{Re}y}{\operatorname{Im}y}\sin\beta_\ell.
\]
This is positive throughout \([0,\theta]\), and \(F_x''=-F_x\), so Jensen's inequality applies to its logarithm. At \(\theta=0\) choose \(1/(U+p)\) equal to the mean of \(1/(U+\lambda_\ell)\) and use the arithmetic-geometric mean inequality.

**Clamping.** Let \(q\) be \(p\) clamped to \([U/100,100U]\) and put \(w(x)=(x-q)/(x+q)\). For every positive \(x\),
\[
 \frac{x+p}{|y+p|}\le d\frac{x+q}{|y+q|},\qquad
 d=\begin{cases}1,&p=q,\\101/99,&p\ne q.\end{cases}
\]
For the lower clamp use \((x+p)/(x+q)\le1\) and the triangle inequalities. For the upper clamp use \((x+p)/(x+q)\le p/q\) and the same inequalities after dividing by \(p,q\). If \(w(y)=(\zeta+\zeta^{-1})/2\), \(|\zeta|=\rho\ge1\), then
\[
 \log\rho=\operatorname{artanh}\left(\frac{2\sqrt{Uq}}{U+q}\sin(\theta/2)\right).
\]
Indeed take \(\zeta=(\sqrt y+i\sqrt q)/(\sqrt y-i\sqrt q)\). For \(p=q\) this gives \(d\rho\le e^{g(\phi)}\). When clamped, the fraction before the sine is \(20/101\), so \(d\rho\le(101/99)\sqrt{3/2}<4/3\).

**A fixed grid for every clamped pole.** On group 3 the angular coordinate
\[
 \alpha(v)=\arccos w(e^{bv})=2\arctan e^{(\log q-bv)/2}
\]
has \(|\alpha'|=b/(2\cosh((bv-\log q)/2))\le E(v)\), because \(b\ge1/2\) and \(|(\log q)/b|\le D\). Therefore every angle in \([0,\pi]\), endpoints included, is within \(T/(2M)\le1/(14n)\) of a grid angle. Every polynomial \(P\) of degree at most \(N\) satisfies
\[
 \max_{[-1,1]}|P|\le 2\max_{\text{group 3}}|P(w(x_i))|.
\]
To verify this, put \(S=\max_{[-1,1]}|P|\) and \(Q(z)=z^N P((z+z^{-1})/2)\). This polynomial of degree at most \(2N\) is bounded by \(S\max(1,|z|^{2N})\) by the maximum principle applied inside and outside the circle. On the unit circle the Cauchy derivative estimate on disks of radius \(1/(2N)\) gives \(|Q'|\le2e NS\). Thus \(|(d/d\alpha)P(\cos\alpha)|\le(2e+1)NS\le7NS\), proving the claim. The same exterior estimate gives \(|P(w(y))|\le S\rho^N\).

Among group 3 choose \(n\) sites maximizing the absolute Vandermonde determinant in \(w(x_i)\). The polynomial cardinals \(P_i\) have modulus at most one at all group 3 sites by replacing a single row in this determinant. Thus \(|P_i(w(y))|\le2\rho^N\). Also the extreme grid coordinates have \(|v_i|\le D+4\log(8M/T)\) by integrating the tails of \(E\). Hence \(x_i\ge c n^{-4}\) and
\[
 \left|\frac y{x_i}\frac{x_i+r}{y+r}\right|
 \le \sec(\theta/2)\max(1,U/x_i)\le Cn^4
\]
uniformly in \(r\). The identity
\[
 \frac{w(y)-w(x_j)}{w(x_i)-w(x_j)}
 =\frac{y-x_j}{x_i-x_j}\frac{x_i+q}{y+q}
\]
now gives
\[
 |L_i(y;r)|\le C n^4 d^N |P_i(w(y))|\le C' n^4(d\rho)^N.
\]
Summation and averaging yield \(|H(z)|\le C n^5\max(e^{g(\phi)},4/3)^N\). Together with the compact contour inequalities and tail estimate this proves the result. The group 3 subset is used only to certify stability. The measurement schedule itself uses all of the prescribed sites and has polynomial dynamic range.

The all-real-axis lower example in the audit applies unchanged, so the optimized risk with this linear budget has \(2k\)-th root tending to \(1+\sqrt2\) at unit noise.

# Strict separation for the minimal count, even with a sublinear surplus

Here \(n=2k\) (a change from the upper-bound notation). For any sequence \(m=n+o(n)\) of fixed-query budgets, let \(A_{n,m}\) be the best amplification over schedules of at most \(m\) real sites. Then
\[
 \liminf_{n\to\infty} A_{n,m}^{1/n}\ge e^{1/100}(1+\sqrt2).
\]
This holds even for known order one. We first establish a strict separation by rigidity and then give a quantitative proof using two fixed pole scales. In particular a strictly positive linear surplus above \(2k\) is necessary to attain the full-axis base. The proof works for the ratio of a time-value difference to the largest data difference, hence also for adversarial per-query absolute noise by midpoint indistinguishability.

## Reduction to a potential inequality

Suppose instead there are schedules of \(m=n+o(n)\) sites with amplification \(A_n\) satisfying \(\limsup n^{-1}\log A_n\le a=\log(1+\sqrt2)\). We may pad with distinct sites to have \(m\ge n+1\). In dimensionless frequency \(x=st/n\) extract a weak limit \(\mu\) of the empirical site measures on the compactified half-line \([0,\infty]\). For each fixed \(L>0\) write
\[
 w(z)=w_L(z)=\frac{z-L}{z+L},\qquad
 \sigma=(w_L)_*\mu,\qquad V(\xi)=\int\log|\xi-v|\,d\sigma(v),
 \qquad c=\inf_{\operatorname{supp}\sigma} V.
\]
We show that \(c> -\infty\) and for some \(u_L>-L\),
\[
 a\ \ge\ u_L+V(w_L(u_L+ir))-c\quad\text{for all }r>0. \tag{1}
\]
The same limiting measure \(\mu\) works for every fixed \(L\).

Fix \(v_0\in\operatorname{supp}\sigma\). From all sites omit the \(m-d=o(n)\) closest in \(w\) to \(v_0\), where \(d=n-2\). Every omitted coordinate tends uniformly to \(v_0\), and the empirical measure of the retained sites still converges to \(\mu\). Form
\[
 P_n(z)=\prod_{j\text{ retained}}\frac{2L(z-x_j)}{x_j+L},
 \qquad H_\lambda(z)=\frac{zP_n(z)}{(z+\lambda)^n},
 \qquad h_n(\lambda)=\frac1{2\pi i}\int_{u-i\infty}^{u+i\infty}
 e^{nz}\frac{P_n(z)}{(z+\lambda)^n}\,dz,
 \quad u> -\operatorname{Re}\lambda.
\]
For real \(\lambda>0\), the evaluation inequality
\[
 |h_n(\lambda)|\le A_n\max_i |H_\lambda(x_i)|
\]
follows by replacing the denominator by distinct nearby poles. All numerator roots are positive, so the residues of \(P_n/\prod_j(z+\lambda_j)\) alternate and give exactly \(k\) positive terms on each side. Returning to physical frequency rescales their rates by \(n/t\). Convergence of the time values follows by dominated convergence on a fixed vertical line, since the integrand decays as \(|z|^{-2}\) there for fixed \(n\).

At the retained sites the data vanish. At each omitted site
\[
 |H_\lambda(x_i)|=\frac{x_i}{(x_i+\lambda)^2}
 \left(\frac{x_i+L}{x_i+\lambda}\right)^d
 \prod_{j\text{ retained}}|w(x_i)-w(x_j)|.
\]
For \(|\lambda-L|\le\delta<L/2\) real, the first factor is bounded by a constant depending on \(L\), the second by \(e^{2n\delta/L}\). Truncating the logarithm of the last factors from below by \(-M\), passing to the weak limit and then taking \(M\to\infty\) gives an upper exponential rate at most \(V(v_0)\), uniformly over omitted sites. This remains valid if the potential is minus infinity.

The residue at \(-\lambda\) shows that \(e^{n\lambda}h_n(\lambda)\) is a polynomial in \(\lambda\) of degree at most \(d\). The exterior polynomial bound proved above using the unit circle, applied on \([L-\delta,L+\delta]\), gives for \(\eta>0\)
\[
 \limsup_n\frac1n\log|h_n(L-i\eta)|
 \le a+V(v_0)+2\delta/L+\delta+\operatorname{arsinh}(\eta/\delta). \tag{2}
\]
Complex values are used solely to estimate this polynomial. The signals and queries in the lower bound are real.

## A single dominant saddle after the complex perturbation

Fix \(\eta>0\) and write \(\lambda=L-i\eta\). For \(z=u+ir\), \(u>-L\), define
\[
 F_n(u,r)=u+\frac1n\sum_{j\text{ retained}}
 \log\left|\frac{2L(z-x_j)}{(x_j+L)(z+\lambda)}\right|.
\]
The absolute integrand is \(e^{nF_n}|z+\lambda|^{-2}\). For every fixed \(u\), the maximizing \(r\) is unique, strictly larger than \(\eta\), and the second derivative there is strictly negative. Indeed the modulus is larger at \(r>0\) than at \(-r\), and strictly increases on \((0,\eta]\). For \(r>\eta\), put \(A_j=(u-x_j)^2\) and
\[
 H(r)=\left(\frac1d\sum_j(A_j+r^2)^{-1}\right)^{-1}-r^2.
\]
The sign of \(\partial_r F_n\) is the sign of
\[
 (u+L)^2\frac r{r-\eta}-\eta r-H(r).
\]
The first two terms strictly decrease from plus infinity to minus infinity, whereas \(H\ge0\) is nondecreasing by Cauchy-Schwarz. At the crossing the derivative of the sign-determining expression is strictly negative. Also the maximizing \(r\) is at most \(\eta+(u+L)^2/\eta\).

Choose \(u_n\) minimizing \(\max_r F_n(u,r)\) over \(u>-L\), and let \(r_n\) be the corresponding maximizing height. For fixed \(L,\eta\), the minimizers stay in a compact subinterval. At \(u=0\) the maximum is bounded above uniformly, since \(2L|z-x|/(x+L)\le 2(|z|+L)\) and \(|z+\lambda|\ge L\). As \(u\downarrow-L\), evaluation at \(r=\eta\) diverges uniformly because the numerators are bounded away from zero and the denominator is \(u+L\). As \(u\to\infty\), evaluation at \(r=u\) gives at least \(u-O_L(1+\log u)\) for bounded \(\eta\), using \(|u+iu-x|\ge c_0(u+x)\) for \(x\ge0\). These bounds are uniform also for \(0<\eta\le1\). The unique nondegenerate maximum is smooth locally in \(u\), so both partial derivatives vanish at \((u_n,r_n)\).

For clarity, the resulting asymptotic has no hidden cancellation. Pass to any subsequence on which \((u_n,r_n)\to(u_*,r_*)\). On compact sets with \(r>0\), \(F_n\) and its derivatives converge locally uniformly to
\[
 F_\eta(u,r)=u+V(w(u+ir))+\log\left|\frac{u+ir+L}{u+ir+L-i\eta}\right|.
\]
This follows by weak convergence since the normalized numerator extends continuously and without zeros to \(x=\infty\) there. The limiting maximum at \(r_*\ge\eta\) is unique and nondegenerate by the same argument with the empirical average replaced by \(\mu\), interpreting the reciprocal integrand as zero at infinity. If all mass is at infinity, the only varying part in \(r\) is \(-\log|z+\lambda|\), with unique nondegenerate maximum at \(\eta\). The maximum controls the whole line uniformly away from any fixed small neighborhood of \(r_n\) by a strict exponential gap. On the positive half-line this follows from monotonicity on each side of the maximum and convergence at the neighborhood boundaries. On the negative half-line, reflect to the positive one and use the strict denominator ratio when the reflected height is close to \(r_n\). The leftover factor \(|z+\lambda|^{-2}\) has uniformly bounded integral.

Locally take analytic logarithms and let \(S_n(z)\) be the analytic phase with real part \(F_n\) and exponential \(e^{nS_n(z)}=e^{nz}P_n(z)/(z+\lambda)^d\). At \(z_n=u_n+ir_n\) one has \(S_n'=0\), \(\operatorname{Re} S_n''=-\partial_{rr}F_n>0\) bounded away from zero along the subsequence, and uniformly bounded third derivative near \(z_n\). Substituting \(r=r_n+s/\sqrt n\) and using the local bound \(e^{-c_1s^2}\) from the negative second derivative gives the nonzero Gaussian leading term
\[
 h_n(L-i\eta)=
 \frac{e^{nS_n(z_n)}}{(z_n+\lambda)^2\sqrt{2\pi n S_n''(z_n)}}(1+o(1)).
\]
The square root has positive real part. Thus the left side of (2) is bounded below by \(F_\eta(u_*,r)\) for every fixed \(r>0\).

Now let \(\eta\downarrow0\), \(\delta=\sqrt\eta\) in (2), passing to a convergent subsequence of the minimizing abscissae by the uniform compactness just established. This gives
\[
 a+V(v_0)\ge u+V(w(u+ir))\qquad(r>0)
\]
for some \(u>-L\). In particular \(V(v_0)>-\infty\). Taking points \(v_0\) approaching the infimum and again using uniform compactness gives \(c>-\infty\) and (1).

## Rigidity of a schedule at the optimal base

The lower bound \(V\ge c\) extends to all of \([-1,1]\). On any gap between support points this follows by integrating concavity of the log distance, and on exterior gaps by monotonicity. For \(\xi=(\zeta+\zeta^{-1})/2\), \(|\zeta|>1\), one has
\[
 V(\xi)-c\ge\log|\zeta|,
\]
strictly unless \(\sigma\) is the arcsine distribution. Indeed \(V(\xi)-\log|\zeta|\) is the Poisson average of \(V(\cos\alpha)\) with pole \(1/\bar\zeta\) in the unit disk. This identity follows by writing \(v=\cos\beta\), factoring
\[
 \xi-v=\frac{\zeta}2(1-e^{i\beta}/\zeta)(1-e^{-i\beta}/\zeta)
\]
and integrating the log moduli. The boundary log singularities are integrable with a uniform \(L^1\) bound by translation. Equality at any exterior point requires a constant boundary potential almost everywhere. Its cosine coefficients of orders \(j\ge1\) are \(-2\int T_j(v)\,d\sigma(v)/j\), from the same factorization and the log series at radii increasing to one. Thus all positive Chebyshev moments vanish, determining the arcsine distribution by polynomial density. For that distribution the boundary potential is \(-\log2\) everywhere, also at the endpoints by the same log integral.

For \(z=u+ir\), \(r>0\), the corresponding Green function is
\[
 G_L(z)=\log\left|\frac{\sqrt z+i\sqrt L}{\sqrt z-i\sqrt L}\right|
 =\operatorname{artanh}\frac{\sqrt{2L(|z|-u)}}{|z|+L}.
\]
Maximizing over \(|z|\ge|u|\) gives
\[
 h_L(u):=u+\sup_{r>0} G_L(u+ir)
 =u+\begin{cases}
 2\operatorname{artanh}\sqrt{-u/L}, & -L<u<-L/3,\\
 \operatorname{artanh}\sqrt{L/(2(L+u))},&u\ge-L/3.
 \end{cases}
\]
For \(L_0=1/\sqrt2\), this function has its unique minimum \(a\) at zero. On the first branch its derivative is \(1-1/[L\sqrt{-u/L}(1+u/L)]<0\). On the second branch the derivative is \(1-\sqrt{L/(2(L+u))}/(L+2u)\), strictly increasing and zero at \(u=0\) for \(L=L_0\).

Applying (1) at \(L_0\) forces \(u_{L_0}=0\). Taking \(r=L_0\) then forces equality in the Poisson inequality. Hence \((w_{L_0})_*\mu\) is arcsine.

Finally take \(L>L_0\) tending down to \(L_0\). Since \(h_L(u_L)\le a\), the formulas and divergence at either end imply \(u_L\to0\). Write \(V_L,c_L\) to specify the coordinate in use. The arcsine conclusion implies that zero belongs to the support of \(\mu\), so \(c_L\le V_L(w_L(0))\). Factoring the differences of the two fractional linear maps gives
\[
 V_L(w_L(z))-c_L\ge
 V_L(w_L(z))-V_L(w_L(0))
 =G_{L_0}(z)+\log\left|\frac{L(z+L_0)}{L_0(z+L)}\right|.
\]
Choose \(z=u_L+ir\) maximizing \(G_{L_0}\) on this vertical line, so \(|z|=L_0+2u_L\) and \(r\to L_0\). The last logarithm is strictly positive for \(L>L_0\) sufficiently close, because the difference of squared numerator and denominator is
\[
 (L-L_0)\big[(L+L_0)|z|^2+2LL_0u_L\big]>0.
\]
Consequently (1) implies \(a> h_{L_0}(u_L)\ge a\), a contradiction. This proves strict separation. No numerical optimization of a site spacing or a candidate density is needed.

## Quantitative alternative to rigidity

In fact
\[
 \liminf A_{n,m}^{1/n}\ \ge\ e^{1/100}(1+\sqrt2).
\]
Here are details independent of the qualitative rigidity contradiction. Let \(a_*\) be any finite subsequential limit of the best log amplification divided by \(n\), taking schedules attaining it up to \(o(1)\) in this normalized logarithm. The reduction to (1) applies verbatim with \(a_*\) in place of \(a\).

For each \(L\), set \(D_L(x)=V_L(w_L(x))-c_L\ge0\), and
\[
 d\omega_L(x)=\frac{\sqrt L}{\pi\sqrt x(x+L)}\,dx,
 \qquad \Delta_L=\int D_L\,d\omega_L.
\]
The distribution \(\omega_L\) maps to arcsine under \(w_L\). Since the Poisson kernel with pole of modulus \(e^{-G}\) is at least \(\tanh(G/2)\), the preceding Poisson formula yields
\[
 V_L(w_L(z))-c_L\ge G_L(z)+\Delta_L\tanh(G_L(z)/2).
 \tag{3}
\]

Use \(L_-=1/\sqrt3\), \(L_+=\sqrt3/2\), \(L_0=1/\sqrt2\), so \(L_\pm=L_0e^{\pm h}\) with \(e^h=\sqrt{3/2}\). Both \(d\omega_{L_\pm}\ge e^{-h/2}d\omega_{L_0}\). Factoring the fractional linear differences gives
\[
 D_{L_+}(x)-D_{L_-}(x)
 =C+\log\frac{x+L_-}{x+L_+}
 =C'+2\operatorname{artanh}(p w_{L_0}(x)),
 \qquad p=\tanh(h/2)=5-2\sqrt6.
\]
The mean absolute value of a symmetric variable plus a constant is minimized at zero shift. Using \(\mathbb E|w_{L_0}|=2/\pi\) under \(\omega_{L_0}\) and \(|\operatorname{artanh}(y)|\ge|y|\), one obtains
\[
 \Delta_{L_-}+\Delta_{L_+}
 \ge e^{-h/2}\int |D_{L_+}-D_{L_-}|\,d\omega_{L_0}
 \ge 4e^{-h/2}p/\pi.
\]
Thus one of these two values of \(L\) satisfies \(\Delta_L>0.057\), using \(e^{-h/2}>0.90\), \(p>0.10\), \(\pi<22/7\).

For this \(L\), put \(v=u_L/L\) and \(g(v)=\sup_{r>0}G_L(Lv+ir)\), given by the two-branch formula above. By (1) and (3),
\[
 a_*\ge Lv+g(v)+\Delta_L\tanh(g(v)/2).
\]
For \(v\ge1/2\), the first two terms are increasing and already exceed \(a+0.01\) at \(1/2\), since \(a<0.89\) and \(1/(2\sqrt3)+\operatorname{artanh}(1/\sqrt3)\ge29/(18\sqrt3)>0.90\). For \(v\le1/2\), the last factor satisfies \(\tanh(g(v)/2)\ge\sqrt3-\sqrt2>0.317\).

To bound the first two terms from below, their minimum for either choice of \(L\) occurs on the second branch. The first branch has strictly negative derivative. On the second branch, writing \(t_v=1/\sqrt{2(1+v)}\), one has
\[
 g(0)=a,\quad g'(0)=-L_0,\qquad
 g''(v)=t_v\left[\frac{1}{2(1+v)(1+2v)}+\frac{2}{(1+2v)^2}\right].
\]
For \(L_-\) the minimum lies in \([0,0.1]\) by the derivative signs at both endpoints, and \(g''>1.1\) there. For \(L_+\) it lies in \([-1/3,0]\), where \(g''>1.7\). The quadratic lower estimates about zero give
\[
 Lv+g(v)\ge a-\max\{0.13^2/2.2,\ 0.16^2/3.4\}>a-0.008.
\]
Combining with \(0.057\cdot0.317>0.018\) proves the quantitative claim.
