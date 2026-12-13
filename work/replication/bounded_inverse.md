# Sharp error for real, normalized resolvent observations

## Claim

Suppose \(\mu\ge0\) on \([0,\infty)\), with mass at most one. For every real \(s>0\), the available number \(Y(s)\) satisfies

\[
  |Y(s)-H_\mu(s)|\le\delta,\qquad
  H_\mu(s)=\int\frac{s}{s+\lambda}\,d\mu(\lambda).
\]

There is no independence assumption, no smoothness constraint on the errors, and no extra information about the measure. Let \(E_\delta\) be the deterministic minimax absolute error of estimating \(f_\mu(1)=\int e^{-\lambda}\,d\mu(\lambda)\) from this entire record. Then, with natural logarithms,

\[
 \boxed{\displaystyle
 \lim_{\delta\downarrow0}\sqrt{\frac{\log(1/\delta)}{\delta}}\,E_\delta=1.}
\]

The same limit holds with mass known to be one. The lower bound even allows only finite atomic probabilities, with no fixed bound on their number of atoms. For fixed known mass \(m>0\), scaling gives \(mE^{(1)}_{\delta/m}\sim\sqrt{m\delta/\log(m/\delta)}\), where the superscript denotes probabilities. Replacing time one by any positive time just rescales the spectrum and the data argument.

This is an asymptotic information bound. The upper bound permits arbitrary processing of the full record. It says nothing by itself about the number of evaluations, computing time, a restricted spectral interval, unnormalized data, relative error, complex shifts or a common perturbation of a matrix.

## 1. Radius of information and logarithmic coordinates

For any two admissible measures, put \(\sigma=(\mu_1-\mu_2)/2\). The exact minimax radius is the supremum of \(|f_\sigma(1)|\) over pairs satisfying \(\|H_\sigma\|_\infty\le\delta\). Their midpoint record is consistent with either. Conversely, the midpoint of the infimum and supremum of the target values consistent with a given record has at most this error. In particular the lower bound applies to adaptive sampling and even randomized estimators under worst-case expected absolute error.

For the upper bound it is enough to allow every real signed \(\sigma\) of total variation at most one satisfying the same data constraint. For the lower bound a zero-mass signed \(\sigma\) of total variation at most one suffices. Use \(2\sigma^+\) and \(2\sigma^-\), adding the same nonnegative measure to each to bring the masses to one.

Write \(a=\sigma(\{0\})\) and let \(\nu\) be the pushforward of the rest under \(\lambda\mapsto\log\lambda\). Put
\[
 L(x)=\frac1{1+e^{-x}},\qquad W(x)=\exp(-e^{-x}),\qquad
 h=a+L*\nu,\qquad w=a+W*\nu.
\]
Then \(h(x)=H_\sigma(e^x)\), \(w(0)=f_\sigma(1)\). With \(\widehat v(\xi)=\int e^{-i\xi x}v(x)\,dx\), beta and gamma integration give
\[
 \widehat{L'}(\xi)=|\Gamma(1+i\xi)|^2=\frac{\pi\xi}{\sinh(\pi\xi)},
 \qquad \widehat{W'}(\xi)=\Gamma(1+i\xi).
\]
Away from zero the multipliers from \(\nu\) to \(h,w\) are
\[
 A(\xi)=\frac{\pi}{i\sinh\pi\xi},\qquad
 B(\xi)=\frac{\Gamma(1+i\xi)}{i\xi}.
\]
On compact frequency intervals including zero, the multiplier from \(h\) to \(w\) is exactly \(D(\xi)=1/\Gamma(1-i\xi)\). To check the zero frequency, apply any smooth compactly supported cutoff to both sides of \(\widehat w=D\widehat h\). The inverse transforms have equal derivatives and the same limit at minus infinity, since \(D(0)=1\).

Set
\[
 t=\pi^{-1}\log(1/\delta),\qquad b=\log t,\qquad
 S_t=t^{-1/2}e^{-\pi t/2},\qquad
 \eta_t=\frac{e^{-itb}B(t)}{|B(t)|}.
\]
The desired error is \(S_t/\sqrt\pi\). Uniformly on each fixed bounded set of \(u\), as \(t\to\infty\),
\[
 \frac{A(t+u)}{\delta}\longrightarrow -2\pi i\,e^{-\pi u},\qquad
 e^{-iub}\frac{B(t+u)}{B(t)}\longrightarrow e^{-\pi u/2},\qquad
 \frac{|B(t)|}{S_t}\longrightarrow\sqrt{2\pi}.
 \tag{1}
\]
For the second limit use \(B(\xi)=\Gamma(i\xi)\) and \(i\psi(i\xi)=i\log\xi-\pi/2+O(1/\xi)\) for \(\xi>0\) large. These are standard consequences of [DLMF §5.11](https://dlmf.nist.gov/5.11). The shift \(b\) cancels the phase slope.

## 2. Upper bound by a finite band and strip interpolation

Fix a real, even, nonnegative Schwartz kernel \(K\) of integral one whose transform \(\kappa\) is supported in \([-1,1]\). For instance use the normalized square of a real Schwartz function with Fourier support in \([-1/2,1/2]\). Write \(K_R(x)=R K(Rx)\), \(\kappa_R(u)=\kappa(u/R)\) for fixed \(R\ge1\). Let \(\nu_b\) be the translate of \(\nu\) by \(-b\). Define the entire function
\[
 P(z)=\int K_R(z-x)e^{-itx}\,d\nu_b(x)
 =\frac1{2\pi}\int_{-R}^R e^{iuz}\kappa_R(u)\widehat{\nu_b}(t+u)\,du .
\]
It has \(\|P(\cdot)\|_1\le1\). Write \(g(x)=h(b+x)/\delta\). This is real and \(|g|\le1\). From (1),
\[
 G_1=K_R*(e^{-it\cdot}g)=-2\pi i\,P(\cdot+i\pi)+o(1)
 \tag{2}
\]
uniformly in \(x\) and all admissible inputs for fixed \(R\). For each fixed integer \(j\) with \(|j|\ge2\), \(G_j=K_R*(e^{-ijt\cdot}g)=o(1)\) uniformly by \(|A(jt+u)|/\delta=O_R(e^{-(|j|-1)\pi t})\). These estimates only use \(|\widehat{\nu_b}|\le1\).

The real data yield the factor \(1/2\) in \(\|G_1\|_\infty\le1/2+o(1)\). Indeed let \(F_N\) be the nonnegative Fejér polynomial with coefficients \(1-|j|/(N+1)\) for \(|j|\le N\), and set \(c_N=N/(N+1)\). For \(t>R\), at each \(x\) and every \(\theta\),
\[
 \left|K_R*\big[g(\cdot)F_N(\theta-t\,\cdot)\big](x)\right|
 \le K_R*F_N(\theta-t\,\cdot)(x)=1 .
\]
The left side is \(|G_0(x)+2c_N\operatorname{Re}(e^{i\theta}G_1(x))+o(1)|\) for fixed \(N\). Choose the two opposite phases maximizing and minimizing the real part, let \(t\to\infty\), then \(N\to\infty\). Equation (2) now gives
\[
 \limsup_{t\to\infty}\|P(\cdot+i\pi)\|_\infty\le \frac1{4\pi}.
 \tag{3}
\]

We use the sharp midpoint inequality
\[
 |P(i\pi/2)|^2\le \frac{\|P(\cdot)\|_1\|P(\cdot+i\pi)\|_\infty}{2\pi}.
 \tag{4}
\]
This is a special case of [Carvalho Corso's generalized three lines lemma, Theorems 1.2–1.3](https://arxiv.org/pdf/2407.10117). For a direct proof here, use \(\phi(z)=(e^z-i)/(e^z+i)\). Its modulus is one on the two edges, with a simple zero at \(z_*=i\pi/2\) and \(|\phi'(z_*)|=1/2\). Integrate \(P(z)\overline{P(\bar z+i\pi)}/\phi(z)\) around the strip. The vertical sides tend to zero by uniform Riemann–Lebesgue decay for each fixed \(P\) over the finite range of imaginary shifts. The magnitude of the residue term is \(4\pi |P(z_*)|^2\). Each horizontal integral is bounded by the product of norms, proving (4).

The target contribution from the two bands with multiplier \(\kappa_R(\xi-t)+\kappa_R(\xi+t)\) is, by (1) and reality,
\[
 2|B(t)|\operatorname{Re}\{\eta_t P(i\pi/2)\}+o_R(S_t).
 \tag{5}
\]
The notation \(o_R(S_t)\) means little-oh as \(t\to\infty\) for each fixed \(R\), uniformly over admissible inputs. The bound for the rest, proved below, is \(O(S_t/R)+o_R(S_t)\) with an absolute implied constant for the chosen kernel. Thus (3)–(5) give, on letting \(R\to\infty\),
\[
 \limsup \frac{E_\delta}{S_t}\le
 2\sqrt{2\pi}\,(8\pi^2)^{-1/2}=\pi^{-1/2}.
\]

### Control of the frequencies outside the two bands

Let \(r=1-\kappa_R(\xi-t)-\kappa_R(\xi+t)\). For \(t>2R+2\) we have \(|r|\le C\,||\xi|-t|/R\) and \(|r'|\le C/R\). Take a smooth cutoff \(\chi_t=1\) on \(|\xi|\le t\), zero for \(|\xi|\ge t+1\), with uniformly bounded derivative. For \((1-\chi_t)r\), integrate \(|B(\xi)r(\xi)|/(2\pi)\) directly using (1) or the exact formula \(|B(\xi)|^2=\pi/(|\xi|\sinh\pi|\xi|)\). This gives \(O(S_t/R)\).

The low part is bounded by \(\delta\|\mathcal F^{-1}(\chi_t r D)\|_1\). Translation preserves the norm, so use \(M=e^{-ib\xi}\chi_t rD\). By Cauchy–Schwarz and Plancherel the inverse norm is bounded by \(C(\|M\|_2+\|M'\|_2)\). On \(t/2\le|\xi|\le t+1\),
\[
 |D|\le C t^{-1/2}e^{\pi|\xi|/2},\qquad
 |D'/D-ib|=|\psi(1-i\xi)-b|\le C.
\]
Consequently \(|M|+|M'|\le C t^{-1/2}e^{\pi|\xi|/2}(1+||\xi|-t|)/R\) there. These \(L^2\) norms times \(\delta\) are \(O(S_t/R)\). The central region \(|\xi|<t/2\) contributes only a polynomial in \(t\) times \(\delta e^{\pi t/4}=o(S_t)\). This also explains why omitting the translation in a multiplier estimate can cause a spurious logarithmic loss.

## 3. Matching indistinguishable probabilities

First construct a bounded holomorphic strip function \(Q\) with boundary moduli
\[
 |Q(x)|=p(x)=\frac1{\pi\cosh x},\qquad
 |Q(x+i\pi)|=d=\frac1{4\pi}.
\]
These are the maximizing moduli in (4). An explicit outer function is
\[
 Q(z)=d\exp\left\{\frac1{\pi i}\int_0^\infty
 \left(\frac1{r-e^z}-\frac r{1+r^2}\right)
 \log\frac{8r}{1+r^2}\,dr\right\}.
 \tag{6}
\]
The real part of the exponent is the upper half-plane Poisson integral of \(\log(8r/(1+r^2))\) on the positive half-axis, zero on the negative half-axis, evaluated at \(e^z\). This verifies boundedness and the boundary moduli, since the logarithm is at most \(\log4\) and locally smooth away from zero. At the center, each edge has harmonic measure \(p(x)\,dx/2\). Since \(\int p=1\) and \(\int p\log p=-\log(2\pi)\), we have
\[
 |Q(i\pi/2)|=\sqrt{d/(2\pi)}=\frac1{2\sqrt2\,\pi}.
 \tag{7}
\]
For the entropy integral, use \(v=2\arctan(e^x)\), so \(p\,dx=dv/\pi\), \(\operatorname{sech}x=\sin v\). This construction also follows from the general extremizer in [Carvalho Corso](https://doi.org/10.1007/s11785-026-01997-3).

A single cosine would waste total variation. Use the real signed polynomial
\[
 q_N(v)=\frac{F_N(v)-F_N(v+\pi)}2 .
\]
It has zero mean, first coefficient \(c_N\), only odd harmonics, and mean absolute value at most one. For fixed \(R,N\), \(t>2R+2\), and a phase \(\theta\), define the following real signed density in the shifted variable \(x=\log\lambda-b\):
\[
 v_t(x)=\int_{\mathbb R} K_R(x-y)p(y)
   q_N(tx+\theta+\arg Q(y))\,dy .
 \tag{8}
\]
The integral of \(v_t\) is exactly zero and its \(L^1\) norm is at most one. Indeed for each \(y\) the pushforward of \(K_R(x-y)\,dx\) by \(x\mapsto tx\bmod 2\pi\) is uniform, since each nonzero Fourier coefficient is zero. Apply this to \(q_N\) and \(|q_N|\), then integrate against \(p\). In particular (8) preserves these properties for every phase.

Its \(j\)th harmonic has Fourier support in \([jt-R,jt+R]\). The positive first harmonic is precisely
\[
 c_N e^{i(tx+\theta)} Q_R(x),\qquad
 Q_R(z)=\int K_R(z-y)Q(y)\,dy .
\]
Moving the contour within the strip gives \(Q_R(x+ia)=(K_R*Q(\cdot+ia))(x)\) for \(0\le a\le\pi\). This uses the rapid decay of \(K_R\) uniformly over each bounded set of imaginary shifts and boundedness of \(Q\). It follows that \(\|Q_R(\cdot+i\pi)\|_\infty\le d\), and \(Q_R(i\pi/2)\to Q(i\pi/2)\) as \(R\to\infty\).

Push \(v_t(x)\,dx\) forward under \(x\mapsto e^{x+b}\) to obtain \(\sigma_t\). All its Fourier bands in the log variable are separated from zero. Formula (1) on the first band and exponential decay on all the higher bands give, uniformly in \(x,\theta\) for fixed \(N,R\),
\[
 \begin{aligned}
 H_{\sigma_t}(e^{x+b})/\delta
 &=2c_N\operatorname{Re}\big\{-2\pi i\,e^{i(tx+\theta)}Q_R(x+i\pi)\big\}+o(1),\\
 f_{\sigma_t}(1)
 &=2c_N |B(t)|\operatorname{Re}\big\{\eta_t e^{i\theta} Q_R(i\pi/2)\big\}+o(S_t).
 \end{aligned}
 \tag{9}
\]
For example, each positive \(j\ge3\) contributes at most \(C_{N,R}e^{-\pi(j-1)t}\) to the first line and \(C_{N,R} t^{-1/2}e^{-\pi jt/2}\) to the second. There is no zero mode because of the frequency gap and zero mass. More explicitly the inverse transforms of \(A\widehat v_t,B\widehat v_t\) vanish at minus infinity and have the required derivatives, which fixes any integration constant.

The first line has supremum at most \(4\pi c_Nd+o(1)=c_N+o(1)<1\) for all sufficiently large \(t\). Choose \(\theta\) so that the real part in the second line is the modulus. For each fixed \(N,R\), the Jordan measures in Section 1 therefore yield a valid pair and
\[
 \liminf_{\delta\downarrow0}\frac{E_\delta}{S_t}\ge
 2c_N\sqrt{2\pi}\, |Q_R(i\pi/2)|.
\]
Let \(R\to\infty\) and \(N\to\infty\). Equation (7) supplies the matching constant \(1/\sqrt\pi\). In particular the record shared by the two inputs can itself be the exact resolvent record of their average probability.

For finite atomic probabilities, approximate both Jordan constructions after normalization, separately at each fixed \(t,N,R\). Truncate the log tails to mass \(o(\delta)\), moving the discarded mass to a finite point, then quantize the bounded interval at mesh \(o(\delta)\). In the log variable the kernels have uniform Lipschitz constants \(1/4\) and \(1/e\). Both errors are \(o(\delta)\), absorbed by the strict slack in (9). This argument imposes no common bound on the number or range of atoms.

## 4. Scope of the literature check

* The Mellin route for real-axis Laplace inversion is classical. [Airapetyan and Ramm, 2000](https://math.k-state.edu/~ramm/papers/408.pdf) develop numerical inversion with real data and a Mellin cutoff. Here the data are \(s\mathcal L f(s)\), and the prior is a positive exponential mixture with bounded mass.
* The sharp strip interpolation, including the mixed \(L^1,L^\infty\) constant and optimizer, is already known in [T. Carvalho Corso, *A Generalized Three Lines Lemma in Hardy-like Spaces*](https://arxiv.org/pdf/2407.10117), Theorems 1.2–1.4. The residue and outer-function computations above specialize this ingredient.
* [Saitoh, Tuan and Yamamoto, *Conditional Stability of a Real Inverse Formula for the Laplace Transform*](https://ems.press/journals/zaa/articles/10906) use a different Bergman–Selberg norm hypothesis. Results for unconstrained Laplace inversion and transform errors in other norms do not directly give the radius above.

I did not locate this exact minimax asymptotic in the searches conducted. This observation does not establish novelty. The steps requiring independent scrutiny are the reduction to two frequency bands, the real-data factor in (2)–(3), and the mass-preserving signed polynomial in (8).

## 5. A finite real design with the same asymptotic constant

The full-record radius can be attained asymptotically from a finite design. For any arbitrarily slowly diverging \(\rho(t)\), one can use
\[
 O\big(t\log t\,\rho(t)\big)\quad\hbox{real observations},\qquad
 |\log s-b|\le64\log t,\quad t=\pi^{-1}\log(1/\delta),\quad b=\log t.
\]
The constant 64 is a loose sufficient choice. For each fixed relative slack \(\epsilon>0\) in the error constant, \(O_\epsilon(t\log t)\) observations suffice. There is no claim of optimal sample count. The estimator can again take the midpoint of the feasible target range. We prove the local continuum estimate first, then sample it.

### 5.1. Local information suffices

Put \(W_t=64\log t\). Suppose \(\|\sigma\|_{\rm TV}\le1\) and
\[
 |h(x+b)|\le (1+o(1))\delta\quad (|x|\le W_t).
\]
Everywhere else we only know \(|h|\le1\). This change requires replacing the compact frequency cutoff in the **upper bound only**. Retain the notation of Section 2, now with
\[
 U(z)=\exp(1-\cosh(z/16)),\qquad
 K_R(z)=c_R e^{-R^2z^2}U(z),\qquad
 \kappa_R=\widehat K_R,\qquad
 \ell=(2\pi)^{-1}\widehat U,
\]
where \(c_R>0\) normalizes the integral to one. Thus \(\int\ell=1\), and \(\int |x|K_R(x)\,dx\le C/R\) since \(c_R=O(R)\) for \(R\ge1\). Define the analytic low-frequency cutoff
\[
 \chi_t(\xi)=\frac{\int_{-t}^{t}\ell(\xi-u)\,du}
                   {\int_{-t}^{t}\ell(-u)\,du}.
\]
Its denominator tends to one. All these Fourier transforms are entire because of the double exponential tails. Fix \(a_*=2\pi\). For real \(\xi,v\), each of \(\ell,\kappa_R\), denoted by \(J\), satisfies
\[
 |J(\xi+iv)|\le C_R\exp\{16|v|\log(|v|+2)+C|v|-a_*|\xi|\}.
 \tag{10}
\]
Indeed shift the integration variable horizontally along the line with imaginary part \(-a_*\operatorname{sgn}\xi\). There \(|U(x+iy)|\le C\exp(-c e^{|x|/16})\), and the Gaussian is bounded by a constant depending on \(R\). Maximizing \(|v|\,|x|-(c/2)e^{|x|/16}\) yields (10), leaving integrable decay. The same estimate on the real axis holds for the first two derivatives by inserting powers of \(x+iy\). Constants for \(\ell\) do not depend on \(R\).

Define \(P\) exactly as in Section 2, with the inverse Fourier integral now over all of \(\mathbb R\). It is bounded by \(C_R\) throughout \(0\le\operatorname{Im}z\le\pi\), and \(\|P(\cdot)\|_1\le1\). Relations (2) and (5) still hold, and \(\|G_j\|_\infty=o(1)\) for fixed \(|j|\ge2\). Here are details of the tails. In each band cut out \(|\xi|\le1\) with a smooth cutoff supported on \(|\xi|\le2\). The inverse norm in \(L^1\) of this cutoff times \(\kappa_R(\xi-jt)\) is \(O_R(e^{-a_*|j|t})\), by (10) and the derivative bound. This handles the possible singularity at frequency zero using \(|w|,|h|\le1\), even after dividing the data by \(\delta\). On the remainder, write \(\xi=jt+u\). The bounds for \(A\) and \(B\) there are \(Ce^{-\pi |j|t+\pi |u|}\) and \(C(|j|t)^{-1/2}(1+|u|)^{1/2}e^{-\pi|j|t/2+\pi |u|/2}\), respectively. After multiplication by \(|\kappa_R(u)|\) the scaled integrands are dominated by integrable functions. Formula (1) and dominated convergence give the claims uniformly, since \(|\widehat{\nu_b}|\le1\).

Apply the Fejér argument for \(|x|\le W_t/2\). The omitted part of the bound on \(g\) costs at most
\[
 \frac{N+1}{\delta}\int_{|u|\ge W_t/2}K_R(u)\,du=o(1)
\]
for fixed \(R,N\), because \(e^{W_t/32}=t^2\). Convolving the Fejér polynomial alone now gives \(1+o(1)\) by (10). Thus (3) holds for \(|x|\le W_t/2\). Apply (4) to \(P(z)\exp(-z^2/W_t)\). The extra factor is \(1+o(1)\) at the center and has modulus at most one on the bottom. On the top it is at most \(e^{\pi^2/W_t}\) throughout and at most \(e^{\pi^2/W_t-W_t/4}\) outside the controlled interval. Since \(|P|\le C_R\) on the top, the resulting bound at the center is unchanged.

### 5.2. The low-frequency kernel must suppress unseen data

As before set \(r(\xi)=1-\kappa_R(\xi-t)-\kappa_R(\xi+t)\). We have
\[
 |r(\xi)|\le C\,||\xi|-t|/R+C_R e^{-a_*t},
 \qquad |r'(\xi)|\le C/R.
\]
On \(|\xi|\ge t\), both \(|\chi_t|\) and \(|\chi_t'|\) are at most \(C e^{-a_*(|\xi|-t)}\). On \(|\xi|\le t\), both \(|1-\chi_t|\) and \(|\chi_t'|\) are at most \(C e^{-a_*(t-|\xi|)}\), with an extra factor \(|\xi|\) for \(|1-\chi_t|\) on \(|\xi|\le1\) because \(\chi_t(0)=1\). These estimates follow by integrating (10) or differentiating the endpoints.

It follows that \(\int |(1-\chi_t)rB|\,d\xi=O(S_t/R)+o_R(S_t)\). Indeed on \(|\xi|\ge t/2\) divide by \(S_t\) and bound the integral by a constant times the integral of
\((|u|/R+C_R e^{-a_*t}) e^{-\pi|u|/2}\) with \(u=|\xi|-t\). In the central half use exponential smallness of \(1-\chi_t\) and its zero at zero. This zero also removes the constant and any distributional ambiguity in using \(B\).

For \(M_0=\chi_t rD\), the translated Plancherel estimate of Section 2 still gives
\[
 \delta\,\|\mathcal F^{-1}M_0\|_1=O(S_t/R)+o_R(S_t).
 \tag{11}
\]
In the region \(t/2\le|\xi|\le2t\), multiply the previous pointwise derivative estimate by \(C e^{-a_*(|\xi|-t)_+}\), replacing \((1+||\xi|-t|)/R\) by \((1+||\xi|-t|)/R+C_R e^{-a_*t}\). Above \(2t\) the extra factor absorbs the growth of \(D,D'\), and below \(t/2\) the old polynomial times \(e^{\pi t/4}\) bound applies. The low multiplier identity with \(D\) extends to this cutoff by truncating in frequency and passing to the limit in Schwartz functions.

Bound (11) suffices on the observed interval. Outside it, shift the inverse Fourier integral for \(M_0\) by \(+in\) or \(-in\) according to the sign of its spatial argument, where \(n=\lceil t\rceil\). We claim, for fixed \(R\) and sufficiently large \(t\),
\[
 \int |M_0(\xi\pm in)|\,d\xi\le e^{40t\log t}.
\]
For the two window factors \(\chi_t\) and \(r\), (10) gives a product bound
\[
 C_R\exp\{32n\log(n+2)+Cn-a_*(|\xi|-t)_+\}.
\]
The gamma recurrence gives
\(|D(\xi\pm in)|\le C(1+n+|\xi|)^n e^{\pi|\xi|/2}\).
The integral of the remaining power and exponential factors is at most \(C(1+t)(1+n+t)^n e^{\pi t/2}\). For the tails use \((1+n+t+u)^n\le(1+n+t)^n e^u\) for \(u\ge0\). This proves the claim. The contours are legal because \(D\) is entire and Stirling's estimate uniformly for the fixed range of imaginary shifts at each \(t\) makes the vertical integrals vanish. Thus if \(k=\mathcal F^{-1}M_0\),
\[
 \int_{|x-b|>W_t}|k(-x)|\,dx
 \le C n^{-1}e^{40t\log t-n(W_t-b)}=o(S_t).
\]
Here the outside region has \(|x|>W_t-b=63\log t\). Hence even data of size one in the unobserved region have negligible contribution. Equations (3)–(5) with the localized bounds prove the same leading upper constant.

### 5.3. Sampling the interval

Partition \([b-W_t,b+W_t]\) into \(\lceil 2W_t\rceil\) equal panels of length at most one. Put \(n_0=\lceil 6t\rceil\), \(m=\lceil \rho(t)n_0\rceil\), and sample the \(m+1\) Chebyshev extrema of degree \(m\) in each panel, exponentiating the nodes to give \(s\). Suppose now that the signed half-difference obeys the data constraint only at these nodes.

On each panel, mapped to \([-1,1]\), \(h\) is bounded by one on the Bernstein ellipse of parameter two. Its imaginary displacement in the original coordinate is at most \(3/8\), and \(|1/(1+\lambda e^{-z})|\le1\) for \(|\operatorname{Im}z|\le\pi/2\). The Chebyshev expansion through degree \(n_0\) therefore gives a real polynomial \(p\) with uniform error \(O(2^{-n_0})=o(\delta)\) on the panel, by the geometric coefficient bound from the circle of radius two. The real trigonometric polynomial \(p(\cos\theta)\) has derivative bounded by \(n_0\|p\|_\infty\) by Bernstein's inequality. A maximizing angle is within \(\pi/(2m)\) of a sampled angle, so
\[
 \|p\|_\infty\le
 \frac{\delta+o(\delta)}{1-\pi n_0/(2m)}.
\]
For diverging \(\rho(t)\) this yields the needed local continuum bound. For fixed \(\rho>\pi/2\), the same argument multiplies the bound in (3) by \(1/(1-\pi/(2\rho))\), so the leading upper error constant grows by at most its square root. The low-frequency remainder still vanishes after \(R\to\infty\). This proves the stated fixed-slack sample bound.
