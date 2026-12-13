# Adversarial check of the fixed-site amplification gap

I checked the version of `minimal_loss.md` with SHA-256 prefix `423d34745fc4` against the signal and noise model in `outputs/Renewal/laplace-audit.md`. The lower bound
\[
\liminf A_{n,m}^{1/n}\ge (1+\sqrt2)e^{1/100},\qquad n=2k,\quad m=n+o(n)
\]
survives. It applies to prescribed positive real sites and unbounded amplitudes, already for order one. The argument gives no numerical threshold for a sufficient fractional surplus, and does not establish the same gap for adaptive sites. The following checks supply details for points where changes to the proof could invalidate it.

## An actual cancellation and its resolution

Take \(n=4\), \(L=1/\sqrt2\), and retained sites \(x_1=1-L,\ x_2=3/2-L\). Write \(C=\prod_{j=1}^2 2L/(x_j+L)\), \(q_j=4(x_j+\lambda)\). Direct inversion gives
\[
\frac{e^{4\lambda}h_4(\lambda)}{4C}
=1-\frac{q_1+q_2}{2}+\frac{q_1q_2}{6}.
\]
At \(\lambda=L\) this vanishes exactly. At \(L-i\eta\) it equals \(-8(i\eta+\eta^2)/3\). A modulus estimate on the unperturbed line alone would miss cancellations. The proof bounds an entire polynomial using an interval of real rates and takes \(n\to\infty\) at fixed \(\eta>0\), which avoids this problem.

For every fixed \(n\), close the vertical line with a left semicircle of radius \(R\) centered at \(u>-\Re\lambda\). The arc integral is \(O_n(e^{nu}/R)\), since the rational factor has degree difference two. Thus the line can move anywhere in that half-plane, including to negative \(u\). The exact identity is
\[
e^{n\lambda}h_n(\lambda)
=\sum_{j=0}^{d}\frac{P_n^{(j)}(-\lambda)}{j!}
\frac{n^{n-1-j}}{(n-1-j)!},\qquad d=n-2.
\]
For real \(\lambda\), splitting the pole into distinct nearby real rates yields alternating residues, \(k\) of each sign. The scale change to \(x=st/n\) multiplies the rates by \(n/t\) while preserving the weights. Convergence under the integral is uniform in the pole splitting for fixed \(n\) on a vertical line with \(u>0\). The individual weights may diverge. This is where the amplitude assumption matters.

The upper bound's bent contour also stays in the slit plane. Start the Bromwich line to the right of the inner arc. On horizontal connectors at height \(T\), sector boundedness gives the bound \(C\int_{-\infty}^{c}e^{tx}\,dx/T\) for a fixed original abscissa \(c\). This tends to zero for each actual pair of signals.

## Uniformity of the saddle argument

Take \(n\ge4\), so \(d/n\ge1/2\). For \(r>\eta\), the derivative of \(F_n\) equals the sign-determining expression in the proof times
\[
\frac{d}{n}\frac{r-\eta}{(H+r^2)((u+L)^2+(r-\eta)^2)}>0 .
\]
Here \(H'=2r(\overline{b^2}/\bar b^2-1)\ge0\) for \(b_j=((u-x_j)^2+r^2)^{-1}\). This also handles a weak limit with some mass at infinity by setting \(b_\infty=0\). If all mass escapes, \(F_\eta=u+\log(2L)-\log|z+\lambda|\), with \(r_*=\eta,\ u_*=1-L\) and vertical curvature \(-1\) at the saddle.

For \(0<\eta\le1\), at \(u=0\) the ratio inside each log is bounded by \(2(1+(|\lambda|+L)/L)\), using \(|z|\le |z+\lambda|+|\lambda|\). For \(-L<u<-L/2\), at \(r=\eta\) the ratio is at least \(L/(u+L)\). For \(u\ge L,\ r=u\), it is at least \(2L/[\sqrt5(2u+L+1)]\), since \(5|u+iu-x|^2-(u+x)^2=(2x-3u)^2\). Thus the minimizing abscissae belong to a common compact subinterval of \((-L,\infty)\), independently of the sites and omitted neighborhood.

For fixed \(\eta\), the heights stay in \([\eta,\eta+(u_n+L)^2/\eta]\). The normalized numerator and the derivatives of its logarithm extend continuously to \(x=\infty\) near any limiting saddle. This gives local uniform convergence of the real phases and their derivatives. The limiting vertical maximum is strict and has negative second derivative. Choose a small radius below \(\eta/2\). Outside it, unimodality bounds the positive half-line by the two endpoint values. For the reflected neighborhood, the gap at height \(-r\) relative to \(+r\) is
\[
\frac d{2n}\log\frac{(u_n+L)^2+(r+\eta)^2}{(u_n+L)^2+(r-\eta)^2},
\]
bounded below by a positive constant. The remaining amplitude integrates to \(\pi/(u_n+L)\). No uniform tail gap as \(\eta\downarrow0\) is needed.

The interior minimum of the envelope forces both partial derivatives to vanish. Local analytic logarithms then give \(S_n'=0\). On the vertical line the quadratic term is \(-S_n''s^2/2\) after scaling, with \(\Re S_n''\) bounded below by a positive constant. Third derivatives are bounded because the saddle stays separated from the roots and pole. Gaussian integration produces the stated factor \(1/[(z_n+\lambda)^2\sqrt{2\pi n S_n''}]\), whose modulus is comparable to \(n^{-1/2}\) on the chosen subsequence. The tail bound therefore also yields a relative error tending to zero.

## Weak limits and the numerical certificate

Pad short schedules to \(\max(m,n+1)\) distinct sites, retaining the original amplification as an upper bound. Extract one limiting measure before selecting either pole scale. Every neighborhood of a support point has positive limiting lower mass, so all \(o(n)\) closest omitted sites converge there uniformly. Truncated log distances are uniformly continuous on the compact square. Pass first to the weak limit, then remove the truncation. For each fixed \(\eta>0\) the saddle gives a lower bound at every fixed height \(r>0\) on a common abscissa. Let \(\eta\downarrow0\) with \(\delta=\sqrt\eta\), then approach the infimum over support points. At \(r=1\) the potential has a uniform lower bound on the compact abscissa interval, ruling out \(c=-\infty\) and all atoms, including endpoint atoms.

The Poisson extension is valid even for singular limiting distributions. The boundary logarithms are translates of \(\log|1-e^{i\alpha}|\) with a common finite \(L^1\) norm. Their radial approximations converge in \(L^1\) by \(|1-se^{i\alpha}|^2\ge s|1-e^{i\alpha}|^2\) for \(1/2\le s<1\) and the upper bound 2 on the modulus. The kernel minimum is \(\tanh(G/2)\). In comparing the two scales, take differences inside the integral, where \(\log((x+L_-)/(x+L_+))\) is bounded even for escaping sites. This avoids any assumption about convergence of separate log moments of the schedules.

The quantitative proof alone suffices. The two density comparisons give \(\max\Delta_L>2(0.90)(0.10)7/22>0.057\). At \(v=0.1\) the smaller-scale derivative is \(1/\sqrt3-1/(1.2\sqrt{2.2})>0\), and \(g''(0.1)>1.19\). On \([-1/3,0]\), \(g''\ge5/(2\sqrt2)>1.7\). These imply the stated quadratic loss below \(0.008\). At \(v\ge1/2\) the first two terms alone exceed \(0.90\). At \(v\le1/2\) the conservative excess over \(\log(1+\sqrt2)\) is at least \(0.057\cdot0.317-0.008=0.010069\). This verifies the claimed exponent without numerical optimization.
