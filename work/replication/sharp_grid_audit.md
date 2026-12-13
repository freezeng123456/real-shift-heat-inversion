# Independent check of the sharp log grid

**Verdict.** The proof in [sharp_schedule.md](sharp_schedule.md) passes for real signed inputs of variation at most one and absolute errors on the normalized observations. For \(L=\log(1/\delta)\) the proposed nonadaptive design gives minimax error \((1+o(1))\sqrt{\delta/L}\) for probabilities and for positive measures of mass at most one. The coefficient \(2/\pi^2\) is sufficient. Its necessity would require a separate lower bound on the number of observations. This check concerns information with unrestricted processing.

## Sites and tails

In the notation of the proof, the main count is \(2(D+W)\omega/\pi+O(1)\). Since \(W=10\pi l^{1/4}\), this is \((2/\pi^2+o(1))L l\). The central panels cost \(O(L l^{3/4})\) even counting repeats. In the interpolation rectangle the horizontal exponent is exactly
\[
-\omega b+Ab^2=-L(1+5\epsilon/8-3\epsilon^2/16-\epsilon^3/128).
\]
The vertical exponent is at most \(-(25/2-o(1))L\). Both absorb the geometric factors and the secant bound. Lattice residues carry the stated sinc factors, whose absolute sum is \(O(\log(LW))\) by bounding the nearest term by one. A coincident node already obeys the observation bound. On each central panel the degree \(n=\lceil 3L\rceil\) gives error \(O(2^{-n})=o(\delta)\). Nearest-angle interpolation loses at most the factor \((1-\pi n/(2\lceil L l^{1/4}\rceil))^{-1}=1+o(1)\) for sufficiently large \(L\).

At \(|x|=D\) the attenuation exponent of the strip window is at least \((\pi/(4e)+o(1))L l^2\). With \(r=l^{-1}\cosh(\alpha x)\), its first two derivatives are bounded by \(C(r+r^2)e^{-r/l}=O(l^2)\). On the truncated top \(y=\pi-1/L\), \(e^{L-ty}=e^{1/\pi}\), so the maximum-modulus bound \(O(L)\) holds for \(VF\). Division by \(V\) is uniform on any fixed compact set.

For each fixed translated Gaussian, the real-axis contribution on \(R<|x|\le D\) is bounded by \(O(l\,e^{-c l+O(\sqrt l)})\). Beyond \(D\) the weighted data are bounded by \(e^{-L}\). This permits local weak-* convergence followed by removal of the tails. Shifting a Gaussian test to \(3\pi/4\) kills each harmonic \(j\ge2\) at order \(O(e^{(1-3j/4)L})\). For real data the negative harmonics are conjugates. Fejér testing against a countable dense set of phases gives \(|g_0|+2|g_1|\le1\) almost everywhere after increasing the degree. This verifies the factor \(1/2\) without assuming uniform convergence of the first harmonic.

## Boundary sign and normalization

The limit from below at \(y=\pi\) has local denominator \(1-e^{-u+i\varepsilon}\) for \(u=x-v\) and \(\varepsilon\downarrow0\). Its reciprocal has singular part \((u-i0)^{-1}\). The point mass therefore contributes \(+i\pi\), and the principal value against \(e^{itu}\) gives another \(+i\pi\). For an even smooth cutoff \(\chi=1\) near zero the remaining integrand contains
\[
\chi(u)\frac{J(v+u)-J(v)}{u}
=\chi(u)\int_0^1J'(v+au)\,da .
\]
Its derivative has \(L^1\) norm bounded uniformly in \(v\) by \(C(\|J'\|_\infty+\|J''\|_\infty)\). The cutoff complement of \(1/u\) has integrable derivative. The regular kernel times \(J\) and the atom at zero cost \(O((\|J\|_1+\|J'\|_1)/t)\) after integration by parts. These bounds justify the integrated edge formula for arbitrary finite signed measures. The limit from inside is taken for fixed \(L\), with the same pole subtraction. For the particular top weight the first two logarithmic derivatives of \(Q\) grow at most linearly in \(|x|\) by \(r=e^x u\) in (6). The Gaussian absorbs that growth, and the error is \(O_\eta(l^2/t)=o(1)\).

The outer function has \(q=\sqrt{d/(2\pi)}\) by the substitution \(v=2\arctan(e^x)\) and the mean of \(\log\sin v\) on \((0,\pi)\). Since \(\phi'(m)=1/2\), the residue multiplier is \(4\pi q=\sqrt2\). The bottom and top bounds are respectively \(1/2\) and \(2\pi d=1/2\) after letting \(\eta\downarrow0\). Hence \(\limsup |F(m)|\le1/\sqrt2\). Replacing \(Q/\phi\) by \(1/(z-p_0)\) gives uniform compact bounds since the distances of \(p_0\) from both edges are bounded below on compact subsets. Cauchy's estimate then controls the derivative.

## Inversion and sharpness

For fixed \(\lambda\), close the two conjugate contours in the \(s\)-plane by a left arc of radius greater than \(2\lambda\) and send the radius to infinity. The residue of \(e^s/(s+\lambda)\) is \(e^{-\lambda}\), also valid at \(\lambda=0\). Superpose only after removing the closing arc. The secant bound on the remaining contour is independent of \(\lambda\). The lower contour has reversed orientation, giving the factor \(\operatorname{Im}/\pi\).

On the segment the real part of \(e^z-iz\) is \(\pi/2+x-e^x\sin x=\pi/2-x^2+O(|x|^3)\). The quadratic coefficient is real and equals \(-1\). On the initial arc the derivative in angle is \(1-e^{-a_0}\sin y>0\), while on the final ray the derivative in log radius is \(-e^x\sin a_0<0\). A fixed truncation with \(e^x\sin a_0>\pi\) leaves an \(O(e^{-L}/L)\) tail. The Gaussian integral and \(dz=(1+i)dx\) leave the factor \(|1+i|/\sqrt2=1\) and scale \(e^{-L/2}\sqrt{\pi/t}/\pi=\sqrt{\delta/L}\).

For the matching [full-record construction](bounded_inverse.md), the signed polynomial has zero mean, mean absolute value at most one and first coefficient \(c_N=N/(N+1)\). Uniform phase under the bandlimited kernel gives zero mass and variation at most one. The first data band contributes at most \(4\pi c_N d+o(1)=c_N+o(1)\) in units of \(\delta\). The optimally phased target gives \(2c_N\sqrt{2\pi}|Q_R(m)|\) in units of \(S_t\), tending to \(1/\sqrt\pi\) after taking \(t\to\infty\) first. These indistinguishable probabilities remain indistinguishable on the grid. Taking half-differences for the upper bound and the midpoint of the feasible target interval introduces no further factor of two.
