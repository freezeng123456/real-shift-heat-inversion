# Independent check of the precision price

I checked [variable_precision.md](variable_precision.md), including its randomized argument, at SHA-256
`812f834e71220e4e39b13e9a5d46e3f58641e92d64f3f7d47787cd7b2c5513b2`.
I find the limit \(\theta=\sqrt{\log \sqrt 2}\) valid for the stated oracle. The argument below records the steps where a different constant or a loss of uniformity could have arisen. I use the notation and equation numbers of that file.

The model allows free representation of real shifts and free computation. The adversary can fix any admissible error for each distinct \((s,b)\), including mutually inconsistent low and high precision errors. Repeats give identical records. Algorithms are understood to be measurable and to return an estimate almost surely on every legal input. The proof does not measure bit complexity, establish stability in floating point arithmetic or cover an oracle required to return a specified rounding of \(H_\mu\).

## Energy and arbitrary sites

The midpoint strip Poisson measure on the bottom is \(p(v)\,dv\). Indeed under \(t=e^v\) it becomes \(dt/(\pi(1+t^2))\) on \(t>0\). Its mass is \(1/2\), which is important for the constant. The upper boundary data of \(K\) vanish. Moving the bottom to height \(h>0\) and then letting \(h\downarrow0\) is justified by \(0\le K(x+ih)\le K(x)\) and bounded Poisson densities at the midpoint for small \(h\). This gives \(K*p=K(\cdot+m)\). The proposed second expression for \(U\) is harmonic up to the two strip boundaries, since the two singularities in the \(e^{z/2}\)-plane are outside the closed first quadrant. Its boundary data and decay agree with the convolution. By symmetry,
\[
\int p(x)(K*p)(x)\,dx=U(m)=\log(2/\sqrt2).
\]

The following explicit version of (5) works for **all** finite sets satisfying (4), uniformly in \(d\), for \(T\ge2\).
\[
\frac1T\sum_j K(d+m-x_j)\le
 \theta+C\frac{(1+\log T)^2}{T}.
\]
For every unit interval its count \(N\) obeys \(N(N-1)K(1)\le T^2\). Thus distances exceeding \(R=2\log T\) contribute \(O(1/T)\) by geometrically summing the two tails, irrespective of the number of extreme outliers. Inside, the counting measure divided by \(T\) has mass \(O(1+\log T)\). For \(M=\lceil T\rceil\) the added diagonal in its \(K_M\)-energy is at most \(O((1+\log T)^2/T)\), since \(K_M(0)=O(1+\log M)\). Each summand is positive semidefinite by the Fourier transform \(2c/(c^2+\xi^2)\) of \(e^{-c|x|}\). Energy Cauchy–Schwarz against translated \(p\) therefore gives the required bound for the mixed truncated kernel. The replacement error is \(O((1+\log T)/T)\), by
\[
\|K-K_M\|_1=8\sum_{j>M,\ j\ {\rm odd}}\frac1{j^2}=O(M^{-1}).
\]
Only the positive truncated kernel is applied to atoms with their diagonal included.

For the selection step, maxima over subsets exist after merging repeats at the highest precision. Removing one selected index bounds its interaction with the rest by the price paid there. Summing these inequalities counts each pair **twice**, exactly as in (4). Adding an omitted index gives the reverse inequality for that site. Hence even arbitrarily close distinct queries and isolated extremely expensive queries obey both the ray bound and the prescribed reading constraints. No minimum gap is used in this direction.

## Achievability and the normalization

On the upper vertical contour \(w=\sqrt{r/2}(1+i(2d-1))\), one gets \(\Re w^2=2r d(1-d)\) and \(U=\frac12\log(1+d^{-2})\). The derivative of the right side in (8) is \(1-2d+2/[d(1+d^2)]\), strictly decreasing with zero at one. Its maximum value for the original expression is \(-\log 2=-2\theta^2\). This matches the lower ray constant without a factor of two. The inversion normalization in (6) follows since the opposite vertical integrals on the positively oriented rectangle are equal and the residues sum to \(e^{-\lambda}\), also when \(\lambda=0\).

For fixed finite truncation radius \(R\), the limiting design energy \(\mathcal E(\nu_R)\) is strictly below one by positivity and the removed mass. The lower spacing \(c/T\) and the summable bound for the nearest \(Th/c\) neighbors give uniform integrability of the off-diagonal energy at \(h\downarrow0\). Rounding (9) adds \(O_R(T)\) to price, so \(T=\sqrt B\) already fits eventually for each fixed \(R\).

On \(\Re\zeta=\tau\), the integrand for the interpolation remainder is bounded by \(C T^2/[(1+|\zeta|)|\zeta-w|]\). Its integral is uniformly \(O(T^2)\) since \(\Re w=a>\tau\) stays separated and \(w\) ranges on a compact arc. At a node the apparent pole cancels by continuity. Shifting the denominators increases \(|B_j(u_j)|\) relative to the unshifted product. Thus each noise contribution is bounded by \(C_R |B_j(w)|\). Capping the kernel at a fixed height makes the deleted single term uniformly \(O(1/T)\) on the normalized scale. The missing limiting integral tends to zero uniformly by the bounded site density and the integrability of the real \(K\). These checks also handle a contour through a node. The upper bound follows with arbitrary fixed exponent slack before sending \(B\) to infinity.

## Interior saddle and phase

For the selected zeros and **any** placement of both auxiliary groups, the count per unit interval of \(2\log(u/\sqrt r)\) is \(O(T)\). Hence
\[
\sup_{q>0}T^{-1}\sum_u\operatorname{sech}\log(u/q)\le C.
\]
The identity for \(D\) in the proof then gives \(V(a,a)\le C\sqrt a\) for small \(a\) and \(V(a,a^2/4)\le C\) globally. Here the factors \(a/|w|\) are at most \(\sqrt a\) and \(2/\sqrt5\) respectively, bounded away from one in the indicated ranges. These estimates hold before placing the second group. At \(a_0=\epsilon/6\) the first group alone gives \(D\ge 2a_0/(5+a_0^2)>a_0/3\) for \(h\le1\). It follows that \(G(a_0)\le-\epsilon^2/36\). The two endpoint lower bounds approach zero at the left and infinity at the right, so the endpoints can be chosen strictly worse for minimization, uniformly in the queried sites. There is no assumption of a minimum over the entire positive axis.

For explicit separation let \(L=2a_+-a_-/2\) and take the second group at equally spaced midpoints on that interval. Choose
\[
0<d<\min\{a_-/2,\ \epsilon/(16L)\}.
\]
For all sufficiently large \(T\), every \([a-d,a+d]\) with \(a\in[a_-,a_+]\) contains at least \(\epsilon T d/L\) such points. For each one
\[
-D_h(a+i\sqrt h,u)\big|_{h=d^2}
 =\frac12\left(\frac1{(a-u)^2+d^2}-\frac1{(a+u)^2+d^2}\right)
 \ge\frac1{8d^2}.
\]
Consequently \(F_h(a,d^2)>0\) uniformly. On the ray each auxiliary zero costs at most \(\operatorname{artanh}(1/\sqrt2)\) in log amplitude. With the energy bound this gives \(G(a)\ge-\theta-2(\epsilon+T^{-1})\operatorname{artanh}(1/\sqrt2)-O((1+\log T)^2/T)\). Pick \(H\) so large that \(a_+^2-H\) is below this lower bound by at least one. Thus every maximizer is below \(H\), and the tail beyond \(\sqrt H\) has both an exponential gap and Gaussian integrability.

The contribution \(D_{hh}\) is positive, decreasing in \(h>0\) and bounded below at \(H\) on the compact set \(a\in[a_-,a_+]\), \(u\in[1,2]\). This gives \(-F_{hh}\ge c_\epsilon>0\) down to zero from above. Strict concavity, the derivative at \(d^2\) and the tail bound yield the unique interior \(h(a)\). Smoothness follows by the implicit function theorem, even when a real zero coincides with \(a\). The endpoint comparison now puts a minimum of \(G\) in the interior, so both first partials vanish there.

On a disk of radius less than \(\min(a_-,d)/2\) about \(w_*\), the logarithmic derivative \(2u/(w^2-u^2)\) and its next two derivatives are uniformly \(O_\epsilon(\min(u,u^{-1}))\). The unit-interval bound makes their sums divided by \(T\) bounded, including if the number of zeros is of order \(T^2\). For the local complex phase this proves \(P'(w_*)=0\) and \(0<c_\epsilon\le\Re P''(w_*)\le |P''(w_*)|\le C_\epsilon\), using harmonicity and \(-4h_* F_{hh}\) for the real part. On \(y\ge0\), \((y^2-h_*)^2\ge d^2(y-y_*)^2\). Thus after \(v=\sqrt T(y-y_*)\) the remainder outside a fixed \(v\)-window is bounded by a uniform Gaussian tail plus an exponentially small term. On each fixed window the cubic remainder is \(O_\epsilon(|v|^3/\sqrt T)\). This proves the uniform saddle estimate including complex phases.

For \(|z|\le [1+(1+a_+)/d]^{-1}\), set \(C_0=\Im z/y_*\), \(A=\Re z-a_*C_0\). Both are real with modulus at most one and \(A+C_0w_*=z\). Choosing the phase of \(z\) to cancel all leading factors leaves a strictly positive constant times \(T^{-1/2}e^{T G(a_*)}\) for the sum of the conjugate saddles. The keyhole sign is positive, since \(\Im[H(-\lambda+i0)/(-\lambda)]=-\Im H(-\lambda+i0)/\lambda\). On the cut the product has modulus one, and the rational factor alone gives the integrable log-coordinate envelope. On positive real shifts its modulus is at most \(cw/(1+w)^3\le 4c/27\), sufficient for the reading slack. Decay at infinity gives zero signed mass.

## Adaptive prior, clipping and stopping

* The witness envelope costs \(O(e^{-3B})\) for moving both log tails. On each panel of width at most one the parameter-two ellipse has imaginary height at most \(3/8<\pi/2\). The two analytic kernels have modulus at most one there for every real \(s>0\). The interpolation error \(O(B\,2^{-6B})\) is \(o(e^{-B})\), after integrating against the bounded variation witness. Reproduction of constants and the cardinal bound give zero mass and \(\|d\|_2\le\|d\|_1=O(B)\) on a common support of size \(O(B^2)\).
* Replacement of any negative weight by resetting the full vector has probability at most \(J e^{-B^2/2}\). Rounding in log shift costs at most \(e^{-B}/8\) for every probability reading. The clipped noise costs at most \(e^{-b}/2\). These statements hold for the full fixed legal record, including at shifts never queried.
* Infinitely many grid noises will typically be clipped. The coupling needs agreement only among visited bins. Conditional on the past and the random seed, a fresh bin in the auxiliary experiment still has independent standard normal noise. There are at most \(B\) such innovations before crossing, so the chance of any visited clipping is at most \(2B e^{-1/(8\alpha^2)}\). Prior to the first discrepancy the legal algorithm chooses the same bins. This reasoning does not condition the Gaussian covariance calculation on the success of the coupling.
* Conditional Gaussian updates use the rounded row, the bin price \(m_b\), and a fresh noise once per bin. A repeated bin, the stopping decision and the prospective over-budget request are all known from the history and seed. For the witness, the paid \(b\) must be used in the subset selection. The row rescaling then costs only \(e^{m_b-b}\le e\), even when \(m_b>B\). The \(o(e^{-B})\) approximation similarly becomes \(o(1)\). Therefore \(\|Md\|_2=O(\sqrt B)\) and \(\alpha\ge c B^{-3}\) give exactly the power \(B^{-4}T^{-1/2}=T^{-17/2}\) in (14). A transcript-specific witness is used only for a deterministic covariance inequality.
* Projection of the estimate to \([0,1]\) reduces legal loss. For the auxiliary normal target, any projected estimate still has conditional absolute risk at least \(\sqrt{2/\pi}\) times its conditional standard deviation. Restricting to the return event is valid because the flag is included in the transcript. The auxiliary target has second moment at most \(1+\alpha^2 J\), so Cauchy–Schwarz bounds transfer on the discrepancy event by \(O(e^{-cB^2})\). Markov's inequality is applied to the legal experiment only, at test cost \((1+\eta)B_0\). Its fixed positive return probability suffices before sending \(\eta\) to zero.

The deterministic upper bound and randomized converse therefore match at the leading exponent. At the specified loss \(C\sqrt{e^{-L}/L}\), the leading price is \(L^2/(4\theta^2)=L^2/(2\log 2)\). This inversion does not resolve lower-order terms.
