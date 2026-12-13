# Scalar heat recovery on a fixed interval

The sharp scalar result in [mass.md](../../outputs/Renewal/mass.md) allows arbitrarily many independent spectral locations at every scale. A fixed-domain elliptic path has fewer low eigenvalues. The following bound uses that fact alone. It concerns the same scalar heat response and the same absolute tolerance on each normalized scalar reading.

Write \(x=T\lambda,\ z=sT,\ L=\log(1/\delta)\). Suppose each admissible positive spectral measure \(\mu\) has mass at most one, is discrete, and its **distinct** dimensionless support points satisfy
\[
 N_\mu(X)=\#\{x\in\operatorname{supp}\mu:x\le X\}\le C(1+\sqrt X),\qquad X\ge0.
\]
The constant is independent of mesh size. The target is \(\int e^{-x}\,d\mu(x)\). At positive \(z\) the reading is \(\int z/(z+x)\,d\mu(x)\) with arbitrary additive error of magnitude at most \(\delta\).

## Claim

Use \(m\) equally spaced dimensionless shifts in \([L,2L]\), including the endpoints. For \(m\asymp L/\log L\) the worst-case error of the feasible-target midpoint satisfies
\[
 E_m\le \delta+\exp(O(m))\big[\delta+(L/m^2)^m\big]. \tag{1}
\]
Constants depend only on \(C\) and the bounds in \(\asymp\). Consequently

* \(m=\lceil L/(\log L-2\log\log L)\rceil\) yields \(\delta\exp(O(L/\log L))=\delta^{1-o(1)}\).
* \(m=\lceil (L/2)/(\log L-3\log\log L)\rceil\) already gives \(o(\sqrt{\delta/L})\). Indeed \(m\log(m^2/L)-L/2\ge m(\log\log L-\log 4)\).

Both statements are asymptotic. They are upper bounds on information cost. They give neither optimal query counts on paths nor a runtime guarantee. Evaluating the midpoint requires solving a constrained inverse problem. No knowledge of the support points and no eigenvalue queries are used by the observation design.

## Proof

Take any two feasible measures and let \(\sigma\) be half their difference. Then \(\|\sigma\|_{\rm TV}\le1\), and \(h(z)=\int z/(z+x)\,d\sigma(x)\) has magnitude at most \(\delta\) at every site. Let \(R=m^2\). For the union \(B\) of the two supports truncated at \(R\), define
\[
 p(z)=\prod_{x\in B}\frac{z+x}{R+x},\qquad H(z)=p(z)h(z).
\]
This auxiliary polynomial can depend on the two feasible measures. Its sole purpose is to bound their target gap. In \(|z|\le R/2\) the product \(H\) is analytic and bounded by one. For \(x\in B\) cancel the pole to obtain the factor \(z/(R+x)\) times the remaining product, each factor bounded by one. For \(x>R\), \(|z/(z+x)|\le1\). This also handles a point at zero by continuation. The series converges locally uniformly there. For sufficiently large L every site is inside this disk and \(|H(z_j)|\le\delta\).

On \(|z|\le2L\), degree \(m-1\) Lagrange interpolation from the sites costs
\[
 \sum_j|\ell_j(z)|\le
 \frac{[8(m-1)]^{m-1}}{(m-1)!}\le (8e)^{m-1}.
\]
Each numerator factor has magnitude at most \(4L\), and the denominator of the \(j\)-th cardinal polynomial has magnitude \((L/(m-1))^{m-1}j!(m-1-j)!\) for \(0\le j<m\). In the contour formula for the interpolation remainder on \(|w|=R/2\), each factor \((z-z_j)/(w-z_j)\) has magnitude at most \(16L/R\) for large L. The remaining integral costs at most two. Thus
\[
 |H(z)|\le (8e)^{m-1}\delta+2(16L/R)^m\qquad (|z|\le 2L). \tag{2}
\]

Choose \(r\in[L,2L]\) at distance at least one from every support point in \([0,4L]\). The excluded intervals have total length \(O(\sqrt L)\). Use the circle \(\Gamma\) of real diameter \([-r,1]\), which satisfies \(1\le|z|\le2L\) and \(\Re z\le1\). For \(x\le4L\), the distance from \(-x\) to this circle is \(\min(1+x,|r-x|)\ge1\). Those factors of \(1/p\) cost at most \(\exp(O(\sqrt L\log L))\). For \(4L<x\le R\) the corresponding inverse factor costs at most \(4R/x\). Writing \(N_B\) for the count in the union,
\[
 \sum_{\substack{x\in B\\x>4L}}\log(4R/x)
 \le N_B(R)\log 4+\int_{4L}^R N_B(y)\,\frac{dy}{y}
 =O(\sqrt R).
\]
Hence \(\sup_\Gamma |1/p|\le e^{O(m)}\). No separation between eigenvalues is required.

The residues of \(e^z h(z)/z\) inside \(\Gamma\) give precisely the signed heat sum over \(x<r\), including any atom at zero. The omitted tail has magnitude at most \(e^{-r}\le\delta\). The contour length is \(\pi(r+1)\), and \(|e^z/z|\le e\). Combine this with (2) and the estimate on \(1/p\) to obtain (1) for the signed half-gap. Taking the midpoint of the extreme feasible target values proves the claim.

## Elliptic path and lower error scale

For the Dirichlet difference matrix on \([0,1]\) with \(n\) interior nodes, mesh \(1/(n+1)\) and edge coefficients \(a_e\in[a_-,a_+]\), \(a_->0\), the quadratic form dominates \(a_-\) times the constant-coefficient form. Its ordered eigenvalues obey
\[
 T\lambda_k\ge 4Ta_-(n+1)^2\sin^2\!\left(\frac{\pi k}{2(n+1)}\right)\ge 4Ta_- k^2.
\]
Thus the required count holds for every unit source, including a single fixed physical source sampled on each mesh. For the cell-centered Neumann path of mesh \(1/n\), the constant mode adds one point and the same calculation applies to \(1\le k<n\). Time and ellipticity bounds are fixed.

If constant edge coefficients in a nontrivial interval are allowed and an interior constant field places at least \(\kappa>0\) of the fixed source's spectral mass in a compact interval \([d,D]\subset(0,\infty)\) uniformly in the mesh, there is also a mesh-uniform lower bound \(\Omega(\delta)\) with the entire scalar record. Compare that field to its multiple \(e^\delta\). The normalized scalar readings change by at most \(\delta/4\) by differentiation in the log multiplier, so they share a legal midpoint record. The heat response changes by at least \(\kappa d e^{-eD}\delta\) for \(0<\delta<1\) small enough to stay in the admissible coefficient range. For example the normalized samples of \(\sin(\pi x)\) on the Dirichlet path have all mass in the first mode for the constant field. This lower bound matches the exponent of \(\delta\) in (1) and leaves the subpower factor unresolved. It excludes a source confined to a known zero mode, for which heat recovery can be trivial.
