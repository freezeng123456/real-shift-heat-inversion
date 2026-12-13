# A sharp necessary number of frequencies

Write \(L=\log(1/\delta)\), \(t=L/\pi\), \(l=\log L\), and \(x=\log(s/t)\). The target is \(\int e^{-\lambda}\,d\mu(\lambda)\) for a probability on the nonnegative half-line. Each oracle answer gives \(\int s/(s+\lambda)\,d\mu(\lambda)\) to absolute error \(\delta\). Fix any \(\eta>0\). With at most
\[
 (2/\pi^2-\eta)L\log L
\]
positive real queries, the worst-case absolute error is at least
\[
 c_\eta\sqrt{\delta/L}\ \exp(c_\eta L^{b_\eta})              \tag{1}
\]
for some \(b_\eta>0\) and all sufficiently large L. This includes deterministic adaptive acquisition and finite atomic input measures with no bound on their cardinality. The [matching upper schedule](sharp_schedule.md) gives the full-data asymptotic constant 1 with leading count \(2/\pi^2\). A separate [randomized reduction](random_sharp.md) uses the fixed-site construction here. The proof below does not use an assumption about the location of the chosen queries or the sizes of their gaps.

## Local obstruction

Fix \(0<\gamma<1/2\) and \(0<\rho<1/\pi^2\). For a sufficiently large **fixed** width W depending on \(\rho\), let \(I=(D-W/2,D+W/2)\) where \(\gamma l\le |D|\le(1-\gamma)l\). If there are at most \((1/\pi^2-\rho)LW\) queries in I, there is a signed spectral measure \(\sigma\) of mass zero with
\[
 \left|\frac{d\sigma(te^v)}{dv}\right|\le Cc(1+|v|)e^{-v^2},\qquad
 |H_\sigma(s_j)|\le\delta/2,\qquad
 f_\sigma(1)\ge c'\sqrt{\delta/L}\exp(c'Le^{-|D|}).        \tag{2}
\]
The positive c can be chosen arbitrarily small, independently of the queries. The measures are dominated by a common probability, which is essential for an adaptive transcript.

### Select a finite set of zeros

Use the kernel
\[
 K(x)=-\log|\tanh(x/4)|,\qquad
 \int_{\mathbb R}K(x)\,dx=\pi^2.
\]
Indeed \(K(x)=2\sum_{j\ge1,\ j\ {\rm odd}} e^{-j|x|/2}/j\). It is positive, strictly decreasing on the positive half-line, convex on each side of zero, and locally integrable with a logarithmic singularity. Allow points of a finite set S to lie anywhere in the compact set
\[
 \mathcal D=([-4l,4l]\setminus I)\ \cup\ \{x_j\}_{j=1}^{n},
\]
where \(x_j=\log(s_j/t)\) are all actual sites, including any outside this interval. Maximize
\[
 L|S|-\sum_{\{a,b\}\subset S}K(a-b)
\]
over finite subsets. A maximizer exists. Partition the compact set into a finite number of intervals of length at most one. Within each such interval the pair cost is at least \(K(1)\), so the objective tends to minus infinity uniformly as the cardinality increases for fixed data and L. For each fixed cardinality use upper semicontinuity, with collisions assigned minus infinity.

Put \(u(x)=\sum_{a\in S}K(x-a)\), \(\Phi=L-u\). Adding any allowed point and removing any selected point respectively give
\[
 u(x)\ge L\quad(x\in\mathcal D),\qquad
 \sum_{b\ne a}K(a-b)\le L\quad (a\in S).                   \tag{3}
\]
Every unit interval now contains at most \(1+L/K(1)\) selected points, including far outside the observation range. Moreover, uniformly over unit intervals J,
\[
 \int_J \Phi_-(x)\,dx=O(\log L).                           \tag{4}
\]
To see this, on a gap \((a,b)\) between consecutive selected points remove **both** endpoint terms from u. The remainder is convex on the closed gap and bounded by L at each endpoint by (3). Thus \((u-L)_+\le K(x-a)+K(b-x)\). On either unbounded gap all terms except the nearest one sum to at most L by monotonicity. A piece of gap of length \(h\le1\) contributes at most \(2\int_0^h K=O(h\log(e/h))\). There are \(O(L)\) pieces in J and their lengths sum to one. Concavity proves (4).

The points selected in I cost at most \(\pi^2(1/\pi^2-\rho)LW\) in the integral of u over I. Points outside I contribute \(O(L)\) in total, independently of W, by grouping them in unit bins measured from the closer endpoint and summing the exponentially decreasing kernel tails. Choosing W sufficiently large gives
\[
 \int_I\Phi_+(x)\,dx\ \ge\int_I\Phi(x)\,dx
 \ \ge\ \rho\pi^2 L W/2.                                  \tag{5}
\]
No regularity or separation of the observation sites is needed.

### An analytic function with these values

Form
\[
 B(z)=\prod_{a\in S}\tanh((z-a)/4),\qquad
 F(z)=e^{L+it z} B(z),\qquad m=i\pi/2.
\]
For \(|\Im z|\le\pi\) one has \(|B|\le1\), with equality on the two outer edges. In \(0<y<\pi\), \(F\) has no zeros and \(\log|F|\) is the harmonic extension of \(\Phi\) on the bottom and zero on the top. More explicitly
\[
 \log|F(x+iy)|=\int_\mathbb R
 \frac{\sin y}{2\pi(\cosh(x-v)-\cos y)}\Phi(v)\,dv .           \tag{6}
\]
For each factor this follows from the strip Poisson formula. For completeness, truncate the strip at \(\pm R\), omitting radius r half-disks at the finitely many boundary zeros. The side data for \(\log|\tanh|\) tend uniformly to zero, and the removed arcs cost \(O(r|\log r|)\) at fixed interior points by the upper-half-plane Poisson comparison for a half-disk (or the conformal map \(z\mapsto z+r^2/z\) outside the disk after translation). Equivalently integrate on the strip with bottom at \(\epsilon>0\) and take \(\epsilon\downarrow0\) by local integrability of \(\log|x|\). The constant L on the bottom extends as \(L-ty\).

Put \(G=Le^{-|D|}\), so \(L^\gamma\le G\le L^{1-\gamma}\). By (3) the positive part of \(\Phi\) is supported in I and outside \([-4l,4l]\), and is at most L everywhere. On compact real x and \(0\le y\le\pi\), (6) gives \(\log|F(x+iy)|\le C G\), also at the edges by continuity of \(|F|\). In a fixed disk around m, (4) gives the lower bound \(-O(\log L)\). At m the kernel is \(1/(2\pi\cosh v)\), so (5) yields
\[
 \Re A(m)=\log|F(m)|\ge c_1G,\qquad
 |A^{(j)}(z)|\le C_jG,\quad 1\le j\le3,                    \tag{7}
\]
where A is a local analytic logarithm of F and the derivative estimates apply on a smaller fixed disk. These follow by interior harmonic estimates for \(\Re A\) and the Cauchy–Riemann equations. All constants can depend on the fixed choices \(\rho,\gamma,W\).

### The displaced saddle and its phase

For real \(a,b\) with \(|a|,|b|\le1\), put
\[
 h(z)=c(a+bz)e^{-z^2}B(z),\qquad H(s)=h(\log(s/t)).
\]
This H is the normalized transform of a real signed measure. The keyhole integral of \(H(s)/s\) on the slit plane gives \(d\sigma(te^v)=\pi^{-1}\Im h(v+i\pi)\,dv\), since the Gaussian kills both circular arcs. The total mass is zero by \(H(+\infty)=0\). The Gaussian envelope and (3) give the first two bounds of (2), choosing c small. In particular these conclusions are uniform in the phase coefficients a and b.

Use the same upper Bromwich contour in log coordinates as in [the grid proof](sharp_schedule.md), starting at real part \(-r\) with r small and fixed. Thus a low-frequency hole is never traversed. The upper integral is
\[
 c e^{-L}\int (a+bz)e^{-z^2}\exp\{t(e^z-iz)+A(z)\}\,dz,
\]
with \(\exp A=F\) understood globally. Divide its imaginary part by \(\pi\) for the target value. In a disk around m the phase \(P(z)=t(e^z-iz)+A(z)\) has a stationary point \(z_*=m+O(G/t)\) since the unperturbed derivative has a simple zero there. Apply Rouché on a circle of radius \(C G/t\) using (7). Then
\[
 P(z_*)=t(i+\pi/2)+A(m)+O(G^2/t),\qquad
 P''(z_*)=it+O(G).
\]
Here \(G=o(t)\) is crucial. Move the central segment to \(z=z_*+(1+i)x,\ |x|\le r\), joining its ends by straight segments back to the unperturbed contour. On this segment
\[
 \Re(P(z)-P(z_*))\le -t x^2/2
\]
for small fixed r and large t by the second and third derivative estimates. On the connecting segments, original inner arc and bounded part of the outer ray the unperturbed real phase per t is at most \(\pi/2-c_2r^2\), since the circular part increases to its endpoint, the ray decreases from its start and the connections have length \(o(1)\). The bound \(\log|F|\le CG=o(t)\) preserves exponential smallness there. For the remaining unbounded ray use \(|B|\le1\) and start it at a fixed log radius with \(e^x\sin r>\pi\).

Gaussian rescaling now gives the upper integral as
\[
 c(1+i)e^{-L+P(z_*)-m^2}\sqrt{\pi/t}\,\big(a+bm+o(1)\big).
\]
The error is uniform for bounded a,b by the quadratic bound. The choice \(m=i\pi/2\) allows \(a+bm\) to be any point of the unit circle. Rotate this leading term to positive imaginary direction, without changing S or the interior saddle. Then (7) and \(G^2/t=o(G)\) prove (2).

## From one sparse interval to the leading constant

Take \(\rho,\gamma>0\) so small that \(2(1-2\gamma)(1/\pi^2-\rho)>2/\pi^2-\eta\). Pack disjoint intervals of the fixed width W into the two bands \(\gamma l\le|x|\le(1-\gamma)l\). At least one interval is sparse. In particular the proof forces a separate leading contribution \(1/\pi^2\) on each side of the central frequency, and proportional counts for any fixed subband on this log scale under a rate-optimal budget.

For adaptive deterministic sites, run the algorithm on the exact record of a log-Gaussian probability with density proportional to \(e^{-v^2/2}\) in the v variable. Choose c so that this probability dominates \(|\sigma|\) uniformly for all transcripts. The probability plus and minus \(\sigma\) gives a pair for which all answers of this transcript are allowed, with the target half-gap in (2). Both can be discretized after the transcript to finite atomic probabilities. Truncate log tails to mass \(o(\delta)\) and then round log rates at mesh \(o(\delta)\), giving uniform \(o(\delta)\) errors by the log-coordinate Lipschitz bounds \(1/4,1/e\). The original transcript is still legal by strict slack. If the algorithm only guarantees a query cap on legal atomic data, any prefix of the Gaussian transcript is itself consistent with such data by this same approximation. This proves (1).
