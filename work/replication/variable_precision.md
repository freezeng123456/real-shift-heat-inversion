# Paying for precision changes the sharp complexity

Let \(\mu\) be a probability on \([0,\infty)\). Querying \((s,b)\), with real \(s>0\) and \(b\ge1\), costs \(b\) and returns a fixed record satisfying
\[
 |Y(s,b)-H_\mu(s)|\le e^{-b},\qquad
 H_\mu(s)=\int\frac{s}{s+\lambda}\,d\mu(\lambda).
\]
There is no precision ceiling. There is no assumed relation between errors at distinct argument pairs. The loss is absolute error for \(f_\mu=\int e^{-\lambda}\,d\mu\). Computation and representing the shifts are free. Use natural logarithms.

**Theorem.** Let \(E(B)\) denote minimax worst expected loss under a worst expected total cost bound \(B\), with the input and admissible record fixed before any randomization. Then
\[
 \lim_{B\to\infty}\frac{-\log E(B)}{\sqrt B}
 =\theta,\qquad \theta=\sqrt{\log\sqrt 2}.
 \tag{1}
\]
The same limit holds for deterministic algorithms, hard budgets and integer precisions. The lower bound uses finite atomic probabilities. The upper bound uses fixed sites and linear reconstruction.

Thus the least cost for error at most \(C\sqrt{e^{-L}/L}\), for any fixed \(C>0\), is
\[
 \left(\frac{1}{2\log 2}+o(1)\right)L^2.
 \tag{2}
\]
This determines the leading log-error exponent and cost, without claiming a multiplicative asymptotic for \(E(B)\). The fixed precision in [the site-count theorem](sharp_count.md) is essential. Increasing precision near the central shifts overcomes the cost of omitting long tails. Even a common precision of order \(L\) with a sufficiently large constant gives order \(L^2\) cost, as follows by raising every precision in the construction below to its maximum.

## 1. Energy and the distinguished potential

Write \(T=\sqrt B\), \(r=1/(4\theta)\), \(s=Tw^2\) with \(\Re w>0\), and for real \(u>0\) put
\[
 D(w,u)=\log\left|\frac{w+u}{w-u}\right|,\qquad
 z=2\log(w/\sqrt r),\quad x=2\log(u/\sqrt r).
\]
Then \(D(w,u)=K(z-x)\) for \(K(z)=-\log|\tanh(z/4)|\). On the real line
\[
 K(x)=2\sum_{j\ge1,\ j\ {\rm odd}}e^{-j|x|/2}/j .
\]
Each partial sum \(K_M\) through \(j\le M\) is positive semidefinite, since \(e^{-c|x|}\) has nonnegative Fourier transform. Write \(\mathcal E(\nu)=\iint K(x-v)\,d\nu(x)\,d\nu(v)\).

Put \(p(x)=1/(2\pi\cosh x)\), \(m=i\pi/2\). The following identities fix both constants in the theorem.
\[
 \begin{split}
 (K*p)(x)&=K(x+m),\\
 U(z):=\int K(z-v)p(v)\,dv
 &=\log\left|\frac{e^{z/2}+e^{i\pi/4}}{e^{z/2}-e^{-i\pi/4}}\right|,\qquad 0\le\Im z\le\pi,\\
 \mathcal E(p\,dx)&=U(m)=\log\sqrt2=\theta^2 .
 \end{split}                                                   \tag{3}
\]
Indeed \(K\) is harmonic in the open upper strip, with zero top data and an integrable log singularity on the bottom. At height \(\pi/2\) its bottom Poisson kernel is \(p\), by the map \(z\mapsto e^z\). One may first move the bottom to height \(h>0\) and pass to zero by integrability. This gives the first equality. Both sides of the second are bounded harmonic functions with those same bottom values \(K(x+m)\), zero on top, and decay at both ends. For the integral these statements follow by convolution, using \(0\le K(x+iy)\le K(x)\). The last equality now follows by symmetry.

Here is a consequence that allows arbitrary clusters and outliers. For any finite set of log sites \(x_j\) with
\[
 \sum_{i\ne j} K(x_i-x_j)\le T^2,                              \tag{4}
\]
one has uniformly over real \(d\)
\[
 T^{-1}\sum_j K(d+m-x_j)\le\theta+o(1).                       \tag{5}
\]
Each unit interval contains at most \(1+T/\sqrt{K(1)}\) points, by (4). Restrict to \(|x_j-d|\le R\) for fixed \(R\), losing \(O(e^{-R/2})\) in (5). The restricted counting measure divided by \(T\) has \(K_M\)-energy at most \(1+O_R(K_M(0)/T)\) including the diagonal. Its mixed \(K_M\)-energy with \(p(\cdot-d)\,dx\) is bounded by \(\theta\sqrt{1+O_R(K_M(0)/T)}\) by Cauchy–Schwarz. Replacing \(K_M*p\) with \(K*p\) costs at most \(O_R(\|p\|_\infty\|K-K_M\|_1)\). Take \(T\), then \(M\), then \(R\) to infinity and use (3).

For later use the inversion formula, on any vertical line \(w=a+iy\) with \(a>0\), is
\[
 f_\sigma=\frac1\pi\int_{-\infty}^\infty
       e^{Tw^2}H_\sigma(Tw^2)\frac{dy}{w}.                    \tag{6}
\]
For each \(\lambda\) integrate \(e^{Tw^2}w/(w^2+\lambda/T)\) around the rectangle with sides \(\Re w=\pm a\), sending its height to infinity. Its residues sum to \(e^{-\lambda}\), including at \(\lambda=0\), and the two vertical integrals agree by oddness. Superposition is valid for finite signed measures by
\[
 |H_\sigma(Tw^2)|\le\|\sigma\|_{\rm TV}\,|w|/\Re w,
 \tag{7}
\]
which follows from the distance of \(w^2\) to the negative real axis.

## 2. A fixed design meeting the exponent

The ideal log-site measure per unit \(T\) is \(p(x)\,dx/\theta\). On the upper half of the line \(a=\sqrt{r/2}\), write
\[
 q=we^{-i\pi/4}/\sqrt r=d+i(d-1),\qquad d\ge1/2 .
\]
Then (3) gives
\[
 2\theta\big(\Re w^2-U(z)/\theta\big)
 =-d(d-1)-\log(1+d^{-2})\le-2\theta^2 .                       \tag{8}
\]
The right side before the inequality is strictly concave and has its maximum at \(d=1\). The lower half follows by reflection. This line in \(w\) describes a parabola in the original shift.

Fix \(\eta>0\). Truncate (6) to \(|y|\le Y\) for fixed \(Y\) with \(a^2-Y^2<-\theta-1\). By (7) the discarded error is exponentially smaller than required. Restrict the ideal measure to \([-R,R]\), calling the result \(\nu_R\), with \(R\) sufficiently large for its potential to differ from the full one by at most \(\eta\) uniformly on the compact contour. This follows from \(K(\Re z-v)\) decay. Use \(n=\lfloor T\nu_R(\mathbb R)\rfloor\) midpoint quantiles \(x_j\) of its normalized distribution, \(u_j=\sqrt r\,e^{x_j/2}\). Take
\[
 s_j=T u_j^2,\qquad b_j=1+\left\lceil\sum_{k\ne j}K(x_j-x_k)\right\rceil .
 \tag{9}
\]
The empirical measures divided by \(T\) converge weakly to \(\nu_R\), with adjacent gaps bounded below by \(c/T\). Consequently the cost divided by \(T^2\) converges to \(\mathcal E(\nu_R)\le1\) and the maximum precision is \(O_R(T)\). For the singularity, neighbors at distance at most \(h<1\) cost at most \(C T h\log(e/h)\) per site by summing \(C+\log(T/(c k))\) through \(k\le Th/c\) on either side. Away from the diagonal use weak convergence.

For clarity the following interpolation gives an actual linear estimator. Let \(\tau=T^{-2}\) and put
\[
 B_A(w)=\prod_{k\in A}\frac{w-u_k}{w+u_k-2\tau},\qquad
 B_*(w)=B_{\{1,\ldots,n\}}(w),\qquad B_j(w)=B_{\{1,\ldots,n\}\setminus\{j\}}(w).
\]
All factors have modulus at most one on \(\Re w>\tau\). For large \(T\) all nodes are in that half-plane. In particular \(|B_j(u_j)|\ge e^{-b_j}\). Replace \(H_\mu(Tw^2)\) in the truncated (6) by
\[
 (1+w)^2\sum_{j=1}^n \frac{Y(s_j,b_j)}{(1+u_j)^2}
                  \frac{B_*(w)}{(w-u_j)B_*'(u_j)} .           \tag{10}
\]
The values at nodes are understood by continuity. For the exact data remainder, integrate
\[
 \frac{H_\mu(T\zeta^2)}{(1+\zeta)^2 B_*(\zeta)(\zeta-w)}
\]
around the half-plane \(\Re\zeta>\tau\). The semicircle vanishes by (7) for each fixed design. On the boundary \(|B_*|=1\), so the integral is \(O(T^2)\) uniformly on the compact contour by (7) and integrability of \(|1+\zeta|^{-1}|\zeta-w|^{-1}\). Residues at \(w,u_j\) give an exact-data error of at most \(C T^2 |B_*(w)|\). The error from noise is at most \(C_R\sum_j|B_j(w)|\), since
\[
 \frac{B_*(w)}{(w-u_j)B_*'(u_j)}
 =\frac{2u_j-2\tau}{w+u_j-2\tau}\frac{B_j(w)}{B_j(u_j)} .
\]

Uniformly on the upper compact contour and also after deleting any one node,
\[
 -T^{-1}\log|B_A(w)|\ \ge\ U(z)/\theta-2\eta
\]
for all large \(T\), where \(A\) is the full set or such a deletion. Indeed moving the denominator by \(2\tau\) costs \(O_R(\tau)\) on this scale. Truncating \(K\) from above gives a continuous kernel on the product of the compact sets, so weak convergence is uniform in \(w\) and deleting a term costs \(o(1)\). The truncation error in the limiting integral tends uniformly to zero by bounded density and \(K(z-v)\le K(\Re z-v)\). Reflection gives the lower half. Equations (6) and (8) now bound the loss by \(O_R(T^2)e^{-(\theta-2\eta)T}\). If necessary use \(T=(1-\eta)\sqrt B\) to meet a hard budget. Letting \(\eta\downarrow0\) proves the achievable half of (1).

## 3. A witness for every design

Consider any finite list \((s_j,b_j)\) of total cost at most \(B=T^2\). For each fixed \(\eta>0\), the construction below gives a signed measure of total mass zero with
\[
 \begin{gathered}
 |H_\sigma(s_j)|\le e^{-b_j}/2,\qquad
 f_\sigma\ge c_\eta T^{-1/2}e^{-(\theta+\eta)T},\\
 |d\sigma(Te^v)|\le C e^{-|v|/2}\,dv.                         \tag{11}
 \end{gathered}
\]
All bounds are uniform over the design. The proof has to handle two risks. Arbitrarily precise sites can overconstrain a fixed saddle, and the two conjugate contributions can cancel.

### Select zeros by precision

At a repeated site use the maximum precision. Set \(x_j=\log(s_j/(Tr))\), and choose a subset \(S\) maximizing
\[
 \sum_{j\in S}b_j-\sum_{\{i,j\}\subset S}K(x_i-x_j).
\]
Removal gives \(\sum_{i\in S\setminus\{j\}}K(x_i-x_j)\le b_j\) for \(j\in S\), hence (4). Addition gives \(\sum_{i\in S}K(x_i-x_j)\ge b_j\) for \(j\notin S\). Thus the factors \((w-u_j)/(w+u_j)\) for \(j\in S\), with \(u_j=\sqrt{s_j/T}\), meet every required reading bound in modulus. Equation (5) controls the loss of log amplitude on the entire ray \(w=a+ia\).

### Find a saddle uniformly separated from the real axis

Add two groups of auxiliary factors of this same form, each with \(\lceil\epsilon T\rceil\) positive zeros, where \(0<\epsilon<1/4\) is fixed and small depending on \(\eta\). Multiplicities are allowed. Take the first group in \([1,2]\), and specify the second below. Use \(u\) for all the selected and auxiliary zeros. Write
\[
 V(a,h)=T^{-1}\sum_u D(a+i\sqrt h,u),\qquad
 F(a,h)=a^2-h-V(a,h),\qquad G(a)=\max_{h\ge0}F(a,h).
\]
Values at zeros are interpreted by limits. By (5) and the boundedness of \(D(a+ia,u)\), uniformly in \(a>0\),
\[
 G(a)\ge F(a,a^2)\ge-\theta-O(\epsilon)-o(1).                 \tag{12}
\]
The auxiliary factors can only reduce readings at positive real sites.

There is a fixed compact interval \([a_-,a_+]\subset(0,\infty)\), depending on \(\epsilon\) alone, with \(G\) larger at either endpoint than at \(a_0=\epsilon/6\) in its interior. To see this, every unit interval in \(2\log(u/\sqrt r)\) contains \(O(T)\) zeros, including both auxiliary groups wherever placed. Use
\[
 D(w,u)=\operatorname{artanh}\left(\frac{\Re w}{|w|}\,
                     \operatorname{sech}\log\frac{u}{|w|}\right).
\]
Summing by unit intervals gives \(V(a,a)\le C\sqrt a\) for small \(a\) and \(V(a,a^2/4)\le C\) for all \(a>0\). Thus \(G(a)\ge a^2-a-C\sqrt a\) near zero and \(G(a)\ge3a^2/4-C\) at infinity. At \(a_0\), each first-group term is at least \(a_0/3\) for \(h\le1\), since \(D\ge2a_0u/(a_0^2+h+u^2)\). For \(h\ge1\) use \(F\le a_0^2-1\). Hence \(G(a_0)\le-\epsilon^2/36\), as needed.

Place the second group equally spaced on \([a_-/2,2a_+]\). For fixed \(a\) each summand
\[
 D(a+i\sqrt h,u)=\tfrac12\log\frac{(a+u)^2+h}{(a-u)^2+h}
\]
is strictly decreasing and strictly convex in \(h>0\). Moreover for some fixed small \(d>0\), uniformly in \(a\in[a_-,a_+]\), \(F_h(a,d^2)>0\). There are at least \(c\epsilon T d\) second-group points within distance \(d\) of \(a\) for large \(T\), and at each one \(-D_h\ge c'/d^2\) there. Choose \(d\) small enough to dominate the derivative \(-1\). By (12) and \(F\le a_+^2-h\) the maximizing \(h\) lies below a fixed \(H\), which can be enlarged freely. Strict concavity now gives a unique smooth maximizer \(h(a)\in(d^2,H)\). On \([d^2/2,H]\), \(-F_{hh}\ge c_\epsilon>0\) by the first auxiliary group. The same lower bound holds down to \(h>0\) by the explicit expression for \(D_{hh}\).

Take an interior minimum of \(G\) on this interval of \(a\), and denote its arguments by \(a_*,h_*\). Put \(w_*=a_*+iy_*\), \(y_*=\sqrt{h_*}\). Both first derivatives of \(F\) vanish there. On a fixed disk around \(w_*\), use a local analytic phase
\[
 P(w)=w^2+T^{-1}\sum_u\log\frac{w-u}{w+u}.
\]
Its real part at \(a+iy\) is \(F(a,y^2)\), so \(P'(w_*)=0\) and \(\Re P''(w_*)=-4h_*F_{hh}(a_*,h_*)\ge c_\epsilon>0\). The second and third complex derivatives are uniformly bounded on a smaller fixed disk. Indeed each log derivative and its first two derivatives are \(O_\epsilon(\min(u,1/u))\) there, and the unit interval bound sums this after division by \(T\). Along the line \(a=a_*\) strict concavity gives a uniform quadratic drop around each of \(\pm y_*\) and a fixed drop away from them for \(0\le y^2\le H\), using
\[
 F(a_*,y^2)\le G(a_*)-c_\epsilon(y^2-h_*)^2.
\]
For the remaining tails use \(F\le a_+^2-y^2\) and take \(H\) sufficiently large in light of (12).

### Realize the signed measure and control the phase

For real \(|A|,|C_0|\le1\) and small fixed \(c>0\), define
\[
 H(s)=c\,\frac{w(A+C_0 w)}{(1+w)^4}\prod_u\frac{w-u}{w+u},
 \qquad w=\sqrt{s/T}.
\]
A keyhole contour for \(H(s)/s\) on the slit plane gives \(H=H_\sigma\) with
\[
 d\sigma(Te^v)=\pi^{-1}\Im H(-Te^v+i0)\,dv .
\]
All factors in the product have modulus at most one on the closed right half-plane. The rational prefactor is \(O(\min(|w|,|w|^{-2}))\) there, which kills both circular arcs and proves the envelope in (11). Since \(H(+\infty)=0\), the mass vanishes. Small \(c\) gives the reading slack.

By (6) the two halves of the contour are complex conjugates. On the upper half the saddle calculation above gives
\[
 f_\sigma=\frac{2c}{\pi}\Re\left[
 e^{T P(w_*)}\sqrt{\frac{2\pi}{T P''(w_*)}}
 \left(\frac{A+C_0 w_*}{(1+w_*)^4}+o(1)\right)\right].
\]
Use the square root with positive real part. Indeed on \(y=y_*+v/\sqrt T\) the phase increment times \(T\) is \(-P''(w_*)v^2/2+O_\epsilon(|v|^3/\sqrt T)\) for bounded \(v\). The uniform quadratic and tail bounds justify the formula uniformly. Since \(\Im w_*\ge d\) and \(w_*\) remains bounded, \(A+C_0 w_*\) can take every value in a disk of fixed positive radius about zero. Choose its phase to make the leading term positive real. Choosing \(\epsilon\) small enough in (12) proves (11).

## 4. Adaptive randomization and expected cost

Here the record must be fixed before drawing the algorithm's seed. A pair of measures depending on that seed would be insufficient. We adapt the [common finite prior argument](random_sharp.md) to different precisions. The only precision ceiling used in this proof is the cost of the transcript being tested.

Fix the test cost \(B=T^2\). Observe the algorithm through return or until it requests a query that would cross \(B\). Before crossing, \(b\le B\) and the number of queries is at most \(B\). Put \(\Delta=e^{-B}\), \(R(s)_i=s/(s+\lambda_i)\), \(v_i=e^{-\lambda_i}\). There exist fixed positive spectral nodes \(\lambda_i\), \(1\le i\le J=O(B^2)\), such that every witness (11) has real coefficients \(d\) satisfying
\[
 \mathbf1^Td=0,\quad \|d\|_2\le C B,\qquad
 \sup_{s>0}|R(s)d-H_\sigma(s)|+|v^Td-f_\sigma|=o(\Delta).      \tag{13}
\]
To see this, move all mass outside \(|\log(\lambda/T)|\le 6B\) to log coordinate zero, at variation cost \(O(e^{-3B})\). Partition this log interval into \(\lceil12B\rceil\) equal panels. Use \(k=\lceil6B\rceil\) Chebyshev roots on each panel, integrating the cardinal polynomials against the moved signed measure to obtain \(d\). Constants are reproduced. Each cardinal polynomial is bounded by two on its panel by its discrete cosine expansion. Thus \(\|d\|_1=O(B)\). In the log variable both kernels are analytic and bounded by one up to imaginary height \(\pi/2\) on both sides. The parameter-two Bernstein ellipse fits in that strip, so the Chebyshev truncation error is \(O(2^{-k})\) by the geometric coefficient bound. Interpolation increases this by at most \(1+2k\), proving (13).

Let \(P_0=I-\mathbf1\mathbf1^T/J\), \(a_0=\mathbf1/J\), \(\alpha=1/(JB)\). In an auxiliary experiment use weights \(a=a_0+\alpha P_0 Z\) with \(Z\sim N(0,I_J)\). For \(b\le B\) round \(\log(s/T)\) to its nearest multiple \(k\Delta\), breaking ties deterministically, set \(m_b=\lceil b\rceil\), and return
\[
 R(Te^{k\Delta})a+\alpha e^{-m_b}\xi_{k,m_b}.
\]
Use independent standard normals for the countably many bins \((k,m_b)\), independent of the weights and seed. Repeats are deterministic. To obtain a legal distribution replace any weight vector with a negative entry by \(a_0\), clip all the noise variables to \([-1/(2\alpha),1/(2\alpha)]\), and for \(b>B\) supply exact values of the legal measure. The log derivative of every probability reading is at most \(1/4\), so rounding costs at most \(\Delta/8\) and clipped noise at most \(e^{-b}/2\). This defines fixed admissible records. Through the test cost, auxiliary and legal transcripts and targets agree except on an event of probability
\[
 \le 2J e^{-B^2/2}+2B e^{-1/(8\alpha^2)} .
\]
The union bound only counts fresh bins along the auxiliary transcript, since each unused noise is independent of the preceding choices. As usual one may extend decision rules by a dummy return on histories inconsistent with a legal record on the common finite support, a finite linear feasibility check including agreement on repeated queries.

Condition on the seed and the auxiliary transcript, including its return flag. Form a matrix \(M\) with one row \(e^{m_b}R(Te^{k\Delta})P_0\) per fresh bin. The conditional covariance of \(Z\) is \((I+M^TM)^{-1}\). This follows inductively by subtracting the prior mean reading, rescaling by \(e^{m_b}/\alpha\) and completing the square at each fresh bin. Choices and stopping depend only on the known history and seed. There is no further likelihood term for repeats or for stopping.

For each transcript apply (11) to the rounded sites with the **actual** precisions paid, including any repeats. By (13), \(P_0d=d\), \(\|Md\|_\infty=O(1)\) since \(m_b\le b+1\), and \(|v^Td|\ge c_\eta T^{-1/2} e^{-(\theta+\eta)T}\). By Cauchy–Schwarz the conditional standard deviation of the normal target \(v^Ta\) is at least
\[
 \alpha\frac{|v^Td|}{\sqrt{\|d\|_2^2+\|Md\|_2^2}}
 \ge c_\eta T^{-17/2} e^{-(\theta+\eta)T}.                     \tag{14}
\]
The witness is only a certificate for this covariance bound. The prior has remained fixed.

On the event of return within the test cost, the conditional expected absolute loss is at least \(\sqrt{2/\pi}\) times (14), since the normal median minimizes absolute loss. Clip the estimate to \([0,1]\) and transfer the loss restricted to this event to the legal experiment. The transfer error is \(O(e^{-cB^2})\) by the coupling and Cauchy–Schwarz, since the auxiliary target has bounded second moment. The return probability changes by at most the coupling error. Thus the legal mean loss is bounded below by a constant times (14) times the legal return probability, less \(O(e^{-cB^2})\).

A hard budget \(B\) gives return probability one. For a worst expected budget \(B_0\), take \(B=(1+\eta)B_0\). The return probability is at least \(\eta/(1+\eta)\) by Markov's inequality. Let \(B_0\to\infty\) and then \(\eta\downarrow0\). This proves the converse in (1). Inverting the exponent using \(-\log(C\sqrt{e^{-L}/L})=L/2+O(\log L)\) gives (2).
