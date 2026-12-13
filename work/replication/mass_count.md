# Real normalized resolvent inversion requires order L log L observations

Let \(L=\log(1/\delta)\), \(t=L/\pi\), and use absolute errors at most \(\delta\) in the normalized readings
\[
 H_\mu(s)=\int \frac{s}{s+\lambda}\,d\mu(\lambda),\qquad s>0.
\]
The target is \(f_\mu=\int e^{-\lambda}\,d\mu(\lambda)\) for an unknown probability on \([0,\infty)\).

**Theorem.** There are absolute constants \(c_0,c_1,c_2>0\) such that, for sufficiently large \(L\), any algorithm using at most \(c_0 L\log L\) real positive shifts has worst-case error at least
\[
 c_1\sqrt{\delta/L}\,\exp(c_2 L^{1/5}).
\]
This includes adaptive randomized algorithms under worst expected absolute error, with the input and its entire admissible record fixed before the random seed. Finite atomic probabilities suffice. Thus [the finite linear upper bound](mass_audit.md) has optimal query order even if one asks only for a fixed multiple of the all-axis radius. The proof below is independent of that upper bound.

**Local version.** Fix any \(0<w\le2\). For a deterministic algorithm, run it on the exact record of the probability \(d\mu_0(te^x)=\pi^{-1/2}e^{-x^2}dx\). If, for even one real \(D\), it queries at most \(\beta L\) sites in
\[
 |\log(s/t)-D|\le w,
\]
its worst error is at least \(c_1\sqrt{\delta/L}\exp(c_3 L e^{-|D|})\), regardless of how many sites are queried elsewhere. The constants here may depend on \(w\). For any fixed tolerance multiple of the all-axis rate, order \(L\) sites are therefore needed separately in each such panel through \(|D|\le\log L-O(1)\), on **both** sides of \(t\). Even perfect coverage of one side cannot repair a missing panel on the other. Section 5 gives a probabilistic local version.

**Mechanism.** In the log coordinate \(z=\log(s/t)\), the inversion saddle lies at \(m=i\pi/2\). A gain in log amplitude of order \(L\) confined to an interval near \(D\) on the real axis gives a gain of order \(Le^{-|D|}\) at the saddle. We force exact zeros at the observed points inside the interval. An ordinary strip Blaschke zero would cost order \(e^{-|D|/2}\) in log amplitude at the saddle. Compensating its first tail term reduces that cost to order \(e^{-|D|}\), while keeping the real-axis modulus bounded by one. Hence each such interval needs order \(L\) observations. There are order \(\log L\) disjoint intervals at useful distances.

## 1. Analytic factors

Set \(q=w/2\in(0,1]\) and use the two real functions
\[
 g(x)=(4-(x/q)^2)e^{-(x/q)^2},\qquad
 p(x)=\frac{2}{(2\cosh(x/3))^{3/2}}.
\]
Both extend analytically to a neighborhood of \(|\Im z|\le\pi\) and are bounded there, with the branch positive on the real axis for \(p\). For \(v=g,p\) put
\[
 F_v(z)=\frac1{\pi i}\int_0^\infty\frac{v(\log r)}{r-e^z}\,dr,\qquad 0<\Im z<\pi.
\]
Its real part is the upper half-plane Poisson integral of \(v(\log r)\) on \(r>0\), with zero data on \(r<0\), at \(e^z\). In particular \(\Re F_v(x)=v(x)\), \(\Re F_v(x+i\pi)=0\), and \(|\Re F_v|\le\|v\|_\infty\) in this half-strip. For continuity at the real edge one may turn the integration ray down by a small angle, using the analytic continuation of \(v(\log r)\) and its decay at both ends. Reflection of \(F_v-v\) across the real edge gives the continuation
\[
 F_v(z)=2v(z)-\overline{F_v(\bar z)},\qquad -\pi\le\Im z<0.
\]
In particular \(\Re F_v\) is uniformly bounded throughout the closed strip.

Set
\[
 B(z)=\frac{1-e^{z/2}}{1+e^{z/2}},\qquad C(z)=B(z)e^{F_p(z)} .
\]
In the strip \(|B|\le1\), with equality on both outer edges. On the real line, for \(x\ne0\),
\[
 -\log|B(x)|=2\operatorname{artanh}(e^{-|x|/2})\ge 2e^{-|x|/2}\ge p(x).
\]
Thus \(|C(x)|\le1\), \(C(0)=0\), and \(|C(x+i\pi)|=1\).

The following expansions hold as \(x=\Re z\to-\infty\) uniformly in a fixed neighborhood of \(\Im z=\pi/2\), including first derivatives of the remainders on a slightly smaller neighborhood. Constants \(a_v\) are real.
\[
 \begin{aligned}
 F_g(z)&=i a_g+\frac{M}{\pi i}e^z+O(e^{2x}),&
 M&=\int_{\mathbb R}g(u)e^{-u}\,du=(7/2-q^2/4)q\sqrt\pi e^{q^2/4}>0,\\
 F_p(z)&=i a_p+2e^{z/2}+O(e^x),&
 \log C(z)&=i a_p+O(e^x).
 \end{aligned} \tag{1}
\]
For verification, subtract \(i a_v=(\pi i)^{-1}\int v(u)\,du\) from the defining integral. The remainder is
\[
 \frac{w}{\pi i}\int_{\mathbb R}\frac{v(u)}{e^u-w}\,du,\qquad w=e^z.
\]
Here \(|e^u-w|\ge c(e^u+|w|)\). For \(g\) expand once, with error bounded by \(C|w|^2\int |g(u)|e^{-2u}du\). For \(p\) split off \(2e^{u/2}\). Its contribution is
\[
 \frac{2w}{\pi i}\int_0^\infty\frac{r^{-1/2}}{r-w}\,dr=2e^{z/2}
\]
by the elementary integral \(\pi/\sqrt{-w}\), with \(\sqrt{-w}=-i e^{z/2}\) here. The remaining function is integrable against \(e^{-u}du\), since \(p(u)-2e^{u/2}=O(e^{7u/6})\) at minus infinity. Finally \(\log B(z)=-2e^{z/2}+O(e^{3x/2})\) on the branch near one. This proves (1), with derivative bounds by Cauchy's estimate.

## 2. A sparse panel and a signed resolvent

Suppose the logs \(d_j=\log(s_j/t)\) include at most \(n\le\beta L\) points in \([D-w,D+w]\).
Use just those \(n\) points in the product below. The positive constants \(\alpha,\beta\) are chosen small, independently of \(L\), first \(\alpha\) and then \(\beta\) sufficiently small relative to \(\alpha\). Put
\[
 A(z)=e^{\alpha L F_g(z-D)}\prod_{j=1}^n C(z-d_j),\qquad
 T(z)=e^{-L-it z-z^2}A(z),\qquad
 h(z)=c\big(e^{i\theta}T(z)+e^{-i\theta}\overline{T(\bar z)}\big).
\]
At queried log sites inside the panel \(T=0\), and outside, \(g(x-D)\le0\) and \(|C(x-d_j)|\le1\), so every sample satisfies \(|h(d_j)|\le2c\delta\). Here and below the same bound applies to every queried site, including any repeats. On the upper edge
\[
 |T(x+i\pi)|=e^{\pi^2-x^2}.
\]
Everywhere in the strip \(|A|\le\exp(K(\alpha+\beta)L)\) for an absolute \(K\) by the bounds on \(\Re F_v\) and \(|B|\). Make \(K(\alpha+\beta)<1\). Then \(|T(x-i\pi)|\le e^{-L+\pi^2-x^2}\).

The function \(H(s)=h(\log(s/t))\) is a signed normalized resolvent. Indeed apply Cauchy's formula on the slit plane to \(H(s)/s\), using the principal logarithm and letting the radii of the inner and outer circles tend to zero and infinity. The Gaussian in the log coordinate kills both circles, uniformly in angle for fixed \(L\). The two banks of the cut yield
\[
 H(s)=\int \frac{s}{s+\lambda}\,d\sigma(\lambda),\qquad
 d\sigma(t e^x)=\frac{1}{\pi}\Im h(x+i\pi)\,dx .
\]
The measure has mass zero since \(H(+\infty)=0\), and \(|\sigma|\le\mu_0\) for a fixed sufficiently small \(0<c\le1/4\), by the two Gaussian edge bounds above. Neither choice depends on \(\theta\) or the query locations.

## 3. Saddle calculation

Write \(r=e^{-|D|}\), \(m=i\pi/2\). The estimates (1) apply at both tails for the real parts and derivative magnitudes. Indeed \(F_v(-\bar z)=\overline{F_v(z)}+i a_v\) by substituting \(r\mapsto1/r\) in its defining integral and using evenness, and \(B(-\bar z)=-\overline{B(z)}\). To control even panels near the center, let \(P_0(u)=1/(2\pi\cosh u)\). The Poisson formula gives
\[
 \Re F_g(m-D)=q\int_{\mathbb R} (4-v^2)e^{-v^2}P_0(D+qv)\,dv\ge c_q r .
\]
Indeed \(P_0(D+qv)/P_0(D)\) is between \(e^{-|v|}\) and \(e^{|v|}\). The contribution of \(|v|\le1\) after dividing out \(q P_0(D)\) is at least \(6e^{-2}\), while the negative tails have magnitude at most \(2 e^{-2}\int_0^\infty(4u+u^2)e^{-3u}du<2e^{-2}\), by writing \(|v|=2+u\).

The function \(C\) has no zeros in a fixed disk about \(m\) or any of its real translates. Consequently (1), with compactness for bounded translates, gives \(|\log|C(m-d_j)||\le K_1 r\) whenever \(|d_j-D|\le w\). For sufficiently small \(\beta/\alpha\) we have
\[
 \log |A(m)|\ge c_q\alpha Lr-K_1 n r\ge (c_q/2)\alpha Lr. \tag{2}
\]
On the same disk, slightly shrunk, for \(j=1,2,3\) we have \(|(\log A)^{(j)}|\le K_2\alpha Lr\), by (1), compactness and Cauchy estimates.

Consider the upper-edge integral
\[
 I=\int_{\mathbb R+i\pi} e^{t e^z} T(z)\,dz.
\]
Set \(\Phi(z)=e^z-i z\) and, locally, \(\Theta(z)=\Phi(z)+t^{-1}\log A(z)\). Since \(\Phi(m)=i+\pi/2\), \(\Phi'(m)=0\), \(\Phi''(m)=i\), the derivative bounds imply that \(\Theta'\) has a zero \(m_*=m+O(\alpha r)\). For example, on a circle of radius \(C\alpha r\) about \(m\) the simple linear term in \(\Phi'\) dominates both its quadratic remainder and the perturbation, for large fixed \(C\) and then small \(\alpha\). We have \(\Theta''(m_*)=i+O(\alpha r)\) and
\[
 \Re(t\Theta(m_*)-L)\ge -L/2+(c_q/2)\alpha Lr-O(\alpha^2 L r^2)\ge -L/2+c_3 Lr
\]
for sufficiently small fixed \(\alpha\).

Deform the upper edge to the segment \(z=m_*+(1+i)x\), \(|x|\le a\), and the two horizontal rays outward from its endpoints. Choose \(a>0\) sufficiently small and fixed. The right connecting side has \(\Re e^z\le0\) and the left has \(|e^z|\to0\), so the Gaussian justifies this step. On the segment,
\[
 \Theta(z)-\Theta(m_*)=i\Theta''(m_*) x^2+O(|x|^3),\qquad
 \Re(\Theta(z)-\Theta(m_*))\le-x^2/2.
\]
On the rays \(\Re\Phi(z)\le\pi/2-a^2/4\). Indeed at \(m\pm (1+i)a\) the real part is \(\pi/2-a^2+O(a^3)\). This leaves slack for the \(O(\alpha r)\) displacement of the endpoints for small \(\alpha\). Along each outward ray \(\Re\Phi=e^{\Re z}\cos(\Im z)+\Im z\) decreases. Take \(K(\alpha+\beta)<a^2/(8\pi)\), so the global bound on \(A\) makes the rays contribute \(O(\exp(-L/2-ta^2/8))\). The choices are consistent. First take a fixed disk and small \(a\), with the derivative bounds uniform for \(0<\beta\le\alpha\le1\). Next take small \(\alpha\), then sufficiently small \(\beta/\alpha\).

On the segment rescale \(x=u/\sqrt t\). The resulting Gaussian integral has coefficient \(-i\Theta''(m_*)=1+O(\alpha r)\), and the cubic correction is \(O(|u|^3/\sqrt t)\) on bounded \(u\)-intervals. The bound \(e^{-u^2/2}\) controls both tails uniformly. Hence
\[
 I=(1+i)\sqrt{\frac{\pi}{-i t\Theta''(m_*)}}\,
   e^{-L+t\Theta(m_*)-m_*^2}(1+o(1)). \tag{3}
\]
The reflected term \(\overline{T(\bar z)}\) has upper-edge integral of absolute value \(O(e^{-L})\) directly. Choose \(\theta\) making \(e^{i\theta}I=i|I|\). The cut formula and (3) give
\[
 f_\sigma=\frac{c}{\pi}\big(|I|+O(e^{-L})\big)
 \ge c_1\sqrt{\delta/L}\exp(c_3 L e^{-|D|}).
\]

## 4. Deterministic transcripts and counting

Run the algorithm on the exact record of \(\mu_0\) and construct \(\sigma\) using the sites in the sparse panel. The probabilities \(\mu_0\pm\sigma\) have that same transcript within \(\delta/2\), and half their target gap is \(f_\sigma\). For a fixed admissible record in each case, return the common answers on the queried sites and the true answers elsewhere. Induction gives the same queries. In fact one can return the common record everywhere except inside the panel at unqueried sites. Finite atomic probabilities suffice by truncation and rounding on the log axis with errors \(o(\delta)\), since the data and target kernels are uniformly Lipschitz there and the readings have strict slack.

Take \(w=2\) for the global bound. Choosing centers spaced seven apart in \([0.7\log L,0.8\log L]\) gives at least \((\log L)/80\) disjoint panels for sufficiently large \(L\). A budget of at most \((\beta/80)L\log L\) leaves one with at most \(\beta L\) sites. In this window \(L e^{-|D|}\ge L^{1/5}\). This proves the deterministic result. A single uncovered fixed panel also gives an exponential loss in \(L\) itself.

## 5. Randomized adaptive sampling

A transcript-dependent pair alone would not prove the randomized lower bound. Here a single distribution on legal input-record pairs works for all algorithms with at most \(N\le L^2\) queries. We first use an auxiliary Gaussian distribution, and then couple it to the legal one. The polynomial factors lost in this step are absorbed by the exponential gain. We assume measurable algorithms and clip their output to \([0,1]\), which can only improve the absolute error on legal inputs.

**A common finite support.** There is a fixed list \(\lambda_1,\ldots,\lambda_J>0\), \(J=O(L^2)\), such that every signed witness \(\sigma\) from Sections 2–3 has a coefficient vector \(b\in\mathbb R^J\) with
\[
 \mathbf1^T b=0,\quad \|b\|_2\le C L,\quad
 \sup_{s>0}|R(s)b-H_\sigma(s)|+|v^Tb-f_\sigma|=o(\delta),
 \quad R(s)_i=\frac{s}{s+\lambda_i},\quad v_i=e^{-\lambda_i}.
 \tag{4}
\]
To see this, move the tails of \(\sigma\) outside \([-L,L]\) in the variable \(x=\log(\lambda/t)\) to the origin in that variable, at cost \(O(e^{-L^2})\) by the Gaussian bound. Divide the interval into \(\lceil 2L\rceil\) equal panels. On each use \(k=\lceil 6L\rceil\) Chebyshev roots and integrate their polynomial cardinals against the moved measure to obtain the coefficients, assigning a shared endpoint to just one panel. The spectral nodes are \(t e^x\) at those roots. The cardinals sum to one and each has sup norm at most two, by the cosine formula
\[
 \ell_j(\cos\theta)=k^{-1}\Big(1+2\sum_{m=1}^{k-1}\cos(m\theta_j)\cos(m\theta)\Big),
 \quad \theta_j=(2j-1)\pi/(2k).
\]
Thus \(\|b\|_1\le 2k\) and mass is preserved. Both kernels are bounded by one for \(|\Im x|\le\pi/2\), so on each panel their Chebyshev truncation error through degree \(k-1\) is \(O(2^{-k})\) by the ellipse of parameter two. Interpolation increases that bound by at most \(1+2k\), proving (4).

**Auxiliary Gaussian experiment.** Put \(P=I-\mathbf1\mathbf1^T/J\), \(a_0=\mathbf1/J\), \(\epsilon=1/(JL)\). Draw \(Z\sim N(0,I_J)\) and take weights \(a=a_0+\epsilon P Z\). For every queried \(s\) round \(\log(s/t)\) to the nearest multiple \(k\delta\), with a fixed tie rule, and return
\[
 Y(s)=R(t e^{k\delta})a+\epsilon\delta\,\xi_k,
\]
where \((\xi_k)_{k\in\mathbb Z}\) are independent standard normals independent of \(Z\) and of the algorithm's seed. The whole record is fixed at the start. A repeat in a bin provides no new datum.

Condition on the algorithm's seed and realized transcript. Let \(B_*\) have rows \(R(t e^{k\delta})P\) for the distinct bins visited. The conditional covariance of \(Z\) equals
\[
 V=(I+\delta^{-2}B_*^T B_*)^{-1}.
\]
This follows inductively by completing the square at each fresh bin after subtracting its known mean and dividing by \(\epsilon\). Given the past, the next site and any stopping decision are fixed and the new bin's noise is independent. Thus the conditional law of \(v^Ta\) is Gaussian with standard deviation \(\epsilon\sqrt{(Pv)^TV(Pv)}\). Every estimate has conditional expected absolute loss at least \(\sqrt{2/\pi}\) times this deviation.

If any panel \(|\log(s/t)-D|\le 3w/2\) had at most \(\beta L\) queries, at most that many rounded bins fall within distance \(w\) of \(D\) for large \(L\). Apply Sections 2–3 to the rounded sites, then (4). This provides \(Pb=b\), \(\|B_* b\|_\infty\le\delta\), and \(v^Tb\ge(c_1/2)\sqrt{\delta/L}\exp(c_3 L e^{-|D|})\). The covariance inequality
\[
 \sqrt{(Pv)^TV(Pv)}
 \ \ge\ \frac{|v^Tb|}{\sqrt{\|b\|_2^2+\delta^{-2}\|B_*b\|_2^2}}
 \ \ge\ \frac{|v^Tb|}{C L}
\]
is Cauchy–Schwarz. The witness certifies a property of the conditional covariance alone. It does not affect the input distribution. Hence on every sparse transcript the auxiliary conditional loss is at least
\[
 c L^{-4}\sqrt{\delta/L}\exp(c_3 L e^{-|D|}). \tag{5}
\]

**Legal distribution.** If any weight is negative, replace all weights by \(a_0\). Clip every \(\xi_k\) to \([-1/(2\epsilon),1/(2\epsilon)]\) in the record formula. Since the kernel has log-shift derivative at most \(1/4\), rounding costs at most \(\delta/8\), and the clipped noise at most \(\delta/2\). This distribution is supported on finite atomic probabilities and fixed admissible records.

Couple the auxiliary and legal experiments by using the same seed, \(Z\), and noise sequence. Their observed transcripts and targets coincide except with probability at most
\[
 2J e^{-L^2/2}+2N e^{-1/(8\epsilon^2)}=O(e^{-c'L^2}).
\]
For the second term use a union bound only over fresh bins along the auxiliary transcript, since each is selected from the past. The auxiliary loss has bounded second moment because the output is clipped and \(\epsilon^2\|Pv\|^2\le\epsilon^2 J\). Thus Cauchy–Schwarz bounds the loss in transferring an expected lower bound to the legal distribution by \(O(e^{-c''L^2})\).

For \(w=2\) and \(N\le(\beta/80)L\log L\), the disjoint radius-three panels of Section 4 force (5) on every transcript with \(L e^{-|D|}\ge L^{1/5}\). Absorb \(L^{-4}\) into the exponential by decreasing its constant, and use worst-case loss at least average loss. This proves the theorem for randomized adaptive algorithms.

More locally, take any finite set of centers satisfying \(|D|\le\log L-\log\log L-A_0\). A transcript with any sparse panel of radius \(3w/2\) in that set incurs the auxiliary conditional lower bound (5) with exponent at least \(c_3 e^{A_0}\log L\). If \(c_3e^{A_0}>5\), a worst-case expected loss of \(O(\sqrt{\delta/L})\) therefore forces the probability of **any** such sparse panel to tend to zero under the single legal distribution above. This follows from the same coupling for transcript events. In particular, for \(N\le L^2\) both the low- and high-shift ranges separately require order \(L\log L\) queries with high probability on that distribution.

**Expected budgets and success probability.** The global order also holds under a worst-case expected query budget. Stop the algorithm after \(n_0=\lfloor(\beta/80)L\log L\rfloor\) queries, recording whether it had returned by then. If the expected budget is at most \(n_0/2\), the event of returning has probability at least one half under the legal distribution and at least \(1/2-o(1)\) under the auxiliary one. This event is transcript measurable. Applying (5) on this event alone and transferring the loss as above proves the same lower bound up to absolute constants. Likewise, for any fixed \(C\) the auxiliary conditional probability of absolute error at most \(C\sqrt{\delta/L}\) on return by \(n_0\) is \(o(1)\) uniformly, by bounding the normal density by the reciprocal of its standard deviation and using the variance bound preceding (5). Thus the legal probability of both success and return by \(n_0\) is \(o(1)\). Any algorithm achieving a fixed positive success probability on every legal input must use order \(L\log L\) queries in worst-case expectation.
