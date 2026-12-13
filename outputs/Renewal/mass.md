# How many real shifted solves does a heat response need?

For an absolute error budget \(\delta\) per normalized reading let \(L=\log(1/\delta)\). As \(\delta\downarrow0\), the smallest worst-case error, even with the whole positive frequency axis available, is
\[
 \boxed{(1+o(1))\sqrt{\delta/L}} .
\]
The leading number of positive real readings needed to attain it is
\[
 \boxed{\left(\frac{2}{\pi^2}+o(1)\right)L\log L} .
\]
Both constants concern normalized real data and worst-case errors. Arbitrarily many modes are allowed. The first formula includes the information limit of the measurements. The second says how many real shifts suffice to reach that limit. Even a fixed multiple of the limiting error requires the same leading number of queries.

## Access and scope

At positive time T, predict
\[
 f(T)=\int_0^\infty e^{-T\lambda}\,d\mu(\lambda)
\quad\text{from}\quad
 Y(s)=\int_0^\infty\frac{s}{s+\lambda}\,d\mu(\lambda)+e(s),
 \quad |e(s)|\le\delta\quad(s>0).
\]
The unknown \(\mu\) is nonnegative with total mass at most one. A known unit mass gives the same two constants. For mass bound M replace \(\delta\) by \(\delta/M\) and multiply the error by M. The real shifts for T are those for time one divided by T. The record is fixed before a randomized algorithm draws its seed. Assume Borel records and measurable decision rules so the expectations exist. Worst expected absolute error takes the expectation over that seed. Real oracle cost counts one returned scalar per shift. The theorem also allows an expected query budget in the worst case.

For a self-adjoint nonnegative operator A and a unit source u, the unknown measure may be its spectrum weighted by u. One reading is the collocated response \(\langle u,s(sI+A)^{-1}u\rangle\). A separate [subordination formula](laplace-audit.md) includes arbitrary positive mixtures of fractional relaxation modes of orders in \((0,1]\). An instrument returning normalized Laplace readings already includes the order. A bare spatial resolvent cannot identify an unknown time law. Independent measurement noise, relative tolerances, complex shifts, operator access on other right hand sides and a priori bounded spectral intervals are different experiments.

## An asymptotically sharp schedule

Use \(t=L/\pi,\ \ell=\log L\), and \(x=\log(sT/t)\). For sufficiently small \(\delta\) take the union of two sets.

1. A uniform log grid with step \(\pi/[(1+\ell^{-1/2})t]\) and half-width \(\ell+4\log\ell+10\pi\ell^{1/4}\), containing zero.
2. On \([-\sqrt\ell,\sqrt\ell]\), divide into \(\lceil2\sqrt\ell\rceil\) equal panels and take the Chebyshev extrema of degree \(\lceil L\ell^{1/4}\rceil\) in each panel.

The second set contributes a lower-order number of readings. The asymptotic constants do not predict a practical count at typical machine tolerances. A [finite implementation](mass-results.md) chooses its shifts differently and checks its own accuracy against an all-frequency lower bound.

## How to turn readings into a prediction

At fixed distinct shifts take \(K_i(x)=s_iT/(s_iT+x)\). Choose a scalar a and real weights w to minimize
\[
 \sup_{0\le x\le\infty}\left|e^{-x}-a-\sum_i w_i K_i(x)\right|
       +\delta\sum_i |w_i|.                                      \tag{1}
\]
Return \(a+\sum_i w_iY(s_i)\). The first term is the largest possible bias, including the limit at infinity. A missing fraction of mass can be put at infinity for this calculation. Each error can take the most adverse sign independently at the distinct shifts. Thus (1) is exactly the worst error of the affine rule in exact arithmetic.

It also gives the best worst-case error among **all** rules at these fixed sites. To see this, compactify the rate axis by \(x/(1+x)\). Dualizing the sup norm and minimizing in a and w gives the supremum of \(\int e^{-x}\,d\sigma\) under
\[
 \|\sigma\|_{\rm TV}\le1,\quad\int d\sigma=0,\quad
 |\int K_i\,d\sigma|\le\delta \quad\text{for all i}.
\]
There is no duality gap. One may minimize over the affine coefficients and maximize over the weak-* compact convex ball of signed measures using the minimax theorem for a continuous affine pairing plus the convex weight penalty. The last two constraints are the respective finiteness conditions on the two infima. Twice the positive and negative parts of this measure, padded equally to unit mass, give two probabilities sharing their midpoint record at the queried sites. For a required finite spectrum move mass at infinity to a sufficiently large finite point and scale the difference by a factor tending to one to maintain feasibility. Finite quadrature on the compact axis preserves all finitely many moments in the argument. This proves the lower bound. For the upper bound the objective is coercive for \(\delta>0\), so optimal weights exist. Taking the middle of the extreme feasible target values has the same worst-case risk, possibly with different pointwise predictions.

## Proof map

**Accuracy.** The [sharp full-record proof](../../work/replication/bounded_inverse.md) uses log frequency. On differentiating the real data and the target profile, their Fourier multipliers are \(|\Gamma(1+i\xi)|^2\) and \(\Gamma(1+i\xi)\). The first decays at twice the exponential rate of the second. A strip inequality and a real first-harmonic estimate give the leading constant. A pair of indistinguishable probabilities supplies the reverse bound. A separate [finite spectral construction](../../work/replication/product_audit.md) uses a cosine of a sum of phases, which also supplies the numerical lower certificates.

**Sufficiency.** The [grid proof](../../work/replication/sharp_schedule.md) controls the central part of the real record to error \((1+o(1))\delta\) on half-differences, while tolerating a logarithmic loss farther out. On an upper strip the real-data oscillation gives a factor \(1/2\), and the opposite edge supplies the signed spectral measure. Bromwich inversion concentrates near \(iL/(\pi T)\). The [grid audit](../../work/replication/sharp_grid_audit.md) checks the edge signs and the Gaussian integral. A different [constructive finite estimator](../../work/replication/mass_audit.md) attains the sharp error with a larger sufficient count.

**Necessity.** In the [deterministic proof](../../work/replication/sharp_count.md), place zeros by maximizing a sum of rewards minus pair costs. The cost kernel \(-\log|\tanh(x/4)|\) has integral \(\pi^2\). If too few observations occur in a fixed-width interval, the potential has a deficit that reaches the inversion contour. The phase can be chosen while preserving a common positive reference distribution. This forces roughly \(L/\pi^2\) readings per unit log length on both sides of the central frequency, in the sense of long fixed-width panels away from the band edges. The two sides each have length asymptotic to \(\log L\). The [randomized proof](../../work/replication/random_sharp.md) converts this construction to a single distribution of admissible fixed records via conditional Gaussian variances. The [independent lower-bound audit](../../work/replication/sharp_lower_audit.md) addresses clustered queries, early returns and finite supports. A [fresh critique](../../work/replication/fresh_scalar_critique.md) examines the restriction to bounded ellipticity.

## Relation to previous work

Real-data inversion using Mellin analysis has a long history, including [Airapetyan and Ramm](https://math.k-state.edu/~ramm/papers/408.pdf). The strip inequality has a sharp general form in [Carvalho Corso](https://doi.org/10.1007/s11785-026-01997-3). The affine inversion viewpoint is related to [Abate and Whitt](https://www.columbia.edu/~ww2040/AbateUnified2006.pdf) and the relation between inversion and rational approximation studied by [Deniskin and Poloni](https://arxiv.org/abs/2510.14799). This study asks for joint optimal error and query count under deterministic absolute errors on the positive real axis. It does not establish publication priority.

The [earlier mode-limited model](laplace.md) allowed unbounded total mass. In that model even full-axis data have exponential amplification in the mode count. Under the bounded-mass model, more spectral modes do not increase the error beyond the first display.
