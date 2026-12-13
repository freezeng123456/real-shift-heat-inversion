# Predicting fractional diffusion from real shifted solves

Suppose a scalar collocated response has the form
\[
 f(t)=\sum_{j=1}^m b_j E_a(-\lambda_j t^a),\qquad
 H(s)=s\mathcal L f(s)=\sum_j b_j\,\frac{s^a}{s^a+\lambda_j}.
\]
Here \(m\le k,\ b_j,\lambda_j\ge0,\ 0<a\le1\), with order shared across a signal and unknown. Only the scalar \(H(s)\) at a requested positive real frequency is observed. With a nonnegative self-adjoint spatial operator \(L\) and readout vector \(u\), this is \(\langle u,s^a(s^a I+L)^{-1}u\rangle\). The instrument must provide the response at s. A code exposing only the bare resolvent at the user's chosen shift cannot evaluate \(s^a\) with unknown a. In that latter setting no amount of bare spatial data identifies the clock. A known a makes either interface usable.

**For any prescribed positive time, \(2k+1\) readings are necessary and sufficient for finite worst-case error with bounded absolute noise and unbounded amplitudes.** Any distinct positive sites suffice, though their conditioning varies. Even deterministic adaptation cannot reduce this threshold. The [proof](laplace-audit.md) constructs positive competing laws when a query is missing. With known initial mass, [the exact identification count](cone-audit.md#sample-count-and-a-known-initial-mass) falls to \(2k\).

**Increasing the number of readings eventually stops helping.** With per-reading error at most \(\delta>0\), unrestricted positive real data have worst-case error of order
\[
 \delta\,(1+\sqrt 2)^{2k}/\sqrt k.
\]
Here and below the constants are independent of k and the target date. The [lower bound](../../work/replication/rate_audit.md) uses nearly coincident ordinary heat poles with alternating residues split into two positive sums. It applies even if every real frequency is available. A [linear-size fixed schedule](../../work/replication/minimal_loss.md) with a [sharper analysis](../../work/replication/linear_sharp.md) attains that order. Its sufficiency constant in the number of sites is large. The proof bounds the diameter of all compatible responses, allowing the midpoint of the extreme predictions. It does not give a fast implementation of that midpoint. The extra queries matter. A [strict separation proof](../../work/replication/minimal_loss.md) and [independent audit](../../work/replication/surplus_audit.md) show that any \(2k+o(k)\) prescribed readings have limiting lower exponential base at least \(e^{0.01}(1+\sqrt2)\), already for ordinary heat. This last separation is open for adaptive sites. All schedules here scale the shifts inversely with target time. This is absolute deterministic noise. Repeated measurements with fresh centered errors are a different experiment.

## A computable rule at the threshold

For \(n=2k+1\) and any trial order c set \(z_i=s_i^{c/2}\). Form
\[
 T_c(h)_{ij}=\frac{h_i z_j+h_j z_i}{z_i+z_j}.
\]
1. Project the observed vector onto \(T_1(h)\succeq0\) in Euclidean norm. Already feasible data pass through. If the projected vector is constant, return that constant, with no order estimate.
2. Bisect for the smallest feasible c with \(T_c(h)\succeq0\). At this order let U be an orthonormal basis of the kernel. The closed cones are strictly nested for nonconstant data. A physical signal with at most k modes lies on its own boundary.
3. For a complex contour point s form \(w=s^{c/2}\), \(D=U^\top(z_i/(z_i+w))_i,\ N=w U^\top(h_i/(z_i+w))_i\). Compute \(H(s)=-D^*N/\|D\|^2\), then invert \(H(s)/s\) at the requested times. Only scalar arithmetic uses complex numbers. No fitted eigenvalue extraction is needed.

The [matrix proof](cone-audit.md) includes order and denominator bounds. The fixed-order interpolation step is related to [classical Stieltjes reconstruction](https://arxiv.org/abs/2101.02775). The [prototype](../../work/replication/laplace_impl/pick.py) uses Clarabel with complementarity refinement, real symmetric eigenvalue tests and an [increased precision fallback](../../work/replication/laplace_impl/refine.py). The [blind test](laplace-results.md) gives mixed timing results against independently implemented spectral least squares. No publication priority or certified binary64 error is claimed.

## Why projection still has finite amplification

The preceding diameter argument for physical inputs alone does not settle this. At its inferred order a projected response may have both endpoint rays and \(k-1\) interior modes. The endpoint at infinity has transform \(s^c\), corresponding to \(t^{-c}/\Gamma(1-c)\) when \(c<1\) and an impulse at zero when \(c=1\). At a strictly positive target the latter contributes zero. The endpoint at zero gives a constant. A projected response may have unbounded initial value.

Compare two projected fits with inferred orders \(a\le b\). Constants can use either order. Write \(y=s^b\). Both admit positive finite measures on the compactified rate line using columns
\[
 C_y(v)=(1+v)y/(y+v),\qquad C_y(\infty)=y.
\]
For the smaller order use the [subordination formula](laplace-audit.md) for finite rates. For its infinite ray with \(q=a/b<1\), use
\[
 y^q=\frac{\sin\pi q}{\pi}\int_0^\infty C_y(v)\frac{v^{q-1}}{1+v}\,dv .
\]
This follows from the beta integral. Subtract the higher-order representation. The negative part has at most r interior atoms and endpoint indicators \(e_0,e_\infty\) with \(2r+e_0+e_\infty\le 2k\). Split the signed measure into d ordered nonzero blocks of constant sign. Each negative interior atom can add at most two blocks and each endpoint at most one. Thus \(d\le n\).

Use the first d ordered measurements \(x_i=s_i^b\). Form a square matrix with column j the integral of \(C_{x_i}\) against the absolute measure on block j. Its determinant is strictly positive. Indeed by multilinearity this is the integral of the Cauchy determinant at one ordered point in each block, multiplied by positive row and column factors. The strict sign persists at infinity, either by the compact variable \(v/(1+v)\) or the explicit determinant limit. For zero difference no matrix is needed.

Replacing row i by the analogous row at y gives, after dividing by the determinant, the coefficient of measurement i in the interpolated difference. These coefficients are averages with common positive determinant weights of
\[
 \frac{y}{x_i}\prod_{j\ne i}\frac{y-x_j}{x_i-x_j}
 \prod_{\ell=1}^d\frac{x_i+v_\ell}{y+v_\ell},
\]
where a factor at infinity is one. The formula follows by a row ratio of Cauchy determinants. The [explicit sector estimate](laplace-audit.md#explicit-constants-for-the-time-inversion) applies with d replacing n. It bounds the inverse by \(C_d\) times the Euclidean difference of the first d readings, where \(C_d\) is the Euclidean norm of the integrated coefficient bounds there. For contour deformation remove any impulse first. The remainder divided by s tends to zero uniformly at the upper and lower horizontal connectors, and the integral of the removed constant times \(e^{st}\) is zero on the deformed contour. The final bound integrates the full difference.

Hence the exact-arithmetic projection rule has error at most \(\max_{d\le n} C_d\) times the measurement error in Euclidean norm, by nonexpansiveness of convex projection and exact recovery of physical inputs. This argument needs no positive lower bound on the smallest spectral gap. It does not give the optimal exponential constant for the practical rule.

## When a mode limit cannot be justified

Even a small spatial discretization can violate the assumption. For a nonnegative spectral measure of total mass at most one [the accuracy and sample count have sharp leading constants](mass.md). The order need not be shared across the spectrum in this setting. Positive fractional modes are themselves mixtures of ordinary heat modes.
