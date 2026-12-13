# Verified finite rules for real heat-response readings

**The independent method achieved slightly smaller worst-case error at all three new noise levels.** Both rules were within 0.25% of the lower bound for an algorithm with access to every positive real frequency. This near equality is the main numerical result. There is no consistent timing winner.

## Uniform guarantees

The target is \(f(1)=\int e^{-\lambda}d\mu\) for *any* probability on nonnegative rates. The returned scalar is \(H(s)=\int s/(s+\lambda)d\mu\) with absolute error at most \(\delta\) per read. Both optimized rules used the same actual count in each row. Entries below round lower bounds down and upper bounds up. Risk is worst-case absolute error for exact evaluation of the stored binary64 coefficients. Full precision and per-curve arithmetic errors are in the [frozen run records](../../work/replication/mass_test/raw/summary.json).

| \(\delta\) | Reads / cap | All-frequency lower | Product upper | Independent upper | Product excess | Independent excess |
|---|---:|---:|---:|---:|---:|---:|
| \(7.5\,10^{-4}\) | 9 / 11 | 0.00961350154 | 0.00963752615 | 0.00963512453 | 0.24991% | 0.22493% |
| \(3\,10^{-6}\) | 22 / 23 | 0.000468476546 | 0.000468493837 | 0.000468488809 | 0.00370% | 0.00262% |
| \(2\,10^{-8}\) | 35 / 35 | 0.0000326935485 | 0.0000326987464 | 0.0000326944606 | 0.01590% | 0.00279% |

The [cosine product](../../work/replication/product_audit.md) supplies both the lower bound and candidate shift locations. Choose positive rates \(r_j^2\), make
\[
 A(s)=\cos\!\left(2\sum_j\arctan(r_j/\sqrt{s})\right)
      =(-1)^n+\sum_j p_j\frac{s}{s+r_j^2},
 \qquad p_j=2\prod_{i\ne j}\frac{r_j+r_i}{r_j-r_i}.
\]
Its modulus never exceeds one. Split the alternating residues and the endpoints into two physical probabilities as in the proof. The [independent calculation](../../work/replication/product_audit.py) verified a [finite pair](../../work/replication/mass_test/finite_lower.json) reaching each stated lower bound, with precision between 219 and 234 bits. This checks all positive frequencies analytically and avoids extrapolating from an adversary tested on a grid. The constructed pairs can include extremely large rates. No such lower bound is asserted for a specified narrow spectral interval.

The [product design](../../work/replication/mass_rule/design.py) optimizes the log rates for a large target gap, takes the interior phase extrema as trial shifts and solves [the affine minimax problem](mass.md#how-to-turn-readings-into-a-prediction) with successive constraints. The [independent design](../../work/replication/mass_compare/rule.py) exchanges shifts and spectral rates on both sides of the same optimization, then solves for joint stationary supports with Newton iterations. Each uses zero oracle readings during setup. A classical [Gaver–Stehfest comparison](../../work/replication/mass_test/classical.py) selected among even counts up to 14 and the given cap using the smallest verified worst-case bound. It used 4, 6 and 8 reads with respective upper bounds of 0.06113, 0.008566 and 0.002241. This illustrates the cost of its noise amplification and uses fewer readings than the two optimized rules.

An independent [interval verifier](../../work/replication/mass_cert/cert.py) encloses the sup norm of the rational approximation residual across the half-line. It uses convergent series on dyadic panels, rescaling the final tail in the reciprocal variable. The upper bound adds \(\delta\sum_i |w_i|\) to this bias. All enclosures met the specified \(10^{-10}\) absolute tolerance. The first optimization reached its 100-iteration limit in the last two rows. Its returned candidates passed the independent checks, which need no stationarity assumption. The comparator recorded zero failed linear programs. All six decisions on the weights of each method and budget were identical in the timed repeats.

## Held-out errors

A separate author sealed [the spectra and perturbation fields](../../work/replication/mass_unseen/cases.py) before method disclosure. The [protocol](../../work/replication/mass_test/LOCK.md) and [hashes](../../work/replication/mass_test/FROZEN.sha256) preceded seed 22982619014141657. Tolerances used during design were \(10^{-3},10^{-5},10^{-8}\). The table gives absolute errors for the new tolerances in descending order, with one deterministic field per spectrum and a common field across methods. Each site received a single value rounded to binary64 after 180-bit reference generation and perturbation. The recorded error was checked at every site.

| Noise | Method | Three pools | Layered PDE | Disordered solid | Interlaced rates |
|---|---|---:|---:|---:|---:|
| 7.5e−4 | Product | 3.939e−3 | 1.685e−3 | 2.311e−3 | 8.239e−5 |
| | Independent | 2.511e−3 | 1.646e−3 | 1.684e−3 | 8.097e−5 |
| | Gaver–Stehfest | 8.533e−3 | 4.214e−3 | 1.147e−2 | 1.317e−2 |
| 3e−6 | Product | 1.085e−7 | 8.904e−5 | 1.010e−4 | 1.369e−4 |
| | Independent | 8.366e−5 | 8.904e−5 | 1.348e−4 | 1.369e−4 |
| | Gaver–Stehfest | 8.329e−4 | 2.636e−3 | 8.289e−4 | 2.324e−5 |
| 2e−8 | Product | 1.406e−5 | 4.720e−6 | 1.711e−6 | 4.259e−6 |
| | Independent | 1.397e−5 | 4.763e−6 | 1.897e−6 | 4.109e−6 |
| | Gaver–Stehfest | 1.356e−4 | 6.531e−4 | 5.865e−5 | 2.201e−4 |

The two-layer anisotropic conductor has 216 discrete modes, the solid 231 and the interlaced case eight. The interlaced field was built to exchange two spectra at \(10^{-5}\), which was not a test tolerance. The classical rule won that column at \(3\,10^{-6}\). A near-minimax rule can lose on any particular field. These are four examples, without a statistical generalization claim.

## Cost and finite precision

Five warm medians per entry, wall / CPU time. Design includes preprocessing and optimization attempts. Verification is separate. Timed prediction is the scalar weighted sum only and excludes spatial solves. Each term needs one distinct positive real reading. The synthetic oracle used a sum over the supplied spectrum, recorded separately in the [worker output](../../work/replication/mass_test/raw). The offline lower proof requires no reads.

| Noise | Method | Design s | Verification s | Prediction μs | First setup incl. verification s |
|---|---|---:|---:|---:|---:|
| 7.5e−4 | Product | 0.652 / 0.233 | 0.046 / 0.043 | 10.8 / 8.8 | 0.35 |
| | Independent | 0.381 / 0.168 | 0.057 / 0.055 | 5.3 / 5.2 | 0.39 |
| | Gaver–Stehfest | 0.448 / 0.098 | 0.062 / 0.022 | 14.9 / 5.4 | 0.18 |
| 3e−6 | Product | 0.412 / 0.406 | 0.113 / 0.108 | 233.0 / 21.0 | 0.55 |
| | Independent | 1.846 / 0.835 | 0.207 / 0.178 | 26.6 / 19.6 | 4.33 |
| | Gaver–Stehfest | 3.218 / 0.133 | 0.174 / 0.023 | 8.2 / 5.3 | 10.59 |
| 2e−8 | Product | 8.156 / 1.296 | 1.640 / 0.373 | 37.5 / 28.3 | 8.63 |
| | Independent | 3.710 / 1.501 | 0.446 / 0.254 | 29.0 / 23.3 | 2.44 |
| | Gaver–Stehfest | 0.107 / 0.060 | 0.006 / 0.006 | 5.3 / 5.0 | 0.23 |

Each prediction statistic pools five batches of 1,000 per case. Process imports varied from 1.29 to 20.39 seconds, separately measured. Large wall-to-CPU differences show severe contention. Resident peaks across the three settings were 66.7–75.8 MiB for the product algorithm, 80.7–82.9 MiB for the independent method and 62.3–62.4 MiB for the classical method. Traced Python peaks were 0.50–2.17 MiB, 5.23 MiB and 22–25 KiB respectively. A high frequency in the first product design reached \(5.37\times10^7\) against \(3.46\times10^4\) in the independent design. Evaluating very different shifts may cost different amounts in a spatial solver.

The observed dot-product discrepancy was below \(2.8\times10^{-13}\) across all methods. This finite check is narrower than a uniform roundoff guarantee. The frozen verifier expects arrays of distinct shifts. A [post-test wrapper](../../work/replication/mass_rule/safe.py) materializes iterators, merges repeated-shift noise charges, validates finite inputs, increases precision when a lower certificate fails and uses exact dyadic accumulation for scalar predictions. Its [separate checks](../../work/replication/mass_rule/safe_test.py) cover iterator and cancellation failures identified in the [audit](../../work/replication/product_audit.md). Timings above use the frozen code.

For a new calculation, the independent design gave the tightest verified bounds here. The product construction supplies the independent impossibility check in both comparisons. See the [accuracy and count theorem](mass.md) for assumptions.
