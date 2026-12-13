# Blind test with scalar real shifts

**Both leading methods recovered the small exact models. Neither won consistently on time.** A three-mode fit on the 22-mode reaction–diffusion problem missed by \(3.10\times 10^{-4}\), even though the input rounding error was less than \(10^{-17}\). This result motivates a separate mass-bounded model.

An independent author chose the [five cases](../../work/replication/laplace_cases/cases.py) and a separate author implemented [nonlinear least squares](../../work/replication/laplace_nls/DIGEST.md). The [protocol](../../work/replication/laplace_test/LOCK.md) and [hashes](../../work/replication/laplace_test/FROZEN.sha256) preceded disclosure. The seed was 844178532678561347. Each method received the same real shifts, binary64 scalar readings, time targets and mode budget. No solver saw the true order, rates, mass, errors or reference. All used zero additional PDE queries. This benchmark measures scalar reconstruction. It does not time PDE solves.

| Case | Reads | Max input error | Pick max error | Independent max error | Grid init max error |
|---|---:|---:|---:|---:|---:|
| Two modes, order .673 | 5 | 8.31e−17 | 1.13e−14 | 3.74e−16 | 2.92e−16 |
| Cluster, order .46 | 7 | 1.67e−5 | 5.20e−5 | 5.20e−5 | 5.20e−5 |
| Clock dilation, true order 1 | 3 | 4.13e−5 | 3.48e−5 | 3.48e−5 | 3.48e−5 |
| Connected path, order .83 | 9 | 5.11e−17 | 6.19e−16 | 6.55e−16 | 1.71e−3 |
| 22 modes fitted with 3, order .74 | 7 | 9.81e−18 | 3.10e−4 | 3.10e−4 | 1.68e−3 |

The errors are the maximum absolute error across the case's four or five targets. They were identical across the six recorded calls for every method. The independent default uses a related spectral feasibility test to initialize the order, followed by a rate pencil and nonlinear refinement when necessary. On some rows it accepts the initializer without a nonlinear solve. Disabling both spectral initializers isolated their contribution. On the network that variant inferred order one and lost about twelve decimal orders of accuracy. That is a failure of this initializer and optimizer combination. It is not an impossibility theorem for nonlinear fits.

| Case | Pick wall / CPU | Independent wall / CPU | Grid init wall / CPU | Pick first | Independent first |
|---|---:|---:|---:|---:|---:|
| Two modes | 2.22 / 2.22 | 3.73 / 3.44 | 23.33 / 23.33 | 1.97 | 2.74 |
| Cluster | 14.63 / 9.38 | 4.36 / 4.30 | 47.22 / 47.22 | 18.81 | 4.74 |
| Clock dilation | 2.12 / 2.12 | 30.74 / 30.64 | 34.28 / 34.24 | 432.35 | 73.21 |
| Connected path | 54.41 / 39.64 | 5.03 / 5.03 | 38.44 / 38.41 | 314.85 | 9.63 |
| Extra modes | 2.80 / 2.80 | 3.51 / 3.52 | 202.57 / 164.97 | 2.09 | 5.03 |

Times in ms include per-fit setup, checks and retries. First calls are elapsed time after imports. Remaining entries use five warm medians in fresh processes per case and method. The clock case reverses on a first call. Imports themselves took 0.91–4.11 s and are separately recorded. Resource competition makes individual ratios machine-specific. Maximum resident memory was 50.6–51.0 MiB for projection and 55.6–56.1 MiB for the comparison fits. Additional traced Python peaks were 69–189 KiB and 11–72 KiB respectively. Library allocations can escape Python tracing.

The clock case entered the constrained projection, taking one solver call, 16 solver iterations and one attempted complementarity refinement. On the path, binary64 order search was followed by 94 multiprecision tests, one multiprecision solve and a second time inversion. In development a nearly singular positive matrix was mistaken for infeasible data. Separating rounding-level defects reduced one error from 2.5e−6 to 4e−15. A solver returning a strictly interior point also caused up to 6.3e−5 error reproducing its own projected readings. Re-solving for the actual returned point reduced the two worst reproduction errors below 1.4e−13. [Development records](../../work/replication/laplace_impl/dev_second/boundary.log) precede the frozen fix. These safeguards do not certify floating-point stability.

Reference data came from the specified spectra in 132-bit ball arithmetic. Readings cost 0.09–0.31 ms per case to generate. Target values used a separate longer parabolic quadrature with truncation allowance or the ordinary exponential. High-precision de Hoog inversion agreed to within 2e−38 of the ball midpoints at first and last targets. See [raw records](../../work/replication/laplace_test/raw/summary.json) and [harness](../../work/replication/laplace_test/run.py) for individual counts, errors and timings. The implementation uses one draw of the cluster noise. The table gives no average-case accuracy or general speedup claim.
