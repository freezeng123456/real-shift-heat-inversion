# Heat response from noisy positive real shifts

Estimate the heat response at a specified time from normalized Laplace readings of a nonnegative spectrum of mass at most one. Each reading has deterministic absolute error at most δ. The whole noisy record is fixed before a randomized method draws its seed.

## Mathematical claim

Write L = log(1/δ). The proposed minimax error is asymptotic to √(δ/L). Achieving it requires (2/π² + o(1)) L log L real readings. The [main proof map](outputs/Renewal/mass.md) separates the full-record limit, the optimal count, the fixed schedule and the randomized lower bound. This access model charges for returned scalars. Costs of solving a particular spatial system require separate measurement.

## Numerical result

The independently designed rule gave a slightly tighter worst-case upper bound than the cosine-product design in all three held-out comparisons. Both were within 0.25% of the corresponding lower bound. The product optimizer reached its iteration limit twice. The independent interval calculation checked the returned coefficients.

| Error allowance | Readings | Lower bound | Product upper | Independent upper |
|---|---:|---:|---:|---:|
| 7.5 × 10⁻⁴ | 9 | 0.00961350154 | 0.00963752615 | 0.00963512453 |
| 3 × 10⁻⁶ | 22 | 0.000468476546 | 0.000468493837 | 0.000468488809 |
| 2 × 10⁻⁸ | 35 | 0.0000326935485 | 0.0000326987464 | 0.0000326944606 |

[Results and timings](outputs/Renewal/mass-results.md) · [Frozen protocol](work/replication/mass_test/LOCK.md) · [Product rule](work/replication/mass_rule/design.py) · [Comparison rule](work/replication/mass_compare/rule.py) · [Interval verifier](work/replication/mass_cert/cert.py) · [Precision costs](work/replication/variable_precision.md)

## Verification

```sh
python3 verify_results.py
```

This read-only Python 3.9+ check verifies the frozen code hashes and calculates the excesses from the recorded upper and lower bounds. The saved worker records are in [raw](work/replication/mass_test/raw). For a fresh experiment use a separate copy, set up NumPy, SciPy, python-flint and mpmath, move the existing raw directory aside, then run run.py and analyze.py from work/replication/mass_test. A fresh run samples a new seed.

AI-assisted research draft, 13 December 2026. Internal checks cover specified mathematical arguments and numerical cases. Independent expert verification and publication priority remain open.
