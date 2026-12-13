# Independent real-reading nonlinear fit

Frozen code and dependency hashes are in `SHA256SUMS`. The implementation used only the stated problem, `Fast` and synthetic development inputs. No other implementation or evaluation inputs were read. The parent subsequently confirmed overlap in the smallest-eigenvalue idea. Use `initializer='grid'` to isolate a comparator without spectral order initialization, or `'scan'` to retain a determinant scan. Default `'margin'` is strongest.

Fit unweighted squared error after dividing all readings by their maximum magnitude. Put x = tanh(a log(s)/2), z = (rate−1)/(rate+1) and w = mass/(rate+1). Then y = (1+x) Σ w/(1−xz). Alternating nodes form two divided-difference matrices for y and −y/sᵃ. Their half-sum and half-difference form a rate pencil. Congruence in a polynomial basis gives the moment and support tests used in the order search. The original scan missed paired determinant roots. This floating-point search gives initial estimates without a certificate.

Additional starts use grid NNLS, analytic variable projection and joint positive Levenberg–Marquardt. Signed intermediate weights cannot win selection. Bounds are a ≥ 10⁻⁸ and z ≤ 1−2⁻⁴⁶. Very large recovered masses near that upper boundary are unreliable.

Over 64 ordinary exact development fits the largest absolute response error was 1.25×10⁻¹¹. A noisy three-mode fit matched the readings to 5.4×10⁻¹⁶ yet erred by 0.00266. A 30-mode spectrum fit with one mode erred by 0.112. These are development results.
