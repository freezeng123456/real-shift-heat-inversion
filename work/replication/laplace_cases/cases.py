"""Held-out positive spectral laws and additive observation errors."""

import numpy as np


def cases(seed):
    """Return independent case records. k is the fitting budget, not the truth."""
    rng = np.random.Generator(np.random.PCG64(seed))
    result = []

    def add(name, k, a, rates, masses, t, note, *, limits=(0.01, 100.0),
            noise=None):
        s = np.geomspace(*limits, num=2*k+1)
        error = np.zeros_like(s) if noise is None else noise(s)
        result.append(dict(name=name, k=k, a=a,
                           rates=np.asarray(rates, dtype=float).tolist(),
                           masses=np.asarray(masses, dtype=float).tolist(),
                           s=s.tolist(), t=t, noise=error.tolist(), note=note))

    add('unknown_order', 2, 0.673, [0.19, 4.6], [0.43, 0.92],
        [0.1, 0.56, 2.4, 10.0],
        'Two separated relaxation rates with exact data and unknown order.')

    add('cluster', 3, 0.46, [0.64, 0.655, 8.1], [0.33, 0.48, 0.27],
        [0.16, 0.51, 1.0, 4.0, 8.7],
        'Two nearby slow rates and one fast rate. Independent uniform '
        'measurement errors bounded by 2e-5 in absolute value.',
        limits=(0.015, 90.0),
        noise=lambda s: rng.uniform(-2e-5, 2e-5, size=s.shape))

    def calibration(s):
        # A small dilation of the log-frequency axis at the admissible boundary.
        q = s**1.0004
        return 1.2*(q/(q+1.4)-s/(s+1.4))

    add('clock_calibration', 1, 1.0, [1.4], [1.2], [0.1, 0.8, 2.7, 7.5],
        'True ordinary relaxation. Log-frequency scale error of +400 ppm '
        'induces additive errors consistent with inadmissible order 1.0004.',
        limits=(0.02, 65.0), noise=calibration)

    # A connected weighted path with a collocated injection and readout.
    # An irreducible tridiagonal matrix has simple spectrum and every
    # eigenvector has a nonzero first component by the row recurrence.
    incidence = np.diff(np.eye(4), axis=0)
    weights = np.array([0.7, 2.9, 1.6])
    L = incidence.T @ (weights[:, None]*incidence)
    rates, vec = np.linalg.eigh(L)
    rates[0] = 0.0  # The exact constant mode of the graph Laplacian.
    add('network', 4, 0.83, rates, vec[0]**2,
        [0.11, 0.35, 1.3, 3.9, 9.2],
        'Four-node weighted path with successive conductances 0.7, 2.9, 1.6. '
        'Unit source and readout at the first node. Exact data include a '
        'conserved mode and three decaying modes.')

    # Homogeneous Dirichlet data, interior indices 1,...,22. Since 23 is
    # prime, no discrete sine mode vanishes at interior node 5.
    modes = np.arange(1, 23)
    rates = 0.13 + 4*0.08*23**2*np.sin(np.pi*modes/46)**2
    masses = (2.0/23)*np.sin(5*np.pi*modes/23)**2
    add('reaction_diffusion', 3, 0.74, rates, masses,
        [0.1, 0.29, 1.1, 3.6, 10.0],
        'Second differences for -0.08 d^2/dx^2 + 0.13 on (0,1) with zero '
        'Dirichlet boundaries and 22 interior nodes. Unit initial vector at '
        'node 5 and readout there. Exact data for 22 modes, fitted with 3.',
        limits=(0.01, 120.0))
    return result
