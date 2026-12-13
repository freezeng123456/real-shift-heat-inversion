"""Sealed relaxation benchmarks. Add delta * noise(name, s, seed) to H(s).

Each case uses one fixed field on the positive real axis for all calls,
algorithms and budgets. The amplitude delta is supplied by the caller.
No random state is shared between case generation and observations.
"""
import numpy as np


def _rng(seed, stream):
    return np.random.default_rng([int(seed) % (1 << 64), stream])


def _record(name, rates, masses, note):
    r = np.asarray(rates, dtype=np.float64)
    p = np.asarray(masses, dtype=np.float64)
    assert r.ndim == 1 and p.shape == r.shape
    assert np.all(np.isfinite(r)) and np.all(r >= 0)
    assert np.all(np.isfinite(p)) and np.all(p >= 0) and p.sum() > 0
    return dict(name=name, rates=r.tolist(), masses=(p / p.sum()).tolist(), note=note)


def _pools(seed):
    # Symmetric representation of a reversible three-state reaction network.
    # A = diag(pi)^(-1/2) L_conductance diag(pi)^(-1/2).
    rng = _rng(seed, 271)
    pi = rng.uniform([0.14, 0.25, 0.29], [0.38, 0.42, 0.57])
    pi /= pi.sum()
    a, b = rng.uniform([0.061, 1.3], [0.22, 3.1])
    lap = np.array([[a, -a, 0], [-a, a + b, -b], [0, -b, b]])
    A = lap / np.sqrt(pi[:, None] * pi[None, :])
    r, Q = np.linalg.eigh(A)
    r[0] = 0.0  # The exact conserved mode.
    return _record('pools', r, Q[1] ** 2,
                   'Middle-pool return probability of a reversible three-state reaction chain. '
                   'A conserved equilibrium mode and two decaying modes.')


def _layers(seed):
    # Cell-centered finite volumes on a unit square with zero normal flux.
    # Face fluxes use harmonic means. The two fields exchange heat locally.
    rng = _rng(seed, 503)
    north, east = 9, 12
    n = north * east
    y, x = np.meshgrid((np.arange(north) + 0.5) / north,
                       (np.arange(east) + 0.5) / east, indexing='ij')
    phases = rng.uniform(-np.pi, np.pi, 4)
    A = np.zeros((2 * n, 2 * n))
    cells = np.arange(n).reshape(north, east)

    def links(p, q, c):
        p, q, c = p.ravel(), q.ravel(), c.ravel()
        A[p, p] += c
        A[q, q] += c
        A[p, q] -= c
        A[q, p] -= c

    for k in (0, 1):
        idx = cells + k * n
        u = np.sin(2 * np.pi * (x + 0.45 * y) + phases[k])
        v = np.cos(2 * np.pi * (y - 0.38 * x) + phases[2 + k])
        kx = (0.009, 0.064)[k] * np.exp(1.02 * u + 0.47 * v)
        ky = (0.034, 0.014)[k] * np.exp(0.61 * u - 0.94 * v)
        links(idx[:, :-1], idx[:, 1:],
              2 * east ** 2 / (1 / kx[:, :-1] + 1 / kx[:, 1:]))
        links(idx[:-1, :], idx[1:, :],
              2 * north ** 2 / (1 / ky[:-1, :] + 1 / ky[1:, :]))
        A[idx, idx] += (0.08, 0.37)[k] * np.exp(0.65 * u * v)
    exchange = 0.83 * np.exp(1.23 * np.sin(5 * x * y + phases[0]) - 0.53 * x)
    links(cells, cells + n, exchange)
    cx, cy = rng.uniform([0.21, 0.23], [0.78, 0.75])
    sensor = np.zeros(2 * n)
    sensor[:n] = np.exp(-0.5 * (((x - cx) / 0.105) ** 2 +
                                ((y - cy) / 0.077) ** 2)).ravel()
    sensor /= np.linalg.norm(sensor)
    r, Q = np.linalg.eigh(A)
    return _record('layers', r, (Q.T @ sensor) ** 2,
                   'Collocated patch heating and sensing on one sheet of a two-layer '
                   'anisotropic conductor. Heterogeneous diffusion, loss and interlayer exchange. '
                   'The spatially discrete finite-volume operator defines the exact target.')


def _glass(seed):
    # Activated independent relaxation sites with broad, clustered barriers.
    rng = _rng(seed, 811)
    lo, hi = -9.0, 9.0
    n = 231
    z = lo + (hi - lo) * (np.arange(n) + rng.random(n)) / n
    c = rng.uniform([-6.1, -0.38, 3.7], [-3.8, 0.49, 6.2])
    w = rng.uniform([0.46, 0.23, 0.49], [1.1, 0.68, 1.48])
    p = 0.17 + np.exp(-0.5 * ((z[:, None] - c) / w) ** 2) @ [0.8, 4.5, 1.1]
    p *= rng.lognormal(0, 0.61, n)
    return _record('glass', 10 ** z, p,
                   'Activated relaxation in a disordered solid. Positive site weights and '
                   'a broad distribution of rates with three barrier clusters.')


def _stencil(seed):
    # With a_j = sqrt(rate_j) and A_j = prod_{k!=j}(a_j+a_k)/(a_j-a_k),
    # sum A_j = 0 for even n. Partial fractions of prod (z-a_j)/(z+a_j)
    # evaluated on z = i sqrt(s) give
    # sum A_j s/(s+a_j^2) = -sin^2(sum atan(a_j/sqrt(s))).
    # Choose the log spacing so the total positive residue is 10^5.
    n = 16
    j = np.arange(n)
    d = j[:, None] - j[None, :]
    keep = ~np.eye(n, dtype=bool)
    lo, hi = 0.05, 5.0
    for _ in range(64):
        h = (lo + hi) * 0.5
        A = np.prod(np.where(keep, np.tanh(d * (h / 4)), 1.0), axis=1) ** -1
        if A[A > 0].sum() > 1e5:
            lo = h
        else:
            hi = h
    center = _rng(seed, 1019).uniform(np.log(1.2), np.log(6.4))
    r = np.exp(center + h * (j - (n - 1) / 2))
    return r, A


def _interlaced(seed):
    r, A = _stencil(seed)
    take = A > 0
    return _record('interlaced', r[take], A[take],
                   'Positive discrete relaxation network with an interlaced alternative. '
                   'At delta = 1e-5 the perturbed observations equal the transfer function '
                   'of the complementary network in exact arithmetic.')


def cases(seed):
    """Return fresh dicts with name, rates, masses and note for an integer seed."""
    return [_pools(seed), _layers(seed), _glass(seed), _interlaced(seed)]


def noise(name, s, seed):
    """Return the normalized additive field at finite s > 0, preserving shape."""
    s = np.asarray(s, dtype=np.float64)
    if not np.all((s > 0) & np.isfinite(s)):
        raise ValueError('s must be finite and positive')
    t = np.log(s)
    if name == 'pools':
        a, b = _rng(seed, 1237).uniform(-np.pi, np.pi, 2)
        f = 0.63 * np.sin(1.79 * t + a) + 0.37 * np.cos(7.11 * t + b)
    elif name == 'layers':
        a, b, c = _rng(seed, 1453).uniform(-np.pi, np.pi, 3)
        f = np.tanh(1.43 * np.cos(3.7 * t + a + 0.31 * t ** 2) +
                    0.65 * np.sin(10.7 * t + b) + 0.32 * np.sin(c))
    elif name == 'glass':
        a, b = _rng(seed, 1669).uniform(-np.pi, np.pi, 2)
        f = 0.74 * np.sign(np.sin(11.91 * t + a)) + 0.26 * np.sin(0.71 * t + b)
    elif name == 'interlaced':
        r, _ = _stencil(seed)
        phase = np.zeros_like(s)
        z = np.sqrt(s)
        for a in np.sqrt(r):
            phase += np.arctan2(a, z)
        f = np.sin(phase) ** 2
    else:
        raise KeyError(name)
    return np.asarray(np.clip(f, -1.0, 1.0))
