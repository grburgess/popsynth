"""
P2 regression: the old distance sampler drew under a flat ceiling ymax =
max of dN/dr on a 500-point grid of [0, r_max]. On a narrow peak the grid
misses the top (ymax = 0.92 x the true maximum), so the draws follow
min(f, ymax) and the core of the peak is under-populated.

Statistic: the number of draws in the core window |r - 3| < W, against the
binomial expectation from quadrature of the density itself (binomial
z-test). N is chosen so that the old sampler's expected shift is >= 7
sigma (at 6 sigma, 2 sigma beyond the |z| < 4 threshold, a false pass on
the old sampler has a ~2 % chance; at 7.8 sigma it is ~1e-4). The old
scalar loop needs ~46 s for this N.
Goes through the public API (draw_distance), so it runs unchanged on the
pre-fix commit.
"""

import numpy as np
import scipy.integrate as integrate

from popsynth.distributions.spherical_distribution import (
    ConstantSphericalDistribution, )

PEAK = 3.0
SIGMA = 0.01
R_MAX = 5.0
W = 0.003  # core window half-width, where the 500-point ceiling clips f
N = 90_000
SEED = 2024


class NarrowPeakDistribution(ConstantSphericalDistribution):

    def dNdV(self, distance):
        return 1e-3 + np.exp(-0.5 * ((distance - PEAK) / SIGMA)**2)


def _quad(f, a, b):
    pts = [p for p in (PEAK - 5 * SIGMA, PEAK, PEAK + 5 * SIGMA) if a < p < b]
    return integrate.quad(f,
                          a,
                          b,
                          points=pts or None,
                          limit=200,
                          epsabs=0,
                          epsrel=1e-10)[0]


def test_narrow_peak_core_count():
    d = NarrowPeakDistribution(seed=1234)
    d.Lambda = 1.0
    d.r_max = R_MAX
    f = lambda r: d.dNdV(r) * d.differential_volume(r) / d.time_adjustment(r)

    # true core probability, and what the old flat ceiling would give
    p = _quad(f, PEAK - W, PEAK + W) / _quad(f, 0.0, R_MAX)
    ymax = np.max(f(np.linspace(0.0, R_MAX, 500)))
    g = lambda r: np.minimum(f(r), ymax)
    p_old = _quad(g, PEAK - W, PEAK + W) / _quad(g, 0.0, R_MAX)
    sd = np.sqrt(N * p * (1 - p))
    shift_old = N * (p_old - p) / sd
    assert shift_old <= -7.0  # the test has the power to fail the old sampler

    d.set_rng(np.random.default_rng(SEED))
    d.draw_distance(N)
    k = int(np.sum(np.abs(d.distances - PEAK) < W))
    z = (k - N * p) / sd
    print(
        f"\nP2 core count: n={N} W={W} expected={N * p:.1f} "
        f"(old ceiling would give {N * p_old:.1f}, shift {shift_old:.2f} sigma) "
        f"observed={k} z={z:.2f}")
    assert abs(z) < 4
