"""
Exactness of the distance sampler: KS tests of draws against reference CDFs
built ONLY from adaptive quadrature (scipy.integrate) of the density itself,
never from the sampler's envelope.
"""

import numpy as np
import pytest
import scipy.integrate as integrate
import scipy.stats as stats

from popsynth.distributions.cosmological_distribution import ZPowerCosmoDistribution
from popsynth.distributions.spherical_distribution import (
    ConstantSphericalDistribution, )
from popsynth.utils.rejection_sample import envelope_rejection_sample

N = 100_000
PEAK = 3.0
PEAK_POINTS = [2.95, 3.0, 3.05]


class NarrowPeakDistribution(ConstantSphericalDistribution):

    def dNdV(self, distance):
        return 1e-3 + np.exp(-0.5 * ((distance - PEAK) / 0.01)**2)


def density(d):
    return lambda r: d.dNdV(r) * d.differential_volume(r) / d.time_adjustment(r
                                                                              )


def _quad(f, a, b, points):
    pts = [p for p in points if a < p < b] or None
    return integrate.quad(f,
                          a,
                          b,
                          points=pts,
                          limit=200,
                          epsabs=0,
                          epsrel=1e-10)[0]


def reference_cdf(f, r_max, points=()):
    """
    CDF of f on [0, r_max] by quadrature. Evaluated on the sorted query
    points as a cumulative sum of integrals between consecutive points
    (quad_vec, vectorised over the intervals) plus quad for the end pieces,
    then checked against one quad over [0, r_max].
    """
    total = _quad(f, 0.0, r_max, list(points))

    def cdf(x):
        x = np.asarray(x, dtype=np.float64)
        order = np.argsort(x)
        xs = x[order]
        lo, hi = xs[:-1], xs[1:]
        seg = integrate.quad_vec(
            lambda t: (hi - lo) * f(lo + (hi - lo) * t),
            0.0,
            1.0,
            epsrel=1e-10,
            norm="max",
        )[0]
        head = _quad(f, 0.0, xs[0], list(points))
        tail = _quad(f, xs[-1], r_max, list(points))
        cum = head + np.concatenate([[0.0], np.cumsum(seg)])
        assert abs(cum[-1] + tail - total) < 1e-6 * total
        out = np.empty_like(x)
        out[order] = cum / total
        return out

    return cdf


def _run(d, seed, points=()):
    d.set_rng(np.random.default_rng(seed))
    d.draw_distance(N)
    cdf = reference_cdf(density(d), d.r_max, points)
    p = stats.kstest(d.distances, cdf).pvalue
    s = d._sampler_stats
    print(f"\n{type(d).__name__}: n={N} proposals={s['proposals']} "
          f"violations={s['violations']} p={p:.4g}")
    assert p > 0.01
    assert s["violations"] == 0
    return p


def test_euclidean_sphere():
    d = ConstantSphericalDistribution(seed=1234)
    d.Lambda = 1.0
    d.r_max = 5.0
    _run(d, 11)


def test_zpower_cosmo():
    d = ZPowerCosmoDistribution(seed=1234)
    d.Lambda = 5.0
    d.delta = 0.1
    d.r_max = 5.0
    _run(d, 12)


def test_narrow_peak():
    d = NarrowPeakDistribution(seed=1234)
    d.Lambda = 1.0
    d.r_max = 5.0
    _run(d, 13, PEAK_POINTS)


def _peak_density():
    d = NarrowPeakDistribution(seed=1234)
    d.Lambda = 1.0
    d.r_max = 5.0
    return d, density(d)


def test_control_low_envelope_is_detected():
    d, f = _peak_density()
    # envelope forced to 30 % of its height around the peak, raise off
    scale = lambda c: np.where(np.abs(c - PEAK) < 0.05, 0.3, 1.0)
    x, _ = envelope_rejection_sample(
        N,
        f,
        d.r_max,
        rng=np.random.default_rng(14),
        _envelope_scale=scale,
        _raise_on_violation=False,
    )
    p = stats.kstest(x, reference_cdf(f, d.r_max, PEAK_POINTS)).pvalue
    print(f"\ncontrol (low envelope, raise off): n={N} p={p:.4g}")
    assert p < 0.01


def test_violation_raises():
    d, f = _peak_density()
    scale = lambda c: np.where(np.abs(c - PEAK) < 0.05, 0.3, 1.0)
    with pytest.raises(RuntimeError, match="exceeds the envelope in bin"):
        envelope_rejection_sample(N,
                                  f,
                                  d.r_max,
                                  rng=np.random.default_rng(14),
                                  _envelope_scale=scale)


def test_assumption_check_raises():
    # turning points one grid cell apart (h = 5 / 4096): grid alternates
    h = 5.0 / 4096
    f = lambda r: 1.0 + 0.5 * np.sin(np.pi * r / h + 0.5)
    with pytest.raises(RuntimeError, match="two turning points"):
        envelope_rejection_sample(10, f, 5.0, rng=np.random.default_rng(1))


# The old flat 500-point ceiling (P2) is tested with power in test_bug_p2.py.
