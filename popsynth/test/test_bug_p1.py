import numpy as np
import popsynth
import pytest
from scipy import integrate, stats

from popsynth.distributions.spherical_distribution import (
    ConstantSphericalDistribution, )


def _ks_p_value(normalize):
    popsynth.silence_progress_bars()
    try:
        np.random.seed(1234)
        d = ConstantSphericalDistribution(seed=1234)
        d.Lambda = 1.0
        d.r_max = 5.0
        if hasattr(
                d, "set_rng"
        ):  # Generator API (after R3); the global seed above serves pre-R3 commits
            d.set_rng(np.random.default_rng(1234))
        d.draw_distance(size=20000, normalize=normalize)
        r = np.asarray(d.distances)

        def dens(x):
            return d.dNdV(x) * d.differential_volume(x) / d.time_adjustment(x)

        total = integrate.quad(dens, 0.0, d.r_max)[0]

        def cdf_one(x):
            return integrate.quad(dens, 0.0, x)[0] / total

        cdf = np.vectorize(cdf_one)
        p = stats.kstest(r, cdf).pvalue
        print(f"\nnormalize={normalize} n={len(r)} p={p}")
        return p
    finally:
        popsynth.show_progress_bars()


def test_draw_distance_normalize_matches_density():
    assert _ks_p_value(True) > 0.01


def test_draw_distance_unnormalized_matches_density():
    assert _ks_p_value(False) > 0.01
