import numpy as np
from scipy import stats

from popsynth.distributions.bpl_distribution import integrate_pl, sample_bpl


def _cdf(x, x0, x1, x2, a1, a2):
    # analytic broken-power-law CDF, continuous at x1, with log pieces for -1
    def piece(lo, hi, a):
        if a == -1.0:
            return np.log(hi / lo)
        return (hi**(a + 1) - lo**(a + 1)) / (a + 1)

    norm2 = x1**(a1 - a2)
    total = piece(x0, x1, a1) + norm2 * piece(x1, x2, a2)
    lo = np.array([piece(x0, xi, a1) for xi in np.minimum(x, x1)])
    hi = np.array([norm2 * piece(x1, xi, a2) if xi > x1 else 0.0 for xi in x])
    return (lo + hi) / total


def test_integrate_pl_index_minus_one():
    w1, w2, total = integrate_pl(1.0, 10.0, 100.0, -1.0, -2.0)
    assert np.isclose(total, np.log(10.0) + 10.0 * (1 / 10 - 1 / 100))
    assert np.isclose(w1 + w2, 1.0)


def test_sample_bpl_index_minus_one_ks():
    rng = np.random.default_rng(42)
    for a1, a2 in [(-1.0, -2.5), (-0.5, -1.0)]:
        u = rng.uniform(size=20000)
        x = sample_bpl(u, 1.0, 10.0, 100.0, a1, a2, rng=rng)
        p = stats.kstest(
            x,
            lambda v: _cdf(np.atleast_1d(v), 1.0, 10.0, 100.0, a1, a2)).pvalue
        assert p > 0.01, (a1, a2, p)
