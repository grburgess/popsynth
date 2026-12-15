import numpy as np
from scipy import stats

from popsynth.aux_samplers.plaw_aux_sampler import BrokenPowerLawAuxSampler

XMIN, XBREAK, XMAX, ALPHA, BETA = 1.0, 10.0, 100.0, -1.2, -2.5


def _draw(seed, n=20000):
    s = BrokenPowerLawAuxSampler("x", observed=False)
    s.xmin, s.xbreak, s.xmax, s.alpha, s.beta = XMIN, XBREAK, XMAX, ALPHA, BETA
    s.set_rng(np.random.default_rng(seed))
    s.true_sampler(n)
    return np.asarray(s.true_values)


def test_bpl_aux_sampler_is_seeded():
    assert np.array_equal(_draw(3), _draw(3))


def test_bpl_aux_sampler_follows_the_density():
    x = _draw(5)
    assert np.all((x >= XMIN) & (x <= XMAX))

    # continuous broken power law: x**a1 below the break, xb**(a1-a2) x**a2 above
    def piece(lo, hi, a):
        return (hi**(a + 1) - lo**(a + 1)) / (a + 1)

    lower = piece(XMIN, XBREAK, ALPHA)
    upper = XBREAK**(ALPHA - BETA) * piece(XBREAK, XMAX, BETA)

    def cdf(v):
        v = np.asarray(v)
        below = piece(XMIN, np.minimum(v, XBREAK), ALPHA)
        above = XBREAK**(ALPHA - BETA) * piece(XBREAK, np.maximum(v, XBREAK),
                                               BETA)
        return (below + above) / (lower + upper)

    assert stats.kstest(x, cdf).pvalue > 1e-3
