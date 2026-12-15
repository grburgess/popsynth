import numpy as np
import pytest

from popsynth.aux_samplers.trunc_lognormal_aux_sampler import (
    TruncatedLog10NormalAuxSampler,
    TruncatedLogNormalAuxSampler,
)


@pytest.mark.parametrize(
    "cls", [TruncatedLogNormalAuxSampler, TruncatedLog10NormalAuxSampler])
def test_truncated_samplers_bounded_and_seeded(cls):

    def draw():
        s = cls("t", observed=True)
        s.mu, s.tau, s.lower, s.upper, s.sigma = 0.0, 1.0, 0.5, 3.0, 0.1
        s.set_rng(np.random.default_rng(7))
        s.true_sampler(20000)
        s.observation_sampler(20000)
        return np.asarray(s.true_values), np.asarray(s.obs_values)

    (t1, o1), (t2, o2) = draw(), draw()
    assert np.all((t1 >= 0.5) & (t1 <= 3.0))
    # the log10 sampler used ln(lower), so its support started at 10**ln(0.5)
    assert t1.min() < 0.51
    assert np.array_equal(t1, t2) and np.array_equal(o1, o2)
