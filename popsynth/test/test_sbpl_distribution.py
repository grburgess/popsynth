"""Unit tests for SmoothlyBrokenPowerLawDistribution / SBPLZPowerCosmoPopulation
(gate-3 re-plan, popinf-gates loop iteration 4.1).

(a) phi(L) integrates to 1 to 1e-8 (scipy quad).
(b) 1e6 draws vs. the analytic CDF: KS p > 0.01.
(c) limiting slopes d ln phi / d ln L -> alpha far below Lstar,
    -> alpha - delta far above Lstar, to 1e-3.
(d) a full SBPLZPowerCosmoPopulation draw with SoftFluxSelection runs.
"""

import numpy as np
import scipy.integrate as integrate
import scipy.stats as stats

import popsynth
from popsynth.distributions.sbpl_distribution import (
    SmoothlyBrokenPowerLawDistribution,
    _ln_phi_shape,
)

# truth used throughout: matches docs/research/2026-09-23-gate3-smooth-ordered-lf.md
LMIN = 1e49
LMAX = 1e55
LSTAR = 1e52
ALPHA = -0.5
DELTA = 1.5  # alpha - beta
W = 0.5
BETA = ALPHA - DELTA


def _make_distribution():
    d = SmoothlyBrokenPowerLawDistribution()
    d.Lmin = LMIN
    d.Lmax = LMAX
    d.Lstar = LSTAR
    d.alpha = ALPHA
    d.delta = DELTA
    d.w = W
    return d


def test_phi_normalization():
    d = _make_distribution()

    val, err = integrate.quad(lambda L: float(d.phi(L)),
                              d.Lmin,
                              d.Lmax,
                              limit=200)

    assert abs(val - 1.0) < 1e-8


def test_draws_match_analytic_cdf_ks():
    d = _make_distribution()

    np.random.seed(0)
    L = d.draw_luminosity(size=1_000_000)
    x = np.log(L)

    # independent, finer (200001-point) trapezoidal CDF than
    # draw_luminosity's own 20001-point tabulation grid, as an
    # ~analytic reference
    grid = np.linspace(np.log(d.Lmin / d.Lstar), np.log(d.Lmax / d.Lstar),
                       200_001)
    ln_g = _ln_phi_shape(grid, d.alpha, d.delta, d.w) + grid
    g = np.exp(ln_g - ln_g.max())
    cdf = np.concatenate(
        ([0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(grid))))
    cdf /= cdf[-1]
    x_grid_abs = grid + np.log(d.Lstar)

    def cdf_interp(xx):
        return np.interp(xx, x_grid_abs, cdf)

    res = stats.kstest(x, cdf_interp)

    assert res.pvalue > 0.01


def test_limiting_slopes():
    d = _make_distribution()

    def dlnphi_dlnL(L, h=1e-4):
        l1 = np.log(d.phi(L * np.exp(h)))
        l2 = np.log(d.phi(L * np.exp(-h)))
        return float((l1 - l2) / (2 * h))

    slope_low = dlnphi_dlnL(d.Lmin * 1.0001)
    slope_high = dlnphi_dlnL(d.Lmax * 0.9999)

    assert abs(slope_low - ALPHA) < 1e-3
    assert abs(slope_high - BETA) < 1e-3


def test_sbpl_zpower_cosmo_population_with_soft_flux_selection():
    pop_gen = popsynth.SBPLZPowerCosmoPopulation(
        Lambda=100,
        delta=-2,
        Lmin=LMIN,
        Lmax=LMAX,
        Lstar=LSTAR,
        alpha=ALPHA,
        lf_delta=DELTA,
        w=W,
        r_max=6,
        seed=1234,
        is_rate=True,
    )

    selection = popsynth.SoftFluxSelection()
    selection.boundary = 5e-7
    selection.strength = 20
    pop_gen.set_flux_selection(selection)

    distance_selection = popsynth.BernoulliSelection()
    distance_selection.probability = 0.3
    pop_gen.set_distance_selection(distance_selection)

    pop = pop_gen.draw_survey(flux_sigma=0.1)

    assert pop.n_objects > 0
    assert pop.n_detections > 0
    assert np.all(np.isfinite(np.asarray(pop.fluxes)))
