import numpy as np
import scipy.integrate as integrate

from popsynth.distribution import DistributionParameter, LuminosityDistribution

# CDF tabulation grid size for inverse-CDF sampling (brief: >= 20000 points,
# uniform in ln L).
_N_GRID = 20001


def _ln_phi_shape(x, alpha, delta, w):
    """ln of the *unnormalized* density in L, as a function of
    x = ln(L / Lstar):

        ln phi(L) = alpha * x - delta * w * softplus(x / w)

    softplus(t) = ln(1 + e^t), computed as ``np.logaddexp(0, t)`` for
    numerical stability (no overflow for large |t|).

    As x -> -inf: softplus(x / w) -> 0, so ln phi -> alpha * x (slope alpha).
    As x -> +inf: softplus(x / w) -> x / w, so
        ln phi -> alpha * x - delta * x = (alpha - delta) * x
    (slope beta = alpha - delta). The transition spans roughly +/- w in x.
    """
    t = np.asarray(x, dtype=float) / w

    return alpha * x - delta * w * np.logaddexp(0.0, t)


def sbpl_phi_unnormalized(L, Lstar, alpha, delta, w):
    """The unnormalized density in L, phi(L) up to the constant that makes
    it integrate to 1 over [Lmin, Lmax]."""

    L = np.asarray(L, dtype=float)
    x = np.log(L / Lstar)

    return np.exp(_ln_phi_shape(x, alpha, delta, w))


def sbpl_normalization(Lmin, Lmax, Lstar, alpha, delta, w):
    """C = integral_Lmin^Lmax phi_unnormalized(L) dL.

    Evaluated by the substitution x = ln(L / Lstar), dL = L dx, so the
    integral runs over the finite, well-conditioned support
    [ln(Lmin / Lstar), ln(Lmax / Lstar)] instead of directly over L (which
    spans the full [Lmin, Lmax] range, here up to six decades).
    """

    x_min = np.log(Lmin / Lstar)
    x_max = np.log(Lmax / Lstar)

    def integrand(x):
        # phi_unnormalized(L) * dL/dx = exp(ln_phi_shape(x)) * Lstar * e^x
        # quad requires a python scalar (numpy>=2 no longer implicitly
        # converts a 0-d array to a scalar; see bpl_distribution.py).
        return float(np.exp(_ln_phi_shape(x, alpha, delta, w) + x) * Lstar)

    C, _ = integrate.quad(integrand, x_min, x_max, limit=200)

    return C


def sample_sbpl(u, Lmin, Lmax, Lstar, alpha, delta, w, n_grid=_N_GRID):
    """Inverse-CDF sample L for each u in [0, 1), via a CDF tabulated on a
    grid uniform in x = ln L (``n_grid`` points spanning
    [ln Lmin, ln Lmax]), with linear interpolation of the CDF in x.
    """

    x_min = np.log(Lmin / Lstar)
    x_max = np.log(Lmax / Lstar)

    x_grid = np.linspace(x_min, x_max, n_grid)

    # density in x (up to an overall constant): phi_unnormalized(L) * L
    ln_g = _ln_phi_shape(x_grid, alpha, delta, w) + x_grid
    # subtract the max before exponentiating for numerical safety; an
    # overall constant factor cancels once the cdf is renormalized below.
    g = np.exp(ln_g - ln_g.max())

    cdf = np.concatenate(
        ([0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(x_grid))))
    cdf /= cdf[-1]

    x_samples = np.interp(u, cdf, x_grid)

    return Lstar * np.exp(x_samples)


class SmoothlyBrokenPowerLawDistribution(LuminosityDistribution):
    _distribution_name = "SmoothlyBrokenPowerLawDistribution"

    Lmin = DistributionParameter(vmin=0)
    Lmax = DistributionParameter(vmin=0)
    Lstar = DistributionParameter(vmin=0)
    alpha = DistributionParameter()
    delta = DistributionParameter(vmin=0)
    w = DistributionParameter(vmin=0)

    def __init__(self, seed: int = 1234, name: str = "sbpl"):
        """A smoothly broken power law luminosity distribution
        (Ryde 1999, arXiv:astro-ph/9811462-style smooth double power law;
        the bounded-break / fixed-transition-width convention follows
        Talbot & Thrane 2018 and GWTC-2's smoothly broken mass function).

        In x = ln(L / ``Lstar``):

            ln phi(L) = alpha * x - delta * w * softplus(x / w) + const

        so d ln phi / d ln L -> ``alpha`` for L << ``Lstar`` and ->
        ``alpha`` - ``delta`` (= beta) for L >> ``Lstar``, with a smooth
        transition of width ~ ``w`` in ln L for every ``delta``. ``phi(L)``
        is a density in L (dN/dL), the same convention as
        :class:`BPLDistribution`, numerically normalized (by quadrature) to
        integrate to 1 over the fixed support [``Lmin``, ``Lmax``].

        :param seed: Random seed
        :type seed: int
        :param name: Name of the distribution
        :type name: str
        :param Lmin: Fixed lower edge of the support
        :type Lmin: :class:`DistributionParameter`
        :param Lmax: Fixed upper edge of the support
        :type Lmax: :class:`DistributionParameter`
        :param Lstar: Break luminosity
        :type Lstar: :class:`DistributionParameter`
        :param alpha: Lower-luminosity slope, d ln phi / d ln L for L << Lstar
        :type alpha: :class:`DistributionParameter`
        :param delta: Slope change at the break, delta = alpha - beta > 0
        :type delta: :class:`DistributionParameter`
        :param w: Transition width, in ln L
        :type w: :class:`DistributionParameter`
        """
        lf_form = r"\ln \phi(L) = \alpha x - \delta w "
        lf_form += r"\,\mathrm{softplus}(x/w) + \mathrm{const},"
        lf_form += r"\ x = \ln(L/L_\star)"

        super(SmoothlyBrokenPowerLawDistribution, self).__init__(seed=seed,
                                                                 name=name,
                                                                 form=lf_form)

    def phi(self, L):

        C = sbpl_normalization(self.Lmin, self.Lmax, self.Lstar, self.alpha,
                               self.delta, self.w)

        return (sbpl_phi_unnormalized(L, self.Lstar, self.alpha, self.delta,
                                      self.w) / C)

    def draw_luminosity(self, size=1):

        u = np.atleast_1d(self.rng.uniform(size=size))

        return sample_sbpl(
            u,
            self.Lmin,
            self.Lmax,
            self.Lstar,
            self.alpha,
            self.delta,
            self.w,
        )
