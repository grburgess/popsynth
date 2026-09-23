from popsynth.distributions.sbpl_distribution import (
    SmoothlyBrokenPowerLawDistribution,
)
from popsynth.populations.spatial_populations import ZPowerCosmoPopulation


class SBPLZPowerCosmoPopulation(ZPowerCosmoPopulation):
    def __init__(
        self,
        Lambda: float,
        delta: float,
        Lmin: float,
        Lmax: float,
        Lstar: float,
        alpha: float,
        lf_delta: float,
        w: float,
        r_max: float = 5,
        seed: int = 1234,
        is_rate: bool = True,
    ):
        """
        A population built on the :class:`ZPowerCosmoDistribution` spatial
        distribution and the :class:`SmoothlyBrokenPowerLawDistribution`
        luminosity distribution. Mirrors :class:`BPLZPowerCosmoPopulation`,
        with the hard-edged broken power law replaced by the smoothly
        broken one.

        Note the two distinct "delta"s: ``delta`` is the index of the
        spatial (1+z)^delta rate evolution (matching
        :class:`BPLZPowerCosmoPopulation`'s ``delta``), while ``lf_delta``
        is the luminosity function's break steepness (alpha - beta) in
        :class:`SmoothlyBrokenPowerLawDistribution`.

        :param Lambda: Local density in units of Gpc^-3
        :type Lambda: float
        :param delta: Index of the spatial (1+z)^delta rate evolution
        :type delta: float
        :param Lmin: Fixed lower edge of the luminosity support
        :type Lmin: float
        :param Lmax: Fixed upper edge of the luminosity support
        :type Lmax: float
        :param Lstar: Break luminosity
        :type Lstar: float
        :param alpha: Lower-luminosity slope of the luminosity function
        :type alpha: float
        :param lf_delta: Luminosity function break steepness, alpha - beta
        :type lf_delta: float
        :param w: Luminosity function transition width, in ln L
        :type w: float
        :param r_max: Maximum redshift
        :type r_max: float
        :param seed: Random seed
        :type seed: int
        :param is_rate: `True` if modelling a population of transient
            events, `False` if modelling a population of steady-state
            objects. Default is `True`.
        :type is_rate: bool
        """

        luminosity_distribution = SmoothlyBrokenPowerLawDistribution(
            seed=seed
        )
        luminosity_distribution.Lmin = Lmin
        luminosity_distribution.Lmax = Lmax
        luminosity_distribution.Lstar = Lstar
        luminosity_distribution.alpha = alpha
        luminosity_distribution.delta = lf_delta
        luminosity_distribution.w = w

        super(SBPLZPowerCosmoPopulation, self).__init__(
            Lambda=Lambda,
            delta=delta,
            r_max=r_max,
            seed=seed,
            luminosity_distribution=luminosity_distribution,
            is_rate=is_rate,
        )
