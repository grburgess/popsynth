"""P5: a second draw_survey on the same PopulationSynth reused the auxiliary
values of the first draw (the samplers stayed flagged as sampled), so a redraw
with another size returned auxiliary arrays of the old length, and a redraw
with the same seed shifted the random stream."""
import numpy as np

import popsynth
from popsynth.aux_samplers.normal_aux_sampler import NormalAuxSampler


def _pop_gen(seed=1234):
    pg = popsynth.populations.ParetoHomogeneousSphericalPopulation(Lambda=0.25,
                                                                   Lmin=1.0,
                                                                   alpha=2.0,
                                                                   seed=seed)
    aux = NormalAuxSampler("x", observed=True)
    aux.mu = 0.0
    aux.tau = 1.0
    aux.sigma = 0.1
    pg.add_auxiliary_sampler(aux)
    sel = popsynth.HardFluxSelection()
    sel.boundary = 1e-2
    pg.set_flux_selection(sel)
    return pg


def test_redraw_resamples_auxiliary_values():
    popsynth.silence_progress_bars()
    pg = _pop_gen()
    pg.draw_survey(flux_sigma=0.1, n_samples=100)
    pop = pg.draw_survey(flux_sigma=0.1, n_samples=200)
    x = np.asarray(pop.x)
    print("n_objects", pop.n_objects, "aux length", len(x))
    assert len(x) == pop.n_objects == 200


def test_redraw_same_seed_is_identical():
    popsynth.silence_progress_bars()
    pg = _pop_gen()
    a = pg.draw_survey(flux_sigma=0.1)
    b = pg.draw_survey(flux_sigma=0.1)
    for name in ("distances", "luminosities", "fluxes", "selection"):
        assert np.array_equal(np.asarray(getattr(a, name)),
                              np.asarray(getattr(b, name))), name
    assert np.array_equal(
        np.asarray(a.x),
        np.asarray(b.x),
    )
