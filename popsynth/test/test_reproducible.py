import numpy as np
import pytest

import popsynth
from popsynth.aux_samplers.normal_aux_sampler import NormalAuxSampler
from popsynth.aux_samplers.trunc_normal_aux_sampler import (
    TruncatedNormalAuxSampler, )

popsynth.silence_progress_bars()


def _arrays(obj, prefix="", seen=None):
    """Yield (path, ndarray) for every ndarray reachable from obj."""
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        if obj.dtype != object:
            yield prefix, obj
        return
    if isinstance(obj, dict):
        items = [(str(k), v) for k, v in obj.items()]
    elif isinstance(obj, (list, tuple)):
        items = [(str(i), v) for i, v in enumerate(obj)]
    elif hasattr(obj,
                 "__dict__") and not isinstance(obj,
                                                (type, np.random.Generator)):
        items = list(vars(obj).items())
    else:
        return
    for k, v in items:
        if k in ("logger", "_logger", "rng", "_rng"):
            continue
        yield from _arrays(v, f"{prefix}.{k}" if prefix else k, seen)


def _pareto(seed):
    pop = popsynth.populations.ParetoHomogeneousSphericalPopulation(
        Lambda=0.25, Lmin=1.0, alpha=2.0, seed=seed)
    aux = NormalAuxSampler("x", observed=True)
    aux.mu, aux.tau, aux.sigma = 0, 1, 0.1
    pop.add_observed_quantity(aux)
    sel = popsynth.HardFluxSelection()
    sel.boundary = 1e-2
    pop.set_flux_selection(sel)
    return pop


def _bpl(seed):
    pop = popsynth.populations.BPLZPowerCosmoPopulation(
        Lambda=5.0,
        delta=0.1,
        Lmin=10.0,
        alpha=-0.5,
        Lbreak=100,
        beta=-2.0,
        Lmax=1000.0,
        r_max=5,
        seed=seed,
    )
    aux = NormalAuxSampler("x", observed=False)
    aux.mu, aux.tau, aux.sigma = 0, 1, 0.1
    pop.add_observed_quantity(aux)
    sel = popsynth.HardFluxSelection()
    sel.boundary = 2e-57
    pop.set_flux_selection(sel)
    dsel = popsynth.BernoulliSelection()
    dsel.probability = 0.5
    pop.set_distance_selection(dsel)
    return pop


def _schechter(seed):
    pop = popsynth.populations.SchechterZPowerCosmoPopulation(Lambda=5.0,
                                                              delta=0.1,
                                                              Lmin=10.0,
                                                              alpha=1.5,
                                                              r_max=5,
                                                              seed=seed)
    aux = TruncatedNormalAuxSampler("x", observed=True)
    aux.mu, aux.tau, aux.lower, aux.upper, aux.sigma = 0, 1, -1, 1, 0.1
    pop.add_observed_quantity(aux)
    sel = popsynth.SoftFluxSelection()
    sel.boundary = 2e-57
    sel.strength = 10
    pop.set_flux_selection(sel)
    return pop


FACTORIES = [_pareto, _bpl, _schechter]
IDS = ["pareto", "bpl", "schechter"]


def _draw(factory, seed):
    pg = factory(seed)
    return pg, pg.draw_survey(flux_sigma=0.1)


def _compare(sa, sb):
    a = dict(_arrays(sa))
    b = dict(_arrays(sb))
    assert set(a) == set(b)
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    return a


@pytest.mark.parametrize("factory", FACTORIES, ids=IDS)
def test_same_seed_bit_identical(factory):
    _, s1 = _draw(factory, 1234)
    _, s2 = _draw(factory, 1234)
    arrays = _compare(s1, s2)
    print(sorted(arrays))
    print("detected fraction", s1.selection.sum() / s1.selection.size)
    assert len(arrays) >= 8
    assert any("selection" in k for k in arrays)
    assert any(
        k.startswith("_auxiliary") or "x" in k.split(".") or "auxiliary" in k
        for k in arrays)
    frac = s1.selection.sum() / s1.selection.size
    assert 0.1 <= frac <= 0.9


@pytest.mark.parametrize("factory", FACTORIES, ids=IDS)
def test_different_seed_differs(factory):
    _, s1 = _draw(factory, 1234)
    _, s2 = _draw(factory, 4321)
    d1, d2 = np.asarray(s1.distances), np.asarray(s2.distances)
    assert d1.shape != d2.shape or not np.array_equal(d1, d2)
