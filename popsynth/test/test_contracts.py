"""Contract tests for popsynth's consumers (program board §2, request R4).

cosmogrb reads populations written by older popsynth versions; these tests
pin the attributes it uses."""
from pathlib import Path

import numpy as np
import pytest

import popsynth

COSMOGRB_POP = Path.home(
) / "coding/projects/cosmogrb/cosmogrb/data/test_grb_pop.h5"
NAMED = [
    "ra", "dec", "distances", "duration", "ep", "alpha", "trise", "tdecay",
    "tau"
]


@pytest.mark.skipif(not COSMOGRB_POP.exists(),
                    reason="cosmogrb checkout not present")
def test_reads_cosmogrb_population_file():
    pop = popsynth.Population.from_file(str(COSMOGRB_POP))
    sub = pop.to_sub_population()
    n = len(np.asarray(sub.distances))
    print("objects in sub-population:", n)
    assert n > 0
    for name in NAMED:
        values = np.asarray(getattr(sub, name))
        assert values.shape == (n, ), name
        assert np.all(np.isfinite(values)), name
    latent = np.asarray(sub.fluxes.latent)
    assert latent.shape == (n, )
    assert np.all(latent > 0)
    assert pop.selection is not None
