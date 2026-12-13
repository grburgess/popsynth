| bug | test id | pre-fix commit | fix commit | pre-fix result | HEAD result |
|---|---|---|---|---|---|
| P1 | popsynth/test/test_bug_p1.py::test_draw_distance_normalize_matches_density | 1a59b9a | 149c437 | FAIL (KS p=0.0) | PASS (KS p=0.707) |
| P5 | popsynth/test/test_bug_p5.py::test_redraw_resamples_auxiliary_values, ::test_redraw_same_seed_is_identical | 5570063 | 2a92372 | FAIL (shape (200,) vs (100,) on redraw; observed fluxes differ on a same-seed redraw) | PASS |

draw_distance(normalize=True) with progress bars silenced passed the unnormalised dNdr to rejection_sample but took the ceiling ymax from the normalised density, so wherever dNdr > ymax every proposal was accepted and draws flattened toward uniform in r.
Only PopulationSynth.draw_survey(normalize=True) with progress bars silenced is affected; the progress-bar branch and normalize=False were already correct.
Reproduce: `git checkout 1a59b9a -- popsynth/distribution.py && uv run pytest -o addopts="" popsynth/test/test_bug_p1.py`

P5: a second `draw_survey` on the same PopulationSynth kept the auxiliary samplers and selectors flagged as sampled, so it reused the first draw's auxiliary values and selections (a redraw of another size failed with a shape mismatch; a same-seed redraw consumed a shorter random stream and so changed the observed fluxes). Fixed by resetting them at the start of `draw_survey`. Affects only code that draws twice from one PopulationSynth object.
Reproduce: `git checkout 5570063 -- popsynth/population_synth.py && uv run pytest -o addopts="" popsynth/test/test_bug_p5.py` (then `git checkout HEAD -- popsynth/population_synth.py`)
