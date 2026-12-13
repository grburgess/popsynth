| bug | test id | pre-fix commit | fix commit | pre-fix result | HEAD result |
|---|---|---|---|---|---|
| P1 | popsynth/test/test_bug_p1.py::test_draw_distance_normalize_matches_density | 1a59b9a | 149c437 | FAIL (KS p=0.0) | PASS (KS p=0.707) |
| P2 | popsynth/test/test_bug_p2.py::test_narrow_peak_core_count | 943758f | 280402e | FAIL (n=90000, z=-5.68; expected shift of the old ceiling -7.79σ; 46 s) | PASS (n=90000, z=1.07) |
| P5 | popsynth/test/test_bug_p5.py::test_redraw_resamples_auxiliary_values, ::test_redraw_same_seed_is_identical | 5570063 | 2a92372 | FAIL (shape (200,) vs (100,) on redraw; observed fluxes differ on a same-seed redraw) | PASS |

draw_distance(normalize=True) with progress bars silenced passed the unnormalised dNdr to rejection_sample but took the ceiling ymax from the normalised density, so wherever dNdr > ymax every proposal was accepted and draws flattened toward uniform in r.
Only PopulationSynth.draw_survey(normalize=True) with progress bars silenced is affected; the progress-bar branch and normalize=False were already correct.
Reproduce: `git checkout 1a59b9a -- popsynth/distribution.py && uv run pytest -o addopts="" popsynth/test/test_bug_p1.py`

P5: a second `draw_survey` on the same PopulationSynth kept the auxiliary samplers and selectors flagged as sampled, so it reused the first draw's auxiliary values and selections (a redraw of another size failed with a shape mismatch; a same-seed redraw consumed a shorter random stream and so changed the observed fluxes). Fixed by resetting them at the start of `draw_survey`. Affects only code that draws twice from one PopulationSynth object.
Reproduce: `git checkout 5570063 -- popsynth/population_synth.py && uv run pytest -o addopts="" popsynth/test/test_bug_p5.py` (then `git checkout HEAD -- popsynth/population_synth.py`)

P2: the old `draw_distance` took a flat ceiling ymax from a 500-point grid of [0, r_max]. On a narrow peak (σ = 0.01) the grid misses the top, so ymax = 0.92 × the true maximum, the draws follow min(f, ymax), and the peak core is under-populated. The fix (R7) replaces the ceiling with a provably bounding piecewise envelope (see sampler.md). The test counts draws in |r − 3| < 0.003 against the quadrature expectation (binomial z-test, |z| < 4 to pass).
Reproduce: copy `popsynth/test/test_bug_p2.py` into a checkout of 943758f and run `uv run pytest -q -o addopts="" popsynth/test/test_bug_p2.py -s` there.
