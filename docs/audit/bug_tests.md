| bug | test id | pre-fix commit | fix commit | pre-fix result | HEAD result |
|---|---|---|---|---|---|
| P1 | popsynth/test/test_bug_p1.py::test_draw_distance_normalize_matches_density | 1a59b9a | 149c437 | FAIL (KS p=0.0) | PASS (KS p=0.707) |

draw_distance(normalize=True) with progress bars silenced passed the unnormalised dNdr to rejection_sample but took the ceiling ymax from the normalised density, so wherever dNdr > ymax every proposal was accepted and draws flattened toward uniform in r.
Only PopulationSynth.draw_survey(normalize=True) with progress bars silenced is affected; the progress-bar branch and normalize=False were already correct.
Reproduce: `git checkout 1a59b9a -- popsynth/distribution.py && uv run pytest -o addopts="" popsynth/test/test_bug_p1.py`
