# Speed baseline (pre-optimisation)

Recorded before any speed commit. Criterion 6 target: 20×, confirmed by the user 2026-12-13 against this baseline.

- Code measured: `1a59b9a` + `popsynth/bench.py` (+ the P1 fix and `.python-version`, merged as `e2a8739`; neither touches the timed path, which uses `normalize=False`)
- Machine: Apple M1 Max
- Python 3.12 (the `.venv` built from the tracked `.python-version`), NumPy 2.5.5, SciPy 1.18.1
- Benchmark: `uv run python -m popsynth.bench --n N --runs R --warmup W`
- Re-measured 2026-12-13 by the orchestrator: the first maker run used a Python 3.14 venv (the pin was gitignored) and a selection boundary of 1e-6 that detected 0 objects. Both corrected; that first run is kept at the end for the record.

## Setup

```python
import popsynth
popsynth.silence_progress_bars()          # progress bars off (they switch to a slower per-object loop otherwise)
pg = popsynth.populations.BPLZPowerCosmoPopulation(Lambda=5.0, delta=0.1, Lmin=10.0, alpha=-0.5, Lbreak=100, beta=-2.0, Lmax=1000.0, r_max=5, seed=1234)
from popsynth.aux_samplers.normal_aux_sampler import NormalAuxSampler
aux = NormalAuxSampler("x", observed=False); aux.mu = 0.0; aux.tau = 1.0
pg.add_auxiliary_sampler(aux)
sel = popsynth.HardFluxSelection(); sel.boundary = 2e-57   # ~median latent flux: 51 % detected at n=1e5
pg.set_flux_selection(sel)
pop = pg.draw_survey(flux_sigma=0.1, n_samples=N)   # draws exactly N objects
```

The setup is rebuilt fresh inside every timed call (`popsynth.bench.draw`).

## Timings (wall clock, `time.perf_counter`, seconds; Python 3.12; warmup 1)

| n | runs | run times | median |
|---|---|---|---|
| 1e4 | 5 | — | 0.094 |
| 1e5 | 5 | — | 0.844 |
| 1e6 | 5 | 10.004, 10.096, 10.011, 10.257, 9.124 | **10.011** |

`BASELINE_SECONDS` in `popsynth/bench.py` = 10.011. A 20× target means ≤ 0.50 s per 10⁶ objects.

## Profile (cProfile, warm `draw(1_000_000)`, by self time; total 10.53 s)

| function | calls | tottime (s) | cumtime (s) |
|---|---|---|---|
| `utils/rejection_sample.py:6 rejection_sample` (scalar Python loop) | 1 | 5.62 | 9.75 |
| numba jitclass boxing wrapper (per-scalar call into the cosmology) | 1 473 642 | 1.29 | 1.29 |
| `cosmological_distribution.py:198 dNdV` | 1 473 641 | 0.92 | 1.54 |
| `distribution.py:314 <lambda>` (dNdr) | 1 473 641 | 0.79 | 4.17 |
| `utils/meta.py:44 __get__` (parameter descriptor) | 2 950 555 | 0.62 | 0.62 |
| builtins `sum` | 10 | 0.50 | 0.50 |
| `cosmological_distribution.py:45 differential_volume` | 1 473 641 | 0.43 | 1.70 |
| `cosmological_distribution.py:74 time_adjustment` | 1 473 641 | 0.14 | 0.14 |

Where the time goes: 93 % is the distance rejection sampler, which proposes one point at a time (1.47 proposals per accepted object) and evaluates dN/dr as a scalar Python call each time. Everything else costs about 0.8 s, of which 0.5 s is ten calls to builtin `sum` (outside the sampler). A vectorised sampler alone reaches about 10×; 20× also needs the remaining 0.8 s halved.

## First maker run (superseded: Python 3.14, boundary 1e-6, 0 detections)

| n | runs | warmup | run times | median |
|---|---|---|---|---|
| 1e4 | 3 | 1 | 0.084, 0.083, 0.096 | 0.084 |
| 1e5 | 5 | 1 | 0.801, 0.734, 0.710, 0.856, 0.880 | 0.801 |
| 1e6 | 5 | 0 | 9.709, 7.673, 6.477, 6.578, 6.939 | 6.939 |

## Profile (cProfile, `draw(100000)`, top 15 by cumulative time)

Single cold call (includes numba JIT compilation), total 3.907 s.

| # | function | cumtime (s) |
|---|---|---|
| 1 | `popsynth/population_synth.py:938(draw_survey)` | 3.909 |
| 2 | `popsynth/distribution.py:304(draw_distance)` | 3.569 |
| 3 | `popsynth/distribution.py:314(<lambda>)` | 3.077 |
| 4 | numba `dispatcher.py:342(_compile_for_args)` | 2.854 |
| 5 | numba `dispatcher.py:873(compile)` | 2.853 |
| 6 | numba `dispatcher.py:79(compile)` | 2.852 |
| 7 | numba `dispatcher.py:86(_compile_cached)` | 2.852 |
| 8 | numba `dispatcher.py:101(_compile_core)` | 2.852 |
| 9 | numba `compiler.py:713(compile_extra)` | 2.852 |
| 10 | numba `compiler.py:433(compile_extra)` | 2.846 |
| 11 | numba `compiler.py:500(_compile_bytecode)` | 2.845 |
| 12 | numba `compiler.py:456(_compile_core)` | 2.845 |
| 13 | numba `compiler_machinery.py:342(run)` | 2.842 |
| 14 | numba `compiler_lock.py:32(_acquire_compile_lock)` | 2.841 |
| 15 | numba `compiler_machinery.py:267(_runPass)` | 2.839 |

Further down, the numba jitclass boxing wrapper (`numba/experimental/jitclass/boxing.py:59`) is called 147,263 times, cumulative 2.523 s.

Where the time goes: `draw_distance` runs a per-object Python lambda (`distribution.py:314`) that calls a numba jitclass method once per object (about 147k boxed calls), so per-object boxing overhead dominates the warm path, and a one-time numba JIT compile (about 2.9 s) inflates this cold profile. The warm 1e5 median (0.801 s) is the more reliable figure.
