# Speed baseline (pre-optimisation)

Recorded before any speed commit. Criterion 6 target (20×) is provisional until reviewed against this baseline.

- Commit measured: `1a59b9a` (branch `audit/baseline`)
- Machine: Apple M1 Max (`sysctl -n machdep.cpu.brand_string`)
- Python: 3.14.2 (the worktree `.venv`, as reported by `uv run`)
- NumPy 2.5.5, SciPy 1.18.1
- Benchmark: `uv run python -m popsynth.bench --n N --runs R --warmup W`

## Setup

```python
import popsynth
popsynth.silence_progress_bars()          # progress bars off (they switch to a slower per-object loop otherwise)
pg = popsynth.populations.BPLZPowerCosmoPopulation(Lambda=5.0, delta=0.1, Lmin=10.0, alpha=-0.5, Lbreak=100, beta=-2.0, Lmax=1000.0, r_max=5, seed=1234)
from popsynth.aux_samplers.normal_aux_sampler import NormalAuxSampler
aux = NormalAuxSampler("x", observed=False); aux.mu = 0.0; aux.tau = 1.0
pg.add_auxiliary_sampler(aux)
sel = popsynth.HardFluxSelection(); sel.boundary = 1e-6
pg.set_flux_selection(sel)
pop = pg.draw_survey(flux_sigma=0.1, n_samples=N)   # draws exactly N objects
```

The setup is rebuilt fresh inside every timed call (`popsynth.bench.draw`).

## Timings (wall clock, `time.perf_counter`, seconds)

| n | runs | warmup | run times | median |
|---|---|---|---|---|
| 1e4 | 3 | 1 | 0.084, 0.083, 0.096 | 0.084 |
| 1e5 | 5 | 1 | 0.801, 0.734, 0.710, 0.856, 0.880 | 0.801 |
| 1e6 | 5 | 0 | 9.709, 7.673, 6.477, 6.578, 6.939 | 6.939 |

`BASELINE_SECONDS` in `popsynth/bench.py` is set to the 1e6 median (6.939 s).

Caveat: the 1e4 smoke run and the 1e5 / 1e6 runs all print "No Objects detected". A check at n=10000 reports `number of detections: 0`, so these timings cover the draw with no detected objects under this selection. This is the setup as specified; it has not been investigated here.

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
