"""Speed benchmark for the BPL-Z power-cosmo survey draw.

Usage: uv run python -m popsynth.bench --n 1000000 --runs 5 --warmup 1
"""

import argparse
import statistics
import sys
import time

import popsynth
from popsynth.aux_samplers.normal_aux_sampler import NormalAuxSampler

# Median wall time (s) of the 1e6-object draw, recorded before any speed work.
BASELINE_SECONDS = 10.011

# Speed-up target (audit criterion 6): 20x, confirmed by the user 2026-12-13 against the baseline.
TARGET_RATIO = 20


def draw(n):
    """Build the benchmark population fresh and draw exactly n objects."""
    popsynth.silence_progress_bars()
    pg = popsynth.populations.BPLZPowerCosmoPopulation(
        Lambda=5.0,
        delta=0.1,
        Lmin=10.0,
        alpha=-0.5,
        Lbreak=100,
        beta=-2.0,
        Lmax=1000.0,
        r_max=5,
        seed=1234,
    )
    aux = NormalAuxSampler("x", observed=False)
    aux.mu = 0.0
    aux.tau = 1.0
    pg.add_auxiliary_sampler(aux)
    sel = popsynth.HardFluxSelection()
    sel.boundary = 2e-57  # ~median latent flux of this setup, so about half are detected
    pg.set_flux_selection(sel)
    return pg.draw_survey(flux_sigma=0.1, n_samples=n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1_000_000)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    for _ in range(args.warmup):
        draw(args.n)

    times = []
    for i in range(args.runs):
        t0 = time.perf_counter()
        draw(args.n)
        dt = time.perf_counter() - t0
        times.append(dt)
        print(f"run {i + 1}/{args.runs}: {dt:.3f} s", flush=True)

    median = statistics.median(times)
    ratio = BASELINE_SECONDS / median
    print(f"median: {median:.3f} s")
    print(f"BASELINE_SECONDS: {BASELINE_SECONDS}")
    print(
        f"ratio = BASELINE_SECONDS / median = {ratio:.2f} (target >= {TARGET_RATIO})"
    )
    sys.exit(0 if ratio >= TARGET_RATIO else 1)


if __name__ == "__main__":
    main()
