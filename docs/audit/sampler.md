# Distance sampler: exact accept/reject under a piecewise envelope (P2, P3)

`SpatialDistribution.draw_distance` now calls
`popsynth.utils.rejection_sample.envelope_rejection_sample(size, dNdr_norm, r_max, rng=self.rng)`
for both progress settings, and stores `self._sampler_stats`. The 500-point flat `ymax` and the per-object scalar loop are gone. The normalisation logic and the probability tail are unchanged.

**Envelope.** [0, r_max] is split into 256 equal bins. In each bin, dN/dr is evaluated on 17 points (edges included) in one vectorised call. A bounded local maximisation follows: 4 rounds that zoom a 17-point grid around the best point, kept inside the bin. The bin height is that maximum times 1.1. The 10 % margin covers what the search can miss: curvature between refinement points, or a second local maximum in the same bin. Bins where every evaluated value is 0 get height 0.

**Sampling.** Each batch is vectorised. A bin is chosen with probability ∝ height × width, r is uniform within the bin, u ~ U(0,1), and r is accepted if u·env(r) < f(r). f is called once per batch, on an array.

**Why it is exact.** Wherever env ≥ f, this is textbook rejection sampling: the accepted r have density exactly ∝ f. The envelope only sets the proposal, and the accept/reject step corrects it against the true density. No tabulated or interpolated CDF is used.

**Guard.** Every proposal is checked for f(r) > env(r). On a violation, the bin is raised to f(r) × 1.1, every sample drawn so far is discarded, and the draw restarts (RuntimeError after 20 restarts). Discarding is what keeps the output exact. Samples accepted under a too-low envelope follow min(f, env), not f, so the returned set always comes from a single run in which the envelope was never violated. The limit: a region that is under-covered but never hit by a proposal cannot be detected. The dense grid plus the refinement is what makes such a region implausible.

**KS tests** (`popsynth/test/test_sampler_exact.py`; 10^5 draws each, seeded). The reference CDFs come only from scipy adaptive quadrature of the density: `quad` (with `points=` at the peak) for the full normalisation and the end pieces, and `quad_vec` over the intervals between sorted samples, checked to 1e-6 against a single `quad` over [0, r_max]. This replaces np.vectorize(quad) because 10^5 full quads are too slow. The assertions in all three cases are p > 0.01 and violations == 0 in the final run, with no restart needed.

| case | n | proposals | violations / restarts | KS p |
|---|---|---|---|---|
| (a) Euclidean sphere, r_max 5 | 100000 | 132838 | 0 / 0 | 0.551 |
| (b) ZPower cosmo, Λ 5, δ 0.1 | 100000 | 132667 | 0 / 0 | 0.701 |
| (c) narrow peak σ = 0.01 at r = 3 | 100000 | 218092 | 0 / 0 | 0.989 |

**Controls.**
- (d) Case (c) with the envelope forced to 0.3× within ±0.05 of the peak and the guard off: KS p = 0 (n = 10^5). The test detects a non-dominating envelope.
- With the same forced envelope and the guard on: 1 restart, then acceptance 0.46. The guard repairs the envelope.
- (e) The old flat ceiling on case (c): the 500-point grid gives ymax / true max = 0.920, so the ceiling sits below the peak. With old `rejection_sample` and n = 2·10^4, KS p = 0.198. **P2 did not reproduce** at this n: the clipped mass is a small fraction of the total. The bias is real (the ceiling is 8 % low), but this test at this n is not powerful enough to see it.

**Speed** (`popsynth.bench --n 1000000 --runs 5`): median 0.731 s vs. the 10.011 s baseline, a ratio of 13.70.
