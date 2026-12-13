# Distance sampler: exact accept/reject under a piecewise envelope (P2, P3)

`SpatialDistribution.draw_distance` now calls
`popsynth.utils.rejection_sample.envelope_rejection_sample(size, dNdr_norm, r_max, rng=self.rng)`
for both progress settings, and stores `self._sampler_stats`. The 500-point flat `ymax` and the per-object scalar loop are gone. The normalisation logic and the probability tail are unchanged.

**Assumption** (a black-box callable cannot be bounded without one). Let h = r_max / (16 · 256) be the envelope grid spacing (1.2·10⁻³ for r_max = 5). dN/dr is non-negative and continuous on [0, r_max], and:
- (A1) distinct turning points (local extrema) of dN/dr are more than 3h apart;
- (A2) dN/dr is either concave or convex on each final golden-section bracket around a local maximum. The bracket is ~10⁻⁴ h wide, so A2 fails only if an inflection point falls inside it.

Smooth densities with finitely many separated turning points satisfy both. A1 is checked at runtime where the grid can resolve it: three consecutive grid differences of alternating sign (+−+ or −+−) put two turning points within 3h, and the build raises RuntimeError naming r and the bin. Differences below 10⁻¹² · max f carry no sign. A pair of turning points that the grid aliases cannot be seen, which is why A1 is an assumption and not a theorem.

**Envelope** (`_build_envelope`, `_mode_bound`). dN/dr is evaluated once, vectorised, on the grid x_0..x_M (M = 4096). Each cell [x_j, x_{j+1}] gets a bound:
- *Monotone cell, or a cell holding only a minimum:* the maximum lies at an edge, so the bound is max(f(x_j), f(x_{j+1})), the higher edge value.
- *Mode cells:* under A1, a cell can contain an interior maximum t only if x_j or x_{j+1} is a discrete local maximum x_i of the grid (f(x_i) ≥ its neighbours; at the domain ends only one neighbour is compared). Then t lies in [x_{i−1}, x_{i+1}], and f is unimodal there, because that window has room for only one turning point. Golden-section maximisation (20 steps, vectorised over all grid maxima) shrinks the bracket to [a, b] and keeps t inside it. Let c be the best interior point, s1 = (f(c) − f(a)) / (c − a) and s2 = (f(c) − f(b)) / (b − c). The bound is max(U, f(a), f(b)) with U = f(c) + max(0, s1 (b − c), s2 (c − a)).
  - If f is concave on [a, b], it lies below the extension of each chord outside that chord's interval, so f ≤ U.
  - If f is convex on [a, b], f ≤ max(f(a), f(b)).
  - U − f(c) is the explicit maximisation tolerance. It is O(f''·(b − a)²), which is 10⁻¹² relative on the narrow peak.

  Both cells of the bracket take this bound.

A bin's height is the maximum over its 16 cells, times (1 + 10⁻¹²). That factor covers the floating-point error in one evaluation of f and in the bound's arithmetic. There is no fudge factor. The ratio of height to the true bin maximum (from a 2000-point-per-bin scan) is 1.000000000001 at the narrow peak and on the ZPower density, and ≤ 1.000004 on the Euclidean r² density. The build takes 0.3 to 0.5 ms (one 4097-point call plus 22 small calls).

**Sampling.** Each batch is vectorised. A bin is chosen with probability ∝ height × width, r is uniform within the bin, u ~ U(0,1), and r is accepted if u·env(r) < f(r). f is called once per batch, on an array.

**Why it is exact.** Under A1 and A2, env ≥ f everywhere, and this is textbook rejection sampling: the accepted r have density exactly ∝ f. The envelope only sets the proposal, and the accept/reject step corrects it against the true density. No tabulated or interpolated CDF is used.

**No restart.** The old guard discarded the draw and restarted on any proposal with f(r) > env(r). Restarting until no violation is seen conditions the output on that event, which biases it, so the guard is removed (`max_restarts` and the `restarts` stat are gone). Every proposal is still checked. `stats["violations"]` counts proposals with f(r) > env(r). A violation now means the assumption failed, so the sampler raises RuntimeError naming the bin and never resamples. `_envelope_scale` (which forces a low envelope) and `_raise_on_violation=False` are test-only hooks for the control below.

**KS tests** (`popsynth/test/test_sampler_exact.py`; 10^5 draws each, seeded). The reference CDFs come only from scipy adaptive quadrature of the density: `quad` (with `points=` at the peak) for the full normalisation and the end pieces, and `quad_vec` over the intervals between sorted samples, checked to 1e-6 against a single `quad` over [0, r_max]. All three cases assert p > 0.01 and violations == 0.

| case | n | proposals | violations | KS p |
|---|---|---|---|---|
| (a) Euclidean sphere, r_max 5 | 100000 | 120768 | 0 | 0.758 |
| (b) ZPower cosmo, Λ 5, δ 0.1 | 100000 | 120612 | 0 | 0.846 |
| (c) narrow peak σ = 0.01 at r = 3 | 100000 | 198183 | 0 | 0.591 |

**Controls.**
- (d) Case (c) with the envelope forced to 0.3× within ±0.05 of the peak and the raise disabled gives KS p = 0 (n = 10^5), so the test detects a non-dominating envelope. With the raise on, the same envelope raises RuntimeError (`test_violation_raises`).
- (e) A density whose turning points are one grid cell apart makes the A1 check raise (`test_assumption_check_raises`).
- (f) The old flat 500-point ceiling (P2) sits at 0.920 × the true peak. The KS test at n = 2·10^4 (p = 0.198) did not have the power to see it. `popsynth/test/test_bug_p2.py` replaces it with a targeted test through `draw_distance`: it counts draws in |r − 3| < 0.003 against the quadrature expectation (binomial z-test). The test asserts the old ceiling's expected shift is ≤ −7σ at n = 9·10^4 (it is −7.79σ). Result: z = −5.68, FAIL, on the pre-fix commit 943758f (46 s), and z = 1.07, PASS, on HEAD. See `bug_tests.md`.

**Speed** (`popsynth.bench`, n = 10^6): median 0.287 s against the 10.011 s baseline, a ratio of 34.94. The envelope build is 0.45 ms on the bench density (ZPower, Λ 5, δ 0.1). Its envelope efficiency (∫f / ∫env) is 0.995. The overall accepted/proposed fraction for 10^6 draws is 0.83, and it includes the 1.2× batch overdraw.
