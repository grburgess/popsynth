# Project learnings · popsynth

Distilled by `loop-distill` 2026-12-13 after popsynth-audit completed (7/7).

## 1 Project state as-is
Foundation package of the cosmogrb program (board: ~/coding/projects/cosmogrb/docs/program/BOARD.md). Branch `py312-numpy2` @ `0dbe64f` (local only, not on master, not pushed): uv + Python 3.12 + NumPy 2; every draw from one `numpy.random.Generator` built from the seed; exact distance sampler under a provably bounding piecewise envelope; 10⁶ objects in ~0.29 s (34× the 10.0 s baseline). Consumers: cosmogrb (file contract, `popsynth/test/test_contracts.py`) and popinf (green on its branch `rerecord-popsynth-streams` @ `0d19729`). Next steps are the user's: merge/push popsynth, merge popinf's branch.

## 2 Loop registry + health

| loop | sessions | criteria | status | last touched | flags |
|---|---|---|---|---|---|
| popsynth-audit | 3 | 7/7 verified | complete 2026-12-13 | 2026-12-13 | — |

## 3 Cross-loop verified facts
- A given seed gives a different (statistically equivalent) universe than popsynth ≤ 606e0ac: stream changed RandomState → PCG64 (board C2) and the distance sampler changed twice (C3, C4). Consumers that pin seeded draws must re-record. Verified by session-3 verifier (popinf green after re-record), 2026-12-13.
- Distance-sampler exactness rests on one stated assumption (dN/dr continuous, turning points > 3·r_max/4096 apart; `docs/audit/sampler.md`); envelope violations raise, never resample. Verified by session-2 verifier (KS vs quad p 0.76/0.85/0.59 at 10⁵, 0 violations), 2026-12-13.
- `.python-version` must stay tracked: when it was gitignored, uv built Python 3.14 venvs in worktrees. Verified 2026-12-13.

## 4 Cross-loop rules
- Program rules live on the board (unbinned exact sampling; fix in own repo; M1 CPU float64).
- Before merging any RNG/sampler change, run popsynth's FULL suite and each consumer's suite (popinf ~17–25 min), and post the board C row with HH:MM before the merge. · used:1 last:2026-12-13

## 5 Loop-system project notes
- Makers in worktrees (`../popsynth-wt-*`); popinf installs this checkout by path, so its suite tests whatever is checked out here.
- Worktrees left in place: popsynth-wt-{env,baseline,p1,rng,sampler,pre,envelope}; removable once the branch is merged.

## 6 Stale / dangling / open
- none

## 7 Promotion ledger
- gl-2026-12-13-stream-change-breaks-seed-pinned-consumer-tests → global learnings · HOLDS (popinf 0d19729 re-records 516→538, 699→774) · status:promoted (tier-1 row)
- gl-2026-12-13-power-regression-test-from-effect-size → global learnings · HOLDS (pre-fix |z|=5.68 fail, HEAD z=1.07; old KS test at n=2e4 asserted nothing) · status:promoted (tier-1 row)
- §4 consumer-suite rule → project CLAUDE.md block · status:proposed — the project has no CLAUDE.md; creating one is gated. Next action: user says yes/no to adding a CLAUDE.md with a loop-distill block holding that one rule.

## 8 Ideation
- popsynth: the other samplers (luminosity BPL numba path, aux truncated normals) were not audited for exactness the way the distance sampler was; candidate follow-up loop if gates 3–5 depend on them.

## 9 Run log
- 2026-12-13 · loop-distill after popsynth-audit complete: 1 loop, 0 flags, ledger rewritten; 2 global rows verified HOLDS (opus verifiers); CLAUDE.md block proposed, not written (no CLAUDE.md); mindgap mirror: 1 new learning node.
