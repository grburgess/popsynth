# Project memory · popsynth-audit

Created 2026-12-13. Read this file fully at session start. Update
after every verifier verdict and at session end — write before walking
away.

<!-- memory ladder: 1 open failure -> 2 investigated -> 3 verified fact -> 4 general rule -> 5 consulted next session
     ...plus one move DOWN: a fact a later verified fact contradicts is RETRACTED
     (deleted), not annotated. See SESSION END step 1. -->

Loop status: complete 2026-12-13
<!-- running | complete <YYYY-MM-DD> | escalated <YYYY-MM-DD>
     rewritten by SESSION END step 1. `loop-distill`'s `unclosed` check
     keys on the absence of `complete`, so a finished loop that never gets
     this line is flagged forever. -->

## Verified facts
<!-- stage 3 — stop guessing about these.
     Format: fact. Verified via <method>, <YYYY-MM-DD>.
     CURRENT STATE ONLY, not a history. RESUME reads this section whole every
     session, so a superseded line is a false fact re-injected every session.
     When a new fact makes one here impossible, retract the old line per
     SESSION END step 1 (delete if the loop dir is committed, else move it to
     ## Superseded) and carry its verbatim text into the Iteration log.
     NOT contradictions — keep both: a baseline and the result measured
     against it, a scope-split, a version-split, a general rule beside its
     special case. UNSURE IS THE DEFAULT: keep both, qualify, and flag for the
     structure pass. Never delete when unsure. -->

- Work continues from local branch `py312-numpy2` (8 modernisation commits on top of master, made by the popinf loop, NOT pushed); popinf's `sim` extra installs this checkout by uv path source. Verified via git log + popinf STATE, 2026-12-13.
- P1 reproduced and fixed: draw_distance(normalize=True) with progress bars off compared against the unnormalised density (KS p 0.0 → 0.707, n=2e4). Verified via independent verifier (pre-fix FAIL / HEAD PASS), 2026-12-13.
- P5 (found this session): a second draw_survey on one PopulationSynth reused the first draw's aux values and selections; fixed by resetting them at draw start (2a92372). Verified via independent verifier, 2026-12-13.
- The exact envelope sampler passes KS vs quad at 1e5 (p 0.551 / 0.701 / 0.989; Euclidean / ZPower / narrow peak) with 0 violations, and the low-envelope control fails (p=0). Verified via independent verifier, 2026-12-13.
- Same seed → bit-identical populations for 3 classes; no global np.random outside tests. Verified via independent verifier, 2026-12-13.
- Baseline: 10.011 s per 1e6 objects (Python 3.12, 51 % detected), 93 % in the scalar rejection loop; after the sampler 0.73–0.77 s (13–14×). Measured via popsynth.bench, 2026-12-13.
- popinf's suite at popsynth 606e0ac: its 4 seed-pinned tests pass; at 943758f (Generator) 3 fail; at e140af9 4 fail (61 passed, 1 xfailed). Verified via PYTHONPATH override of popinf's venv, 2026-12-13.
- .python-version was gitignored, so uv built Python 3.14 venvs in fresh checkouts; now tracked (f6e5b67). Verified via ls .venv/lib, 2026-12-13.
- R7 provable envelope (2026-12-13): 4097-point grid, monotone cells bounded by the higher edge, grid-maximum neighbourhoods by golden-section + chord-extension bound (valid if f concave or convex on the final bracket), ×(1+1e-12) rounding only; stated assumption: turning points > 3·r_max/4096 apart. KS 0.758/0.846/0.591 at 1e5, 0 violations. Verified by session-2 verifier on 0dbe64f.
- P2 reproduces with power: old flat 500-point ceiling gives z = −5.68 in the peak window at n = 9e4 (943758f), HEAD z = 1.07. Verified by session-2 verifier (fails pre-fix, passes HEAD), 2026-12-13.
- Speed: builtin sum over 10⁶-element bool arrays cost 0.35 s of 0.66 s; np.sum is bit-identical; bench 34.4–34.9× (0.29 s). Verified by session-2 verifier, 2026-12-13.
- popinf at 0dbe64f: 3 failed / 62 passed / 1 xfailed; test_gate3_model quad test now passes; NUTS case that fails is [pivot] (was [anchor] at e140af9). Verified by session-2 verifier, 2026-12-13.
- popinf (branch rerecord-popsynth-streams @ 0d19729) is green against popsynth 0dbe64f: 65 passed, 1 xfailed (declared). Verified by session-3 verifier, 2026-12-13.

## General rules
<!-- stage 4 — consult before re-deriving.
     Promoted when a pattern is verified ≥2×. -->
- Run the FULL suite on a maker's branch before merging it, not only the files the maker touched: the sampler branch passed its 5 named test files and broke 2 untouched ones (test_flatland, test_delta). (2026-12-13)
- Any change to random streams or a sampler breaks consumers' seed-pinned tests even when the statistics are identical: run each consumer's suite BEFORE merging and post the C row with that result. (2026-12-13)
- A powered regression test computes its expected effect size first (quad deficit → σ shift ≥ 7) and asserts it; a KS test at convenient n can silently miss an 8 % local bias (P2 at 2e4, session 1).
- Post board C rows with HH:MM; day-level dates cannot prove 'posted before merge' (session-2 verifier). Recovered here from transcript timestamps.

## Routing overrides (learned)
<!-- task class | tier | reason | YYYY-MM-DD
     consulted by the router BEFORE GOAL.md §6 default routing.
     never above the ceiling; a class still failing at the ceiling is an
     Open failure, not a routing problem. -->

## Open failures
<!-- stages 1–2 — investigate next session.
     Format: <YYYY-MM-DD> · symptom · hypothesis. -->

none — all GOAL §2 criteria verified 2026-12-13 (session 3).

## Advisor log
<!-- one line per advisor call; see references/advisor-protocol.md -->
none

## Iteration log
<!-- one line per iteration:
     <session>.<iter> · class:<label> · tier:<used> · maker: <action> · verdict: PASS | gaps(<n>): <short> -->
1.1 · class:env-uv · tier:haiku · maker: pyproject [project] table + dev extra + uv.lock; setuptools<81 + ipython_genutils as runtime deps (class_registry needs pkg_resources, ipyvolume needs ipython_genutils); 42 passed, 0 skips (1a59b9a, merged) · verdict: deferred to the end-of-session verifier (C1). Orchestrator found .python-version gitignored → worktrees built 3.14 venvs; fixed f6e5b67.
1.2 · class:baseline+bug-regression · tier:haiku+sonnet · maker: popsynth.bench + baseline (orchestrator re-measured on 3.12 with a selection that detects 51 %: 10.011 s / 1e6, 93 % in scalar rejection_sample) merged 508df21; P1 reproduces (KS p=0.0 → 0.707, n=2e4), 1-line fix 149c437 + bug_tests.md, merged a2c0a33, BOARD C1 posted before merge · verdict: deferred to the end-of-session verifier (C3, C6 provisional).
1.3 · class:rng-threading (A, core) · tier:sonnet · maker: RNGMixin (.rng/set_rng) on Distribution/AuxiliarySampler/SelectionProbability, draw_survey(rng=None) → default_rng(seed), _set_rng walks components, bernoulli → rng.random (08deeb7); MISSED its brief's step 4 (rejection_sample got no rng) — orchestrator fixed 5570063 · verdict: deferred to end-of-session verifier (C4).
1.4 · class:rng-threading (B, leaves) · tier:sonnet · maker: 15 leaf files → self.rng / random_state=self.rng, test_reproducible (3 populations) (c2f4913); orchestrator found P5 (redraw reused stale aux values + selections; shape error on size change) → failing-first test_bug_p5 + fix 2a92372 (fails on 5570063, passes on HEAD); BOARD C2 posted before merge · verdict: deferred to end-of-session verifier (C3, C4).
1.5 · class:exact-sampler · tier:opus (medium) · maker: envelope_rejection_sample (256-bin piecewise-constant envelope, dense+local max ×1.1, violation guard with discard-and-restart), draw_distance uses it on both progress paths; test_sampler_exact: KS vs quad p 0.551/0.701/0.989 (1e5; Euclidean / ZPower / narrow peak), 0 violations, control (envelope 0.3× at peak, guard off) p=0; old flat ceiling 8 % below the narrow peak but KS p=0.198 at 2e4 (P2 not detected at that n); bench 0.731 s → 13.7× (70aa9cb); BOARD C3 posted; merged e140af9 after rng full suite 52 passed · verdict: end-of-session verifier next.
1.5v · class:verify · tier:sonnet · verifier on fresh clone of py312-numpy2 @ e140af9 · verdict: gaps(4): C1 test_flatland/test_delta crash (envelope sampler reshaped a scalar density); C2 popinf 4 failed + test_contracts.py missing; C6 12.95× provisional; C7 §1 stale. PASS C3 (P1, P5 fail pre-fix/pass HEAD), C4, C5 (KS 0.551/0.701/0.989, control p=0). Orchestrator after verify: scalar-density broadcast fix 82d250b, test_contracts.py c915ca6 (passes), board updated; popinf 4 failures traced: all pass on 606e0ac, 3 fail on 943758f (stream change), 4th needs sampler → R6 needs-user.
2.1 · class:bench (speed) · tier:orchestrator (7 one-line edits, no agent) · maker: builtin sum over 10⁶ bool arrays → np.sum in population.py / selection_probability.py (e57081a); null plant: seeded 2e4 bench output bit-identical incl. n_detections int64; full suite 58 passed; bench median 0.299 s = 33.5× (target 20× confirmed by user, GOAL §2/§3 de-provisionalised, 8c302e6) · verdict: deferred to end-of-session verifier (C6).
2.2 · class:exact-sampler · tier:opus (medium) · maker: R7 provable envelope (4097-pt grid; monotone cells → higher edge; grid-max neighbourhoods → golden-section + chord-extension bound, concave/convex on final bracket; ×(1+1e-12) rounding only; alternating-difference check raises), restart guard removed, violations raise; test_bug_p2 (public draw_distance, peak-window binomial z, n=9e4): 943758f z=−5.68 FAIL, HEAD z=1.07 PASS; KS 0.758/0.846/0.591, 0 violations, control p=0 (280402e, 454f33c; orchestrator comment fix 2173b8b); BOARD C4 posted before merge 0dbe64f; merged full suite 60 passed; bench 34.87× · verdict: verifier next.
2.3v · class:verify · tier:sonnet · verifier on fresh clone @ 0dbe64f · verdict: PASS C1 (60 passed, 0 skips, py3.12.16/numpy 2.5.5), C3 (P1/P2/P5 each fail pre-fix, pass HEAD), C4, C5 (KS 0.758/0.846/0.591, 0 violations, control p=0, quad CDF), C6 (34.44×); gaps(2): C2 popinf 3 failed/62 passed/1 xfailed — the R6 seed-pinned tests, owned by popinf per R6(a); C7 §1 criteria cell stale + C-row order only day-level (fixed §1 after verify).
3.1v · class:verify · tier:sonnet · verifier on 0dbe64f for C2+C7 · verdict: C2 PASS (popinf 65 passed, 1 xfailed [declared test_d_brief_bars] on popinf rerecord-popsynth-streams @ 0d19729, imports this checkout; contract test passes); C7 GAP (stale §1/§2, no posting times). Orchestrator: posting times for C1–C4 recovered from the session transcript and written to the board; §1/§2 refreshed.
3.2v · class:verify-mechanical · tier:haiku · C7 re-check · verdict: PASS (C1 row before merge in the same command, C2 −5 min, C3 −1 min, C4 −4 s; §1 current; R3–R5 accepted with reasons). All 7 criteria PASS.

## Consult
<!-- skills/files to read at session start, one per line -->
- ../../.claude/PROJECT-LEARNINGS.md
- /Users/jburgess/coding/projects/cosmogrb/docs/program/BOARD.md   <!-- program board: protocol, contracts, requests -->
- /Users/jburgess/coding/projects/cosmogrb/docs/audit/2026-12-13-audit-plan.md   <!-- why this loop exists (§7) -->   <!-- project layer: cross-loop facts, rules, loop-system notes -->

## Auto mode
<!-- read by an auto session to decide continue-vs-halt against the ceiling BEFORE designing the session. -->
- status: on
- budget spent: 10 / 30
- session-in-progress: no   <!-- set `yes <ISO timestamp>` at session start, back to `no` at SESSION END; a wakeup that finds `yes` must not double-run. This is the ONLY double-run guard. Exceptions: RESUME's liveness test may treat it as stale (newest loop/worktree write > 2 h old AND no live process) and resume the interrupted iteration; separately, `loop-distill` may clear a long-abandoned flag — and only when this STATE's mtime is >24h AND `Last session` is not today; a merely slow session (long build, wide test matrix) is flagged, never cleared. -->
- last wakeup: none (session 1 run interactively)
- halt reason: loop complete 2026-12-13 (7/7 verified)

## Last session
<!-- Session <k> of <max sessions> · <YYYY-MM-DD> · what happened · criteria <n>/<m> passing
     Next: <exact next action> -->

Session 3 of 6 · 2026-12-13 · 2 verifier iterations: C2 PASS after popinf re-recorded (65 passed, 1 xfailed); C7 fixed (transcript posting times, §1/§2 refreshed) and re-verified PASS. Criteria 7/7 passing. LOOP COMPLETE.
Next: user's call — merge py312-numpy2 (0dbe64f) toward master and push; popinf merges its branch rerecord-popsynth-streams. Nothing pushed by the loop.

## Memory check
2026-12-13 · session 1: 7 verified facts added (each with method + date), 2 general rules (full suite before merge; consumer suites before stream changes), open failures rewritten to current state (P1 line closed → verified fact; P2 line replaced by the KS-power note); no retractions.
2026-12-13 · session 2: 4 verified facts (R7 bound, P2 power, speed, popinf at 0dbe64f), 1 general rule (power the regression test from its effect size); open failures rewritten (C6 + P2 + C1 closed by verifier; C2 now external); session-1 facts kept (baseline vs result, not contradictions); no retractions.
2026-12-13 · session 3: 1 verified fact (popinf green), 1 general rule (C rows carry HH:MM); open failures cleared (all closed by verifier); no retractions.

## Superseded
<!-- Retracted lines, kept verbatim for provenance. NOT READ AT RESUME — this
     is the one STATE.md section the session-start read skips, which is the
     whole point: the line leaves the working set without leaving the file.
     Only the structure pass and loop-distill read it.
     Format: <YYYY-MM-DD retracted> · <verbatim old line> · superseded by: <handle> -->
