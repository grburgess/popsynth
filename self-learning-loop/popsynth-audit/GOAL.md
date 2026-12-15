# Goal · popsynth-audit

Created 2026-12-13. All 7 sections below are required before the
loop may start (hard gate).

Program: this loop is a foundation loop of the cosmogrb program. Read
`~/coding/projects/cosmogrb/docs/program/BOARD.md` at session start and
follow its protocol; requests R3, R4, R5 there are addressed to this loop.

## 1 · Goal
Audit and modernise popsynth, the population simulator under cosmogrb and
popinf, in its own repository (work continues from the local branch
`py312-numpy2`, which already carries the Python 3.12 / NumPy 2 fixes made
for popinf). Make it install cleanly with uv, reproducible from a seed,
exact in its samplers, and fast enough to draw universes of 10⁶ objects on
the M1 Max, without breaking its two consumers (cosmogrb and popinf). Known
leads from the 2026-12-13 read, all unconfirmed: (P1) in
`distribution.py` `draw_distance(normalize=True)` with
`show_progress=False`, the rejection ceiling `ymax` is taken from the
NORMALISED density but `rejection_sample` compares against the
UNNORMALISED `dNdr`, which would bias distances; (P2) the ceiling is a
maximum over a 500-point grid, which can sit below a narrow peak, and it is
a flat ceiling (a hull is preferred, program rules); (P3) the distance
draw is a per-object Python `while` loop; (P4) random draws use global
`np.random` state. Program rule: samplers must stay exact (accept/reject
against the true density; no interpolated inverse CDFs).

## 2 · Done-criteria (grader-checkable)
| # | Criterion | How the verifier checks it |
|---|-----------|----------------------------|
| 1 | **Installs and tests green.** In a fresh clone of the loop branch, `uv sync --extra dev` on Python 3.12 succeeds with NumPy ≥ 2 and current scipy/astropy; `uv run pytest -q` passes with no skips/xfails other than those listed in `docs/audit/skips.md` with reasons. | Run both commands in a clean clone; compare the skip list with `docs/audit/skips.md`. |
| 2 | **Consumers unbroken.** popinf's suite passes against this branch (`cd ~/coding/projects/popinf && uv run --extra dev --extra sim pytest -q`, popinf's `sim` extra pointing at this checkout), and `popsynth.Population.from_file("~/coding/projects/cosmogrb/cosmogrb/data/test_grb_pop.h5").to_sub_population()` exposes `ra, dec, distances, duration, fluxes.latent, ep, alpha, trise, tdecay, tau`. | Run popinf's suite (log to a file, read the summary line); run `uv run pytest -q popsynth/test/test_contracts.py`. |
| 3 | **Bug regressions.** For each bug in `docs/audit/bug_tests.md` (at least P1 if it reproduces, and any others found), a test that fails on the recorded pre-fix commit and passes on HEAD. If P1 does not reproduce, the file says so with the evidence. | For each row: check out the pre-fix commit, run the test, see FAIL; on HEAD see PASS. |
| 4 | **Reproducible.** The same seed gives bit-identical populations (all arrays, including auxiliary and selection) for 3 population classes; different seeds differ; no global `np.random.*` call remains in `popsynth/` outside tests. | `uv run pytest -q popsynth/test/test_reproducible.py`; `grep -rnE "np\.random\.(seed|rand|uniform|normal|choice|random|poisson)\b" popsynth --include=*.py` returns nothing outside tests. |
| 5 | **Samplers exact.** For the distance sampler on 3 populations (one Euclidean sphere, one ZPower cosmological, one with a narrow peak), a KS test of 10⁵ draws against the CDF computed by `scipy.integrate.quad` on the true density gives p > 0.01; the envelope-violation counter is 0. The same test on a sampler with the ceiling deliberately set below the peak FAILS (control). | `uv run pytest -q popsynth/test/test_sampler_exact.py -v`; read that the CDF comes from quad on the density, not from the sampler's own envelope. |
| 6 | **Speed (target 20×, confirmed by the user 2026-12-13 on BOARD R6/log).** Drawing 10⁶ objects from `BPLZPowerCosmoPopulation` with one auxiliary sampler and a selection is ≥ 20× faster than the baseline in `docs/audit/baseline.md` (recorded before any speed commit), median of 5 warm runs. | `uv run python -m popsynth.bench` prints the ratio and exits 0 only if it meets the target; the verifier runs it. |
| 7 | **Board kept.** BOARD.md §1 status line current; every change to the §2 popsynth contract has a §4 `C` row posted before its merge commit; R3, R4, R5 are `accepted`/`done` or `declined` with a reason. | Read BOARD.md; compare §4 row dates with `git log` merge dates. |

### Controls (REQUIRED when any criterion is a metric, rate or gate on data)
| # | Slot | Control → expected |
|---|------|--------------------|
| C1 | Headroom + event census | Baseline timings and profile in `docs/audit/baseline.md` before any speed commit; criterion 6 target set from it. KS tests state sample size. |
| C2 | Null plant | Refactor-only commits (vectorising without changing the algorithm) reproduce the previous seeded output bit-for-bit. |
| C3 | Positive plant | Criterion 5: known density → KS against its quad CDF. |
| C4 | Gate fires | Criterion 5 control: ceiling below peak → KS FAILS. |
| C5 | Denominator ledger | Tests print draws used. |
| C6 | Independence ledger | Reference CDF from quad on the density function only, never from sampler internals. |

## 3 · Verifier rubric
The verifier receives ONLY: the artifact + sections 2–3 of this file.
- PASS only on evidence the verifier produces itself by running the stated commands and reading the stated files.
- Thresholds are literal; unlisted skips/xfails are a GAP.
- Criterion 3: a regression test that passes on the pre-fix commit is a GAP.
- Criterion 5: a reference CDF derived from the sampler under test is a GAP.
- Criterion 6: PASS when the bench exits 0 (ratio ≥ 20); report the ratio.
- Report per criterion: PASS | GAP with a one-line reason and the command output.

## 4 · Budgets
- Max iterations per session: 5
- Max sessions before forced escalation: 6
- Auto mode: on — both-bounded: self-continue across sessions + run non-stop within. Default on; set `off` for a manual loop. See STATE.md § Auto mode.
- Total budget ceiling: 30 total iterations — a hard stop across ALL sessions; auto mode never continues past it.
- Stop-and-notify triggers: ceiling hit | session cap | 2× no-progress | irreversible/outward action (publish/delete/submit/send, including `git push` and PyPI release) | classifier-block with no §6 sibling | subagent null-twice | repeated maker thrash | advisor STOP | loop complete | any change to the popinf-facing probability convention (needs-user) | any edit outside ~/coding/projects/popsynth (post a BOARD request instead). On any trigger: HALT + PushNotification, no further wakeup.

## 5 · Escalation rule
Write the blocker to STATE.md Open failures and to BOARD.md (`needs-user` if it needs the user), end the session with a summary and one concrete question. Specific case: if fixing P1 changes the output of populations popinf already fit, escalate before merging with the size of the change.

## 6 · Model routing
Ceiling (auto-detected at INIT, not asked): opus (claude-opus-5-5)
Alias ladder: haiku < sonnet < opus < fable
Classifier-block sibling: none — surface to user
Advisor: none — user direction 2026-12-13 (no top-tier model by default); repeat failures escalate to the user instead

Router — tier and effort are fixed per task class below (user direction 2026-12-13: "we do not need high thinking opus for everything"; global learning gl-2026-11-14-small-sonnet-agents-explicit-file-lists). Every maker is a single-task agent whose prompt inlines the exact files it may read/edit and the commands it may run, forbids other reads, caps tool calls (≤ 40 for sonnet, ≤ 20 for haiku) and returns a fixed output table. Cheap checks (ls, grep, running one pytest file) are done by the orchestrator itself, with no agent. Opus is used only for the classes marked opus, and never at high effort unless marked.

| Task class | Role | Model | Effort | Why this tier |
|------------|------|-------|--------|---------------|
| env-uv | pyproject/uv, static version, deps | haiku | low | branch already modernised |
| baseline | bench + profile | haiku | low | run and record |
| consumer-contracts | contract tests (cosmogrb fields, popinf suite) | sonnet | medium | |
| bug-regression | failing-first test + fix (P1, others) | sonnet | medium | one bug per agent |
| rng-threading | Generator through every draw | sonnet | medium | many files, mechanical pattern |
| exact-sampler | hull/bounded-envelope distance sampler, vectorised | opus | medium | exactness argument, small code |
| bench | `popsynth.bench` | haiku | low | |
| board-sync | BOARD.md rows | haiku | low | |
| verify | independent verifier (GOAL §2–3 only) | sonnet | medium | rubric = run stated commands, read stated files |
| verify-mechanical | grep / ls / skip-list / board-date checks | haiku | low | mechanical |

Escalation within the table: a class that fails verification twice moves one tier up (haiku → sonnet → opus) via STATE.md § Routing overrides; effort rises only after the tier does.
Learned promotions override the table above — see STATE.md § Routing overrides.

Note: the em-dash characters (—, →) and the §, · symbols must be preserved exactly.

## 7 · Engine
workflow — independent items (env, RNG threading, sampler rewrite, contracts) fan out and are verified separately.
Isolation: worktree — git repo; makers branch from `py312-numpy2` in their own worktrees; nothing is pushed (outward action, user's call).
