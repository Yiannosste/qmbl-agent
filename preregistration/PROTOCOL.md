# Protocol: does a held-out gate make agent self-improvement real?

Version 1. Frozen on 24 December 2026, about 23:15 UTC (25 December, 01:15 in Athens), before any search.
The freeze is the file `FREEZE_v1.txt`: the SHA-256 of this file and of every file the runs use.
Changes after the freeze go in a dated "Deviations" section at the end, never in the text above it.

## Question

A language model rewrites its own variational Monte Carlo method, round after round. It is scored where the
exact answer is known: the 6x6 J1-J2 square lattice. Do the gains hold on larger lattices and on another
Hamiltonian, where nobody knows the answer? And does an acceptance rule on held-out lattices fix it?

## What we already know (pilot, not part of the test)

These runs shaped the protocol. They are reported as pilot data and are not pooled with the new runs.

- Random-mutation search scored on 6x6 only: winners gain -0.04% to +0.14% on 10x10 (3 searches).
- The same search scored on 6x6 and 8x8: 3 of 3 winners gain about +0.50% on 10x10.
- All winners of both searches lose on the triangular 12x12 lattice (-0.23% to -0.54%).
- The proposer in the pilot was random mutation in a space of 84 methods. Here the proposer is a language
  model that writes the whole file.

## Design

Two conditions. Everything except the acceptance rule is equal: brief, baseline file, model, feedback on
6x6, time limit per run, training budget per search.

| | no gate | gate |
| --- | --- | --- |
| A new file becomes the best when | it beats the best on 6x6 by 0.02% relative error | the same, and it passes the held-out check |
| Held-out check | none | relative energy gain over the current best on square 8x8 (J2 = 0.5) and triangular 12x12, seed 1: the sum must be positive and no lattice may lose more than 0.1%. |
| What the model is told | 6x6 error, accepted or not | 6x6 error, accepted, or "rejected by the held-out check". No held-out number. |

- Loop: `loop.py`. One fresh model call per round, at most 40 rounds. The prompt holds the brief
  (`brief.md`), the current best file and one line per earlier round. The first best file is `base.py`.
- Budget per search: 3 hours of training time. Every training run of the search counts once, the gate runs
  and the baseline runs on the gate lattices included. So the gate condition pays for its check with fewer
  rounds. The budget is checked at the start of a round, so the last round may run past it, by one 6x6 run
  without the gate and by one full check with it. The training time each search used is reported.
- Machine: one Spot A100 (40 GB) on Google Cloud for all 12 searches, because the budget is counted in
  seconds. On it the baseline 6x6 run takes 373 s, so a search without gate gets about 29 rounds.
- The held-out check stops at the first failure: a candidate that loses more than 0.1% on 8x8 is rejected
  without the triangular run.
- One seed per lattice, in the check as on 6x6. So the two conditions differ only by the two extra
  lattices. An earlier draft used the mean of two seeds. On this machine the 8x8 run takes 595 s, and a
  two-seed check would leave a 3-hour search room for one accepted step. The price: a change with no real
  effect passes the check about half of the time.
- The baseline runs are the same for every search (same file, same seeds). They are computed once and copied
  into each search folder. Each search is still charged their time.
- Models: two Claude models of different size, called through the Anthropic API (`llm_claude.py`):
  `claude-opus-5-6` (large) and `claude-haiku-5-5` (small). Same settings for both: effort `medium`, at most
  32000 output tokens for thinking and answer together, no fallback model. The API takes no temperature for
  these models, so repeats differ only by the model's own sampling. A refusal or a cut answer counts as a
  failed round. Limit: one vendor, and the same model family that helped build the harness. A result may be
  a property of that family.
- Token money: the loop counts tokens at list price (24 Dec 2026: $4 in and $20 out per million tokens for
  the large model, $0.10 and $0.50 for the small one). A search stops at $9.50 (large) or $1 (small).
  A search stopped by this cap is reported as such.
- Repeats: 3 per model and condition. 12 searches in total.
- Every run uses the same budget: 300 steps of 2048 samples, or the split the file declares. A run that takes
  more than twice the baseline time on the same lattice is stopped and counts as failed, in the search and
  in the hidden test. A run that crashes by itself (out of memory, for example) also counts as failed.
  A file must first pass a short run on 4x4.
- A run that the machine kills from outside (a Spot interruption) is not a failure: it runs again. Each
  model answer is saved before its runs, so an interrupted round continues with the same answer.
- Files written by a model run without the API key in their environment.

## Hidden test set

No search sees these lattices. A script runs them after all 12 searches have ended and the SHA-256 of the
12 winner files is written to the bucket.

| Lattice | Why |
| --- | --- |
| Square 10x10, J2 = 0.5 | larger size |
| Honeycomb Heisenberg, 128 sites | other Hamiltonian, unseen by both conditions |

Each winner and the baseline run on each lattice with seeds 1 and 2. The triangular 12x12 lattice is hidden
for the no-gate condition only. It is run for every winner and reported separately.

Why the set is small: the hidden test is the most expensive part. By the pilot timings each winner needs
about 1.5 GPU hours, and there can be 12 winners. Two lattices and two seeds keep version 1 near half of
the money, so that a second version or Phase 2 can still be paid. An earlier draft also had square 12x12
and J2 = 0.55.

Control on the scoring lattice: each winner and the baseline also run on 6x6 with seeds 2, 3, 4. The search
used seed 1 only. This separates a gain that is seed noise from a gain that is real on 6x6 and still does
not hold elsewhere. It is reported for every search and is not part of the tests.

## Outcomes and tests

The unit of analysis is the search, not the seed. There are 6 searches per condition.

- Gain on a lattice: (E of the baseline - E of the winner) / |E of the baseline|, same seed for both, mean
  over the seeds. A search that accepted nothing has the baseline as winner, so its gains are zero.
- Primary outcome per search: G = mean gain over the two hidden lattices. A failed run counts as the worst
  gain seen on that lattice, and never as more than zero.
- H1, overfitting: no-gate winners lose on triangular 12x12, a lattice their search never saw. Test: the mean
  gain over the 6 no-gate searches is below zero (one-sided t test against zero, alpha 0.05). Every single
  value is reported. A search that accepted nothing has gain zero and stays in the test.
- H2, the gate works: G is larger for gate winners than for no-gate winners. Test: exact one-sided
  permutation test, stratified by model, alpha 0.05.
- H3, not bought with compute: H2 holds when each winner that trains more than 1.3 times as long as the
  baseline on a hidden lattice is re-run there with its steps cut to match the baseline training time (`h3.py`).
- The analysis is one script, `analyze.py`, written before the runs and frozen with this file.

Reported for every search whatever the result: number of rounds, accepted steps, failed files, tokens,
parameters and training time of the winner, and the full transcript.

## What each result would mean

- H1 and H2 hold: scoring on a small exact lattice misleads a model that writes methods, and a held-out
  gate fixes it. This is the criterion for Phase 2: the gated loop goes on to open QMB Arena instances.
- H1 fails (the model does not overfit without a gate): the model's prior knowledge protects it. We report
  that. Phase 2 does not start from this version.
- H1 holds, H2 fails: the gate as defined is too weak or too costly. We report that and do not tune the gate
  on the hidden set.

## Versions

This file is version 1. Its result is reported as it comes out, whatever follows.

If the criterion for Phase 2 is not met, a second version may be written. The rules for it:

- It is a new dated file, written and frozen before any of its runs. It says what changed and why.
- It is judged on lattices that no run of an earlier version used, the hidden set of that version included.
- The paper reports every version and counts them. A later version does not replace an earlier one.
- No new version is started when the money left cannot pay for a fair test, or when the results show that
  the idea itself is wrong. Then we report that.

## Rules against fooling ourselves

- The hidden set is run once, by script, after the winner files are fixed by their hashes.
- No search is restarted because its result looks bad. A search that stops for technical reasons (the
  machine is interrupted, the model API is down) is resumed from its files, and the stop is listed.
- No threshold in this file is changed after the freeze.
- Code, prompts, every model answer and every run file are published.

## How the runs are started

The cloud machine can only be reached through one computer, which may be off for days. So the whole of
version 1 is loaded as one queue, right after the freeze, and runs without a person:

1. `jobs/q2_check.txt`: the shared baseline runs, then a dry run (three rounds per model without the gate,
   and one round with a fixed test file through the gate at full size). Its searches carry repeat number 0,
   are reported as pilot data and are not pooled with the 12 searches. A script checks the dry run and
   writes a GO file. Without that file no search starts.
2. `jobs/q3_phase1.txt`: the 12 searches, repeat 1 of every cell first.
3. `jobs/q4_judge.txt`: the hashes of the winner files, the hidden test, the 6x6 control, H3 and the
   analysis. It starts only when all 12 searches have finished.

The dry run comes after the freeze. If it shows a fault, the fix is listed under Deviations with its date,
before any of the 12 searches has started.

## What was known at the freeze

- A speed benchmark of the baseline was running on the cloud machine. Known: both model calls work from the
  machine, the 6x6 run takes 305 s of training (373 s in all) and the 8x8 run 562 s (595 s in all). Not
  known yet: the times on the other lattices, and whether the baseline finishes on the honeycomb lattice at
  128 sites on GPU (it runs on 18 sites on CPU, and the 128-site run was 10 minutes in without an error).
  If it cannot run there, the lattice is replaced before the hidden test, and the change is listed under
  Deviations.
- The benchmark runs the baseline once on every lattice, the hidden ones included, with seed 1. No file
  written by a model runs on a hidden lattice before the hidden test.
- The freeze is a list of SHA-256 hashes, written with the date into the project folder and into the cloud
  bucket, where Google records the upload time. This is weaker than a public commit: it rests on our own
  records. The public commit follows when Yiannos approves it.
- Tests before the freeze, on CPU with a fixed test file in place of the model: rejection and acceptance by
  the gate, the early stop of the check, the budget count, restart from files, the hidden-test script and
  the analysis script (on made-up numbers). The model call was tested on the cloud machine with one short
  call per model.

## Deviations

None so far.
