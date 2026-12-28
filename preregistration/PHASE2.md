# Phase 2: do the winners hold on more lattices and at a larger budget?

Version 1 of Phase 2. Written on 25 December 2026, while the 12 searches of Phase 1 were running and before
any run of its hidden test. The freeze is the file `FREEZE_p2.txt`: the SHA-256 of this file and of the files
it adds. Phase 2 uses the frozen code of Phase 1 (`judge.py`, `h3.py`, `analyze.py`, `fitness2.py`,
`base.py`) without a change. Changes after the freeze go in a dated "Deviations" section at the end.

## When it runs

Only if Phase 1 meets its criterion: H1 and H2 of `PROTOCOL.md` hold. The first line of the job reads the
analysis file of Phase 1 and stops if they do not (`p2_start.py`). In that case nothing of this file runs,
and a version 2 of Phase 1 is written by the rules of `PROTOCOL.md`.

## Why

Phase 1 leaves two doubts open, both because of cost.

1. Its hidden set is two lattices. A difference between gate and no gate could be a property of these two.
2. Every run is short: 300 steps. A gain could be a head start that the baseline makes up when both train
   longer.

Part A answers the first doubt and Part B the second.

## What Phase 2 is not

It is not a set of entries to the QMB Arena. No state is saved and nothing is submitted. The money left
after Phase 1 is about 40 A100 hours, and runs at record scale cost more. So the sentence of the paper frame
"the maintainers measure every state again" is not tested here. Phase 2 measures energies with our own code,
the same way for every file. Arena entries stay a later step, and Yiannos decides it.

Four of the five lattices of Part A are arena instances. This gives every energy a public reference: the
best energy on the arena's table.

## Part A: more hidden lattices

Files: every distinct winner of the 12 searches of Phase 1, and the baseline. One run each: seed 1, the
budget of Phase 1 (300 steps of 2048 samples, or the split the file declares), the same time limit (twice
the baseline time on that lattice).

Lattices. No run of Phase 1 used them: no search, no check, no hidden test, no benchmark.

| Lattice | Arena instance | Why |
| --- | --- | --- |
| Square 10x10, J2 = 0.45 | `J1J2/square_100_P_0.45` | other coupling |
| Honeycomb Heisenberg, 7x7 cells, 98 sites | `Heisenberg/honeycomb-7x7_98_P` | other size of a hidden Hamiltonian |
| Square 8x8, J2 = 0.4 | `J1J2/square_64_P_0.4` | other coupling at the size of the check |
| Square 12x12, J2 = 0.5 | `J1J2/square_144_P_0.5` | larger size |
| Triangular 6x6 | none, the exact energy is known | the other Hamiltonian at a small size |

The pilot before Phase 1 used square 12x12 and triangular 6x6, with other methods. No file written by a
model has run on them.

Outcomes. The unit is the search, as in Phase 1. Gains are defined as in Phase 1, with one seed.

- GA per search: mean gain over the four arena lattices.
- P1, the gate result extends: GA is larger for gate winners than for no-gate winners. Test: the exact
  one-sided permutation test of Phase 1, stratified by model, alpha 0.05.
- P2, not bought with compute: P1 holds when each winner that trains more than 1.3 times as long as the
  baseline is run again with its steps cut to the baseline training time (`h3.py`).
- Triangular 6x6 is reported and not tested. In the pilot a method chosen on square 6x6 gained on triangular
  6x6 and lost on triangular 12x12. So this lattice separates "other Hamiltonian" from "other Hamiltonian at a
  large size". The script prints a t test for it, and we do not use that test.
- Reported for every file and lattice: energy per site, its statistical error, the gain, the training time.

The frozen script keeps the labels of Phase 1 in what it prints. In `p2/analysis.txt` the line "H2" is P1,
the line "H3" is P2, and the line "H1" is the unused t test on triangular 6x6. The column G is GA and the
column T is the gain on triangular 6x6.

What each result would mean.

- P1 and P2 hold: the result of Phase 1 is not a property of its two hidden lattices.
- P1 fails: the result of Phase 1 does not extend. We report both, and the claim of the paper is limited to
  what Phase 1 showed.

## Part B: five times the budget

Files: in each condition, the winner of the search with the largest G in Phase 1 (the first in name order on
a tie), and the baseline. If that winner is the baseline file, the condition has no file here. If both
conditions give the same file, it runs once.

Lattices: square 10x10 with J2 = 0.5 and honeycomb 7x7. For both, the gain at 300 steps is known by then:
from the hidden test of Phase 1 and from Part A.

Runs: 1500 steps of 2048 samples, seed 1, time limit twice the baseline. A file that trains more than 1.3
times as long as the baseline is run again with its steps cut to the baseline training time.

Outcome: the gain over the baseline at 1500 steps, next to the gain at 300 steps. There is no test: two
files and two lattices are too few. We report whether the gain stays, shrinks or turns negative. The table is
built from the run files. In `p2long/analysis.txt` the column G is the gain on square 10x10 and the column T
the gain on honeycomb 7x7, and any test line there is not used.

Limit: the two files are chosen by G, which uses the hidden set of Phase 1. So their gain at 300 steps on
square 10x10 is a selected number and can be too high. The runs at 1500 steps are new.

## Cost and order

Measured baseline times on the A100: 10x10 995 s, 8x8 595 s. Estimated: honeycomb 7x7 750 s, 12x12 1550 s,
triangular 6x6 250 s. With 12 winners at 1.3 times the baseline time, Part A takes about 24 A100 hours with
the equal-time runs, and Part B 8 to 16.

Part A runs first, its lattices in the order of the job list, the most expensive one last. The project has a
hard stop on spending. If it ends the job early, the lattices that are complete are analysed and the missing
ones are named.

Part B is loaded with Part A if at least 40 A100 hours are left under the stop when Phase 2 starts. With
fewer, it waits for the end of Part A and is loaded if at least 16 hours are left then. If not, Part B does
not run and the paper says so.

## Rules

The rules of Phase 1 stay: one run by script, no run repeated because its result looks bad, no threshold
changed after the freeze, an interrupted run starts again and is not a failure, every run file is published.

## How it is started

Two jobs, loaded after the analysis of Phase 1 exists: `jobs/q5_phase2.txt` (the guard and Part A) and
`jobs/q6_phase2_long.txt` (Part B). The first line of job 5 is the guard, and every other line of both jobs
starts only if the guard has passed. The lines call the frozen scripts of Phase 1 with other lattices and a
new output folder (`p2` and `p2long`), so no file of Phase 1 is overwritten.

## What was known at the freeze

- The dry run of Phase 1 and the logs of its first searches: for each round the 6x6 error and the verdict
  of the check, and the token cost. Two searches had finished and the third was running.
- No file written by a model had run on any hidden lattice.
- Tested on CPU with made-up results of Phase 1 and very short runs: the guard refuses when the criterion is
  not met, the copy of the winners, the choice of the two files for Part B, and every line of both jobs on
  the real lattices.

## Deviations

None so far.
