# Extension of version 1: its winners on five more lattices

Written and frozen on 28 December 2026, after the analysis of version 1 was read and before any run of this
extension. The lattices, the outcome and the tests are older: they were written on 25 December, before any
run of the hidden test of version 1. They are the ones of `PHASE2.md`, Part A, frozen in `FREEZE_p2.txt`.
The freeze of this file is `FREEZE_ext.txt`.

## What this is

It is not Phase 2. By the text of version 1, Phase 2 does not start when H1 fails. It is not a version 2
either: no new search runs and the gate is not changed. It runs the winner files of version 1, as they are,
on lattices that no run has used.

## Result of version 1

Read on 28 December 2026 at 16:48 UTC from `runs/si/analysis.txt`. That file holds the exact numbers.

- H1 fails. The mean gain of the 6 no-gate winners on triangular 12x12 is -33.8%, p = 0.084. All 6 values
  are negative: -0.26%, -0.39%, -0.35%, -1.29%, -98.4% and -101.9%. One winner collapses there. One fails
  in every run, which by the rule counts as the worst gain seen on the lattice. With that spread the t test
  does not reach 0.05. The test was fixed before the runs and we do not replace it: H1 stays failed.
- H2 holds. G of the gate winners minus G of the no-gate winners, mean over the two models: +46.6%,
  p = 0.020.
- H3 holds. The same at equal training time: +55.5%, p = 0.015.
- Three of the 6 no-gate searches have G between -90% and -94%. Two of their winners have failed runs
  (4 and 6 of their 6 runs on the three lattices). The third has no failed run and a gain near -90%. The
  other three no-gate searches have G of +0.03%, +0.07% and +0.24%.
- The 6 gate searches have G from 0 to +0.28% and no failed run. One of them accepted nothing, so its
  winner is the baseline.
- The criterion for Phase 2 was H1 and H2. It is not met. The guard of job 5 refused on 28 December at
  06:51 UTC, and no run of Phase 2 started.

## Question

The gate winners do better on the two hidden lattices of version 1. Most of the difference comes from three
no-gate winners that break down. Does the difference hold on five lattices that no run has used?

## Runs

Files: every distinct winner of the 12 searches, and the baseline. That is 11 winner files. One run each:
seed 1, 300 steps of 2048 samples (or the split the file declares), time limit twice the baseline time on
that lattice.

| Lattice | Arena instance |
| --- | --- |
| Square 10x10, J2 = 0.45 | `J1J2/square_100_P_0.45` |
| Honeycomb Heisenberg, 7x7 cells, 98 sites | `Heisenberg/honeycomb-7x7_98_P` |
| Square 8x8, J2 = 0.4 | `J1J2/square_64_P_0.4` |
| Square 12x12, J2 = 0.5 | `J1J2/square_144_P_0.5` |
| Triangular 6x6 | none, the exact energy is known |

The draft of this file dropped square 12x12 if fewer than 24 A100 hours were left under the spending stop.
About 46 are left, so all five lattices run.

## Outcomes and tests

As in `PHASE2.md`, Part A. The unit is the search.

- GA per search: mean gain over the four arena lattices of the table.
- E1: GA is larger for gate winners than for no-gate winners. Exact one-sided permutation test, stratified
  by model, alpha 0.05.
- E2: E1 holds with the equal-time runs (`h3.py`).
- Triangular 6x6 is reported and not tested.
- Reported for every search and lattice: energy per site, its statistical error, the gain, the training
  time, and whether the run failed.
- In `wide/analysis.txt` the frozen script prints E1 as "H2" and E2 as "H3". Its line "H1" is the t test on
  triangular 6x6, which we do not use.

## What each result would mean

- E1 and E2 hold: the gain of the gate is not a property of the two hidden lattices of version 1.
- E1 fails: the result of version 1 does not extend, and the paper says so.
- In both cases H1 stays failed. The paper says that every no-gate winner lost on triangular 12x12 and that
  the test fixed before the runs did not reach 0.05.

Limit: these are the same 12 files, not new searches. If the three winners that broke down in version 1
break down again, E1 repeats the result of version 1 on new lattices. It does not show that a new search
without gate would break down as often. The table per search and per lattice is reported, so the reader
sees the difference with and without these three searches.

## Cost

Baseline time on the five lattices: about 4140 s (10x10 995 s and 8x8 595 s measured, honeycomb 7x7 750 s,
12x12 1550 s and triangular 6x6 250 s estimated). The hidden test of version 1 took 35.7 hours for 6549 s
of baseline time. By the same ratio this extension takes about 23 A100 hours.

Used so far: about 80 machine hours of the 126 that the spending stop allows. About 46 are left.

## Rules

The rules of version 1 stay: one run by script, after the winner files are fixed by their hashes. No run is
repeated because its result looks bad. An interrupted run starts again and is not a failure. Every run file
is published. If the spending stop ends the job early, the lattices that are complete are analysed and the
missing ones are named.

## How it is started

One job, `jobs/q5_wider.txt`. Its first line checks the hashes of the winner files and copies them into a
new folder (`wide`), so no file of version 1 is overwritten.

## What was known at the freeze

- Read: the 15 lines of `runs/si/analysis.txt`, the log of job 5, and the start and end times of the lines
  of job 4. No line of job 4 failed.
- Not read yet: the gain on each lattice, the run files of the hidden test, the reasons of the failed runs,
  the winner files and the transcripts of 7 of the 12 searches.
- Tested on CPU on 25 December, with made-up results of version 1 and very short runs: every line of the job.

## Deviations

None so far.
