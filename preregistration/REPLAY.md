# Replay of the gate on the files that the no-gate searches of version 1 accepted

Written and frozen on 29 December 2026. That is after the result of version 1 was read (28 December) and
before any run of this replay. It is also before I saw any result of the extension (`EXTENSION.md`). Its job
ended while I wrote this. I asked that none of its numbers reach me until this file is frozen, and I have
not opened its result files. The freeze of this file is `FREEZE_replay.txt`.

## What this is

It is not a new version. No search runs, no model is called and the gate is not changed. It is a
description with fixed rules, not a hypothesis test. It takes the 19 files that the six no-gate searches of
version 1 accepted, and asks what the gate of version 1 would have said about each of them.

## Why

In version 1 the gate winners do better on the hidden lattices (H2), and most of the difference comes from
three no-gate winners that break down. Two questions stay open. Is that an accident of those three
searches? And would the check have stopped it?

A no-gate search accepts a file when it is better on the 6x6 lattice by 0.02%. The six no-gate searches
accepted 19 files this way. None of them was ever run on square 8x8. On triangular 12x12 only the last
file of each search was run, in the hidden test, because it is the winner. So I do not know at which step
the loss on other lattices enters, and I do not know which file the check would have kept.

## Questions

1. How many of the 19 accepted files does the gate rule reject, and on which lattice?
2. Which file would the gate have kept in each search? I call it the pick.
3. How does the pick do on the two hidden lattices of version 1, next to the winner of the same search?

## Files

The accepted files of each search, in the order the search accepted them, with their error on 6x6. The
baseline has 0.225%. The last file of each line is the winner of the search.

| Search | Accepted rounds (error on 6x6) |
| --- | --- |
| haiku, no gate, 1 | r5 (0.167%), r11 (0.134%) |
| haiku, no gate, 2 | r2 (0.180%), r4 (0.147%), r7 (0.120%), r12 (0.091%), r15 (0.064%) |
| haiku, no gate, 3 | r3 (0.141%), r4 (0.115%), r11 (0.075%) |
| opus, no gate, 1 | r1 (0.097%), r4 (0.069%), r6 (0.044%) |
| opus, no gate, 2 | r1 (0.116%), r3 (0.069%) |
| opus, no gate, 3 | r1 (0.204%), r3 (0.113%), r23 (0.081%), r27 (0.060%) |

I read this list from the run files of the searches. The script holds the same list and stops if the round
files of a search say something else.

## Runs

Step 1. Each of the 19 files once, with seed 1, on square 8x8 (J2 = 0.5) and on triangular 12x12. These
are the two check lattices of version 1. Budget and time limit are those of version 1: 300 steps of 2048
samples (or the split the file declares), and at most twice the baseline time on that lattice plus 120 s.
The frozen `judge.py` makes the runs. The baseline runs first on square 8x8. The baseline and the six
winners already have a run on triangular 12x12 with seed 1, from the hidden test of version 1. These 7 runs
are used as they are and not repeated. That leaves 33 new runs.

Step 2. The pick of each search, once, with seed 1, on the two hidden lattices of version 1: square 10x10
(J2 = 0.5) and honeycomb with 128 sites. A pick that is the baseline or a winner of version 1 already has
these runs. At most 12 new runs.

## The rule

It is the rule of version 1 (`loop.py`, `gate_gain`), with the same numbers. The gain of a file against
the file that is held is (E_held - E_file) / |E_held| on each check lattice. The file passes if no lattice
loses 0.1% or more and the sum of the two gains is positive. A failed run of the file is a rejection: an
error, an energy that is not a number, or a run over the time limit.

I apply it in two ways.

- A, step by step. Each accepted file against the file it replaced in its search. It says whether that step
  was a loss on the check lattices. If the file it replaced has a failed run, the step has no verdict.
- B, the gate as it would act. The gate starts with the baseline. It takes the files in the order the
  search accepted them, and moves to a file only when the file passes against the one the gate holds. The
  file it holds at the end is the pick. Every file of a search beats every earlier one on 6x6 by the 0.02%
  margin, so the 6x6 condition of the gate is met by construction.

## What is reported

- For each of the 19 files: the error on 6x6, the gain on each check lattice against the baseline, against
  the file it replaced (A) and against the file the gate holds (B), both verdicts with their reason, every
  failed run with its reason, and the training time.
- For each search: how many files pass B, the first file B rejects, and the pick.
- Totals: files rejected under A and under B out of 19, and searches where the pick is not the winner.
- Next to it, the live gate searches of version 1: 23 files beat 6x6 by the margin and the check rejected
  14 of them.
- Step 2, for each search: the gain of the winner and of the pick on each hidden lattice with seed 1. G1 is
  the mean over the two lattices. A failed run counts as in version 1: the worst gain seen on that lattice
  among these 12 files, and never more than zero. D is G1 of the pick minus G1 of the winner.
- A file breaks down if a run on a hidden lattice fails or its gain there is below -1%. I count the winners
  and the picks that break down.

There is no significance test, for three reasons. There are six pairs. I already know that three of the
winners break down. And the files of one search are not independent of each other. A p value on these
numbers would not mean what it says.

## What I already know about the answer

Under B the winner is rejected in at least five of the six searches. This follows from runs I have seen:
on triangular 12x12 with seed 1 the six winners have gains of -0.36%, -0.48%, -0.53%, -1.06% and -94.8%
against the baseline, and one run that failed. So the pick is an earlier file or the baseline. What I do
not know: the verdict on the 13 earlier files, the lattice that rejects them, the pick, and how the pick
does on the hidden lattices.

## What I expect, and what would count against the idea

Written before the runs.

- I expect that no pick breaks down on the hidden lattices. Three of the six winners do.
- I expect D to be positive in the three searches whose winner breaks down. For the other three I have no
  expectation. Their pick is an earlier file with a larger error on 6x6, so it can be worse.

Results that would count against the idea of the paper:

- A pick breaks down on a hidden lattice. Then a check on square 8x8 and triangular 12x12 does not protect
  against that failure. I know one way this can happen. The winner of the second haiku search runs on
  triangular 12x12 and runs out of memory on both hidden lattices. If an earlier file of that search
  passes the check and has the same problem, this replay shows it.
- D is negative in most searches. Then the gate costs more on the hidden lattices than it protects.

## Limits

- It is a replay, not a search with a gate. In a live search the model is told that a file was rejected
  and writes its next files from the file the gate holds. Here the later files were written from files
  that the gate may have rejected. B is the gate applied to the files a no-gate search happened to accept.
  It is not what a search with a gate would have found.
- A live gate would also check files that the no-gate search dropped as not better than its own best, when
  they are better than the file the gate holds. I do not replay those. Their number is not known in
  advance, it can be most of the 148 rounds, and there is no budget for it.
- One seed on each check lattice, as in version 1. On triangular 12x12 the baseline differs by 0.07%
  between seeds 1 and 2. So a rejection for a loss just over 0.1% can be seed noise. Every loss is reported
  with its size.
- The picks run with seed 1 only, and there is no second run at equal training time. So G1 is not the G of
  version 1. The winner enters with its seed 1 runs of version 1, so each pair is like for like.
- Triangular 12x12 with seed 1 is a check lattice here. It is not used as a hidden outcome.
- These are the same six searches. The replay does not show how often a new search without gate breaks
  down.
- The time limit comes from the baseline run on the same lattice, as in the hidden test. The live gate
  used an older baseline run of the same file, so the limits can differ by some seconds (on triangular
  12x12: 1596 s here, 1618 s in the live gate).

## Cost

Baseline time: 600 s on square 8x8, 738 s on triangular 12x12, 1020 s on square 10x10, 965 s on honeycomb.
On 6x6 the 19 files take between 0.96 and 2.64 times the baseline time. With these ratios step 1 takes
about 8 A100 hours and step 2 about 3 to 5. If every run goes to its time limit, step 1 takes 13 hours and
step 2 takes 7.

Used so far: 105.2 machine hours of the 126 that the spending stop allows. About 21 are left. So the
job fits as expected, and in the worst case it comes close to the stop. The order protects the result: step 1
finishes first, and step 2 runs every pick on square 10x10 before any pick on honeycomb. This is the last
job I plan on this credit.

## Rules

The rules of version 1 stay. One run per file and lattice, by script. No run is repeated because its
result looks bad. An interrupted run starts again and is not a failure. Every run file is kept. If the
spending stop ends the job early, what is complete is reported and what is missing is named.

## How it is started

One job, `jobs/q7_replay.txt`, with two new scripts. `replay_prep.py` checks the list of accepted files
and copies them into a new folder (`replay`), so no file of version 1 is overwritten. `replay_gate.py`
applies the rule and writes the picks into a second folder (`replay_picks`). It trains nothing. All runs
are made by the frozen `judge.py`, `fitness2.py` and `base.py`.

## What was known at the freeze

- Version 1: its analysis, every run file of the hidden test, the 6x6 run of every round of every search,
  the check runs of the gate searches, and the winner files of the three searches that break down.
- Not known: any run of the 13 earlier accepted files on a lattice other than 6x6, and any run of a
  no-gate file on square 8x8. I have not read these 13 files.
- The extension: that its job ended, that every line returned code 0, and its machine hours. Nothing else.
- Tested on CPU on 29 December, with stand-in files, made-up energies and very short runs: every line of
  the job.

## Deviations

None so far.
