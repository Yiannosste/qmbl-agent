# Phase 2: deviations from the frozen text

`PHASE2.md` is frozen (`FREEZE_p2.txt`). Its text says that changes go in a section at its end. They are kept
in this file instead, so that the frozen file keeps its hash and anyone can check it.

## 1. Job 5 is loaded before the analysis of Phase 1 exists

Written 2026-12-25, 17:58 UTC. At that time the searches of Phase 1 were running and no run of its hidden
test had started.

What the frozen text says: the two jobs are "loaded after the analysis of Phase 1 exists".

What changes: job 5 (`jobs/q5_phase2.txt`, the guard and Part A) is loaded today. The file is the frozen one,
byte for byte. Job 6 is not loaded today: its rule needs the hours left when Phase 2 starts.

Why: a job can be loaded only through Yiannos's computer, and it is on today. Loaded now, Phase 2 does not
wait for the next time that computer is on.

Why nothing else changes:

- The runner takes the loaded jobs in name order. So job 5 starts only after job 4, the hidden test and the
  analysis of Phase 1, has ended.
- The first line of job 5 is still the guard. It passes only if the analysis file of Phase 1 exists and H1
  and H2 hold in it.
- The analysis script writes that file only when every run of the hidden test exists. It stops with an error
  if one is missing.
- In every other case no line of job 5 runs. The cost is one start of the machine, a few minutes.

What we give up: a look at the result of Phase 1 before Phase 2 starts. The criterion was fixed before the
runs, so that look would not change the decision.
