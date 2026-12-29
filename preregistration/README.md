# Preregistration: a held-out gate for a self-improving agent

This folder fixes, before I read the results, how I test one claim. An agent that improves its own method on a
small lattice, where the exact energy is cheap, can overfit to that lattice. A check on larger lattices that
the agent never scores on should prevent it.

## What is here

| File | What it is |
| --- | --- |
| `FREEZE_v1.txt` | SHA-256 of the protocol of Phase 1 and of every script and job list it uses. |
| `MANIFEST.sha256` | The same hashes in the format of `sha256sum -c`, with the hash of `FREEZE_v1.txt`. |
| `FREEZE_p2.txt` | SHA-256 of the protocol of Phase 2 and of the files it adds. |
| `PROTOCOL.md` | The protocol of Phase 1, byte for byte as frozen on 24 December. |
| `PHASE2.md` | The protocol of Phase 2, byte for byte as frozen on 25 December. |
| `PHASE2_DEVIATIONS.md` | The one change to Phase 2 so far, written on 25 December before the hidden test. Its SHA-256 in the bucket copy is `a5b4e71cf7dc127da3c1b374914b1a5eb3df616e83684b4479d8c12cfa44491a`. |
| `FREEZE_ext.txt` | SHA-256 of the extension of Phase 1, of its job list and of the Phase 1 scripts it calls. |
| `EXTENSION.md` | The extension, byte for byte as frozen on 28 December: the winners of Phase 1 on five more lattices. It also states the result of Phase 1. |
| `FREEZE_replay.txt` | SHA-256 of the replay of the gate, of its two scripts and its job list, and of the Phase 1 scripts it calls. |
| `REPLAY.md` | The replay, byte for byte as frozen on 29 December: the gate rule of Phase 1 applied to the 19 files that the six searches without the gate accepted. It has no significance test. |

The scripts and job lists named in these lists are not in this folder yet. They come with the paper, and
their hashes are fixed here.

## Timeline (UTC)

- 2026-12-24 23:11:49. Protocol of Phase 1 frozen. None of the 12 searches had started.
- 2026-12-24 23:20:56. Copy of the frozen files written to the cloud bucket of the project.
- 2026-12-25 02:15. The 12 searches start on one GPU. The hidden test is queued behind them and starts by
  itself when they end.
- 2026-12-25 14:14:22. Protocol of Phase 2 frozen. The searches were running. No file written by a model had
  run on a hidden lattice.
- 2026-12-25 18:01:02. Copy of the Phase 2 files written to the bucket.
- 2026-12-28 16:43:55. First commit of this folder: the three hash records.
- 2026-12-28 16:47:33. The three texts added. Up to this commit I had not opened any result of the hidden
  test. The last thing I had read from the runs was the search logs on 25 December at 17:56, with 5 of 12
  searches finished.
- 2026-12-28 16:48. I opened the results for the first time. The logs show that the hidden test ran from
  26 December 19:03 to 28 December 06:44.
- 2026-12-28 16:54:24. Extension frozen. I had read the 15 lines of the analysis of Phase 1 and nothing
  else of the hidden test. No run of the extension had started.
- 2026-12-28 16:58:05. Copy of the extension files written to the bucket. The job started at 16:59.
- 2026-12-28 18:00. The extension and its hash record added here. The job is still running. I have seen
  that its first line, the copy of the winner files, ended without error. I have not opened any of its
  results.
- 2026-12-29 17:56. The job of the extension ended. Every line returned without error. I did not open its
  results.
- 2026-12-29 18:08:20. Replay frozen. I had read the results of Phase 1. I had not opened any result of the
  extension, and no run of the replay had started.
- 2026-12-29 18:18:31. Copy of the replay files written to the bucket. The job started at 18:19:55.
- 2026-12-29 18:22:13. I opened the results of the extension for the first time.
- 2026-12-29 19:28. The replay and its hash record added here, with the result of the extension below. The job
  of the replay is expected to end on 30 December. I know that its first line, the check of the file list,
  ended without error. I have not opened any of its results.

## Where Phase 1 stands

H2 and H3 hold. H1 failed: all six winners found without the gate lose on the triangular 12x12 lattice, but
the test fixed before the runs gives p = 0.084. The criterion for Phase 2 was H1 and H2, so Phase 2 did not
start. I do not replace the test. `EXTENSION.md` gives the numbers and says what runs instead.

The extension holds. E1: on the four new lattices the mean gain of the winners found with the gate, minus
that of the winners found without it, is +34.7%, p = 0.010. E2, the same at equal training time: +36.9%,
p = 0.0075. The size comes from the same three winners found without the gate that break down in Phase 1.
They fail or collapse on the new lattices too. Among the winners that run everywhere the mean gain is
+0.17% with the gate (six files) and +0.07% without it (three files). I made that last comparison after I
saw the data.

## What this proves and what it does not

A hash on my own disk proves nothing by itself. Two things date the freeze. The bucket: Google sets the
creation time of each object and I cannot change it. The bucket is private, and I can show it on request.
And this commit: it makes the hashes public before I read the results.

It is weaker than a commit made on 24 December would have been. The public record starts today.

The extension is different. I froze it after I read the result of Phase 1, so it is not blind to that
result. Its lattices and its test are older: they are Part A of `PHASE2.md`, frozen on 25 December. What it
fixes in advance is which files run, on which lattices, and how the result is judged.

The replay is not blind either. I froze it after I read the results of Phase 1 and before I opened any
result of the extension. It is a description with fixed rules, not a test. `REPLAY.md` says what I expect
and what would count against the idea.

## How to check a file

```
sha256sum PROTOCOL.md        # compare with the line in FREEZE_v1.txt
sha256sum PHASE2.md          # compare with the line in FREEZE_p2.txt
sha256sum EXTENSION.md       # compare with the line in FREEZE_ext.txt
sha256sum REPLAY.md          # compare with the line in FREEZE_replay.txt
sha256sum -c MANIFEST.sha256 # with all the listed files in one folder
```
