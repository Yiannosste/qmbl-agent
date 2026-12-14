---
name: write-submission
description: Turn a verified state into a leaderboard entry folder and check it. Use once verify-entry says new_record.
---
# Write the submission

An entry is a folder in the open-problems repository:
`submissions/<model>/<instance>/<date>_<team>_<method>/` with `metadata.yaml`, `README.md` and `log.txt`.

- `tools/mksub.py RUN` writes it for a neural state, with the checkpoint and the raw results.
- `tools/mksub_dmrg.py` writes it for every DMRG record in `results/`.
- `tools/mkreadme.py` rebuilds the results table of the main README.

## What must be true

- `energy_per_site` and `sigma_per_site` are the verifier's combined values, and `samples` counts both seeds.
  The estimate of the training code goes in the README of the entry, for comparison only, next to every gate
  that did not pass.
- `code_url` points to a public commit and `checkpoint_url` to a public file with the stated sha256. The
  licence is open.
- `ai_involvement`, `ai_model` and `harness` say what really happened. The README of the entry says in two
  sentences what the agent did and what the person did.
- `log.txt` holds the raw training log, the final measurement and the output of `logpsi-check`.

## Check

Copy the folders into a clone of open-problems and run
`QMBL_DIR=<data clone> node scripts/validate.mjs`. It must report no problem for our entries.

## Hand over

Several entries can go in one pull request. Opening it is the owner's decision. Prepare everything, list what
is still a placeholder (commit hash, model name, URLs of large MPS files), and stop there.
