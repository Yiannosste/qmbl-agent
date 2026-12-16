# On the node

You run on the GPU node itself, next to your own training runs. One A100 with 80 GB, shared with
other work.

## What changes from the brief

- You do not submit jobs. The `cloud-gpu` skill describes how the node is rented and what it costs. Read its
  parts on evictions and money. Skip `azjob.py` and `ctl.py`: your `start` tool does their work.
- The skills name files as `nqs/train.py` or `nqs/run_task.sh`. Here they are in your folder, without `nqs/`.
  The first lines of each script say how to call it. Read them (`head -12 run_task.sh`) before the first use.
- Work in the folder you start in. It holds `train.py`, `states.py`, `run_task.sh`, `vscore.sh`, `lpcheck.sh`,
  `instances/`, the verifier in `verifier/`, the skills in `skills/` and the list of open problems in
  `open_targets.json`.
- A run is a lane: `start` gives it a name and a shell command, and the output goes to `lanes/NAME.log`.
  `tail` reads the end of that log. A training run takes one to three hours, so start it, `wait`, then `tail`.
- The node can be taken away at any time. Then you start again with your notes and the list of lanes that
  were running. Start those lanes again with the same commands: training resumes from its checkpoint and
  scoring skips finished seeds.
- Your memory is short. After every decision and every result, call `note`. The notes are all you keep.

## Tools

`skill`, `sh`, `start`, `tail`, `stop`, `wait`, `note`, `finish`. One tool call per turn. Read a skill before
you use what it covers.

## Shared node

Other runs may use the same GPU. Stay inside your folder. Never stop a process you did not start. Begin every
run name with `slm_`, so your files do not mix with theirs. Check free memory with `nvidia-smi` before you
start a run.
