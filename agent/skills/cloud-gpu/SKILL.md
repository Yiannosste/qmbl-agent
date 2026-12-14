---
name: cloud-gpu
description: Run and steer GPU jobs on one low-priority Azure ML node under a hard spending cap. Use for anything that needs the A100.
---
# Cloud GPU under a cap

One low-priority A100 80 GB (`Standard_NC24ads_A100_v4`) costs about 0.87 EUR per hour in Sweden Central.
The dedicated price is five times that. Never use it.

## How a job runs

- `cloud/azjob.py` submits a command job over REST. The job downloads the code tarball, runs `setup.sh`,
  then starts `nqs/agentd.py`.
- `agentd.py` polls a control file in blob storage. Each line is a lane: a shell command that runs next to
  the others on the same GPU. `cloud/ctl.py JOB "command"` adds a lane to the live job. `KILLLANE n` stops
  one. `EXIT` ends the job when the lanes are done.
- Every run syncs its directory to `runs/NAME` in the container. `cloud/st.py` reads the last step of each.
- `cloud/waitfor.sh` waits for a result file or for the job to end. Run it in the background and do other
  work until it returns.

## Evictions

A low-priority node is taken away every two to three hours. The job restarts and `agentd.py` replays the
control file from the top. So every lane must be safe to repeat: training resumes from its checkpoint and
scoring skips finished seeds. A lane must not depend on a folder that another lane creates. After an
eviction both start together and the second one fails.

## Money

- Set a budget with alerts in the resource group before the first job.
- The cost API reports hours late. Count node-hours times the hourly price yourself.
- The cluster scales to zero after 5 idle minutes. Check that it did when the last lane ends.
- The first night used about 8 node-hours, under 10 EUR of a 100 EUR cap.
