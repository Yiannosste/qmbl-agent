# Add lanes to a job that is already running.
#   python ctl.py JOB "line" ["line" ...]   append instruction lines to control/JOB.txt
#   python ctl.py JOB                       show the file with its line numbers (line number = lane id)
# The job runs nqs/agentd.py, which polls this file. See agentd.py for the instructions it takes.
import sys

import azjob

c = azjob.svc().get_container_client(azjob.CONTAINER)
b = f"control/{sys.argv[1]}.txt"
try:
    t = c.download_blob(b).readall().decode()
except Exception:                                   # new job: the file starts empty
    t = ""
if len(sys.argv) > 2:
    t = t.rstrip("\n") + "\n" + "\n".join(sys.argv[2:]) + "\n"
    c.upload_blob(b, t.lstrip("\n"), overwrite=True)
for i, line in enumerate(t.lstrip("\n").splitlines(), 1):
    print(i, line[:150])
