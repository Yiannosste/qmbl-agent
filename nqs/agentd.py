# Runs several commands ("lanes") side by side on one GPU node, and takes new ones while the job runs.
# It polls the text blob control/$RUN_NAME.txt. One instruction per line, and the line number is the lane id:
#   <shell command>      start it now as a lane
#   AFTER <n> <command>  start it when lane n has ended
#   KILLLANE <n>         stop lane n
#   EXIT                 leave once every lane has ended
# Without EXIT the job leaves after 15 idle minutes.
# A low-priority node can be evicted. The job then restarts and replays the file from the top, so every
# lane command must be safe to repeat: training resumes from its checkpoint, scoring skips finished seeds.
import os, signal, subprocess, time, urllib.request

base, q = os.environ["BLOB_SAS"].split("?", 1)
url = f"{base}/control/{os.environ['RUN_NAME']}.txt?{q}"
procs, waiting, n, leave, idle_since = {}, {}, 0, False, None


def start(i, cmd):
    print(f"[agentd] lane {i}: {cmd}", flush=True)
    procs[i] = subprocess.Popen(["bash", "-c", cmd], start_new_session=True)


while True:
    try:
        lines = urllib.request.urlopen(url, timeout=60).read().decode().splitlines()
    except Exception as err:
        print(f"[agentd] control: {err}", flush=True)
        lines = []
    for line in lines[n:]:
        n += 1
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line == "EXIT":
            leave = True
        elif line.startswith("KILLLANE "):
            i = int(line.split()[1])
            waiting.pop(i, None)
            if i in procs and procs[i].poll() is None:
                os.killpg(procs[i].pid, signal.SIGTERM)
                print(f"[agentd] killed lane {i}", flush=True)
        elif line.startswith("AFTER "):
            _, dep, cmd = line.split(None, 2)
            waiting[n] = (int(dep), cmd)
        else:
            start(n, line)
    for i, (dep, cmd) in list(waiting.items()):
        if dep in procs and procs[dep].poll() is not None:
            del waiting[i]
            start(i, cmd)
    for i, p in procs.items():
        if p.poll() is not None and not getattr(p, "told", False):
            p.told = True
            print(f"[agentd] lane {i} ended, code {p.returncode}", flush=True)
    busy = any(p.poll() is None for p in procs.values()) or bool(waiting)
    idle_since = None if busy else (idle_since or time.time())
    if not busy and (leave or time.time() - idle_since > 900):
        break
    time.sleep(20)
