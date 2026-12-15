# A small tool loop that lets a language model work as the agent on the GPU node.
# The model sees the brief (AGENT.md), the node notes (NODE.md), the skill list and its own notes.
# It acts through eight tools: read a skill, run a command, start/tail/stop a lane, wait, note, finish.
# Any OpenAI-compatible endpoint works (vLLM here).
#
#   python loop.py --model Qwen/Qwen3-14B-AWQ --task "..." [--url http://localhost:8000/v1] [--hours 6]
#
# State lives in agent_state/ (notes.md, lanes.json, transcript.jsonl) and is pushed to blob storage after
# every step, so a restarted node picks up where the last one stopped.
import argparse, json, os, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--task", required=True)
ap.add_argument("--url", default="http://localhost:8000/v1")
ap.add_argument("--key", default=os.environ.get("LLM_API_KEY", "none"))
ap.add_argument("--hours", type=float, default=6, help="wall-clock budget, counted across restarts")
ap.add_argument("--max-steps", type=int, default=400)
ap.add_argument("--text-tools", action="store_true", help="for endpoints without native tool calls")
ap.add_argument("--keep", type=int, default=16, help="past turns the model still sees")
ap.add_argument("--skills", default=str(HERE / "skills"))
ap.add_argument("--brief", default=str(HERE / "AGENT.md"))
ap.add_argument("--node", default=str(HERE / "NODE.md"))
a = ap.parse_args()

S = Path("agent_state"); S.mkdir(exist_ok=True)
L = Path("lanes"); L.mkdir(exist_ok=True)
os.environ.setdefault("BLOB_PREFIX", "runs/agent")
AGENT_PREFIX = os.environ.get("AGENT_PREFIX", "agent/" + os.environ.get("RUN_NAME", "local"))
try:
    import blob
except ImportError:                                   # off the node there is no blob module
    blob = None


def sync(pull=False):
    if blob is None or not blob.SAS:
        return
    old, blob.PREFIX = blob.PREFIX, AGENT_PREFIX
    try:
        blob.pull(S) if pull else blob.push(S)
    finally:
        blob.PREFIX = old


sync(pull=True)
if (S / "report.md").exists():                       # this run already ended: a replayed lane does nothing
    print("[loop] already finished", flush=True)
    sys.exit(0)
notes, lanes_f, log_f, meta_f = S / "notes.md", S / "lanes.json", S / "transcript.jsonl", S / "meta.json"
meta = json.loads(meta_f.read_text()) if meta_f.exists() else {"t0": time.time(), "steps": 0, "tokens_in": 0,
                                                                "tokens_out": 0, "restarts": -1}
meta["restarts"] += 1
old_lanes = json.loads(lanes_f.read_text()) if lanes_f.exists() else {}
procs = {}

skills = {}
for d in sorted(Path(a.skills).iterdir()):
    t = (d / "SKILL.md").read_text()
    m = re.search(r"^description:\s*(.+)$", t, re.M)
    skills[d.name] = (m.group(1) if m else "", t)


def clip(s, n=3000):
    return s if len(s) <= n else s[:800] + f"\n... [{len(s) - n} characters cut] ...\n" + s[-(n - 800):]


def t_skill(name):
    return skills[name][1] if name in skills else f"no skill '{name}'. Skills: {', '.join(skills)}"


def t_sh(cmd, timeout=120):
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=min(int(timeout), 600))
        return clip(f"exit {r.returncode}\n{r.stdout}{r.stderr}")
    except subprocess.TimeoutExpired:
        return "timeout. Use start for anything long."


def t_start(name, cmd):
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    if name in procs and procs[name].poll() is None:
        return f"lane {name} is already running"
    f = open(L / f"{name}.log", "a")
    procs[name] = subprocess.Popen(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    old_lanes[name] = cmd
    lanes_f.write_text(json.dumps(old_lanes, indent=1))
    t_note(f"[auto] started lane {name}: {cmd}")
    return f"lane {name} started"


def state_of(name):
    if name not in procs:
        return "not running (from before a restart)" if name in old_lanes else "unknown"
    c = procs[name].poll()
    return "running" if c is None else f"ended, exit {c}"


def t_tail(name, lines=25):
    p = L / f"{name}.log"
    if not p.exists():
        return f"no lane '{name}'. Lanes: {', '.join(old_lanes) or 'none'}"
    return f"[{name}: {state_of(name)}]\n" + clip("\n".join(p.read_text(errors="replace").splitlines()[-int(lines):]))


def t_stop(name):
    if name in procs and procs[name].poll() is None:
        os.killpg(procs[name].pid, signal.SIGTERM)
        return f"lane {name} stopped"
    return f"lane {name} is not running"


def t_wait(minutes):
    end = time.time() + 60 * min(float(minutes), 30)
    running = [n for n in procs if procs[n].poll() is None]
    if not running:                                   # nothing to wait for: say so instead of sleeping
        return "no lane is running. " + ("; ".join(f"{n}: {state_of(n)}" for n in old_lanes) or "no lanes")
    while time.time() < end and all(procs[n].poll() is None for n in running):
        time.sleep(10)
    for n in running:
        if procs[n].poll() is not None:
            t_note(f"[auto] lane {n} ended, exit {procs[n].returncode}")
    return "; ".join(f"{n}: {state_of(n)}" for n in old_lanes) or "no lanes"


def t_note(text):
    with open(notes, "a") as f:
        f.write(time.strftime("%H:%M ") + text.strip() + "\n")
    return "noted"


TOOLS = {
    "skill": (t_skill, "Read one skill.", {"name": "string"}),
    "sh": (t_sh, "Run a short shell command (under 2 minutes) and get its output.", {"cmd": "string"}),
    "start": (t_start, "Start a long command as a named lane in the background.", {"name": "string", "cmd": "string"}),
    "tail": (t_tail, "Last lines of a lane's log, and whether it still runs.", {"name": "string"}),
    "stop": (t_stop, "Stop a lane.", {"name": "string"}),
    "wait": (t_wait, "Sleep up to 30 minutes, or until a lane ends.", {"minutes": "number"}),
    "note": (t_note, "Write one line to your notes. The notes survive restarts.", {"text": "string"}),
    "finish": (None, "End the run with the final report.", {"report": "string"}),
}
SPEC = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": {k: {"type": v} for k, v in p.items()}, "required": list(p)}}}
    for n, (_, d, p) in TOOLS.items()]


def system():
    left = a.hours - (time.time() - meta["t0"]) / 3600
    s = Path(a.brief).read_text() + "\n" + Path(a.node).read_text() + "\n## Skills\n"
    s += "\n".join(f"- `{n}`: {d}" for n, (d, _) in skills.items())
    if a.text_tools:
        s += ("\n\n## How to call a tool\nAnswer with one JSON object and nothing else:\n"
              '{"name": "TOOL", "arguments": {...}}\nTools:\n')
        s += "\n".join(f"- {n}({', '.join(p)}): {d}" for n, (_, d, p) in TOOLS.items())
    s += f"\n\n## Task\n{a.task}\n\n## Now\nHours left: {left:.1f}. Restarts so far: {meta['restarts']}.\n"
    s += "Lanes: " + ("; ".join(f"{n} ({state_of(n)}): {c}" for n, c in old_lanes.items()) or "none") + "\n"
    s += "\n## Your notes\n" + (notes.read_text() if notes.exists() else "(empty)")
    return s


def ask(msgs):
    body = {"model": a.model, "messages": msgs, "temperature": 0.2, "max_tokens": 2048}
    if not a.text_tools:
        body.update(tools=SPEC, tool_choice="auto")
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + a.key,
                                          "api-key": a.key})
    for attempt in range(5):
        try:
            t = time.time()
            r = json.loads(urllib.request.urlopen(req, timeout=300).read())
            if time.time() - t > 60:
                print(f"[loop] slow model call: {time.time() - t:.0f} s", flush=True)
            u = r.get("usage", {})
            meta["tokens_in"] += u.get("prompt_tokens", 0); meta["tokens_out"] += u.get("completion_tokens", 0)
            return r["choices"][0]["message"]
        except Exception as err:
            detail = err.read().decode(errors="replace")[:300] if hasattr(err, "read") else ""
            print(f"[loop] model call failed: {err} {detail}", flush=True)
            if "tool choice" in detail.lower() and not a.text_tools:    # the endpoint has no native tool calls
                a.text_tools = True
                raise RuntimeError("switch to text tools")
            time.sleep(15 * (attempt + 1))
    raise SystemExit("model endpoint is gone")


def record(**kw):
    with open(log_f, "a") as f:
        f.write(json.dumps({"t": time.time(), "step": meta["steps"], **kw}) + "\n")


NUDGE = ('Call one tool. If you cannot call tools directly, answer with only '
         '{"name": TOOL, "arguments": {...}}. Use finish when the work is done.')
turns, report = [], None                              # a turn = [assistant message, tool result message]
first = "Begin." if meta["restarts"] == 0 else "The node restarted. Read your notes and the lane list, then go on."
while meta["steps"] < a.max_steps and time.time() - meta["t0"] < a.hours * 3600:
    msgs = [{"role": "system", "content": system()}, {"role": "user", "content": first}]
    for t in turns[-a.keep:]:
        msgs += t
    try:
        m = ask(msgs)
    except RuntimeError:                              # first call found no tool support: rebuild in text mode
        turns = []
        continue
    meta["steps"] += 1
    calls = m.get("tool_calls") or []
    text = re.sub(r"<think>.*?</think>", "", m.get("content") or "", flags=re.S).strip()
    if not calls:                                     # some models write the call as JSON in the text
        j = re.search(r'\{.*"name"\s*:\s*"(\w+)".*\}', text, re.S)
        try:
            d = json.loads(j.group(0)) if j else None
            if d and d["name"] in TOOLS:
                calls = [{"id": f"call{meta['steps']:05d}", "type": "function", "function": {
                    "name": d["name"], "arguments": json.dumps(d.get("arguments") or d.get("parameters") or {})}}]
                text = ""
        except Exception:
            pass
    if not calls:
        record(say=text)
        turns.append([{"role": "assistant", "content": text or "(nothing)"},
                      {"role": "user", "content": NUDGE}])
        continue
    c = calls[0]
    name = c["function"]["name"]
    try:
        args = json.loads(c["function"]["arguments"] or "{}")
        if isinstance(args, str):                     # some models wrap the arguments twice
            args = json.loads(args)
        if set(args) <= {"name", "arguments"} and isinstance(args.get("arguments"), dict) and name != "skill":
            args = args["arguments"]
        elif name == "skill":
            args = {"name": args.get("name", "")}
        if name == "finish":
            report = args.get("report", "")
            record(say=text, tool=name, args=args)
            break
        out = TOOLS[name][0](**args) if name in TOOLS else f"no tool '{name}'"
    except Exception as err:
        args, out = c["function"].get("arguments"), f"error: {type(err).__name__}: {err}"
    print(f"[loop] {meta['steps']} {name} {json.dumps(args)[:200]} -> {str(out)[:200]!r}", flush=True)
    record(say=text, tool=name, args=args, out=out)
    if a.text_tools:
        turns.append([{"role": "assistant", "content": json.dumps({"name": name, "arguments": args})},
                      {"role": "user", "content": f"Result of {name}:\n{out}"}])
    else:
        turns.append([{"role": "assistant", "content": text, "tool_calls": [c]},
                      {"role": "tool", "tool_call_id": c.get("id", "0"), "content": str(out)}])
    meta_f.write_text(json.dumps(meta))
    sync()

meta["ended"] = time.time()
meta_f.write_text(json.dumps(meta))


def facts():
    """What the files say, whatever the model wrote: one line per run folder, from measure.json (the state's
    own energy) and entry.json (the verifier's verdict). No entry.json means the run was never verified."""
    rows = []
    for d in sorted(Path(".").glob("out_*")):
        row = {"run": d.name[4:], "own_energy_per_site": None, "verifier": "not verified"}
        try:
            row["own_energy_per_site"] = json.loads((d / "measure.json").read_text())["energy_per_site"]
        except Exception:
            pass
        try:
            e = json.loads((d / "entry.json").read_text())
            row["verifier"] = {k: e.get(k) for k in ("energy_per_site", "sigma_per_site", "verified", "new_record")}
        except Exception:
            pass
        rows.append(row)
    return rows


rows = facts()
(S / "results.json").write_text(json.dumps(rows, indent=1))
report = (report or "No report: the run hit its step or time limit.") + "\n\n## Checked against the files\n"
report += "\n".join(f"- {r['run']}: own estimate {r['own_energy_per_site']}, verifier: {r['verifier']}" for r in rows) or "- no runs"
(S / "report.md").write_text(report + "\n")
sync()
print("[loop] done.", json.dumps(meta), flush=True)
