# mkreadme.py: build the results table from results/ and put it into README.md.
# Neural states: results/<id>/entry.json (the verifier's combine) or measure.json. DMRG: results/<id>/summary.json.
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..") + "/"
E = json.load(open(os.path.join(HERE, "entries.json")))

rows = []
for run, e in E.items():
    p = REPO + f"results/{e['instance'].replace('/', '__')}/"
    if not os.path.exists(p + "entry.json"):
        continue                                    # not verified: stays out of the table
    ent = json.load(open(p + "entry.json"))
    if not (ent.get("verified") and ent.get("new_record")):
        continue
    source = e["bar"][e["bar"].index(" (") + 2:-1]
    rows.append((e["instance"], ent["energy_per_site"], ent["sigma_per_site"], e["bar_energy"], e["bar_sigma"],
                 source, e.get("label", "GCNN, VMC"), "2 seeds: " + ", ".join(x["status"] for x in sorted(ent["measurements"], key=lambda x: x["seed"]))))
for f in sorted(glob.glob(REPO + "results/*/summary.json")):
    d = json.load(open(f))
    if d.get("status") != "record":
        continue
    card = json.load(open(os.path.dirname(f) + f"/score_D{d['dmrg_D']}_seed1.json"))
    rows.append((d["instance_id"], d["energy_per_site"], None, d["bar"], d["bar_sigma"], d["bar_method"],
                 f"DMRG, D = {d['dmrg_D']}", "exact contraction: " + card["status"]))


def fmt(e, s):
    d = 8 if abs(e) < 0.1 else 6                   # electron gas energies per electron are small
    return f"{e:.{d}f}" + (f" ± {s:.0e}" if s else "")


out = ["| Instance | Energy per site | Energy to beat | Gain | Bar from | Method | Verifier |",
       "|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda r: (r[6].startswith("DMRG"), r[0])):
    out.append(f"| `{r[0]}` | {fmt(r[1], r[2])} | {fmt(r[3], r[4])} | {r[3] - r[1]:.1e} | {r[5]} | {r[6]} | {r[7]} |")
table = "\n".join(out)
template = open(os.path.join(HERE, "README.tmpl.md")).read()
open(REPO + "README.md", "w").write(template.replace("RESULTS_TABLE", table).replace("N_RECORDS", str(len(rows))))
print(table)
