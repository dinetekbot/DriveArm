"""Generate paired metrics locally. Never include final trials in selection."""
from pathlib import Path
import csv
import sys
import json
from statistics import mean
from v2_score import results, summarize

ROOT = Path("outputs")


def group(c):
    name=c["name"]
    if c["level"]==3:
        return "combined"
    if c["kind"]=="straight":
        return "straight"
    if c["offset"] or c["heading"]:
        return "recovery"
    if c["length"]>8:
        return "curves"
    if any(c[k]!=1 for k in ("mass","friction","steering","wheelbase")):
        return "dynamics"
    if c["speed"]!=.55:
        return "speed"
    if name in ("control","left","right","s"):
        return "control"
    return "appearance"


def report(tag):
    rows=results(ROOT,tag)
    s=summarize(rows)
    groups={}
    for r in rows:
        groups.setdefault(group(r["config"]),[]).append(r)
    s["groups"]={g:dict(n=len(rs),clean=sum(r["outcome"]=="completed" for r in rs),
                     compliance=mean(r["footprint"]["compliance"] for r in rs),
                     mae=mean(r["mae_m"] for r in rs)) for g,rs in groups.items()}
    s["failures"]={r["config"]["name"]:r["outcome"] for r in rows if r["outcome"]!="completed"}
    s["saturated"]=[r["config"]["name"] for r in rows if max(r["peak_Nm"])>=3.49999]
    s["sim_s"]=sum(r["sim_s"] for r in rows)
    s["wall_s"]=sum(r["wall_s"] for r in rows)
    s["predictions"]=sum(len(r["trace"]) for r in rows)
    return rows,s


def main(tags):
    dest=ROOT/"v2-analysis"
    dest.mkdir(exist_ok=True)
    summaries={}
    with (dest/"cases.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow("run case group outcome clean_m clearance_m compliance exit_s first_tire mae_m peak_m rms_rad_s reversals precision gap_mm torque_Nm teacher_Nm joint_violations warnings median_ms".split())
        for tag in tags:
            rows,s=report(tag)
            summaries[tag]=s
            if tag.startswith("dev-"):
                base=set(summaries["v1"]["passed"])
                s["gains"]=sorted(set(s["passed"])-base)
                s["regressions"]=sorted(base-set(s["passed"]))
            print(tag,s["clean"],s["n"],{k:v["clean"] for k,v in s["groups"].items()})
            for r in rows:
                lane=r["footprint"]
                writer.writerow([tag,r["config"]["name"],group(r["config"]),r["outcome"],
                                 lane["clean_m"],lane["clearance_m"],lane["compliance"],lane["exit_s"],lane["tire"],
                                 r["mae_m"],r["peak_m"],r["rms_rad_s"],r["reversals"],
                                 r["config"]["name"] in s["precision"],r["gap_mm"],max(r["peak_Nm"]),
                                 r["teacher_Nm"],r["joint_violations"],r["warnings"],r["median_ms"]])
    (dest/"summary.json").write_text(json.dumps(summaries,indent=2,allow_nan=False))


if __name__=="__main__":
    main(["v1"]+sys.argv[1:])
