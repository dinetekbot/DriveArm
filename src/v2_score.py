"""Paired evaluation and one-way selection. Read only development trials for selection."""
from pathlib import Path
import json
from statistics import mean,median
import sys
from v2_protocol import DEV,FINAL,read


def results(root,tag):
    dev = root/DEV if (root/DEV).exists() else DEV
    final = root/FINAL if (root/FINAL).exists() else FINAL
    if tag=="v1":
        path=root/"stress"
        step=5000
        sha=None
    else:
        path=root/"v2-results"/tag
        step=int(tag.split("-")[1])
        sha=read(path/("left.json" if tag.startswith("final-") else "baseline.json"))["v2_sha256"]
        assert len(sha)==64
    plan=read(final)["test"] if tag.startswith("final-") else read(dev)["plan"]["scenarios"]
    rows=[]
    for case in plan:
        r=read(path/(case["config"]["name"]+".json"))
        assert r["layout"]==case["layout"] and r["config"]==case["config"]
        assert r["checkpoint"]==step and r.get("v2_sha256")==sha
        rows.append(r)
    return rows


def summarize(rows):
    unsafe=[r["config"]["name"] for r in rows if r["outcome"] in
            ("unstable","joint-limit","physics-stop","target-limit") or r["joint_violations"]
            or r["teacher_Nm"] or r["warnings"] or r["gap_mm"]>=1 or r["wheel_peak_rad"]>.7]
    clean=[r["config"]["name"] for r in rows if r["outcome"]=="completed"]
    precision=[r["config"]["name"] for r in rows if r["recovery"] and r["recovery"]["before_exit"]]
    return dict(step=rows[0]["checkpoint"],sha256=rows[0].get("v2_sha256"),n=len(rows),
                clean=len(clean),passed=clean,unsafe=unsafe,precision=precision,
                compliance=mean(r["footprint"]["compliance"] for r in rows),
                mae=mean(r["mae_m"] for r in rows),rms=mean(r["rms_rad_s"] for r in rows),
                reversals_per_s=sum(r["reversals"] for r in rows)/sum(r["sim_s"] for r in rows),
                gap_mm=max(r["gap_mm"] for r in rows),torque=max(max(r["peak_Nm"]) for r in rows),
                latency_ms=median(x for r in rows for x in r["latency_ms"]))


def rank(s):
    return s["clean"],s["compliance"],len(s["precision"]),-s["rms"]


if __name__=="__main__":
    tags=sys.argv[1:]
    select="--select" in tags
    if select:
        tags.remove("--select")
        assert __debug__ and all(t.startswith("dev-") for t in tags)
    scores={t:summarize(results(Path("outputs"),t)) for t in tags}
    print(json.dumps(scores))
    if select:
        best=max((s for s in scores.values() if not s["unsafe"]),key=rank)
        with Path("outputs/v2-selection.json").open("x") as f:
            json.dump(dict(step=best["step"],sha256=best["sha256"],scores=scores),f,indent=2)
