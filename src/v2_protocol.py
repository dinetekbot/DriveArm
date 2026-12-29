"""Freeze the final test without running a policy. Build exact episode-balanced epochs."""
from pathlib import Path
from dataclasses import asdict
from collections import Counter
import random
import hashlib
import json

from stress_suite import Case

DATA = Path("combined84/outputs/lerobot/combined-84")
DEV = Path("v1-benchmark-lock.json")
FINAL = Path("v2-final-lock.json")
STEPS = 10000


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def indices(bounds, samples, seed=21):
    # Without replacement per episode until exhausted. Include ends with LeRobot padding.
    rng = random.Random(seed)
    pools = [[] for _ in bounds]
    counts = Counter()
    result = []
    while len(result) < samples:
        order = list(range(len(bounds)))
        rng.shuffle(order)
        for i in order:
            if not pools[i]:
                pools[i] = list(range(*bounds[i]))
                rng.shuffle(pools[i])
            result.append(pools[i].pop())
            counts[i] += 1
            if len(result) == samples:
                break
    assert max(counts.values()) - min(counts.values()) <= 1
    return result


def sampling(root):
    groups = read(root/"manifest.json")["groups"]
    eps = sorted((e for g in groups.values() for e in g["episodes"]), key=lambda e:e["episode"])
    bounds = []
    at = 0
    for i, ep in enumerate(eps):
        assert ep["episode"] == i and ep["accepted"] and ep["split"] == "train"
        bounds.append((at, at + ep["frames"]))
        at += ep["frames"]
    assert len(eps) == 84 and at == 16444
    seq = indices(bounds, STEPS * 4)
    import bisect
    ends = [b for a,b in bounds]
    counts = Counter(bisect.bisect_right(ends, idx) for idx in seq)
    assert len(counts)==84 and set(counts.values()) == {476,477}
    assert len(set(seq)) == sum(min(b-a,counts[i]) for i,(a,b) in enumerate(bounds))
    print("Unique starts",len(set(seq)), "of",at)
    return bounds, seq


def final_cases():
    return [
        Case("left",0,"left",61), Case("right",0,"right",62), Case("s",1,"s",63),
        Case("weave",2,"weave",64,length=15,peak=.287,transition=.71),
        Case("slalom",2,"slalom",65,length=15,peak=.268,transition=.79),
        Case("left-shift",2,"left",66,offset=.2), Case("right-shift",2,"right",67,offset=-.2),
        Case("left-yaw",2,"left",68,heading=-10), Case("right-yaw",2,"right",69,heading=10),
        Case("shade",1,"left",70,shadows=True), Case("trees",1,"s",71,scenery=True),
        Case("surface",1,"right",72,surface=True),
        Case("fast",2,"left",73,speed=.7), Case("axle",2,"right",74,wheelbase=1.15),
        Case("mixed-left",3,"left",75,offset=-.15,heading=-7,light=.75),
        Case("mixed-s",3,"s",76,shadows=True,contrast=.78,speed=.65),
    ]


def freeze(root, dev):
    from stress import Course
    assert digest(dev) == "47ba1c86ad307bcf0ac8d00c75708f73adeb07cac86a7536c9e0c4c81e5197d8"
    assert digest(root/"checksums.json") == "52e69bfd38e4c7eb9d2215d33a81f75d78d5d7acbd8e7d4d86646515fb584c40"
    lock = read(dev)
    layouts = set(lock["train_layouts"])
    centers = {read(p)["center"] for p in (root/"labels").glob("*.json")}
    def center(r):
        return hashlib.sha256(r.center.round(6).astype("<f8").tobytes()).hexdigest()
    for entry in lock["plan"]["scenarios"]:
        road = Course(Case(**entry["config"]))
        assert road.id == entry["layout"]
        layouts.add(road.id)
        centers.add(center(road))
    cases = []
    for c in final_cases():
        road = Course(c)
        assert road.id not in layouts and center(road) not in centers
        layouts.add(road.id)
        centers.add(center(road))
        cases.append(dict(config=asdict(c),layout=road.id,center=center(road)))
    _, seq = sampling(root)
    return dict(test=cases, seed=21, development=digest(dev), data=digest(root/"checksums.json"),
                samples=hashlib.sha256(json.dumps(seq).encode()).hexdigest(),
                selection="Exclude unsafe models. Maximize clean cases, then mean footprint compliance, precision recoveries, then minimize mean wheel RMS rate.")


if __name__ == "__main__":
    with Path("outputs/v2-final-lock.json").open("x") as f:
        json.dump(freeze(Path("outputs/lerobot/combined-84"), Path("outputs")/DEV), f, indent=2)
