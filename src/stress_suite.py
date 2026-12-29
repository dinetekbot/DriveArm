"""Fixed evaluation cases. Reserved geometry IDs must not enter future training."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    level: int
    kind: str = "right"
    seed: int = 4
    length: int = 8
    offset: float = 0
    heading: float = 0
    speed: float = 0.55
    mass: float = 1
    friction: float = 1
    steering: float = 1
    wheelbase: float = 1
    peak: float = 0.24
    transition: float = 1
    light: float = 1
    sun: float = 0
    surface: bool = False
    texture: bool = False
    stripes: bool = False
    scenery: bool = False
    shadows: bool = False
    brightness: float = 0
    contrast: float = 1

    def check(self):
        if not (
            self.level in range(4)
            and self.length in (8, 15, 30, 50)
            and self.kind in ("straight", "left", "right", "s", "weave", "late", "slalom")
            and 0.3 <= self.speed <= 0.75
            and abs(self.offset) <= 0.3
            and abs(self.heading) <= 15
            and 0.5 <= self.light <= 1.45
            and 0.6 <= self.contrast <= 1.35
            and abs(self.brightness) <= 40
            and all(
                0.8 <= x <= 1.2 for x in (self.mass, self.friction, self.steering, self.wheelbase)
            )
            and 0.05 <= self.peak <= 0.34
            and 0.35 <= self.transition <= 2
            and self.name.replace("-", "").replace("_", "").isalnum()
        ):
            raise ValueError(self)


def suite():
    cases = [
        Case("baseline", 0, "straight", 0),
        Case("control", 0),
        Case("long15", 1, "straight", length=15),
        Case("long30", 2, "straight", length=30),
        Case("long50", 2, "straight", length=50),
        Case("bends", 1, "weave", length=15, transition=1.4),
        Case("late", 2, "late", length=15, peak=0.30),
        Case("slalom", 2, "slalom", length=15, peak=0.30, transition=0.5),
        Case("sharp", 2, "weave", length=15, peak=0.33, transition=0.4),
    ]
    for sign, label in [(1, "plus"), (-1, "minus")]:
        for n in (1, 2, 3):
            level = 1 if n == 1 else 2
            cases.extend(
                [
                    Case(f"offset-{label}{10*n}", level, offset=sign * n / 10),
                    Case(f"yaw-{label}{5*n}", level, heading=sign * n * 5),
                ]
            )
    for name, options in dict(
        dim=dict(light=0.65),
        sun=dict(sun=-1.2),
        warm=dict(surface=True),
        grain=dict(texture=True),
        yellow=dict(stripes=True),
        hedge=dict(scenery=True),
        shadows=dict(shadows=True),
        bright=dict(brightness=32),
        flat=dict(contrast=0.68),
    ).items():
        cases.append(Case(name, 1, **options))
    for speed in [35, 45, 65, 75]:
        cases.append(Case(f"speed{speed}", 2 if speed in (35, 75) else 1, speed=speed / 100))
    for k, sign in (("mass", 1), ("friction", -1), ("steering", -1), ("wheelbase", 1)):
        for n in (1, 2):
            cases.append(Case(k + str(n * 10), n, **{k: 1 + sign * n / 10}))
    cases.extend(
        [
            Case("drift-left", 3, offset=0.3, heading=15),
            Case("drift-right", 3, offset=-0.3, heading=-15),
            Case("dusk", 3, light=0.65, sun=-1.2, contrast=0.68, shadows=True, scenery=True),
            Case(
                "combined",
                3,
                "weave",
                length=15,
                peak=0.30,
                transition=0.5,
                offset=-0.2,
                heading=-10,
                mass=1.1,
                friction=0.9,
                steering=0.9,
                speed=0.65,
                surface=True,
                stripes=True,
            ),
        ]
    )
    return sorted(cases, key=lambda c: c.level)


def expansion():
    """Bisect the first observed pass/fail bracket for each ordered single-factor series."""
    from stress import OUT
    from dataclasses import replace
    import json

    bank = {c.name: c for c in suite()}

    def completed(c):
        record = json.loads((OUT / (c.name + ".json")).read_text())
        if record["outcome"] in ("unstable", "physics-stop", "target-limit"):
            raise ValueError("Review physical or numerical stops before expanding")
        return record["outcome"] == "completed"

    extra = []
    series = []
    for suffix in ("plus", "minus"):
        for field, label, values in [
            ("offset", "offset", (10, 20, 30)),
            ("heading", "yaw", (5, 10, 15)),
        ]:
            series.append((field, [f"{label}-{suffix}{v}" for v in values]))
    for field in ["mass", "friction", "steering", "wheelbase"]:
        series.append((field, [field + "10", field + "20"]))
    series.extend([("speed", ["speed45", "speed35"]), ("speed", ["speed65", "speed75"])])
    for field, names in series:
        before = bank["control"]
        for name in names:
            after = bank[name]
            if completed(before) != completed(after):
                mid = (getattr(before, field) + getattr(after, field)) / 2
                extra.append(replace(after, name="bracket-" + name, level=2, **{field: mid}))
                break
            before = after
    return extra
