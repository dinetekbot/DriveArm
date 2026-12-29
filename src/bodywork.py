"""Visual-only coachwork and test track. Coordinates in metres."""

from math import cos, sin, pi, tau
from xml.etree.ElementTree import SubElement as add

from steering import xyz


def shape(body, kind, material, **kw):
    return add(
        body,
        "geom",
        type=kind,
        material=material,
        contype="0",
        conaffinity="0",
        mass="0",
        group="2",
        **kw
    )


def box(body, material, pos, size, **kw):
    return shape(body, "box", material, pos=xyz(pos), size=xyz(size), **kw)


def rod(body, mat, a, b, r, kind="capsule"):
    return shape(body, kind, mat, fromto=xyz(a) + " " + xyz(b), size=str(r))


def shell(asset, car, name, mat, sections):
    """Loft rounded cross-sections (y, half-width, bottom, top) along the car."""
    vertices, faces = [], []
    steps = 32

    def rounded(x):
        return abs(x) ** 0.52 * (-1 if x < 0 else 1)

    for j, (y, w, low, high) in enumerate(sections):
        for i in range(steps):
            a = tau * i / steps
            vertices.extend(
                [w * rounded(cos(a)), y, (low + high) / 2 + (high - low) / 2 * rounded(sin(a))]
            )
            if j:
                u = (j - 1) * steps + i
                v = (j - 1) * steps + (i + 1) % steps
                faces.extend([u, u + steps, v, v, u + steps, v + steps])
    last = (len(sections) - 1) * steps
    for i in range(1, steps - 1):
        faces.extend([0, i, i + 1, last, last + i + 1, last + i])
    add(asset, "mesh", name=name, vertex=xyz(vertices), face=" ".join(map(str, faces)))
    shape(car, "mesh", mat, mesh=name)


def materials(asset):
    palette = {
        "paint": ".015 .42 .46",
        "carbon": ".055 .075 .095",
        "grille": ".013 .023 .032",
        "alloy": ".65 .73 .78",
        "amber": "1 .38 .035",
        "leather": ".36 .145 .063",
        "lamp": ".85 .97 1",
        "red": ".94 .045 .018",
        "asphalt": ".27 .30 .34",
        "line": ".94 .94 .89",
        "grass": ".32 .44 .32",
        "trees": ".18 .35 .25",
    }
    for name, rgb in palette.items():
        mat = add(
            asset,
            "material",
            name=name,
            rgba=rgb + " 1",
            specular=".65" if name in ("paint", "alloy") else ".12",
            shininess=".55",
        )
        if name in ("lamp", "red"):
            mat.set("emission", ".55")
    add(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".28 .56 .82",
        rgb2=".94 .96 .98",
        width="512",
        height="3072",
    )


def finish_wheel(tire, side):
    def disc(mat, x, depth, radius):
        rod(tire, mat, (side * x, 0, 0), (side * (x + depth), 0, 0), radius, "cylinder")

    disc("alloy", 0.038, 0.003, 0.082)
    disc("grille", 0.041, 0.002, 0.075)
    disc("carbon", 0.043, 0.002, 0.047)
    for i in range(10):
        a = tau * i / 10
        rod(
            tire,
            "alloy",
            (side * 0.047, 0.019 * cos(a), 0.019 * sin(a)),
            (side * 0.044, 0.075 * cos(a + 0.16), 0.075 * sin(a + 0.16)),
            0.005,
        )
    disc("carbon", 0.045, 0.008, 0.023)
    disc("amber", 0.053, 0.002, 0.014)
    for i in range(32):
        a = tau * i / 32
        rod(
            tire,
            "carbon",
            (-0.032, 0.114 * cos(a), 0.114 * sin(a)),
            (0.032, 0.114 * cos(a + 0.05), 0.114 * sin(a + 0.05)),
            0.002,
        )


def style(root, car, wheels, base, track, radius, deck):
    asset = root.find("asset")
    materials(asset)
    shell(
        asset,
        car,
        "hood",
        "paint",
        [
            (-0.635, 0.128, -0.012, 0.038),
            (-0.606, 0.181, -0.039, 0.073),
            (-0.52, 0.198, -0.049, 0.106),
            (-0.40, 0.19, -0.047, 0.129),
            (-0.32, 0.188, -0.046, 0.151),
            (-0.294, 0.183, -0.042, 0.153),
        ],
    )
    shell(
        asset,
        car,
        "tail",
        "paint",
        [
            (0.307, 0.18, -0.04, 0.13),
            (0.37, 0.19, -0.04, 0.145),
            (0.52, 0.204, -0.04, 0.121),
            (0.57, 0.187, -0.03, 0.091),
            (0.585, 0.156, -0.01, 0.06),
        ],
    )
    shell(
        asset,
        car,
        "skirt",
        "carbon",
        [
            (-0.645, 0.14, -0.051, -0.041),
            (-0.6, 0.215, -0.055, -0.038),
            (-0.24, 0.215, -0.055, -0.038),
            (0.54, 0.21, -0.055, -0.038),
            (0.60, 0.18, -0.05, -0.036),
        ],
    )
    # Dashboard with inset dial faces oriented toward the driver.
    box(car, "carbon", (0, -0.286, 0.091), (0.185, 0.017, 0.077))
    rod(car, "leather", (-0.175, -0.275, 0.166), (0.175, -0.275, 0.166), 0.011)
    for x in (-0.122, -0.063, 0.063, 0.122):
        rod(car, "alloy", (x, -0.27, 0.124), (x, -0.265, 0.124), 0.025, "cylinder")
        rod(car, "grille", (x, -0.265, 0.124), (x, -0.262, 0.124), 0.022, "cylinder")
        rod(car, "amber", (x, -0.261, 0.124), (x + 0.012, -0.261, 0.134), 0.0018)
    for side in (-1, 1):
        x = side * track / 2
        for end in (-1, 1):
            y = end * base / 2
            wheel = wheels[("f" if end < 0 else "r") + ("l" if side > 0 else "r")]
            finish_wheel(wheel, side)
            rod(car, "carbon", (side * 0.17, y, 0), (x, y, radius - deck), 0.017)
            # Follow the steering knuckle, keeping tire clearance at full lock.
            hub = car.find("body[@name='hub_" + wheel.get("name")[-2:] + "']")
            for i in range(-8, 9):
                a = i * 0.135
                box(
                    hub,
                    "paint",
                    (0, -0.134 * sin(a), 0.134 * cos(a)),
                    (0.054, 0.010, 0.005),
                    euler=xyz([a, 0, 0]),
                )
                box(
                    hub,
                    "amber",
                    (0, -0.140 * sin(a), 0.140 * cos(a)),
                    (0.009, 0.010, 0.0015),
                    euler=xyz([a, 0, 0]),
                )
                # Polished beading follows each fender edge.
                for sign in (-1, 1):
                    h = sign * 0.053
                    rod(
                        hub,
                        "alloy",
                        (h, -0.137 * sin(a - 0.068), 0.137 * cos(a - 0.068)),
                        (h, -0.137 * sin(a + 0.068), 0.137 * cos(a + 0.068)),
                        0.0018,
                    )
            rod(hub, "carbon", (-side * 0.048, 0, 0), (-side * 0.048, 0, 0.133), 0.005)
        # Sculpted side panels, sill, beltline, intakes and roll cage.
        shape(car, "ellipsoid", "paint", pos=xyz([side * 0.188, 0, 0.036]), size=".055 .316 .105")
        rod(car, "carbon", (side * 0.22, -0.284, -0.029), (side * 0.22, 0.287, -0.029), 0.016)
        rod(car, "leather", (side * 0.183, -0.246, 0.124), (side * 0.183, 0.243, 0.124), 0.012)
        for i in range(4):
            y = 0.085 + 0.028 * i
            rod(car, "grille", (side * 0.24, y, 0.01), (side * 0.237, y + 0.018, 0.069), 0.007)
        rod(car, "carbon", (side * 0.145, 0.281, 0.04), (side * 0.145, 0.281, 0.318), 0.014)
        rod(car, "carbon", (side * 0.145, 0.281, 0.286), (side * 0.14, 0.51, 0.107), 0.01)
        rod(car, "alloy", (side * 0.16, -0.26, 0.126), (side * 0.226, -0.228, 0.192), 0.006)
        shape(
            car,
            "ellipsoid",
            "paint",
            pos=xyz([side * 0.235, -0.225, 0.199]),
            size=".047 .016 .025",
        )
        shape(
            car,
            "ellipsoid",
            "alloy",
            pos=xyz([side * 0.235, -0.215, 0.199]),
            size=".041 .008 .021",
        )
        rod(car, "alloy", (side * 0.065, -0.61, -0.03), (side * 0.184, -0.585, -0.03), 0.006)
        rod(car, "amber", (side * 0.13, -0.61, 0.006), (side * 0.163, -0.609, 0.006), 0.006)
        # Round projector lights with contrasting bezels.
        x = side * 0.146
        for mat, y, r in (
            ("carbon", -0.609, 0.04),
            ("alloy", -0.618, 0.035),
            ("lamp", -0.623, 0.029),
        ):
            rod(car, mat, (x, y, 0.061), (x, y + 0.018, 0.061), r, "cylinder")
        rod(car, "red", (side * 0.077, 0.58, 0.056), (side * 0.16, 0.58, 0.056), 0.011)
        for i in range(5):
            box(
                car,
                "carbon",
                (side * 0.107, 0.36 + 0.031 * i, 0.14 - 0.004 * i),
                (0.046, 0.009, 0.006),
            )
    rod(car, "carbon", (-0.145, 0.281, 0.318), (0.145, 0.281, 0.318), 0.014)
    rod(car, "red", (-0.065, 0.295, 0.318), (0.065, 0.295, 0.318), 0.004)
    # Nose trim, grille surround and paired bonnet louvres.
    for z in (-0.021, 0.038):
        rod(car, "alloy", (-0.106, -0.641, z), (0.106, -0.641, z), 0.003)
    for side in (-1, 1):
        rod(car, "alloy", (side * 0.106, -0.641, -0.021), (side * 0.106, -0.641, 0.038), 0.003)
        for i in range(5):
            y = -0.47 + i * 0.019
            z = 0.117 + i * 0.0038
            rod(car, "carbon", (side * 0.056, y, z), (side * 0.116, y, z - 0.005), 0.0036)
    box(car, "grille", (0, -0.633, 0.009), (0.105, 0.007, 0.029))
    for i in range(-5, 6):
        box(car, "alloy", (0.018 * i, -0.641, 0.009), (0.001, 0.001, 0.022))
    for y, z, length, angle in [
        (-0.556, 0.093, 0.047, 0.38),
        (-0.46, 0.119, 0.06, 0.19),
        (-0.36, 0.142, 0.043, 0.26),
    ]:
        box(car, "amber", (0, y, z), (0.024, length, 0.0018), euler=xyz([angle, 0, 0]))


def trackside(world):
    """Non-colliding markings and scenery above the existing ground plane."""
    box(world, "grass", (0, 0, -0.006), (40, 40, 0.0062))
    box(world, "asphalt", (0, 0, -0.004), (1.55, 35, 0.005))
    for side in (-1, 1):
        box(world, "line", (side * 1.42, 0, 0.0015), (0.018, 35, 0.0004))
        for i in range(-26, 10):
            box(
                world,
                "red" if i % 2 else "line",
                (side * 1.55, i * 0.45, 0.003),
                (0.07, 0.224, 0.002),
            )
        for i in range(-10, 4):
            y = i * 1.5
            box(world, "line", (side * 1.84, y, 0.15), (0.023, 0.023, 0.15))
            box(world, "carbon", (side * 1.84, y, 0.25), (0.024, 0.024, 0.029))
            box(world, "amber", (side * 1.84, y + 0.024, 0.25), (0.014, 0.002, 0.012))
            x = side * (3.8 + 1.2 * cos(i * 7))
            rod(world, "leather", (x, y, 0), (x, y, 0.75), 0.062, "cylinder")
            for dx, dy, z in [(0, 0, 1.3), (0.23, 0.14, 0.97), (-0.24, -0.1, 0.87)]:
                shape(
                    world,
                    "ellipsoid",
                    "trees",
                    pos=xyz([x + dx, y + dy, z + 0.17 * sin(i)]),
                    size=".46 .45 .56",
                )
    for i in range(-16, 7):
        box(world, "line", (0, 1.2 * i, 0.0015), (0.013, 0.27, 0.0004))
