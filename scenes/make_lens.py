#!/usr/bin/env python3
"""Writes the lens scenes.

Prescription: double Gauss f/2, 50 mm. Radii, spacings, nd and clear diameters:
lenses/dgauss.50mm.dat of pbrt-v4-scenes ("US patent 2,673,491 Tronnier, Modern
Lens Design p.312"); Abbe numbers: Kolb et al. 1995, fig. 1.
Usage: make_lens.py  -> scenes/lens_*.json
"""
import json, math, os

LENS = [  # radius, thickness, (nd, Vd) behind the surface, clear diameter
    (29.475, 3.76, (1.670, 47.1), 25.2),
    (84.83, 0.12, None, 25.2),
    (19.275, 4.025, (1.670, 47.1), 23.0),
    (40.77, 3.275, (1.699, 30.1), 23.0),
    (12.75, 5.705, None, 18.0),
    ("stop", 4.5, None, 17.1),
    (-14.495, 1.18, (1.603, 38.0), 17.0),
    (40.77, 6.065, (1.658, 57.3), 20.0),
    (-20.385, 0.19, None, 20.0),
    (437.065, 3.22, (1.717, 48.0), 20.0),
    (-39.73, 0.0, None, 20.0),
]
MGF2 = 550 / 4 / 1.38  # quarter wave at 550 nm


def image_distance(obj):
    """Paraxial image distance behind the last vertex for an object at -obj."""
    n, y, u = 1.0, 1.0, 1.0 / obj
    for i, (r, t, g, _) in enumerate(LENS):
        if r != "stop":
            m = g[0] if g else 1.0
            u = (n * u - y * (m - n) / r) / m
            n = m
        y += u * t
    return -y / u


def scene(coated, stop_radius, blades=6, focus=6000.0, world=True, rot=10.0):
    media = {"air": {"n": {"constant": 1.0}}, "mgf2": {"n": {"constant": 1.38}}}
    rows, prev, z = [], None, 0.0
    for r, t, g, d in LENS:
        if r == "stop":
            rows.append({"screen": {"polygon": {"blades": blades, "radius": stop_radius, "rot_deg": rot}}, "t": t, "d": d})
        else:
            name = "air"
            if g:
                name = "g%d_%d" % (round(g[0] * 1000), round(g[1] * 10))
                media[name] = {"n": {"glass": {"nd": g[0], "vd": g[1]}}}
            row = {"r": r, "t": t, "d": d, "n": name}
            if coated and (g is None or prev is None):
                row["films"] = [["mgf2", MGF2]]
            rows.append(row)
            prev = g
        z += t
    zs = z + image_distance(focus)
    grey = lambda v: {"lambert": {"constant": v}}
    y0 = -1500.0
    el = [{"stack": {"z0": 0.0, "medium": "air", "mount": 40.0, "rows": rows}}]
    lamp = [-900.0, 600.0, -5500.0]
    if world:
        el += [
            {"quad": {"o": [-9000, y0, -200], "u": [18000, 0, 0], "v": [0, 0, -9000], "material": grey(0.25)}},
            {"quad": {"o": [-9000, y0, -8500], "u": [18000, 0, 0], "v": [0, 9000, 0], "material": grey(0.35)}},
            # lamp post, two blocks and a sphere: ordinary diffuse matter
            {"box": {"min": [-930, y0, -5530], "max": [-870, 500, -5470], "material": grey(0.2)}},
            {"box": {"min": [500, y0, -6900], "max": [1300, 300, -6100], "material": {"lambert": {"table": [[450, 0.08], [560, 0.2], [610, 0.6]]}}}},
            {"box": {"min": [-2600, y0, -7600], "max": [-1700, -300, -6700], "material": {"lambert": {"table": [[460, 0.55], [520, 0.3], [600, 0.12]]}}}},
            {"sphere": {"c": [150, y0 + 350, -5000], "r": 350, "inside": "air", "outside": "air", "material": grey(0.6)}},
        ]
    return {
        "media": media, "ambient": "air", "elements": el,
        "lights": [{"position": lamp, "candela": 1000.0, "spectrum": {"blackbody": 5500.0}, "radius": 2.0}],
        "sensor": {"z": zs, "width": 36.0, "height": 24.0, "nx": 1080, "ny": 720, "medium": "air"},
        "aim": {"front_z": -0.01, "front_radius": 12.6, "back_z": z, "back_radius": 10.0},
    }


here = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    for name, a in {
        "lens_uncoated": dict(coated=False, stop_radius=3.0),
        "lens_coated": dict(coated=True, stop_radius=3.0),
        "lens_coated_wide": dict(coated=True, stop_radius=6.2),
    }.items():
        with open(os.path.join(here, name + ".json"), "w") as f:
            json.dump(scene(**a), f, indent=1)
    print("back focal distance, object at infinity: %.3f mm" % image_distance(1e12))
