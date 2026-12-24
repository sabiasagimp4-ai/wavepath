#!/usr/bin/env python3
"""Writes the glass scenes, photographed through the coated double Gauss.

MEASURED (source)
  N-SF11, N-BK7        Sellmeier coefficients, Schott catalogue
  water                Cauchy form used for the tear film in make_eye.py
  camera               make_lens.py
ASSUMED
  everything about the arrangement; the dye in the water; smoke of 100 nm
  radius spheres, 5e4 per mm^3; the soap film: water, 380 nm, equally thick all round.
"""
import json, math, os
import make_lens

SF11 = {"n": {"sellmeier": [[1.73759695, 0.313747346, 1.89878101], [0.013188707, 0.0623068142, 155.23629]]}}
BK7 = {"n": {"sellmeier": [[1.03961212, 0.231792344, 1.01046945], [0.00600069867, 0.0200179144, 103.560653]]}}
WATER = {"n": {"cauchy": [1.3243, 3095.0]}}


def camera(focus, stop, center=(0, 0), res=(900, 600), before="air"):
    s = make_lens.scene(True, stop, focus=focus, world=False)
    st = s["elements"][0]["stack"]
    st["medium"] = before
    for r in st["rows"]:
        if r.get("n") == "air":
            r["n"] = "clean"
    s["media"]["clean"] = {"n": {"constant": 1.0}}
    s["sensor"].update(medium="clean", center=list(center), nx=res[0], ny=res[1])
    s["lights"] = []
    return s


def grey(v):
    return {"lambert": {"constant": v}}


def prism_beam():
    s = camera(600.0, 4.0)
    s["media"]["air"]["particles"] = {"radius_nm": 100, "index": {"constant": 1.5}, "per_mm3": 5e4}
    s["media"]["sf11"] = SF11
    a = math.radians(33.2)  # least deviation in the green for a 60 degree prism
    px, py, z = -70.0, 35.0, -600.0
    h = 60 * math.sqrt(3) / 2
    tri = [[px, py + 2 * h / 3, z - 40], [px + 30, py - h / 3, z - 40], [px - 30, py - h / 3, z - 40]]
    y = py + 2 * h / 3 - h / 2
    d, o = (math.cos(a), math.sin(a)), (math.cos(a), -math.sin(a))
    on = lambda t: [px - 15 + d[0] * t, y + d[1] * t, z]
    hole, lamp = on(-140), on(-900)
    s["elements"] += [
        {"prism": {"a": tri[0], "b": tri[1], "c": tri[2], "e": [0, 0, 80], "inside": "sf11", "outside": "air"}},
        # lamp box: a black tube, closed behind, with a 1 mm radius hole in front
        {"tube": {"c": on(-930), "axis": [d[0] * 790, d[1] * 790, 0], "r": 12.0, "inside": "air", "outside": "air", "material": "absorber"}},
        {"disc": {"c": on(-930), "n": [d[0], d[1], 0], "r1": 12.0, "above": "air", "below": "air", "material": "absorber"}},
        {"disc": {"c": hole, "n": [d[0], d[1], 0], "r0": 1.0, "r1": 12.0, "above": "air", "below": "air", "material": "absorber"}},
        # a grey card that catches the spectrum
        {"quad": {"o": [95, -125, -690], "u": [170, 0, 0], "v": [0, 0, 180], "material": grey(0.2)}},
        {"quad": {"o": [-900, -600, -900], "u": [1800, 0, 0], "v": [0, 1200, 0], "material": grey(0.3)}},
        # a window beside the camera, mirrored by the front face of the prism
        {"quad": {"o": [-240, 42, 20], "u": [190, 0, 0], "v": [0, 130, 0], "material": {"emitter": [{"blackbody": 5500.0}, 10.0]}}},
        {"sphere": {"c": [0, 0, -300], "r": 2500, "inside": "air", "outside": "air", "material": "absorber"}},
    ]
    s["lights"] = [{"position": lamp, "candela": 2e5, "spectrum": {"blackbody": 5500.0}, "radius": 0.0, "through": [hole, 1.05]}]
    s["aim"]["front_radius"] = 11.0
    return s


def drop(lamp=0.0):
    """A thin white beam through a hole in the wall meets one water drop.
    `lamp`: radius of the lamp, 1100 mm from the drop."""
    s = camera(1000.0, 4.0)
    s["media"]["water"] = WATER
    wall, z, r = -1000.0, -800.0, 0.25
    s["elements"] += [
        {"sphere": {"c": [0, 0, z], "r": r, "inside": "water", "outside": "air", "material": {"interface": []}}},
        # what passes the drop is caught by a black disc before the camera
        {"disc": {"c": [0, 0, z + 20], "n": [0, 0, 1], "r1": 6.0, "above": "air", "below": "air", "material": "absorber"}},
        {"disc": {"c": [0, 0, wall], "n": [0, 0, 1], "r0": 2.0, "r1": 900.0, "above": "air", "below": "air", "material": grey(0.8)}},
        {"sphere": {"c": [0, 0, -400], "r": 2500, "inside": "air", "outside": "air", "material": "absorber"}},
    ]
    s["lights"] = [{"position": [0, 0, -1900], "candela": 1e6, "spectrum": {"blackbody": 5500.0}, "radius": lamp, "through": [[0, 0, z], r]}]
    s["aim"]["front_radius"] = 11.0
    return s


def table():
    s = camera(690.0, 3.0, center=(0, 7.0))
    s["media"].update(bk7=BK7, sf11=SF11, water=WATER, soap=WATER)
    s["media"]["dyed"] = {**WATER, "kappa": [[400, 6e-7], [470, 1e-7], [520, 5e-7], [580, 3.0e-6], [640, 4.5e-6], [730, 5e-6]]}
    T = -165.0
    ph = 62 * math.sqrt(3) / 2
    ifc = {"interface": []}
    gx, gz, ro, ri = 25.0, -640.0, 33.0, 30.0
    yb, yw, yt = T + 0.05, T + 62.0, T + 105.0
    up = [0, 1, 0]
    s["elements"] += [
        {"quad": {"o": [-700, T, -1150], "u": [1400, 0, 0], "v": [0, 0, 900], "material": grey(0.62)}},
        {"quad": {"o": [-900, T - 100, -1150], "u": [1800, 0, 0], "v": [0, 1200, 0], "material": {"lambert": {"table": [[430, 0.16], [500, 0.2], [600, 0.3], [700, 0.34]]}}}},
        # lamp and window
        {"sphere": {"c": [-290, 235, -930], "r": 32, "inside": "air", "outside": "air", "material": {"emitter": [{"blackbody": 4000.0}, 2.0e5]}}},
        {"quad": {"o": [420, -100, -900], "u": [0, 0, 420], "v": [0, 420, 0], "material": {"emitter": [{"blackbody": 7500.0}, 700.0]}}},
        # solid ball
        {"sphere": {"c": [-88, T + 40.02, -680], "r": 40, "inside": "bk7", "outside": "air", "material": ifc}},
        # tumbler, a third full of dyed water, with a stick in it
        {"tube": {"c": [gx, yb, gz], "axis": [0, yt - yb, 0], "r": ro, "inside": "bk7", "outside": "air", "material": ifc}},
        {"disc": {"c": [gx, yb, gz], "n": up, "r1": ro, "above": "bk7", "below": "air", "material": ifc}},
        {"disc": {"c": [gx, yt, gz], "n": up, "r0": ri, "r1": ro, "above": "air", "below": "bk7", "material": ifc}},
        {"tube": {"c": [gx, yw, gz], "axis": [0, yt - yw, 0], "r": ri, "inside": "air", "outside": "bk7", "material": ifc}},
        {"tube": {"c": [gx, T + 8, gz], "axis": [0, yw - T - 8, 0], "r": ri, "inside": "dyed", "outside": "bk7", "material": ifc}},
        {"disc": {"c": [gx, T + 8, gz], "n": up, "r1": ri, "above": "dyed", "below": "bk7", "material": ifc}},
        {"disc": {"c": [gx, yw, gz], "n": up, "r1": ri, "above": "air", "below": "dyed", "material": ifc}},
        {"tube": {"c": [gx - 19, T + 11, gz + 4], "axis": [44, 135, -8], "r": 2.6, "inside": "air", "outside": "air", "material": {"lambert": {"table": [[560, 0.06], [610, 0.7]]}}}},
        # prism lying on a face
        {"prism": {"a": [105, T + 0.02, -560], "b": [167, T + 0.02, -585], "c": [136, T + 0.02 + ph, -572.5], "e": [-36, 0, -89], "inside": "sf11", "outside": "air"}},
        # soap bubble
        {"sphere": {"c": [120, T + 125, -760], "r": 42, "inside": "air", "outside": "air", "material": {"interface": [["soap", 380.0]]}}},
        {"sphere": {"c": [0, 0, -400], "r": 4000, "inside": "air", "outside": "air", "material": "absorber"}},
    ]
    return s


here = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    for name, s in {"glass_prism": prism_beam(), "glass_table": table(), "drop_rainbow": drop(),
                    # as wide as the sun looks: 0.53 degrees
                    "drop_rainbow_sun": drop(5.09)}.items():
        with open(os.path.join(here, name + ".json"), "w") as f:
            json.dump(s, f, indent=1)
