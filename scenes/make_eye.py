#!/usr/bin/env python3
"""Writes the eye scenes.  Lengths in mm unless a name says otherwise.

MEASURED (source)
  surfaces, conics, spacings  Escudero-Sanz & Navarro 1999, tables 1-2
  indices at 458/543/589/633  same, table 2; cubic-in-1/lambda^2 shape through them
  lashes: number, length      Wikipedia "Eyelash" (90-160 upper, 7-8 mm; 75-80 lower, 5-6 mm)
  lash diameter 71.7 um       same page
  hair index 1.55             Marschner et al. 2003
  lipid layer 60 nm           PubMed 28728282;  tear film 3.3 um: PubMed 12766052
  large lens particles        volume fraction 6e-6, diameter 1.4 um:
                              van den Berg & Spekreijse 1999 and a paper citing it
  fibre-cell spacing          about 10 um at the equator
ASSUMED (no source found; change them and the picture changes)
  lash angles and splay, hair absorption, particle index 1.46 in a 1.42 host,
  membrane 15 nm of index 1.50 stacked over 40 um, tear thickness ripple
  100 nm rms over 1 mm, meniscus radius 0.3 mm, shape of the pupil margin.
"""
import json, math, os
import random

GAP = 0.002  # thin bodies need a place of their own along the ray
LINES = [458.0, 543.0, 589.3, 632.8]
NAV = {  # Escudero-Sanz & Navarro 1999
    "cornea": [1.3828, 1.3777, 1.376, 1.3747],
    "aqueous": [1.3445, 1.3391, 1.3374, 1.336],
    "lens": [1.4292, 1.4222, 1.42, 1.4183],
    "vitreous": [1.3428, 1.3377, 1.336, 1.3347],
}


def cauchy(ns):
    """Least squares n = a + b / lambda^2 + c / lambda^4 through the table."""
    q = [1e5 / l**2 for l in LINES]
    A = [[sum(x ** (i + j) for x in q) for j in range(3)] for i in range(3)]
    b = [sum(n * x**i for n, x in zip(ns, q)) for i in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            f = A[j][i] / A[i][i]
            A[j] = [u - f * v for u, v in zip(A[j], A[i])]
            b[j] -= f * b[i]
    x = [0.0] * 3
    for i in (2, 1, 0):
        x[i] = (b[i] - sum(A[i][j] * x[j] for j in range(i + 1, 3))) / A[i][i]
    return [x[0], x[1] * 1e5, x[2] * 1e10]


def scene(lashes=True, lids=(4.0, -5.0), pupil=3.0, scatter=True, cells=True, tears=True, spectrum=None, angle=0.0):
    media = {k: {"n": {"cauchy": cauchy(v)}} for k, v in NAV.items()}
    media["air"] = {"n": {"constant": 1.0}}
    # The tear film is optically an outermost skin of the cornea.
    media["tear"] = {"n": {"cauchy": [1.3243, 3095.0]}}
    media["lipid"] = {"n": {"constant": 1.477}}
    media["protein"] = {"n": {"cauchy": [1.4474, 4400.0]}}
    media["membrane"] = {"n": {"constant": 1.50}}
    media["hair"] = {"n": {"constant": 1.55}, "kappa": [[400, 3.5e-3], [550, 2.0e-3], [700, 1.2e-3]]}
    rng = random.Random(11)
    margin = [[k, rng.gauss(0, 0.012 / k), rng.uniform(0, 2 * math.pi)] for k in range(2, 26)]
    front = {"r": 7.72, "k": -0.26}
    rows = []
    if lids:
        rows.append({**front, "d": 15.0, "t": GAP, "screen": {"lids": {"upper": [lids[0], 30.0], "lower": [lids[1], 45.0], "meniscus": 0.3, "liquid": "tear"}}})
    if tears:
        rows.append({**front, "d": 15.0, "t": GAP, "screen": {"ripple": {"rms_nm": 100, "corr": 1.0, "liquid": "tear", "seed": 5}}})
    rows += [
        {**front, "d": 13.0, "t": 0.55, "n": "cornea", "films": [["lipid", 60.0], ["tear", 3300.0]] if tears else []},
        {"r": 6.50, "d": 12.8, "t": 3.05 - GAP, "n": "aqueous"},
        {"d": 12.0, "t": GAP, "screen": {"pupil": {"radius": pupil, "harmonics": margin}}},
        {"r": 10.20, "k": -3.1316, "d": 12.0, "t": 0.1, "n": "lens"},
    ]
    inside = 4.0 - 0.1
    if cells:
        # Superficial fibre cells: 10 um at the equator (r = 4.5 mm).
        # The 40 um stack is crossed in four 10 um steps, because light spreads
        # from cell to cell inside it.
        for i in range(4):
            rows.append({"r": 10.20, "k": -3.1316, "d": 12.0, "t": 0.010 if i < 3 else 0.87, "screen": {"radial_cells": {
                "rows": round(2 * math.pi * 4.5 / 0.010), "wall_nm": 15, "depth_um": 10, "jitter": 0.1, "membrane": "membrane", "r0": 0.7, "seed": 6}}})
        inside -= 0.9
    if scatter:
        per_mm3 = 6e-6 / (4 / 3 * math.pi * 0.7e-3**3)
        for s in range(3):
            rows.append({"r": [30.0, 0.0, -12.0][s], "d": 12.0, "t": inside / 3, "screen": {"spheres": {
                "radius_nm": 700, "index": "protein", "per_mm2": per_mm3 * 4.0 / 3, "seed": 21 + s}}})
    else:
        rows[-1]["t"] += inside
    rows.append({"r": -6.0, "k": -1.0, "d": 12.0, "t": 16.3203, "n": "vitreous"})
    el = [{"stack": {"z0": -GAP * ((1 if lids else 0) + (1 if tears else 0)), "medium": "air", "rows": rows}}]
    if lashes:
        common = {"globe": 12.0, "diameter_um": [71.7, 8], "medium": "hair", "spread_deg": 7.0, "splay": 3.0, "half_width": 5.0}
        # Lid margins stand about 2 mm in front of the corneal surface.  Only the
        # hairs rooted within 5 mm of the pupil axis are built (28 mm of lid carry
        # the full count); light from the others would need > 10 degrees to enter.
        el.append({"eyelashes": {**common, "count": round(125 * 10 / 28), "y0": lids[0], "rc": 30.0, "z0": -1.2, "length": [7.5, 0.8],
                                 "root_deg": -28.0, "tip_deg": 35.0, "side": 1.0, "slices": 4, "seed": 31}})
        el.append({"eyelashes": {**common, "count": round(78 * 10 / 28), "y0": lids[1], "rc": 45.0, "z0": -1.2, "length": [5.5, 0.6],
                                 "root_deg": -5.0, "tip_deg": 40.0, "side": -1.0, "slices": 3, "seed": 32}})
    d = 1e5
    # Field +-5 degrees; one degree is 0.29 mm on this retina.
    half = 1.46
    return {
        "media": media, "ambient": "air", "elements": el,
        "lights": [{"position": [0.0, 0.0, -d], "candela": 1e5, "spectrum": spectrum or {"blackbody": 5500.0}, "radius": 0.0}],
        "sensor": {"z": 0.55 + 3.05 + 4.0 + 16.3203, "width": 2 * half, "height": 2 * half, "nx": 800, "ny": 800, "medium": "vitreous"},
        "aim": {"front_z": -12.0, "front_radius": 6.0, "back_z": 7.6, "back_radius": 5.5},
    }


here = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    squint = (1.6, -1.9)
    bare = dict(lashes=False, lids=None, scatter=False, cells=False, tears=False)
    for name, a in {
        "eye_open": {},
        "eye_squint": dict(lids=squint),
        "eye_1_pupil_only": bare,
        "eye_2_lens": {**bare, "scatter": True, "cells": True},
        "eye_3_no_lashes": dict(lashes=False, lids=squint),
    }.items():
        with open(os.path.join(here, name + ".json"), "w") as f:
            json.dump(scene(**a), f, indent=1)
