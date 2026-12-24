#!/usr/bin/env python3
"""Radial glare of an eye image against the CIE disability-glare equation.

Nothing in the scenes was fitted to this curve; it is a check from outside.
Usage: glare_profile.py out/eye_open.wave.wp [...]
"""
import array, math, struct, sys

MM_PER_DEG = 16.7 * math.pi / 180  # posterior nodal distance of the model eye
FLUX = 0.291 * math.pi * 6.0**2 * 10.0  # lux mm^2 reaching the retina: scene is lit with 10 lux


def cie(t, age=25.0, p=0.5):  # CIE 146:2002 general equation, sr^-1
    return 10 / t**3 + (5 / t**2 + 0.1 * p / t) * (1 + (age / 62.5) ** 4) + 0.0025 * p


def load(path):
    b = open(path, "rb").read()
    assert b[:8] == b"WPIMG001"
    w, h = struct.unpack("<II", b[8:16])
    a = array.array("f", b[16:])
    return w, h, a[1::6]


edges = [0.3, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
print("%-28s" % "deg" + "".join("%9.2f" % ((a + b) / 2) for a, b in zip(edges, edges[1:])))
print("%-28s" % "CIE, age 25" + "".join("%9.3f" % cie((a + b) / 2) for a, b in zip(edges, edges[1:])))
for f in sys.argv[1:]:
    w, h, y = load(f)
    s = [[0.0, 0] for _ in edges[1:]]
    px = 2 * 1.46 / w / MM_PER_DEG
    for j in range(h):
        for i in range(w):
            t = math.hypot(i - w / 2 + 0.5, j - h / 2 + 0.5) * px
            for k in range(len(s)):
                if edges[k] <= t < edges[k + 1]:
                    s[k][0] += y[j * w + i]
                    s[k][1] += 1
                    break
    print("%-28s" % f.split("/")[-1] + "".join("%9.3f" % (a / n * (180 / math.pi * MM_PER_DEG) ** 2 / FLUX) for a, n in s))
