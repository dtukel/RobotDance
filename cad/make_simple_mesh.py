"""Simplified RV-7FL-like shapes for the viewer, built only from the kinematic dimensions of dg/robot.py (cylinders and
boxes, no Mitsubishi CAD data) -> web/rv7fl_simple_mesh.js. Free to share under the repository license.

    py -3.12 cad/make_simple_mesh.py

Format as the CAD export (cad/make_cad_mesh.py): one part per link, vertices in the frame after the joint rotation
(link -1 = base), so the viewer moves both in the same way.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "web" / "rv7fl_simple_mesh.js"
LIGHT, DARK = [0.93, 0.93, 0.91], [0.30, 0.30, 0.32]


def cylinder(c, axis, r, h0, h1, n=24):
    """closed cylinder around `axis` ("x", "y", "z") through point c, from h0 to h1 along the axis"""
    a = "xyz".index(axis)
    u, v = [i for i in range(3) if i != a]
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = []
    for h in (h0, h1):
        for k in range(n):
            p = np.array(c, float)
            p[a] += h
            p[u] += r * np.cos(t[k])
            p[v] += r * np.sin(t[k])
            V.append(p)
    c0, c1 = np.array(c, float), np.array(c, float)
    c0[a] += h0
    c1[a] += h1
    V += [c0, c1]
    F = []
    for k in range(n):
        k1 = (k + 1) % n
        F += [(k, k1, n + k1), (k, n + k1, n + k), (2 * n, k1, k), (2 * n + 1, n + k, n + k1)]
    return np.array(V), np.array(F)


def box(x0, x1, y0, y1, z0, z1):
    V = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    Q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    F = [t for a, b, c, d in Q for t in ((a, b, c), (a, c, d))]
    return V, np.array(F)


def join(*prims):
    V, F, off = [], [], 0
    for v, f in prims:
        V.append(v)
        F.append(f + off)
        off += len(v)
    return np.vstack(V), np.vstack(F)


PARTS = [  # (link, colour, primitives) - dimensions [m] from dg/robot.py: C1 0.400, C2 0.435, C3 0.470, C4 0.085, A2 -0.050
    (-1, LIGHT, [cylinder((0, 0, 0), "z", 0.15, 0.0, 0.03), box(-0.20, 0.12, -0.13, 0.13, 0.0, 0.225)]),
    (0, LIGHT, [cylinder((0, 0, 0), "z", 0.115, 0.225, 0.36), cylinder((0, 0, 0.40), "y", 0.10, -0.13, 0.14)]),
    (1, LIGHT, [box(-0.06, 0.06, -0.08, 0.08, 0.0, 0.435), cylinder((0, 0, 0), "y", 0.095, -0.10, 0.10),
                cylinder((0, 0, 0.435), "y", 0.08, -0.10, 0.10)]),
    (2, LIGHT, [cylinder((0, 0, 0), "y", 0.085, -0.075, 0.075), box(-0.10, 0.07, -0.07, 0.07, 0.0, 0.10)]),
    (3, LIGHT, [cylinder((0.005, 0, 0), "z", 0.06, -0.37, -0.05), box(-0.05, 0.065, -0.06, 0.06, -0.06, 0.0)]),
    (4, DARK, [cylinder((0, 0, 0), "y", 0.045, -0.035, 0.035), cylinder((0, 0, 0), "z", 0.04, 0.0, 0.075)]),
    (5, DARK, [cylinder((0, 0, 0), "z", 0.032, 0.075, 0.085)]),
]
parts = []
for link, col, prims in PARTS:
    V, F = join(*prims)
    parts.append(dict(link=link, color=col, V=np.round(V, 4).ravel().tolist(), F=F.ravel().astype(int).tolist()))
OUT.write_text("// Simplified RV-7FL-like shapes made from the kinematic dimensions (not Mitsubishi CAD data).\n"
               "var RVMESH=" + json.dumps(parts, separators=(",", ":")) + ";", encoding="utf8")
print("written", OUT, sum(len(p["F"]) // 3 for p in parts), "triangles")
