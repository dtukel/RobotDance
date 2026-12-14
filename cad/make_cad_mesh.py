"""Optional: the real RV-7FL shapes in the viewer, built LOCALLY from Mitsubishi's CAD data that you download yourself.

The Mitsubishi CAD data are not part of this repository and must not be redistributed. To use them:
  1. Download the RV-7FL 3-D CAD data (STEP) from Mitsubishi Electric (FA product site, or the RT ToolBox3 package:
     "3D CAD/F Series/rv-7fl_rev_B_step.zip") and unzip it into cad/local/, so that this file exists:
        cad/local/rv-7fl_rev_B_step/rv-7fl_so-assy_gaikei_asm.stp
  2. pip install cadquery-ocp
  3. py -3.12 cad/make_cad_mesh.py
This writes cad/local/rv7fl_mesh.js (ignored by git); the viewer then shows it instead of web/rv7fl_simple_mesh.js.
"""
import json
import sys
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_ChildIterator, TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dg import robot  # noqa: E402

SRC = HERE / "local" / "rv-7fl_rev_B_step" / "rv-7fl_so-assy_gaikei_asm.stp"
OUT = HERE / "local" / "rv7fl_mesh.js"
PARTS = ("RV-7F_BASE_01", "RV-7F_SHOLDER_02", "RV_7FL_NO1ARM_03", "RV-7F_ELBOW_04", "RV_7FL_NO2ARM_05", "RV-4F_WRIST_06")
LINK = (-1, 0, 1, 2, 3, 4)                                    # joint whose output frame carries the part
Q0 = np.radians([0, 0, 90, 0, 0, 0])                          # posture of the STEP assembly
C_TO_R = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])   # robot = C_TO_R @ cad
COLOR = [[0.93, 0.93, 0.91]] * 5 + [[0.30, 0.30, 0.32]]
CELL = 0.008                                                  # [m] vertex clustering (smaller file, faster viewer)


def rot(ax, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if ax[2] == 1 else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def link_T(q):
    R, p, out = np.eye(3), np.zeros(3), []
    for (off, ax), qi in zip(robot.CHAIN["joints"], q):
        p = p + R @ np.asarray(off, float)
        R = R @ rot(ax, qi)
        out.append((R, p))
    return out


def name(lab):
    a = TDataStd_Name()
    return a.Get().ToExtString() if lab.FindAttribute(TDataStd_Name.GetID_s(), a) else "?"


def mesh(shape):
    BRepMesh_IncrementalMesh(shape, 1.0, False, 0.5, True)    # 1 mm chord (model in mm)
    V, F, off = [], [], 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face(ex.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is not None:
            T = loc.Transformation()
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(T)
                V.append((p.X(), p.Y(), p.Z()))
            rev = f.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                F.append((off + a - 1, off + c - 1, off + b - 1) if rev else (off + a - 1, off + b - 1, off + c - 1))
            off += tri.NbNodes()
        ex.Next()
    return np.array(V) / 1000.0, np.array(F, dtype=np.int64)


def decimate(V, F):
    key = np.round(V / CELL).astype(np.int64)
    _, rep, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    sums = np.zeros((len(rep), 3))
    np.add.at(sums, inv, V)
    Vc = sums / np.bincount(inv, minlength=len(rep))[:, None]
    Fc = inv[F]
    ok = (Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])
    Fc = Fc[ok]
    _, first = np.unique(np.sort(Fc, 1), axis=0, return_index=True)
    return Vc, Fc[np.sort(first)]


def main():
    if not SRC.exists():
        sys.exit(f"STEP file not found: {SRC}\nSee the instructions at the top of this script.")
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    r = STEPCAFControl_Reader()
    r.SetNameMode(True)
    assert r.ReadFile(str(SRC)) == 1
    r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    labels, it = [], TDF_ChildIterator(st.Label(), False)
    while it.More():
        labels.append(it.Value())
        it.Next()
    asm = [lab for lab in labels if st.IsAssembly_s(lab)]
    asm = [lab for lab in asm if name(lab).endswith("GAIKEI_ASM")] or asm
    shapes, it = {}, TDF_ChildIterator(asm[0], False)
    while it.More():
        c = it.Value()
        if st.IsComponent_s(c):
            ref = TDF_Label()
            st.GetReferredShape_s(c, ref)
            shapes[name(ref)] = st.GetShape_s(c)
        it.Next()
    T0 = link_T(Q0)
    parts = []
    for nm, li, col in zip(PARTS, LINK, COLOR):
        V, F = mesh(shapes[nm])
        V = V @ C_TO_R.T
        if li >= 0:                                           # in the link frame at the assembly posture
            R, p = T0[li]
            V = (V - p) @ R
        V, F = decimate(V, F)
        parts.append(dict(link=li, color=col, V=np.round(V, 4).ravel().tolist(), F=F.ravel().astype(int).tolist()))
        print(f"{nm:20s} {len(F):6d} triangles")
    OUT.write_text("// RV-7FL shapes from Mitsubishi's CAD data. LOCAL ONLY, not for redistribution.\n"
                   "var RVMESH=" + json.dumps(parts, separators=(",", ":")) + ";", encoding="utf8")
    print("written", OUT)


if __name__ == "__main__":
    main()
