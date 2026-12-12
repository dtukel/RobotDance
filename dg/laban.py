"""Computable Laban descriptors (Body, Space, Effort, Shape) for a human dancer (AIST++ COCO-17 keypoints) and for the
RV-7FL (joint angles), so that the same movement qualities can be compared between the dancer and the robot.

The quantities follow the usual computational reading of Laban Movement Analysis (as in Larboulette & Gibet 2015):
  Body    which parts carry the movement: share of the kinetic energy
            dancer: legs + pelvis travel / arms / head + trunk;   robot: J1 (base, travel) / J2-J3 (arm) / J4-J6 (wrist)
  Space   kinesphere = volume swept by the extremities around the body centre in 2 s windows (convex hull) [m^3],
          reach = mean distance of the extremities from the body centre [m],
          general space = how far the dancer travels on the floor (std of the pelvis xy) / the robot's J1 sweep
  Effort  Weight = mean over 1 s windows of the maximum kinetic energy of the extremities (strong / light),
          Time   = mean |acceleration| (sudden / sustained),
          Flow   = mean |jerk| (free / bound),
          Space  = directness of the extremity paths in 1 s windows (direct / indirect, 1 = straight)
  Shape   rising / sinking = std of the extremity height, spreading / enclosing = std of the horizontal extremity
          distance from the body centre
Extremities: dancer wrists + head (nose), body centre = mid-hip; robot flange, body centre = the J2 axis (base + 0.4 m).
Units differ between dancer and robot; compare them through correlations or z-scores, not absolute values.
"""
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial import ConvexHull, QhullError

from . import robot

FS = 30.0
NAMES = ["body_travel", "body_arm", "body_head", "space_kinesphere", "space_reach", "space_general",
         "effort_weight", "effort_time", "effort_flow", "effort_space", "shape_vertical", "shape_spread"]
GROUPS = {"Body": NAMES[0:3], "Space": NAMES[3:6], "Effort": NAMES[6:10], "Shape": NAMES[10:12]}


def _lp(x, fc=6.0, fs=FS):
    if len(x) < 20:
        return x
    b, a = butter(2, fc / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def _hull(p):
    try:
        return ConvexHull(p).volume
    except (QhullError, ValueError):
        return 0.0


def _effort_space(P, fs=FS, win=1.0):
    """P (T, n, 3) extremity paths -> directness |end - start| / path length, mean over 1 s windows and extremities"""
    k = int(win * fs)
    out = []
    for s in range(0, len(P) - k, k // 2):
        seg = P[s:s + k]
        path = np.linalg.norm(np.diff(seg, axis=0), axis=-1).sum(0)
        disp = np.linalg.norm(seg[-1] - seg[0], axis=-1)
        ok = path > 1e-3
        if ok.any():
            out.append(np.mean(disp[ok] / path[ok]))
    return float(np.mean(out)) if out else float("nan")


def _common(E, C, fs=FS):
    """E (T, n, 3) extremities, C (T, 3) body centre -> Space / Effort / Shape descriptors"""
    dt = 1.0 / fs
    R = E - C[:, None]
    v = np.gradient(E, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    ke = (v ** 2).sum(-1).sum(-1)                         # kinetic energy of the extremities (unit masses)
    k1, k2 = int(fs), int(2 * fs)
    weight = np.mean([ke[s:s + k1].max() for s in range(0, max(1, len(ke) - k1), k1 // 2)])
    kin = [_hull(R[s:s + k2].reshape(-1, 3)) for s in range(0, max(1, len(R) - k2), k1)]
    hor = np.linalg.norm(R[..., :2], axis=-1)
    return dict(space_kinesphere=float(np.mean(kin)), space_reach=float(np.linalg.norm(R, axis=-1).mean()),
                effort_weight=float(weight), effort_time=float(np.linalg.norm(a, axis=-1).mean()),
                effort_flow=float(np.linalg.norm(j, axis=-1).mean()), effort_space=_effort_space(E, fs),
                shape_vertical=float(E[..., 2].std(0).mean()), shape_spread=float(hor.std(0).mean()))


def dancer(K, fs_in=60.0):
    """AIST++ keypoints (T, 17, 3) [m], z up, 60 fps -> descriptor dict"""
    K = np.asarray(K, float)[::int(round(fs_in / FS))]
    K = _lp(K.reshape(len(K), -1)).reshape(K.shape)
    pel = 0.5 * (K[:, 11] + K[:, 12])
    v = np.gradient(K, 1 / FS, axis=0)
    e = (v ** 2).sum(-1)
    legs, arms, head = e[:, [11, 12, 13, 14, 15, 16]].sum(1), e[:, 7:11].sum(1), e[:, [0, 5, 6]].sum(1)
    tot = max((legs + arms + head).sum(), 1e-9)
    d = _common(K[:, [9, 10, 0]], pel)
    d.update(body_travel=float(legs.sum() / tot), body_arm=float(arms.sum() / tot), body_head=float(head.sum() / tot),
             space_general=float(np.sqrt(pel[:, :2].var(0).sum())))
    return d


def robot_desc(q):
    """RV-7FL joints (T, 6) [deg], 30 fps -> descriptor dict"""
    q = np.asarray(q, float)
    F = robot.flange_xyz(q)
    C = np.zeros_like(F)
    C[:, 2] = 0.4
    w = np.radians(np.gradient(q, 1 / FS, axis=0)) ** 2
    tot = max(w.sum(), 1e-9)
    d = _common(F[:, None], C)
    d.update(body_travel=float(w[:, 0].sum() / tot), body_arm=float(w[:, 1:3].sum() / tot),
             body_head=float(w[:, 3:].sum() / tot), space_general=float(q[:, 0].std()))
    return d


def vec(d):
    return np.array([d[k] for k in NAMES], float)
