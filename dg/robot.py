"""Mitsubishi RV-7FL: limits, vectorised forward kinematics and the limit filter for generated motion.

Joint convention as dancesim.robot.RV7FL (q = 0 arm vertical; (0, 0, 90, 0, 90, 0) forearm horizontal, flange down).
Speed / acceleration limits = those of the paper (Table 3, dancesim.controller.DEFAULT), the "paperv" setting.
"""
import numpy as np

Q_MECH = np.array([(-240, 240), (-110, 130), (0, 162), (-200, 200), (-120, 120), (-360, 360)], float)   # [deg]
MARGIN = 2.0                                                    # [deg] inside the mechanical range
V_MAX = np.degrees([1.5, 1.5, 2.0, 2.5, 2.5, 2.5])              # [deg/s]  paper v_max
A_MAX = np.degrees([15.0, 15.0, 20.0, 30.0, 30.0, 30.0])        # [deg/s^2] paper a_max
V_CAT = np.array([288, 321, 360, 337, 450, 720], float)          # catalogue speeds [deg/s]
Z_MIN = 0.15                                                    # [m] flange above the base plane
C1, C2, C3, C4, A2 = 0.400, 0.435, 0.470, 0.085, -0.050
CHAIN = {"joints": [[[0, 0, 0], [0, 0, 1]], [[0, 0, C1], [0, 1, 0]], [[0, 0, C2], [0, 1, 0]],
                    [[A2, 0, C3], [0, 0, 1]], [[0, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, 0, 1]]], "tool": [0, 0, C4]}


def flange_xyz(q):
    """q (..., 6) [deg] -> flange position (..., 3) [m] (closed-form OPW, as RV7FL.fk_opw)"""
    t = np.radians(q)
    t1, t2, t3, t4, t5 = t[..., 0], t[..., 1], t[..., 2], t[..., 3], t[..., 4]
    b = t2 + t3
    r = C2 * np.sin(t2) + A2 * np.cos(b) + C3 * np.sin(b)
    z = C1 + C2 * np.cos(t2) - A2 * np.sin(b) + C3 * np.cos(b)
    ex = np.cos(b) * np.cos(t4) * np.sin(t5) + np.sin(b) * np.cos(t5)        # tool axis in the arm frame
    ey = np.sin(t4) * np.sin(t5)
    ez = -np.sin(b) * np.cos(t4) * np.sin(t5) + np.cos(b) * np.cos(t5)
    rx, ry = r + C4 * ex, C4 * ey
    return np.stack([rx * np.cos(t1) - ry * np.sin(t1), rx * np.sin(t1) + ry * np.cos(t1), z + C4 * ez], -1)


def wrist_centre_rz(j2, j3):
    """wrist centre (radius, height) in the arm plane [m] for J2, J3 [deg] (arrays)"""
    a2, b = np.radians(j2), np.radians(j2 + j3)
    return np.stack([C2 * np.sin(a2) + A2 * np.cos(b) + C3 * np.sin(b),
                     C1 + C2 * np.cos(a2) - A2 * np.sin(b) + C3 * np.cos(b)], -1)


def track(r, dt, V, A, x0=None):
    """speed- and acceleration-limited tracking of the references r (T, n) (time-optimal braking law)"""
    T, n = r.shape
    x = r[0].copy() if x0 is None else np.asarray(x0, float).copy()
    v = np.zeros(n)
    rd = np.gradient(r, dt, axis=0)
    y = np.empty_like(r)
    for k in range(T):
        e = r[k] - x
        # time-optimal braking far from the reference; near it a linear approach (time constant 2 dt), so the
        # discrete tracker settles instead of chattering around the reference (bang-bang at 30 Hz: 1-3 deg)
        vd = np.clip(rd[k] + np.sign(e) * np.minimum(np.sqrt(2.0 * 0.9 * A * np.abs(e)), np.abs(e) / (2.0 * dt)), -V, V)
        v = v + np.clip(vd - v, -A * dt, A * dt)
        x = x + v * dt
        y[k] = x
    return y


def limit_filter(q, dt, vfrac=0.97, afrac=0.95, x0=None):
    """mechanical range, then speed / acceleration limits: forward + backward tracker (lag and lead cancel, limits are
    convex), then one forward pass so the limits hold exactly."""
    lo, hi = Q_MECH[:, 0] + MARGIN, Q_MECH[:, 1] - MARGIN
    q = np.clip(q, lo, hi)
    V, A = vfrac * V_MAX, afrac * A_MAX
    z = 0.5 * (track(q, dt, V, A) + track(q[::-1], dt, V, A)[::-1])
    out = track(z, dt, V, A, x0=q[0] if x0 is None else x0)
    return np.clip(out, lo, hi)


def keep_above_floor(q, z_min=Z_MIN, iters=60):
    """where the flange is lower than z_min, raise the arm (J2 back, J3 opened) smoothly around those frames"""
    q = q.copy()
    for _ in range(iters):
        z = flange_xyz(q)[:, 2]
        bad = z < z_min
        if not bad.any():
            return q, True
        w = np.convolve(bad.astype(float), np.hanning(31) / np.hanning(31).max(), mode="same").clip(0, 1)
        q[:, 1] -= 2.0 * w
        q[:, 2] -= 1.0 * w
        q = np.clip(q, Q_MECH[:, 0] + MARGIN, Q_MECH[:, 1] - MARGIN)
    return q, bool(flange_xyz(q)[:, 2].min() >= z_min)


def check(q, dt):
    v = np.gradient(q, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    z = flange_xyz(q)[:, 2]
    return dict(v_use=(np.abs(v).max(0) / V_MAX).round(3).tolist(), a_use=(np.abs(a).max(0) / A_MAX).round(3).tolist(),
                in_range=bool(np.all(q >= Q_MECH[:, 0]) and np.all(q <= Q_MECH[:, 1])), z_min=round(float(z.min()), 3))
