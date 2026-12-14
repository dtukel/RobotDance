"""Teacher retargeting: AIST++ dancer (COCO-17 3-D keypoints, 60 fps, z up, metres) -> RV-7FL joints at 30 fps.

The same body signals as sim/retarget_body.py, but with FIXED physical gains (no per-sequence amplitude rescaling),
so that a big, fast dance gives a big robot motion and a calm one a calm motion; the model can then learn how the
size of the motion follows the music. Afterwards the paper's speed/acceleration limits are applied (robot.limit_filter),
so every training target is already feasible for the RV-7FL.

  J1  SPACE: the dancer's place on the floor, lateral to the main front (pelvis, 0.7 Hz low-pass): 120 deg x tanh(l / 0.6 m),
      so travelling across the stage over a phrase becomes a big J1 sweep (spatial depth); plus the body turn,
      45 deg x sin(facing vs main front), reduced for fast spins; plus a side swing of the active hand (12 deg x tanh)
      (v2; v1 had only 70 deg x sin(facing))
  depth: the dancer coming forward towards the front -> the wrist reaches out 0.12 m x tanh(d / 0.6 m), J2 leans 8 deg
  J2, J3  active-arm wrist (vs its shoulder, body frame: forward, up) x 0.8 -> robot wrist centre around (0.50, 0.95) m,
      2-link inverse kinematics (elbow up); pelvis drop and torso tilt lean J2 forward
  J4  right minus left wrist height: 45 deg x tanh(d / 0.4 m)
  J5  head pitch: the tool looks down as much as the face (J2 + J3 + J5 = 90 + psi), J5 >= 12 deg
  J6  wrist-to-wrist line vs the shoulder line, 0.6 x angle, soft +-75 deg
"""
import numpy as np
from scipy.signal import butter, filtfilt

from . import robot

KP_FPS = 60.0
OUT_FPS = 30.0
ARM_K = 0.8
SPACE_DEG = 120.0             # J1 for the dancer far on the left / right of the floor (tanh of lateral / 0.6 m)
C_ARM = np.array([0.50, 0.95])
# v4 (beat band): the v3 teacher low-passed the arm, head, lean, wrist-height and wrist-line signals at 1.2-2 Hz, below
# the beat (1.3-2.2 Hz), so the training targets carried almost no beat. BEAT_FC raises those cut-offs; BOUNCE maps the
# dancer's vertical pelvis bounce (band 0.8 Hz .. BEAT_FC) to J2 / J3 [deg per m]. BEAT_FC = None gives the v3 teacher.
BEAT_FC = None
BOUNCE = (60.0, 40.0)
# v5 (levels): the v4 teacher kept the flange low (median 0.60 m, below 1.0 m in 99.6 % of the frames), because the
# wrist of the active arm is mostly 0.2-0.4 m below the dancer's shoulder and the lean only went forward. TEACHER5 maps
# the height of the higher wrist (soft maximum of both) to the robot wrist centre with gain T5_GAIN around T5_Z0, lets the
# arm come closer to vertical when the hand is raised, allows a longer reach, and uses the signed torso tilt (a back
# bend leans J2 back). TEACHER5 = False gives the v4 teacher.
TEACHER5 = False
T5_Z0, T5_GAIN, T5_DROP = 1.10, 1.1, 20.0     # v5 wrist-centre height at the shoulder level [m], height gain, crouch lean [deg]


def _fc(f):
    return f if BEAT_FC is None else max(f, BEAT_FC)


def _bp(x, lo, hi, fs=KP_FPS):
    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=0)


def _lp(x, fc, fs=KP_FPS):
    b, a = butter(2, fc / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def _front(l, r):
    d = (r - l)[:, :2]
    f = np.stack([-d[:, 1], d[:, 0]], 1)
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)


def _arm_ik(tgt, iters=30):
    """wrist-centre targets (T, 2) -> J2, J3 [deg]; damped Gauss-Newton on all frames at once, elbow-up branch"""
    x = np.tile([20.0, 90.0], (tgt.shape[0], 1))
    h = 0.01
    for _ in range(iters):
        p = robot.wrist_centre_rz(x[:, 0], x[:, 1])
        e = tgt - p
        J = np.stack([(robot.wrist_centre_rz(x[:, 0] + h, x[:, 1]) - p) / h,
                      (robot.wrist_centre_rz(x[:, 0], x[:, 1] + h) - p) / h], -1)       # (T, 2, 2)
        JtJ = np.einsum("tki,tkj->tij", J, J) + 1e-6 * np.eye(2)
        step = np.linalg.solve(JtJ, np.einsum("tki,tk->ti", J, e)[..., None])[..., 0]
        x = np.clip(x + np.clip(step, -15, 15), [-100.0, 5.0], [120.0, 155.0])
    return x


def retarget(K, limits=True):
    """K (N, 17, 3) at 60 fps -> q (M, 6) [deg] at 30 fps"""
    K = np.asarray(K, float)
    lsh, rsh, lhip, rhip = K[:, 5], K[:, 6], K[:, 11], K[:, 12]
    lwr, rwr = K[:, 9], K[:, 10]
    pel, sh = 0.5 * (lhip + rhip), 0.5 * (lsh + rsh)
    across = rsh - lsh
    u_ac = across[:, :2] / np.maximum(np.linalg.norm(across[:, :2], axis=1, keepdims=True), 1e-6)
    fw_b = np.stack([-u_ac[:, 1], u_ac[:, 0]], 1)
    yaw = np.unwrap(np.arctan2(across[:, 1], across[:, 0]))
    up = sh - pel
    tilt = np.degrees(np.arctan2(np.hypot(up[:, 0], up[:, 1]), up[:, 2]))
    if TEACHER5:                                                     # signed: forward > 0, back bend < 0
        tilt = np.degrees(np.arctan2(np.sum(up[:, :2] * fw_b, 1), up[:, 2]))

    # active arm (blend by the smoothed arm speeds)
    relL, relR = lwr - lsh, rwr - rsh
    spd = lambda d: _lp(np.linalg.norm(np.gradient(_lp(d, 2.0), axis=0) * KP_FPS, axis=1), 0.5)   # noqa: E731
    aL, aR = spd(relL), spd(relR)
    wR = _lp(0.5 + 0.5 * np.tanh((aR - aL) / (0.25 * (aR + aL) + 1e-6)), 0.5)
    rel = wR[:, None] * relR + (1 - wR[:, None]) * relL
    arm_fwd = _lp(np.sum(rel[:, :2] * fw_b, 1), _fc(1.2))
    if TEACHER5:
        hz = 0.1 * np.logaddexp(relL[:, 2] / 0.1, relR[:, 2] / 0.1)   # soft maximum of the two wrist heights
        arm_up = _lp(hz, _fc(1.2))
    else:
        arm_up = _lp(rel[:, 2], _fc(1.2))
    side_act = _lp(np.sum(((wR[:, None] * rwr + (1 - wR[:, None]) * lwr) - pel)[:, :2] * u_ac, 1), 2.0)

    # J1: facing
    face = (K[:, 0] - 0.5 * (K[:, 3] + K[:, 4]))[:, :2] / 0.08
    face /= np.maximum(1.0, np.linalg.norm(face, axis=1, keepdims=True))
    fvec = _front(lsh, rsh) + _front(lhip, rhip) + face
    facing = np.degrees(_lp(np.unwrap(np.arctan2(fvec[:, 1], fvec[:, 0])), 2.0))
    mean_dir = np.degrees(np.arctan2(np.sin(np.radians(facing)).mean(), np.cos(np.radians(facing)).mean()))
    ref = np.radians(facing - mean_dir)
    om = _lp(np.abs(np.gradient(ref) * KP_FPS), 0.5)            # [rad/s] turning rate, slow envelope
    g = np.minimum(1.0, 40.0 / (45.0 * np.maximum(om, 1e-6)))      # fast spin: smaller sway, peak <= 40 deg/s
    # space: where the dancer is on the floor, in the stage frame (front = mean facing, sequence mean = centre)
    f0 = np.array([np.cos(np.radians(mean_dir)), np.sin(np.radians(mean_dir))])
    l0 = np.array([-f0[1], f0[0]])                                   # the dancer's left
    pc = _lp(pel[:, :2] - pel[:, :2].mean(0), 0.7)                   # floor travel, slow (phrase scale)
    lat, dep = pc @ l0, pc @ f0
    j1 = (SPACE_DEG * np.tanh(lat / 0.6) + 45.0 * g * np.sin(ref)     # floor position + body turn
          - 12.0 * np.tanh(side_act / 0.3))                          # + side swing of the active hand

    # J2, J3: arm map + pelvis
    if TEACHER5:
        tgt = np.stack([0.50 + ARM_K * arm_fwd - 0.4 * np.maximum(arm_up, 0.0), T5_Z0 + T5_GAIN * arm_up], 1)
    else:
        tgt = C_ARM + ARM_K * np.stack([arm_fwd, arm_up], 1)
    tgt[:, 0] += 0.12 * np.tanh(dep / 0.6)                          # dancer comes forward -> the arm reaches out
    soft = lambda x, lo, w: lo + w * np.log1p(np.exp((x - lo) / w))   # noqa: E731
    tgt[:, 0] = soft(tgt[:, 0], 0.18 if TEACHER5 else 0.32, 0.04)
    sh2 = np.array([0.0, robot.C1])
    dv = tgt - sh2
    dn = np.linalg.norm(dv, axis=1, keepdims=True)
    r0, rw = (0.72, 0.16) if TEACHER5 else (0.62, 0.14)
    dm = np.where(dn > r0, r0 + rw * np.tanh((dn - r0) / rw), dn)
    tgt = sh2 + dv * np.maximum(dm, 0.30) / np.maximum(dn, 1e-6)
    arm = _arm_ik(tgt[::2])                                         # 30 fps
    pz = _lp(pel[:, 2], 2.0)
    drop = np.clip((np.percentile(pz, 95) - pz) / 0.5, 0.0, 1.2)
    lean = (T5_DROP if TEACHER5 else 30.0) * drop + 0.4 * _lp(tilt, _fc(2.0)) + 8.0 * np.tanh(dep / 0.6)

    asym = _lp(rwr[:, 2] - lwr[:, 2], _fc(2.0))
    hd = K[:, 0] - 0.5 * (K[:, 3] + K[:, 4])
    head_down = _lp(np.degrees(-np.arctan2(hd[:, 2], np.hypot(hd[:, 0], hd[:, 1]))), _fc(1.2))
    ww = rwr - lwr
    sweep = np.degrees(np.angle(np.exp(1j * (np.arctan2(ww[:, 1], ww[:, 0]) - yaw))))
    sweep = _lp(np.degrees(np.unwrap(np.radians(sweep))), _fc(2.0))

    s = slice(None, None, 2)
    j2 = arm[:, 0] + lean[s]
    j3 = arm[:, 1]
    if BEAT_FC is not None and BOUNCE is not None:          # pelvis goes down -> lean forward, elbow closes
        bz = _bp(pel[:, 2], 0.8, BEAT_FC)[s]
        j2 = j2 - BOUNCE[0] * bz
        j3 = j3 - BOUNCE[1] * bz
    j4 = 45.0 * np.tanh(asym[s] / 0.4)
    psi = np.clip(40.0 + head_down[s] * 50.0 / 60.0, 10.0, 90.0)
    j5 = 90.0 + psi - j2 - j3
    j5 = 12.0 + 4.0 * np.log1p(np.exp((j5 - 12.0) / 4.0))            # soft max(J5, 12)
    j6 = 75.0 * np.tanh(0.6 * (sweep[s] - np.median(sweep)) / 75.0)
    q = np.column_stack([j1[s], j2, j3, j4, np.minimum(j5, 110.0), j6])
    if limits:
        q = robot.limit_filter(q, 1.0 / OUT_FPS)
        q, _ = robot.keep_above_floor(q, robot.Z_MIN + 0.04)
        q = robot.limit_filter(q, 1.0 / OUT_FPS)
    return q
