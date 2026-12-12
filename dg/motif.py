"""Motif and development (choreographic composition) and a ballet-like turn of the whole robot.

Motif and development: a choreographer starts from a short motif, often one eight (8 counts), and develops it with
composition techniques instead of inventing new steps: repetition, mirroring to the other side of the stage,
retrograde (the phrase backwards), a bigger or smaller version, the same phrase on another level (lower / higher).
Here every section of the song (between novelty boundaries) takes its first eight of the generated motion as the
motif; in the following eights of the section, every second eight is a development of the motif (the others keep
the motion generated for that music, so the music dependence of the model stays). Works on the raw network output
(joints and fast stream, (T, 6) each), before the chorus copy and the post-processing, which applies all limits.

Turn ("promenade"): a dancer turning on the spot is the robot turning about J1. The full turn has to fit the J1 range
(+-240 deg) and the paper's J1 limits (86 deg/s, 860 deg/s^2), so it is slow, like a ballet promenade, not a fast
pirouette: a preparation to the side (J1 = +-125 deg), one full turn through the front (about 5 s, the arm raised
overhead), and a return to the generated motion.
"""
import numpy as np

from . import audio, robot

EIGHT = 8
DEV_CYCLE = ["repeat", "mirror", "retrograde", "bigger", "lower", "mirror+bigger", "smaller", "higher"]
DEV_TR = dict(repeat="tekrar", mirror="ayna (sahnenin öbür yanı)", retrograde="tersten", bigger="büyütme",
              smaller="küçültme", lower="alçak seviye", higher="yüksek seviye", **{"mirror+bigger": "ayna + büyütme"})
MIRROR_SIGN = np.array([-1, 1, 1, -1, 1, -1], float)      # J1, J4, J6 change sign: the same move on the other side
LEVEL = {"lower": np.array([0, 8, 8, 0, 0, 0], float), "higher": np.array([0, -6, -6, 0, 0, 0], float)}   # [deg]


def _eights(beats, downbeat):
    return np.arange(downbeat % EIGHT, len(beats) - EIGHT, EIGHT)


def develop(q, fast, d, seed=0, skip=None, fs=audio.FPS):
    """q, fast (T, 6) raw network output; d = audio features; skip (T,) bool: frames left alone (e.g. chorus copies).
    Returns q, fast and the list of developments dict(t=(t0, t1), kind, motif=(m0, m1)) [s]"""
    beats = np.asarray(d["beats_all"], float)
    if beats.size < 3 * EIGHT:
        return q, fast, []
    T = len(q)
    t = np.arange(T) / fs
    pos = np.interp(t, beats, np.arange(len(beats)))
    st = _eights(beats, d["downbeat"])
    on, off = d["music_on"] + 2.0, d["music_off"] - 4.0
    sec = np.searchsorted(beats, np.r_[d.get("sections", [])]) if d.get("sections") else np.zeros(0, int)
    sec_of = np.searchsorted(sec, st, side="right")          # section index of every eight
    rng = np.random.default_rng([2000 + seed, int(100 * d["music_off"])])
    cyc = list(rng.permutation(DEV_CYCLE))
    qo, fo = np.array(q, float), np.array(fast, float) if fast is not None else None
    out, ci = [], 0
    ramp = max(2, int(0.5 * 60.0 / d["bpm"] * fs))
    groups = []                                              # phrases of up to 4 eights inside each section
    for s in np.unique(sec_of):
        E = list(st[sec_of == s])
        groups += [E[i:i + 4] for i in range(0, len(E), 4)]
    for E in groups:
        E = [e for e in E if beats[e] >= on and beats[min(e + EIGHT, len(beats) - 1)] <= off]
        if skip is not None:
            E = [e for e in E if not skip[int(beats[e] * fs):int(beats[e + EIGHT] * fs)].any()]
        if len(E) < 2:
            continue
        m = E[0]                                             # eight 1: the motif (as generated)
        for i, e in enumerate(E[1:], 1):
            if i == 2:                                       # eight 3 stays as generated, eights 2 and 4 develop it
                continue
            kind = cyc[ci % len(cyc)]
            ci += 1
            k0, k1 = int(round(beats[e] * fs)), int(round(beats[e + EIGHT] * fs))
            p = pos[k0:k1] - e                               # beat position inside the eight, 0..8
            if kind == "retrograde":
                p = EIGHT - p
            src = np.interp(m + p, np.arange(len(beats)), beats) * fs
            k = np.clip(np.floor(src).astype(int), 0, T - 2)
            f = (src - k)[:, None]
            X = q[k] * (1 - f) + q[k + 1] * f
            Fx = None if fast is None else fast[k] * (1 - f) + fast[k + 1] * f
            if "mirror" in kind:
                X, Fx = X * MIRROR_SIGN, None if Fx is None else Fx * MIRROR_SIGN
            g = 1.3 if "bigger" in kind else 0.7 if kind == "smaller" else 1.0
            if g != 1.0:
                c = X.mean(0)
                X = c + g * (X - c)
                Fx = None if Fx is None else g * Fx
            if kind in LEVEL:
                X = X + LEVEL[kind]
            w = np.ones(k1 - k0)
            r = min(ramp, (k1 - k0) // 2)
            sw = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, r + 1) / (r + 1))
            w[:r], w[-r:] = sw, sw[::-1]
            qo[k0:k1] = (1 - w[:, None]) * qo[k0:k1] + w[:, None] * X
            if fo is not None:
                fo[k0:k1] = (1 - w[:, None]) * fo[k0:k1] + w[:, None] * Fx
            out.append(dict(t=(round(k0 / fs, 2), round(k1 / fs, 2)), kind=kind,
                            motif=(round(float(beats[m]), 2), round(float(beats[m + EIGHT]), 2))))
    return qo, fo, out


# ------------------------------------------------------------------------------------------------------ turns
TURN_START = 125.0          # [deg] J1 at the start of the turn (one side); it ends at -+235 deg, the other side
TURN_V, TURN_A = 0.88 * robot.V_MAX[0], 0.85 * robot.A_MAX[0]
TURN_UP = np.array([0.0, 25.0, -15.0])  # [deg] J2, J3, J5 during the turn: arm overhead (flange ~1.38 m, home 0.60 m)
TURN_RISE, TURN_LOWER = 1.2, 1.5        # [s] rise into the pose before the turn, come down after it


def _move(delta, n, fs=audio.FPS, v=TURN_V, a=TURN_A):
    """position profile (n,) from 0 to delta with a velocity plateau and raised-cosine ramps"""
    T = n / fs
    disc = T * T - 2 * np.pi * abs(delta) / a          # distance = vp (T - tau), tau = pi vp / (2 a)
    vp = a * (T - np.sqrt(max(disc, 0.0))) / np.pi
    tau = min(T / 2, np.pi * vp / (2 * a))
    t = (np.arange(n) + 0.5) / fs
    ramp = np.clip(np.minimum(t, T - t) / max(tau, 1e-9), 0, 1)
    vel = 0.5 - 0.5 * np.cos(np.pi * ramp)
    x = np.cumsum(vel)
    return delta * x / x[-1]


def _need(delta, v=TURN_V, a=TURN_A):
    """time [s] a move of `delta` deg needs with plateau v and raised-cosine ramps (peak acceleration a)"""
    tau = np.pi * v / (2 * a)
    return abs(delta) / v + tau


def plan_turns(d, q_j1, busy, fs=audio.FPS, max_turns=None):
    """turn windows: list of dict(k=(prep, turn, back, end) frames, a0, a1). Starts on a bar from a section start
    if possible; busy (T,) bool marks frames already used (chorus copies, final pose); one turn per 35 s of music, none in shorter pieces"""
    beats = np.asarray(d["beats_all"], float)
    if beats.size < 16:
        return []
    T = len(q_j1)
    per = float(np.median(np.diff(beats)))
    bars = beats[d["downbeat"] % 4::4]
    on, off = d["music_on"] + 3.0, d["music_off"] - 4.5
    n_max = max_turns if max_turns is not None else int((d["music_off"] - d["music_on"]) // 35)   # none below 35 s
    sec = list(d.get("sections", []))
    mid = 0.5 * (d["music_on"] + d["music_off"])
    cands = sorted(bars, key=lambda b: (min([abs(b - s) for s in sec] or [9e9]) > per * 2, abs(b - mid)))
    out, used = [], np.zeros(T, bool)
    for b in cands:
        if len(out) >= n_max:
            break
        k0 = int(round(b * fs))
        if k0 >= T or b < on:
            continue
        side = 1.0 if q_j1[k0] >= 0 else -1.0
        a0, a1 = side * TURN_START, side * (TURN_START - 360.0)
        def beats_for(t):                                    # noqa: E306
            return int(np.ceil(t / per))
        n_p = beats_for(_need(a0 - q_j1[k0]) + 0.2)
        n_t = beats_for(_need(360.0) + 0.1)                                 # the turn itself, ends on a beat
        k_ret = min(T - 1, k0 + int((_need(abs(a0 - q_j1[k0])) + _need(360.0) + 3.0) * fs))
        n_b = beats_for(_need(abs(a1 - q_j1[k_ret])) + 0.3)
        kp = k0
        kt = int(round(np.interp(np.searchsorted(beats, b) + n_p, np.arange(len(beats)), beats) * fs)) \
            if np.searchsorted(beats, b) + n_p < len(beats) else T
        kb = int(round(np.interp(np.searchsorted(beats, b) + n_p + n_t, np.arange(len(beats)), beats) * fs)) \
            if np.searchsorted(beats, b) + n_p + n_t < len(beats) else T
        ke = int(round(np.interp(np.searchsorted(beats, b) + n_p + n_t + n_b, np.arange(len(beats)), beats) * fs)) \
            if np.searchsorted(beats, b) + n_p + n_t + n_b < len(beats) else T
        if ke >= T or ke / fs > off or busy[kp:ke].any() or used[max(0, kp - int(8 * fs)):ke + int(8 * fs)].any():
            continue
        used[kp:ke] = True
        out.append(dict(k=(kp, kt, kb, ke), a0=a0, a1=a1, beats=n_t))
    return sorted(out, key=lambda x: x["k"][0])


def apply_turns(q, turns, fs=audio.FPS):
    """J1 follows preparation -> full turn -> return. The arm rises into an overhead pose (TURN_UP, like a dancer's
    arms above the head, en haut) during the end of the preparation, holds it, still, through the whole turn, and
    comes down into the dance again at the start of the return (smooth cosine blends, no small oscillation)"""
    q = q.copy()
    T = len(q)
    for tr in turns:
        kp, kt, kb, ke = tr["k"]
        a0, a1 = tr["a0"], tr["a1"]
        j_end = q[ke, 0]
        q[kp:kt, 0] = q[kp, 0] + _move(a0 - q[kp, 0], kt - kp, fs)
        q[kt:kb, 0] = a0 + _move(a1 - a0, kb - kt, fs)
        q[kb:ke, 0] = a1 + _move(j_end - a1, ke - kb, fs)
        pose = q[kt, 1:].copy()
        pose[[0, 1, 3]] = TURN_UP                           # J2, J3, J5; J4 and J6 keep their angles
        r_in = min(int(TURN_RISE * fs), kt - kp)
        r_out = min(int(TURN_LOWER * fs), ke - kb)
        a, b = kt - r_in, kb + r_out
        w = np.ones(b - a)
        s_in = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, r_in + 1) / (r_in + 1))
        s_out = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, r_out + 1) / (r_out + 1))
        w[:r_in], w[len(w) - r_out:] = s_in, s_out[::-1]
        b = min(b, T)
        w = w[:b - a]
        q[a:b, 1:] = (1 - w[:, None]) * q[a:b, 1:] + w[:, None] * pose
    return q
