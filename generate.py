"""Generate an RV-7FL dance for any music or video (its soundtrack is used) with the trained model.

    py -3.12 generate.py <music-or-video file> [--seed 0] [--guidance 2.0] [--out results/<name>]

Writes <out>/dance_joints_30Hz.csv (t, J1..J6 [deg], beat flag), <out>/dance_tcp_30Hz.csv (t, TCP X, Y, Z [mm] in the
base frame, TCP speed [mm/s], beat flag; TCP = flange centre, no tool) and <out>/dance.json (for the viewer).
The motion starts and ends at the home posture, keeps the RV-7FL range, the paper's speed/acceleration limits
(Table 3) and the flange >= 0.15 m above the base plane. No robot program (DANCE.prg) is written.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from dg import audio, motif, repeat, robot
from dg import figures as figlayer
from dg import stage as stagelayer
from dg.model import DanceDiffusion

HERE = Path(__file__).parent
CKPT = HERE / "checkpoints" / "dance_diffusion.pt"
_NET = {}


def load_model(path=None):
    path = path or CKPT                                  # module-level CKPT can be switched (evaluation of v3 / v4)
    if path not in _NET:
        C = torch.load(path, map_location="cpu", weights_only=False)
        net = DanceDiffusion(feat_dim=C["feat_dim"], patch=C.get("patch", 2), nj=C.get("nj", 6))
        net.load_state_dict(C["ema"])
        net.eval()
        _NET[path] = (net, C)
    return _NET[path]


def mins(t, v, fs):
    k = max(1, int(0.1 * fs))
    v = np.convolve(v, np.ones(k) / k, mode="same")
    return t[1:-1][(v[1:-1] < v[:-2]) & (v[1:-1] <= v[2:])]


def beat_score(beats, kin, s=0.1):
    """share of the music beats with a kinetic minimum nearby (Gaussian, s = 0.1 s), as sim/two_robot_metrics.py"""
    if beats.size == 0 or kin.size == 0:
        return float("nan")
    return float(np.mean(np.exp(-np.abs(beats[:, None] - kin[None, :]).min(1) ** 2 / (2 * s * s))))


def beat_lock(q, F, fs=audio.FPS, harm=1, margin=2.0):
    """phase locking of the joint speed to the beat grid: |sum v exp(i harm 2 pi phi)| / sum v (fade-in/out excluded).
    harm = 1: speed minima on the beats (a sway that stops on every beat); harm = 2: on beats and half-beats;
    0 = no relation to the beat. Chance level: the same score against another song's beats (evaluate.py)."""
    n = min(q.shape[0], F.shape[0])
    v = joint_speed(q[:n], fs)
    ph = np.arctan2(F[:n, 34], F[:n, 35])
    m = slice(int(margin * fs), n - int(margin * fs))
    return float(np.abs((v[m] * np.exp(1j * harm * ph[m])).sum()) / max(v[m].sum(), 1e-9))


def joint_speed(q, fs):
    return np.linalg.norm(np.gradient(q, 1 / fs, axis=0), axis=1)


def generate_from_features(F, seed=0, guidance=2.0, steps=40, overlap=None, threads=None, return_fast=False):
    """-> q (T, 6) [deg] and the home-posture mean; v4 (two streams): q = slow + fast, and with return_fast also the
    fast stream (T, 6) [deg] (the learned beat-band motion)"""
    net, C = load_model()
    nj = C.get("nj", 6)
    if threads:
        torch.set_num_threads(threads)
    W, mean, std = C["W"], C["mean"], C["std"]
    overlap = overlap or W * 3 // 10                     # 3 s of a 10 s window
    T = F.shape[0]
    g = torch.Generator().manual_seed(int(seed))
    out = np.zeros((T, nj), np.float32)
    st, prev = 0, None
    while True:
        Fw = F[st:st + W]
        n = Fw.shape[0]
        if n < W:
            Fw = np.concatenate([Fw, np.repeat(Fw[-1:], W - n, 0)])
        known = torch.zeros(1, W, nj)
        kmask = torch.zeros(1, W, 1)
        if prev is not None:
            known[0, :overlap] = torch.from_numpy(prev)
            kmask[0, :overlap] = 1.0
        x = net.sample(torch.from_numpy(Fw[None]), known, kmask, steps=steps, guidance=guidance, generator=g)[0].numpy()
        out[st:st + n] = x[:n]
        if st + n >= T:
            break
        prev = x[W - overlap:W]
        st += W - overlap
    q = out * std + mean
    if nj == 12:
        fast = q[:, 6:]
        q = q[:, :6] + fast
        return (q, mean[:6], fast) if return_fast else (q, mean[:6])
    return (q, mean, None) if return_fast else (q, mean)


def structure_segments(d, T, fs=audio.FPS, min_len=2.0):
    """segments of structure-aware sampling: section boundaries (novelty) and the start/end of the source and the
    destination of every repeated passage (dg.repeat). -> list of (k0, k1, key): a destination segment gets the key
    of the segment where its source starts, so that it is sampled from the same noise."""
    beats = np.asarray(d["beats_all"], float)
    P = repeat.passages(d["F"], beats, d["downbeat"], d["music_on"], d["music_off"]) if len(beats) > 16 else []
    fr = lambda b: int(round(beats[min(int(b), len(beats) - 1)] * fs))
    cuts = {0, T}
    cuts |= {int(round(s * fs)) for s in d.get("sections", [])}
    for p in P:
        cuts |= {fr(p["src"][0]), fr(p["src"][1]), fr(p["dst"][0]), fr(p["dst"][1])}
    cuts = sorted(c for c in cuts if 0 <= c <= T)
    keep = [cuts[0]]                                     # merge cuts closer than min_len (keeps passage starts first)
    for c in cuts[1:]:
        if c - keep[-1] >= min_len * fs or c == T:
            keep.append(c)
    if keep[-1] != T:
        keep[-1] = T
    segs = [(a, b) for a, b in zip(keep[:-1], keep[1:]) if b > a]
    keys = list(range(len(segs)))
    for p in P:
        d0, s0 = fr(p["dst"][0]), fr(p["src"][0])
        di = [i for i, (a, b) in enumerate(segs) if abs(a - d0) <= 1]
        si = [i for i, (a, b) in enumerate(segs) if abs(a - s0) <= 1]
        if di and si:
            keys[di[0]] = keys[si[0]]
    return [(a, b, k) for (a, b), k in zip(segs, keys)], P


def generate_structured(F, d, seed=0, guidance=2.0, steps=40, prefix=30, return_fast=False):
    """structure-aware sampling (baseline of the paper): the same trained model, sampled section by section. Every
    segment of structure_segments starts a new sample from its own noise (seeded by the dance seed and the segment
    key, so a repeated passage gets the noise of its source); only the last `prefix` frames (1 s) of the previous
    segment are given as known prefix, which keeps the motion continuous across the boundary. Inside a segment the
    windows overlap as in generate_from_features."""
    net, C = load_model()
    nj = C.get("nj", 6)
    W, mean, std = C["W"], C["mean"], C["std"]
    overlap = W * 3 // 10
    T = F.shape[0]
    segs, P = structure_segments(d, T)
    out = np.zeros((T, nj), np.float32)
    for a, b, key in segs:
        g = torch.Generator().manual_seed(int(seed) * 1000 + 17 + int(key))
        st = a - prefix if a > 0 else 0
        kp = a - st                                      # known frames at the start of the first window
        while True:
            Fw = F[st:st + W]
            n = Fw.shape[0]
            if n < W:
                Fw = np.concatenate([Fw, np.repeat(Fw[-1:], W - n, 0)])
            known = torch.zeros(1, W, nj)
            kmask = torch.zeros(1, W, 1)
            if kp > 0:
                known[0, :kp] = torch.from_numpy(out[st:st + kp])
                kmask[0, :kp] = 1.0
            x = net.sample(torch.from_numpy(Fw[None]), known, kmask, steps=steps, guidance=guidance, generator=g)[0].numpy()
            e = min(st + n, b)
            out[st + kp:e] = x[kp:e - st]
            if e >= b:
                break
            kp = overlap
            st = e - overlap
    q = out * std + mean
    info = dict(segments=[(round(a / audio.FPS, 2), round(b / audio.FPS, 2), int(k)) for a, b, k in segs], passages=P)
    if nj == 12:
        fast = q[:, 6:]
        q = q[:, :6] + fast
        return (q, mean[:6], fast, info) if return_fast else (q, mean[:6], info)
    return (q, mean, None, info) if return_fast else (q, mean, info)


# ---------------------------------------------------------------- CPG beat layer (paper's rhythm oscillator)
# Combined motion (as the paper's "posture + CPG"): the model gives space / posture / pattern, low-passed below the beat
# (J1 0.5 Hz, J2..J6 0.6 x beat frequency) and limited to POSTURE_SHARE of the speed and acceleration limits; the CPG
# gives the rhythm with the rest:
#   J2, J3, J5  A cos(theta)        bounce / nod peaking on every beat (stops on beats and half-beats)
#   J4, J6      A cos(theta / 2)    side sway that turns every second beat and stops on every beat
POSTURE_SHARE = np.array([0.90, 0.55, 0.55, 0.50, 0.50, 0.50])
BEAT_AMP = np.array([0.0, 4.0, 6.0, 15.0, 10.0, 20.0])      # [deg]
BEAT_HALF = np.array([False, False, False, True, False, True])   # cos(theta / 2) instead of cos(theta)


def cpg_phase(F, bpm, fs=audio.FPS, K=20.0, K_omega=20.0, sub=5):
    """adaptive-frequency phase oscillator of the paper (eqs. (2)-(3), rhythm layer), taught by the tracked beat phase:
    theta' = Omega - K e sin(theta),  Omega' = -K_omega e sin(theta),  e = s - cos(theta),  s = cos(2 pi phi_beat).
    Returns theta (frames) and Omega [rad/s]; theta = 0 (mod 2 pi) on the beats once locked."""
    phi = np.arctan2(F[:, 34], F[:, 35])                 # beat phase (2 pi phi) from dg.audio
    s = np.cos(phi)
    T, dt = F.shape[0], 1.0 / (fs * sub)
    th, Om = float(phi[0]), 2 * np.pi * bpm / 60.0
    out, om = np.empty(T), np.empty(T)
    for k in range(T):
        for _ in range(sub):
            e = s[k] - np.cos(th)
            th += dt * (Om - K * e * np.sin(th))
            Om += dt * (-K_omega * e * np.sin(th))
        out[k], om[k] = th, Om
    return out, om


ENV_GAIN_MAX = 2.5          # learned accent scale: BEAT_AMP x clip(envelope / training median, 0, ENV_GAIN_MAX)


def learned_amp(fast, fast_ref, fs=audio.FPS):
    """v4: accent amplitudes (T, 6) [deg] from the model's fast stream: the network decides how much and with which
    joints, the CPG decides when. Envelope sqrt(2 mean fast^2) over 0.6 s, relative to its median in the training data,
    smoothed over 1 s, times the nominal BEAT_AMP."""
    from scipy.ndimage import uniform_filter1d
    k = max(1, int(0.6 * fs))
    env = np.sqrt(np.maximum(2.0 * uniform_filter1d(np.asarray(fast, float) ** 2, k, axis=0, mode="nearest"), 0.0))
    g = np.clip(env / np.maximum(np.asarray(fast_ref, float), 1e-3)[None], 0.0, ENV_GAIN_MAX)
    g = uniform_filter1d(g, int(fs), axis=0, mode="nearest")
    return BEAT_AMP[None] * g


# dance styles. "other" is the behaviour of the paper. "ballet": no bounce on the beat in J2/J3 and no nod in J5
# (tiring in ballet), the side sway of J4/J6 once over a bar instead of every beat, the posture smoother; the turn
# (promenade) is used only in ballet
STYLES = {
    "other": dict(gain=np.ones(6), div=np.where(BEAT_HALF, 2.0, 1.0), post=0.6, turns=False, name="diğer"),
    "ballet": dict(gain=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0]), div=np.array([1.0, 1, 1, 4, 1, 4]), post=0.35,
                   turns=True, name="bale"),
}
BALLET_WORDS = re.compile(r"ballet|bale|balet|pas.de|pointe|tutu|swan|nutcracker|tchaikovsky|adagio", re.I)


def resolve_style(style, path):
    """"auto": ballet for AIST Ballet Jazz (mJB*) and for files whose name says ballet; otherwise "other" """
    if style in STYLES:
        return style
    name = Path(path).name
    return "ballet" if re.match(r"mJB\d", name) or BALLET_WORDS.search(name) else "other"


def beat_layer(theta, Om, fs=audio.FPS, amp=None, style="other"):
    """beat accents (T, 6) [deg]; each amplitude limited so that the accent alone uses <= 45 % of the joint's speed and
    acceleration limit at the current tempo. amp (T, 6): learned amplitudes (v4) instead of the fixed BEAT_AMP.
    style: per-joint gain and period in beats (STYLES)"""
    S = STYLES[style]
    w = np.maximum(np.abs(Om), 1.0)[:, None] / S["div"][None]
    A = np.minimum(BEAT_AMP[None] if amp is None else amp, np.minimum(0.45 * robot.V_MAX[None] / w, 0.45 * robot.A_MAX[None] / w ** 2))
    return S["gain"][None] * A * np.cos(theta[:, None] / S["div"][None])


HOLD_RATE = 5.0             # holds per minute (dancers: 4.9/min, results/pause_analysis.json + holds_where)
HOLD_BEATS = (0.5, 1.0)     # hold lengths in beats (dancers: median 0.53, 90 % below 1.3 beats)


def hold_windows(theta, Om, music_on, music_off, seed=0, amp=None, fs=audio.FPS, rate=HOLD_RATE, gap_beats=6):
    """"hit and hold": frames (k0, k1) in which the whole robot stands still. Dancers stop about five times a minute
    for half a beat to a beat, mostly arriving on a beat; the stops do not follow quiet passages of the music. Holds
    start on CPG beats (theta = 0 mod 2 pi, where every accent has zero speed), at least gap_beats apart, not in the
    first and last 3 s; with learned amplitudes (v4) the beats with the strongest accent are preferred (a hit)."""
    rng = np.random.default_rng(1000 + seed)
    k = np.nonzero(np.diff(np.floor(theta / (2 * np.pi))) > 0)[0] + 1          # frames of the CPG beats
    t = k / fs
    k = k[(t > music_on + 3.0) & (t < music_off - 3.0)]
    if k.size < 2:
        return []
    per = 2 * np.pi / np.maximum(np.abs(Om[k]), 1.0)                           # beat period [s]
    n = int(round(rate * (music_off - music_on - 6.0) / 60.0))
    w = rng.random(k.size)
    if amp is not None:                                                        # strongest accents first (+ randomness)
        a = np.asarray(amp)[k][:, 1:].sum(1)
        w = w + 2.0 * (a - a.min()) / max(np.ptp(a), 1e-9)
    out, used = [], np.zeros(k.size, bool)
    for i in np.argsort(-w):
        if len(out) >= n:
            break
        if used[max(0, i - gap_beats):i + gap_beats + 1].any():
            continue
        used[i] = True
        d = HOLD_BEATS[int(rng.random() < 0.4)] * per[i]
        out.append((int(k[i]), int(k[i] + round(d * fs))))
    return sorted(out)


def apply_holds(q, holds, Om, fs=audio.FPS):
    """freeze q over each hold, then join the running motion again over half a beat (cosine blend)"""
    q = q.copy()
    for k0, k1 in holds:
        k1 = min(k1, len(q) - 1)
        r = max(2, int(round(0.5 * 2 * np.pi / max(abs(Om[k0]), 1.0) * fs)))
        q0 = q[k0].copy()
        q[k0:k1] = q0
        s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, r + 1) / (r + 1))
        e = min(len(q), k1 + r)
        q[k1:e] = q0 + (q[k1:e] - q0) * s[:e - k1, None]
    return q


def posture_lowpass(q, f_beat, fs=audio.FPS, k=0.6):
    """zero-phase low-pass of the model's motion below the beat: J1 0.5 Hz, J2..J6 0.6 x beat frequency"""
    from scipy.signal import butter, filtfilt
    out = q.copy()
    if q.shape[0] < 40:
        return out
    out[:, 0] = filtfilt(*butter(2, 0.5 / (fs / 2)), q[:, 0])
    out[:, 1:] = filtfilt(*butter(2, min(k * f_beat, 0.45 * fs) / (fs / 2)), q[:, 1:], axis=0)
    return out


def loudness_gate(level, fs=audio.FPS, lo=-30.0, hi=-18.0):
    """0 in silence, 1 when the music is loud (dB vs the song's 95th percentile); zero-phase 0.25 s smoothing"""
    g = np.clip((np.asarray(level, float) - lo) / (hi - lo), 0.0, 1.0)
    k = max(1, int(0.25 * fs))
    return np.convolve(np.pad(g, k, mode="edge"), np.ones(k) / k, mode="same")[k:-k]


def soft_range(q, lo, hi, w=8.0):
    """range limit with a smooth knee (tanh over the last w deg): the reference slows down before the limit, so the
    speed/acceleration-limited tracker does not run into the hard clip (which would stop a joint within one frame)"""
    up, dn = hi - w, lo + w
    y = np.where(q > up, up + w * np.tanh((q - up) / w), q)
    return np.where(q < dn, dn - w * np.tanh((dn - q) / w), y)


def _final_filter(q, dt, home, active, vfrac=0.97, afrac=0.95):
    """range + speed/acceleration limits; outside the music (active False) the reference is the home posture, and the
    last pass runs forward from home, so the robot never moves before the music starts"""
    lo, hi = robot.Q_MECH[:, 0] + robot.MARGIN, robot.Q_MECH[:, 1] - robot.MARGIN
    q = soft_range(q, lo + 1.0, hi - 1.0)               # 1 deg left for the tracker's overshoot
    V, A = vfrac * robot.V_MAX, afrac * robot.A_MAX
    z = 0.5 * (robot.track(q, dt, V, A) + robot.track(q[::-1], dt, V, A)[::-1])
    z[~active] = home
    return np.clip(robot.track(z, dt, V, A, x0=home), lo, hi)


FINAL_HOLD_AFTER = 0.8      # [s] the final pose is held until this long after the music ends ...
FINAL_RETURN = 3.0          # [s] ... then the robot goes home slowly, in silence


def final_pose_frame(d, fs=audio.FPS, before=0.4, window=4.0):
    """frame of the last strong beat (the "1" of an eight, else of a bar) at least `before` s before the music ends and
    within the last `window` s; the last beat there if no downbeat; None if the piece is too short"""
    b = np.asarray(d["beats_all"], float)
    on, off = d["music_on"], d["music_off"]
    ok = lambda x: x[(x <= off - before) & (x >= max(off - window, on + 3.0))]        # noqa: E731
    c = ok(b[d["downbeat"] % 8::8]) if b.size else b          # the "1" of an eight first, then of a bar, then a beat
    if c.size == 0:
        c = ok(b[d["downbeat"] % 4::4])
    if c.size == 0:
        c = ok(b)
    return int(round(c[-1] * fs)) if c.size else None


def _pad_to(x, n):
    x = np.asarray(x, float)
    return x if len(x) >= n else np.concatenate([x, np.repeat(x[-1:], n - len(x), axis=0)])


def postprocess_final(q_in, home, k_f, fs=audio.FPS, t_in=1.5, beat=None, music=None, holds=None, turns=None,
                      style="other", figs=None):
    """ending with a final pose: the dance runs to the last strong beat (frame k_f), stops there, holds the pose until
    FINAL_HOLD_AFTER s after the music, then returns home in FINAL_RETURN s (the trajectory is extended for that)"""
    dt = 1.0 / fs
    on, off = music["music_on"], music["music_off"]
    k_rel = int(round((off + FINAL_HOLD_AFTER) * fs))
    T = max(len(q_in), k_rel + int((FINAL_RETURN + 0.5) * fs))
    t = np.arange(T) / fs
    q_in = _pad_to(q_in, T)
    w = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - on) / t_in, 0, 1))               # starts with the music
    q = home + (q_in - home) * w[:, None]
    if beat is not None:
        th = np.asarray(beat[0], float)
        th = np.concatenate([th, th[-1] + (th[-1] - th[-2]) * np.arange(1, T - len(th) + 1)]) if len(th) < T else th
        Om = _pad_to(beat[1], T)
        amp = _pad_to(beat[2], T) if len(beat) > 2 else None
        q = posture_lowpass(q, float(np.median(Om)) / (2 * np.pi), fs, STYLES[style]["post"])
        q = robot.limit_filter(q, dt, vfrac=POSTURE_SHARE, afrac=POSTURE_SHARE, x0=home)
        lev = np.concatenate([music["level"][:T], np.full(max(0, T - len(music["level"])), -80.0)])
        gate = w * loudness_gate(lev, fs)
        Fg, Mg = (np.zeros((T, 6)), np.zeros((T, 6))) if figs is None else (_pad_to(figs[0], T), _pad_to(figs[1], T))
        q = q + (beat_layer(th, Om, fs=fs, amp=amp, style=style) * (1.0 - Mg) + Fg) * gate[:, None]
        if holds:
            q = apply_holds(q, [h for h in holds if h[1] < k_f - fs * 0.5], Om, fs)
    if turns:                                                                      # ballet-like turn about J1
        q = motif.apply_turns(q, turns, fs)
    qf = q[k_f].copy()
    q[k_f:k_rel] = qf                                                              # the final pose
    r = int(FINAL_RETURN * fs)
    s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, r + 1) / (r + 1))
    q[k_rel:k_rel + r] = qf + (home - qf) * s[:, None]
    q[k_rel + r:] = home
    active = t >= on
    q = _final_filter(q, dt, home, active)
    for k in range(6):
        q, ok = robot.keep_above_floor(q, robot.Z_MIN + 0.03 + 0.02 * k)
        q = _final_filter(q, dt, home, active)
        if robot.flange_xyz(q)[:, 2].min() >= robot.Z_MIN:
            break
    moving = np.abs(q - home).max(1) > 0.3
    t_set = t[moving].max() if moving.any() else on
    s = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - t_set) / 0.3, 0, 1))
    return home + (q - home) * np.where(t > t_set, s, 1.0)[:, None]


def postprocess(q_in, home, fs=audio.FPS, t_in=1.5, t_out=1.5, beat=None, music=None, holds=None, turns=None,
                style="other", figs=None):
    """fade in from / out to the home posture with the music, then range, floor and speed/acceleration limits.
    beat = (theta, Omega) of the CPG: the model's motion is first low-passed and limited to POSTURE_SHARE of the
    limits, then the beat accents (gated by the loudness) are added, then the full limits are applied.
    The robot stays at home before the music starts and is home again when it ends: the fade-out is moved earlier
    until the limited motion has settled by the end of the music."""
    T = q_in.shape[0]
    t = np.arange(T) / fs
    dt = 1.0 / fs
    on, off = (music["music_on"], music["music_off"]) if music else (0.0, t[-1])
    off = min(off, t[-1])
    active = (t >= on) & (t <= off)
    end = off
    for _ in range(8):
        to = min(t_out, max(0.3, (end - on) / 3))
        w = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - on) / t_in, 0, 1))          # starts with the music
        w *= 0.5 - 0.5 * np.cos(np.pi * np.clip((end - t) / to, 0, 1))        # home by `end`
        q = home + (q_in - home) * w[:, None]
        if beat is not None:
            q = posture_lowpass(q, float(np.median(beat[1])) / (2 * np.pi), fs, STYLES[style]["post"])
            q = robot.limit_filter(q, dt, vfrac=POSTURE_SHARE, afrac=POSTURE_SHARE, x0=home)
            gate = w if music is None else w * loudness_gate(music["level"][:T], fs)
            Fg, Mg = (np.zeros((T, 6)), np.zeros((T, 6))) if figs is None else figs
            q = q + (beat_layer(beat[0], beat[1], fs=fs, amp=beat[2] if len(beat) > 2 else None, style=style)
                     * (1.0 - Mg) + Fg) * gate[:, None]                 # no accents in silence; figures mute them
            if holds:                                    # hit and hold: the whole robot stops for 1/2 to 1 beat
                q = apply_holds(q, holds, beat[1], fs)
        if turns:                                        # ballet-like turn about J1
            q = motif.apply_turns(q, turns, fs)
        q = _final_filter(q, dt, home, active)
        for k in range(6):                               # the limit filter can lower the arm again: growing margin
            q, ok = robot.keep_above_floor(q, robot.Z_MIN + 0.03 + 0.02 * k)
            q = _final_filter(q, dt, home, active)
            if robot.flange_xyz(q)[:, 2].min() >= robot.Z_MIN:
                break
        moving = np.abs(q - home).max(1) > 0.3
        t_set = t[moving].max() if moving.any() else on
        lag = t_set - (off - 0.3)                        # settled (within 0.3 deg) 0.3 s before the music ends
        if lag <= 1.0 / fs or end - on < 2.0:
            break
        end -= lag + 0.1                                 # settle earlier
    # remove the last <= 0.3 deg smoothly (cosine over 0.3 s), then hold home exactly
    s = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - t_set) / 0.3, 0, 1))
    q = home + (q - home) * np.where(t > t_set, s, 1.0)[:, None]
    return q


def generate(path, seed=0, guidance=2.0, steps=40, progress=None, beat_layer_on=True, holds=True, chorus=True,
             final_pose=True, motifs=True, turns=True, style="auto", figures=False, showcase=False, stage=False, sampling="standard",
             lead_ms=0.0):
    t0 = time.time()
    if progress:
        progress("müzik okunuyor ve vuruşlar bulunuyor")
    d = audio.file_features(path)
    if progress:
        progress(f"dans üretiliyor ({d['duration']:.0f} s müzik, {d['bpm']:.0f} BPM)")
    if sampling == "structure":                          # baseline: structure-aware sampling of the same model
        q, mean, fast, sinfo = generate_structured(d["F"], d, seed, guidance, steps, return_fast=True)
    else:
        q, mean, fast = generate_from_features(d["F"], seed, guidance, steps, return_fast=True)
        sinfo = None
    rp = repeat.passages(d["F"], d["beats_all"], d["downbeat"], d["music_on"], d["music_off"]) if chorus else []
    src = repeat.src_frames(rp, d["beats_all"], len(q))
    k_f = final_pose_frame(d) if final_pose else None
    tw = []
    style = resolve_style(style, path)
    if turns and STYLES[style]["turns"]:                 # ballet turns first: the other layers keep clear of them
        busy = src >= 0
        if k_f is not None:
            busy[max(0, k_f - int(2 * audio.FPS)):] = True
        tw = motif.plan_turns(d, q[:, 0], busy)
    in_turn = np.zeros(len(q), bool)
    for x in tw:
        in_turn[x["k"][0]:x["k"][3]] = True
    dev = []
    if motifs:                                           # motif and development, before the chorus copy
        q, fast, dev = motif.develop(q, fast, d, seed=seed, skip=(src >= 0) | in_turn)
    ramp = int(round(60.0 / d["bpm"] * audio.FPS))       # one beat
    q = repeat.apply(q, src, ramp)                       # a returning chorus is danced with the same phrase
    fast = None if fast is None else repeat.apply(fast, src, ramp)
    st_turns = []
    if stage:                                            # prototype: J1 faces every part of the audience, phrase by phrase
        face, st_turns = stagelayer.plan(d, seed=seed, T=len(q))
        q = stagelayer.apply(q, face, active=~in_turn)
    home = mean.astype(float).copy()
    home[[0, 3, 5]] = 0.0
    bt = cpg_phase(d["F"], d["bpm"]) if beat_layer_on else None
    _, C = load_model()
    if bt is not None and fast is not None:              # v4: learned accent amplitudes
        bt = (*bt, learned_amp(fast, C["fast_ref"]))
    hw = hold_windows(bt[0], bt[1], d["music_on"], d["music_off"], seed, bt[2] if len(bt) > 2 else None) \
        if bt is not None and holds else []
    hw = repeat.map_holds(hw, src)
    hw = [h for h in hw if not any(t["k"][0] - audio.FPS <= h[0] <= t["k"][3] for t in tw)]
    fg, figs = [], None
    if figures and bt is not None:                       # prototype: named figures on the eights of the phrase
        busy = in_turn.copy()
        if k_f is not None:
            busy[max(0, k_f - int(2 * audio.FPS)):] = True
        gm = re.match(r"m([A-Z]{2})\d", Path(path).name)       # AIST genre code from the file name, if any
        fg = figlayer.plan(d, busy, T=len(q), seed=seed, showcase=showcase, genre=gm.group(1) if gm else None)
        figs = figlayer.render(fg, d, len(q))
        hw = [h for h in hw if not any(f["k"][0] - audio.FPS <= h[0] <= f["k"][1] for f in fg)]
    if k_f is not None:                                  # end on the last strong beat and hold the pose
        hw = [h for h in hw if h[1] < k_f - audio.FPS * 0.5]
        q = postprocess_final(q.astype(float), home, k_f, beat=bt, music=d, holds=hw, turns=tw, style=style, figs=figs)
    else:
        q = postprocess(q.astype(float), home, beat=bt, music=d, holds=hw, turns=tw, style=style, figs=figs)
    fs = audio.FPS
    t = np.arange(q.shape[0]) / fs
    if lead_ms:                      # whole dance lead_ms earlier: the accents read better as "on" the beat to the
        ts = t + lead_ms / 1000.0    # eye; a time shift keeps every speed/acceleration limit (0 in the paper)
        q = np.stack([np.interp(ts, t, q[:, j]) for j in range(q.shape[1])], 1)
    beats = d["beats"][(d["beats"] > d["music_on"] + 1.5) & (d["beats"] < d["music_off"] - 1.5)]
    kin = mins(t, joint_speed(q, fs), fs)
    mv = re.search(r"_v(\d+)", str(C.get("data", "")))      # model version = training data version (v5 = v4 net + teacher v5)
    rep = dict(model=f"v{mv.group(1) if mv else C.get('version', 1)}, {C['step']} adım", file=Path(path).name, duration_s=round(float(t[-1]), 2), bpm=round(d["bpm"], 1), seed=int(seed), sampling=sampling, segments=sinfo["segments"] if sinfo else None,
               guidance=guidance, beat_layer=bool(beat_layer_on), beat_score=round(beat_score(beats, kin), 3),
               style=style, holds=len(hw), stage_turns=[dict(t_s=[round(x["k"][0] / fs, 2), round(x["k"][1] / fs, 2)], to_deg=x["to"]) for x in st_turns], figures=[dict(name=f["name"], name_tr=figlayer.FIG_TR[f["name"]], mirror=f["mirror"], t_s=[round(f["k"][0] / fs, 2), round(f["k"][1] / fs, 2)]) for f in fg], motifs=[dict(t_s=list(x["t"]), kind=x["kind"], name=motif.DEV_TR[x["kind"]], motif_s=list(x["motif"])) for x in dev], turns_s=[[round(k / fs, 2) for k in x["k"]] for x in tw], final_pose_s=None if k_f is None else [round(k_f / fs, 2), round(d["music_off"] + FINAL_HOLD_AFTER, 2), round(d["music_off"] + FINAL_HOLD_AFTER + FINAL_RETURN, 2)], holds_s=[[round(a / fs, 2), round(b / fs, 2)] for a, b in hw], downbeat_s=round(float(d["beats_all"][d["downbeat"]]), 3) if len(d["beats_all"]) else 0.0, repeats=[dict(src_s=[round(float(d["beats_all"][p["src"][0]]), 2), round(float(d["beats_all"][p["src"][1]]), 2)], dst_s=[round(float(d["beats_all"][p["dst"][0]]), 2), round(float(d["beats_all"][min(p["dst"][1], len(d["beats_all"]) - 1)]), 2)], similarity=round(p["score"], 2)) for p in rp], beat_lock=round(beat_lock(q, d["F"]), 3), beat_lock2=round(beat_lock(q, d["F"], harm=2), 3),
               mean_speed_deg_s=round(float(joint_speed(q, fs).mean()), 1),
               j1_range_deg=[round(float(q[:, 0].min())), round(float(q[:, 0].max()))],
               music_s=[round(d["music_on"], 2), round(d["music_off"], 2)],
               sections_s=d.get("sections", []), **robot.check(q, 1 / fs),
               lead_ms=float(lead_ms), compute_s=round(time.time() - t0, 1))
    return dict(fps=fs, q=np.round(q, 3).tolist(), beats=np.round(d["beats"], 3).tolist(), home=home.tolist(),
                chain=robot.CHAIN, report=rep)


def save(res, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    q = np.asarray(res["q"])
    t = np.arange(q.shape[0]) / res["fps"]
    beat = np.zeros(q.shape[0])
    b = np.asarray(res["beats"])
    beat[np.clip(np.round(b * res["fps"]).astype(int), 0, q.shape[0] - 1)] = 1
    np.savetxt(out / "dance_joints_30Hz.csv", np.column_stack([t, q, beat]), delimiter=",", fmt="%.4f",
               header="t_s,J1_deg,J2_deg,J3_deg,J4_deg,J5_deg,J6_deg,beat", comments="")
    p = robot.flange_xyz(q) * 1000.0                    # TCP (flange centre, no tool) in the base frame [mm]
    v = np.linalg.norm(np.gradient(p, 1.0 / res["fps"], axis=0), axis=1)
    np.savetxt(out / "dance_tcp_30Hz.csv", np.column_stack([t, p, v, beat]), delimiter=",", fmt="%.4f",
               header="t_s,X_mm,Y_mm,Z_mm,TCP_speed_mm_s,beat", comments="")
    (out / "dance.json").write_text(json.dumps(res), encoding="utf8")
    return out


# English for the command line (the web interface translates these itself)
MSG_EN = [(r"^müzik okunuyor ve vuruşlar bulunuyor$", "reading the music and tracking the beats"),
          (r"^dans üretiliyor \((\d+) s müzik, (\d+) BPM\)$", r"generating the dance (\1 s of music, \2 BPM)")]
MOTIF_EN = {"repeat": "repeat", "mirror": "mirror (other side of the stage)", "retrograde": "retrograde", "bigger": "bigger",
            "smaller": "smaller", "lower": "lower level", "higher": "higher level", "mirror+bigger": "mirror + bigger"}


def msg_en(m):
    for pat, rep in MSG_EN:
        if re.match(pat, m):
            return re.sub(pat, rep, m)
    return m


def report_en(rep):
    """report with English names (model steps, motif developments; figures keep their English key only)"""
    rep = dict(rep)
    rep["model"] = str(rep.get("model", "")).replace("adım", "steps")
    rep["motifs"] = [dict(m, name=MOTIF_EN.get(m["kind"], m["kind"])) for m in rep.get("motifs", [])]
    rep["figures"] = [{k: v for k, v in f.items() if k != "name_tr"} for f in rep.get("figures", [])]
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-beat", action="store_true", help="without the CPG beat layer (model only)")
    ap.add_argument("--stage", action="store_true", help="use the whole stage: J1 turns to every part of the audience")
    ap.add_argument("--figures", action="store_true", help="named dance figures (grapevine, kick, ...)")
    ap.add_argument("--lead-ms", type=float, default=0.0,
                    help="move the whole dance this many ms earlier (e.g. 120: accents look on the beat; 0 in the paper)")
    a = ap.parse_args()
    res = generate(a.file, a.seed, a.guidance, a.steps, progress=lambda m: print(msg_en(m), flush=True),
                   beat_layer_on=not a.no_beat, stage=a.stage, figures=a.figures, lead_ms=a.lead_ms)
    res["report"] = report_en(res["report"])
    out = save(res, a.out or HERE / "results" / f"{Path(a.file).stem}_s{a.seed}")
    r = res["report"]
    print(f"style {r['style']}, tempo {r['bpm']} BPM, {r['duration_s']} s, seed {r['seed']}, beat lock {r['beat_lock2']}, "
          f"mean joint speed {r['mean_speed_deg_s']} deg/s, within joint ranges: {'yes' if r['in_range'] else 'NO'}")
    print(f"sections at {r['sections_s']} s; {len(r['repeats'])} repeated passage(s); {r['holds']} holds; "
          f"{len(r['motifs'])} motif developments; {len(r['turns_s'])} turn(s); {len(r['stage_turns'])} stage facing(s); "
          f"{len(r['figures'])} figure(s); J1 range {r['j1_range_deg']} deg")
    print("written", out)


if __name__ == "__main__":
    main()
