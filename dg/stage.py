"""Stage layer (prototype, 14 Dec 2026): J1 turns the dancer to every part of the audience.

The learned J1 follows where the AIST++ dancers travel on the floor, which is little in short basic dances, so the
generated dances face a narrow part of the audience (J1 range about 75 deg, slow std about 17 deg). A solo dancer turns
to the whole audience while repeating a movement with the body; here J1 does that while J2-J6 keep dancing.

Plan: the audience is split into sectors (centers SECTORS, deg, 0 = front). Every half phrase (two eights inside a
section; the AIST songs are only 30-54 s long) faces one sector; the next turns to another sector, starting on count 1
and taking 4 counts (8 if the turn is large, so that J1 stays within FACING_SHARE of its limits). The order starts at
the front, goes to one far side, then to the near sector of the other side, the other far side and the remaining near
sector, so every sector is visited before one repeats.
The learned J1 is kept on top, scaled by KEEP, so the dancer's own travel and turns still show.
"""
import numpy as np

from . import audio, robot

SECTORS = np.array([-90.0, -45.0, 0.0, 45.0, 90.0])     # [deg] audience sectors (0 = front)
KEEP = 0.5                                               # share of the learned J1 (around its mean) kept on top
FACING_SHARE = 0.6                                       # the facing turn alone uses at most 60 % of J1's v and a
EIGHT = 8
EIGHTS_PER_FACING = 2                                    # a new facing every half phrase (16 counts)


def _phrases(d):
    beats = np.asarray(d["beats_all"], float)
    st = np.arange(d["downbeat"] % EIGHT, len(beats) - EIGHT, EIGHT)
    st = st[(beats[st] >= d["music_on"] + 1.0) & (beats[st] <= d["music_off"] - 4.0)]
    if st.size == 0:
        return []
    sec = np.searchsorted(beats, np.r_[d.get("sections", [])]) if d.get("sections") else np.zeros(0, int)
    sec_of = np.searchsorted(sec, st, side="right")
    out = []
    for s in np.unique(sec_of):
        E = list(st[sec_of == s])
        out += [E[i:i + EIGHTS_PER_FACING] for i in range(0, len(E), EIGHTS_PER_FACING)]
    return out


def order(n, seed=0, key=0):
    """n sector indices: front, one far side, the near sector of the other side, the other far side, the remaining near
    sector, then again (the side that comes first is seeded); four facings already reach both far sides"""
    sgn = 1 if np.random.default_rng([4000 + seed, key]).random() < 0.5 else -1
    seq = [0.0, 90.0 * sgn, -45.0 * sgn, -90.0 * sgn, 45.0 * sgn]
    idx = [int(np.argmin(np.abs(SECTORS - x))) for x in seq]
    return [idx[i % len(idx)] for i in range(n)]


def plan(d, seed=0, fs=audio.FPS, T=None):
    """-> facing target J1 (T,) [deg] and the list of turns dict(k=(k0, k1), to=deg)"""
    beats = np.asarray(d["beats_all"], float)
    T = T or int(round(d["music_off"] * fs)) + 1
    t = np.arange(T) / fs
    P = _phrases(d)
    face = np.zeros(T)
    if len(P) < 2:
        return face, []
    idx = order(len(P), seed, int(100 * d["music_off"]))
    V, A = FACING_SHARE * robot.V_MAX[0], FACING_SHARE * robot.A_MAX[0]
    cur, turns = 0.0, []
    for g, i in zip(P, idx):
        tgt = float(SECTORS[i])
        e = g[0]
        delta = abs(tgt - cur)
        need = max(np.pi / 2 * delta / V, np.pi * np.sqrt(delta / (2 * A)))     # raised-cosine move: peak v and a
        per = float(np.median(np.diff(beats[e:e + 5])))
        n = 4 if need <= 4 * per else 8
        k0 = int(round(beats[e] * fs))
        k1 = int(round(beats[min(e + n, len(beats) - 1)] * fs))
        x = np.clip((t[k0:] - t[k0]) / max(t[k1] - t[k0], 1e-6), 0, 1) if k1 > k0 else np.ones(T - k0)
        face[k0:] = cur + (tgt - cur) * (0.5 - 0.5 * np.cos(np.pi * x))
        turns.append(dict(k=(k0, k1), to=tgt))
        cur = tgt
    return face, turns


def apply(q, face, active=None):
    """J1 = facing + KEEP x (learned J1 - its mean); active (T,) bool: frames where the layer acts (False: learned J1)"""
    q = np.array(q, float)
    j1 = q[:, 0]
    new = face[:len(q)] + KEEP * (j1 - j1.mean())
    if active is not None:
        w = np.convolve(active[:len(q)].astype(float), np.ones(31) / 31, mode="same")      # 1 s blend at the edges
        new = w * new + (1 - w) * j1
    q[:, 0] = new
    return q


def coverage(q, fs=audio.FPS, on=0.0, off=None, min_share=0.05):
    """share of SECTORS that J1 faces (nearest sector) for at least min_share of the music, J1 range, slow std"""
    from scipy.signal import butter, filtfilt
    t = np.arange(len(q)) / fs
    m = (t >= on + 2) & (t <= (off if off is not None else t[-1]) - 2)
    j1 = np.asarray(q)[m, 0]
    near = np.argmin(np.abs(j1[:, None] - SECTORS[None]), 1)
    share = np.bincount(near, minlength=len(SECTORS)) / max(1, len(j1))
    slow = filtfilt(*butter(2, 0.3 / (fs / 2)), j1) if len(j1) > 30 else j1
    return dict(sectors=int((share >= min_share).sum()), share=np.round(share, 2).tolist(),
                j1_range=float(np.ptp(j1)), j1_slow_std=float(slow.std()))
