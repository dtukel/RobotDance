"""Figure layer (prototype, 14 Dec 2026): named dance figures placed on the eights of the musical phrase.

A figure is a joint-offset template in BEATS (counts), added to the commanded motion like the CPG accents; the joints
it uses mute the CPG accents while it runs. Its time axis is the tracked beat grid, so its accents land on the counts
at any tempo; its amplitude is bounded by the tempo like the accents (eq. (7) of the paper), and the final limit
filter keeps every limit as before.

Figures (robot versions of dance figures):
  grapevine  8 counts: four side steps (J1 +-8 deg each, a step in half a beat, then still), the "cross" as a J4 sway
             and a small knee dip (J2) on every step; four steps out, four back.
  kick       4 counts: kick on count 2 and on count 4 (J3 opens, J5 flicks, J2 leans in; extension over 3/4 beat),
             the second kick to the other side (J1).
  circle     8 counts: the flange draws a circle on the floor plan: J1 sideways, J2/J3 reach out and in.

  huit, appel  Paso Doble (cape figure eight with J6; stamp on count 2); whisk  Samba/Waltz (side, dip on the "a");
  natural_turn  Waltz turn with rise and fall, adapted to 4/4; chasse_flick  Jive (three small steps, flick of J5);
  twizzle  ice dance (wrist spin with J4 + J6, as far as the speed limits allow, and back).
  step_serpentine, step_circular, step_midline, step_diagonal  16 counts: the step-sequence patterns of solo ice dance
  as floor geometries of the flange (J1 angle + J2/J3 reach), with a knee dip on every count and a J4 sway; at most
  one step sequence per dance, as in a competition program; a phrase with a step sequence answers it mirrored in
  eights 3-4. The figure names come
  from the British Dance Council solo syllabi and the U.S. Figure Skating solo dance handbook; the robot versions are
  our own simplified interpretations, not the technique-book descriptions.

Placement grammar: phrases of four eights from the downbeat, inside each section (novelty boundaries). The first eight
of a phrase carries a figure, the fourth eight answers with the mirrored figure; eights 2 and 3 stay as generated (music
dependence kept). The figure of a phrase follows its energy (loudness + onset strength, ranked within the song): the
quietest third -> a calm figure (circle, huit, natural turn), the middle -> grapevine, whisk, chasse + flick, the
loudest -> kick, appel, twizzle. Among them the style decides (FIG_STYLE): a figure scores by how close the song's
tempo is to its dance's tempo and whether the song's genre (from the AIST file name, if known) fits it; a figure
already used scores lower, so the figures vary.
"""
import numpy as np

from . import audio, robot

EIGHT = 8
MIRROR = np.array([-1, 1, 1, -1, 1, -1], float)       # J1, J4, J6 change sign
SHARE = 0.6                                           # a figure alone uses at most 60 % of a joint's v and a limit


def _smooth(x):
    """0 -> 1 raised-cosine step for x in [0, 1]"""
    x = np.clip(x, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def grapevine(u):
    """u: beat position 0..8 -> offsets (len(u), 6) [deg]"""
    out = np.zeros((len(u), 6))
    step = 8.0
    for i in range(8):
        sgn = 1.0 if i < 4 else -1.0                   # four steps out, four back
        out[:, 0] += sgn * step * _smooth((u - i) / 0.5)
        out[:, 3] += (10.0 if i % 2 == 0 else -10.0) * np.sin(np.pi * np.clip(u - i, 0, 1))    # cross: J4 sway
        out[:, 1] += 3.0 * np.sin(np.pi * np.clip(u - i, 0, 1)) ** 2                          # knee dip
    return out


def kick(u):
    """u: 0..4; kicks peak on counts 2 and 4 (u = 1 and 3). Robot version: the extension takes 3/4 of a beat and ends
    on the count, held for 1/4 beat, then the arm folds back over 3/4 beat (a human kick in 1/4 beat would exceed the
    acceleration limits of J2/J3 at street-dance tempi, so the bound of render() would shrink it to a third)"""
    out = np.zeros((len(u), 6))
    for c, side in ((1.0, 1.0), (3.0, -1.0)):
        x = u - c                                       # 0 on the count
        ext = np.where((x > -0.75) & (x <= 0), _smooth((x + 0.75) / 0.75), 0.0) + \
            np.where((x > 0) & (x <= 0.25), 1.0, 0.0) + np.where((x > 0.25) & (x < 1.0), 1.0 - _smooth((x - 0.25) / 0.75), 0.0)
        out[:, 2] += -28.0 * ext                         # J3 opens on the count
        out[:, 4] += -35.0 * ext                         # J5 flick (the "foot")
        out[:, 1] += 6.0 * ext                           # J2 leans into the kick
        out[:, 0] += side * 12.0 * np.sin(np.pi * np.clip((u - c + 1.0) / 2.0, 0, 1))         # J1 to the side
    return out


def circle(u):
    """u: 0..8; one circle of the flange on the floor plan"""
    out = np.zeros((len(u), 6))
    ph = 2 * np.pi * u / 8.0
    env = _smooth(u / 1.0) * _smooth((8.0 - u) / 1.0)
    out[:, 0] = 25.0 * np.sin(ph) * env                  # sideways
    r = (1.0 - np.cos(ph)) * 0.5 * env                   # 0 -> 1 -> 0: reach out and back in
    out[:, 1] = 12.0 * r                                 # J2 forward
    out[:, 2] = -14.0 * r                                # J3 opens: the reach grows
    return out


def _bump(x, w):
    """raised-cosine bump: 1 at x = 0, 0 for |x| >= w"""
    return np.where(np.abs(x) < w, 0.5 + 0.5 * np.cos(np.pi * x / w), 0.0)


def huit(u):
    """Paso Doble "huit" (the cape figure eight), 8 counts: the flange draws a figure eight, J6 swirls the cape"""
    ph = 2 * np.pi * u / 8.0
    env = _smooth(u / 1.0) * _smooth((8.0 - u) / 1.0)
    out = np.zeros((len(u), 6))
    out[:, 0] = 22.0 * np.sin(ph) * env                  # side to side once
    out[:, 1] = 8.0 * np.sin(2 * ph) * env               # forward/back twice: the eight
    out[:, 2] = -10.0 * np.sin(2 * ph) * env
    out[:, 5] = 45.0 * np.sin(ph) * env                  # the cape
    return out


def appel(u):
    """Paso Doble "appel" (stamp), 4 counts: the arm drops over 3/4 beat to land on count 2 (a sharper drop would be
    cut down by the acceleration limits), holds through count 3 and releases over counts 3-4"""
    out = np.zeros((len(u), 6))
    drop = _smooth((u - 0.25) / 0.75) * (u < 2.0) + (u >= 2.0) * (1.0 - _smooth((u - 2.0) / 2.0))
    out[:, 1] = 12.0 * drop                              # J2: down on the count
    out[:, 2] = 18.0 * drop                              # J3 folds: the arm sinks
    out[:, 4] = 22.0 * drop                              # J5: the tool looks down at the floor
    return out


def whisk(u):
    """Samba / Waltz whisk, 4 counts ("1 a 2" to each side): side step, cross dip on the "a", up on the count"""
    out = np.zeros((len(u), 6))
    for c, side in ((0.0, 1.0), (2.0, -1.0)):
        out[:, 0] += side * 10.0 * (_smooth((u - c) / 0.5) - _smooth((u - c - 1.0) / 1.0))
        out[:, 1] += 6.0 * _bump(u - c - 0.75, 0.5)      # dip on the "a"
        out[:, 3] += side * 12.0 * _bump(u - c - 0.75, 0.6)
    return out


def natural_turn(u):
    """Waltz natural turn with rise and fall, adapted to 4/4, 8 counts: the body turns 45 deg over a bar and back
    (reverse turn) over the next; down on count 1 of each bar, rising through 2-3, lowering at the end of 4"""
    out = np.zeros((len(u), 6))
    out[:, 0] = 45.0 * (_smooth(u / 4.0) - _smooth((u - 4.0) / 4.0))
    bar = np.mod(u, 4.0)
    rf = -np.cos(2 * np.pi * bar / 4.0)                  # -1 on count 1 (down) .. +1 on count 3 (up)
    env = _smooth(u / 0.5) * _smooth((8.0 - u) / 0.5)
    out[:, 1] = -7.0 * rf * env                          # rise: J2 back, J3 open; fall: forward, folded
    out[:, 2] = -9.0 * rf * env
    return out


def chasse_flick(u):
    """Jive chasse (quick-a-quick, three small steps) to each side, then a flick on count 4, 4 counts"""
    out = np.zeros((len(u), 6))
    for c, side in ((0.0, 1.0), (2.0, -1.0)):
        for k, dt in enumerate((0.25, 0.75, 1.25)):      # 1 a 2 / 3 a 4
            out[:, 0] += side * 5.0 * _smooth((u - c - dt + 0.25) / 0.5)
        out[:, 0] -= side * 15.0 * _smooth((u - c - 1.25) / 0.75)              # back to the middle
        out[:, 1] += 3.0 * sum(_bump(u - c - dt, 0.25) for dt in (0.25, 0.75, 1.25))   # small bounce per step
    out[:, 4] += -30.0 * _bump(u - 3.25, 0.75)           # flick of the "foot" (J5) after count 4
    out[:, 2] += -12.0 * _bump(u - 3.25, 0.75)
    return out


def twizzle(u):
    """ice-dance twizzle, robot version, 8 counts: the wrist spins one way (J4 and J6 together) and back. A full
    360 deg turn in a few beats exceeds the J4/J6 speed limit, so the bound of render() sets how far it turns"""
    out = np.zeros((len(u), 6))
    spin = _smooth(u / 4.0) - _smooth((u - 4.0) / 4.0)          # four counts each way
    out[:, 5] = 360.0 * spin
    out[:, 3] = 120.0 * spin
    out[:, 1] = -4.0 * spin                              # a little lift during the spin
    return out


def _steps(u, L):
    """small knee dip (J2) on every count: the steps of a step sequence"""
    return 2.5 * np.sin(np.pi * np.clip(np.mod(u, 1.0), 0, 1)) ** 2 * (u < L)


def _stepseq(u, j1, r, L=16.0):
    """step sequence on a floor geometry, robot version: J1 angle j1(u) [deg] and reach r(u) in [-1, 1] (+ out to the
    audience, - in) of the flange on the floor plan, a dip on each count, the body sways on the J4 every two counts"""
    env = _smooth(u / 1.0) * _smooth((L - u) / 1.0)
    out = np.zeros((len(u), 6))
    out[:, 0] = j1 * env
    out[:, 1] = 13.0 * r * env + _steps(u, L) * env
    out[:, 2] = -16.0 * r * env
    out[:, 3] = 8.0 * np.sin(np.pi * u / 2.0) * env
    return out


def step_serpentine(u):
    """serpentine step sequence, 16 counts: three lobes from side to side while travelling out and back"""
    return _stepseq(u, 30.0 * np.sin(3 * np.pi * u / 16.0), (1 - np.cos(2 * np.pi * u / 16.0)) / 2)


def step_circular(u):
    """circular step sequence, 16 counts: the flange goes round one circle in front of the robot"""
    th = 2 * np.pi * u / 16.0
    return _stepseq(u, 40.0 * np.sin(th), 1.0 - np.cos(th) - 0.5)


def step_midline(u):
    """midline step sequence, 16 counts: straight out along the axis to the audience and back (J1 stays)"""
    sn = np.sin(np.pi * u / 8.0)                          # out to +1 in the first half, in to -0.6 in the second
    return _stepseq(u, 0.0 * u, sn * (0.8 + 0.2 * sn))


def step_diagonal(u):
    """diagonal step sequence, 16 counts: straight out to one front corner and back (J1 and reach together)"""
    s = (1 - np.cos(2 * np.pi * u / 16.0)) / 2
    return _stepseq(u, 30.0 * s, 1.4 * s - 0.4)


# name: (template, length in counts, joints used, share of the limits, energy class 0 calm / 1 middle / 2 strong)
FIGURES = {"grapevine": (grapevine, 8, np.array([1, 1, 0, 1, 0, 0], bool), SHARE, 1),
           "kick": (kick, 4, np.array([1, 1, 1, 0, 1, 0], bool), 0.8, 2),
           "circle": (circle, 8, np.array([1, 1, 1, 0, 0, 0], bool), SHARE, 0),
           "huit": (huit, 8, np.array([1, 1, 1, 0, 0, 1], bool), SHARE, 0),
           "appel": (appel, 4, np.array([0, 1, 1, 0, 1, 0], bool), 0.8, 2),
           "whisk": (whisk, 4, np.array([1, 1, 0, 1, 0, 0], bool), SHARE, 1),
           "natural_turn": (natural_turn, 8, np.array([1, 1, 1, 0, 0, 0], bool), SHARE, 0),
           "chasse_flick": (chasse_flick, 4, np.array([1, 1, 1, 0, 1, 0], bool), 0.8, 1),
           "twizzle": (twizzle, 8, np.array([0, 1, 0, 1, 0, 1], bool), 0.95, 2),
           "step_serpentine": (step_serpentine, 16, np.array([1, 1, 1, 1, 0, 0], bool), SHARE, 1),
           "step_circular": (step_circular, 16, np.array([1, 1, 1, 1, 0, 0], bool), SHARE, 0),
           "step_midline": (step_midline, 16, np.array([0, 1, 1, 1, 0, 0], bool), SHARE, 2),
           "step_diagonal": (step_diagonal, 16, np.array([1, 1, 1, 1, 0, 0], bool), SHARE, 1)}
STEPSEQ = {"step_serpentine", "step_circular", "step_midline", "step_diagonal"}
FIG_TR = dict(grapevine="yan adım (grapevine)", kick="tekme", circle="zemin dairesi", huit="huit (pelerin sekizi, Paso)",
              appel="appel (ayak vuruşu, Paso)", whisk="whisk (Samba/Vals)", natural_turn="natural turn, rise & fall (Vals)",
              chasse_flick="chassé + flick (Jive)", twizzle="twizzle (buz dansı)",
              step_serpentine="adım dizisi: yılankavi", step_circular="adım dizisi: dairesel",
              step_midline="adım dizisi: orta hat", step_diagonal="adım dizisi: diyagonal")
# style of a figure: preferred tempo [BPM] (its dance's tempo, folded into the 80-130 BPM of the AIST songs) and the
# AIST genres whose movement vocabulary it fits (BR break, PO pop, LO lock, MH middle hip-hop, LH LA hip-hop, HO house,
# WA waack, KR krump, JS street jazz, JB ballet jazz)
FIG_STYLE = {"grapevine": dict(bpm=110, genres={"PO", "MH", "LH", "HO"}),
             "kick": dict(bpm=115, genres={"BR", "KR", "LO", "JS"}),
             "circle": dict(bpm=95, genres={"WA", "JB", "JS"}),
             "huit": dict(bpm=120, genres={"WA", "JS", "KR"}),          # Paso Doble 120-124
             "appel": dict(bpm=120, genres={"KR", "BR", "LO"}),         # Paso Doble
             "whisk": dict(bpm=100, genres={"HO", "PO", "JB"}),         # Samba 96-104
             "natural_turn": dict(bpm=88, genres={"JB", "WA"}),         # Waltz 84-90 (in 3/4)
             "chasse_flick": dict(bpm=125, genres={"LO", "HO", "PO", "MH"}),  # Jive 168-176, the fastest AIST songs
             "twizzle": dict(bpm=110, genres={"BR", "JB", "LH"}),
             # step sequences: any tempo of the AIST range (the tempo term is then a constant 0.5)
             "step_serpentine": dict(bpm=None, genres={"JS", "JB", "WA", "HO"}),
             "step_circular": dict(bpm=None, genres={"JB", "WA", "PO"}),
             "step_midline": dict(bpm=None, genres={"KR", "BR", "MH", "LH"}),
             "step_diagonal": dict(bpm=None, genres={"LO", "JS", "PO", "HO"})}
SHOWCASE = ["circle", "grapevine", "kick", "huit", "appel", "whisk", "natural_turn", "chasse_flick", "twizzle",
            "step_serpentine", "step_circular", "step_midline", "step_diagonal"]


def _peaks(name, period):
    """peak joint speed and acceleration of a figure at a beat period [s] (template sampled finely)"""
    fn, L = FIGURES[name][:2]
    u = np.linspace(0, L, int(L * 200) + 1)
    x = fn(u)
    dt = period / 200
    v = np.abs(np.gradient(x, dt, axis=0)).max(0)
    a = np.abs(np.gradient(np.gradient(x, dt, axis=0), dt, axis=0)).max(0)
    return v, a


def plan(d, busy=None, fs=audio.FPS, T=None, seed=0, showcase=False, genre=None):
    """-> list of dict(name, k=(k0, k1), e=eight index, mirror) for the song features d; busy (T,) bool: frames to avoid
    (turns, final pose). showcase: every eight gets the next figure of SHOWCASE (to see them all in one song).
    genre: AIST genre code (e.g. "BR") if known; the figure of a phrase is the best by energy class, tempo, genre and
    variety (a figure used before loses 1.2 per use)"""
    beats = np.asarray(d["beats_all"], float)
    if beats.size < 3 * EIGHT:
        return []
    T = T or int(round(d["music_off"] * fs)) + 1
    st = np.arange(d["downbeat"] % EIGHT, len(beats) - EIGHT, EIGHT)
    on, off = d["music_on"] + 2.0, d["music_off"] - 4.0
    st = st[(beats[st] >= on) & (beats[np.minimum(st + EIGHT, len(beats) - 1)] <= off)]
    if st.size == 0:
        return []
    sec = np.searchsorted(beats, np.r_[d.get("sections", [])]) if d.get("sections") else np.zeros(0, int)
    sec_of = np.searchsorted(sec, st, side="right")
    # section energy: loudness (dB) + onset strength, z-scored over the song's frames
    lev = np.asarray(d["level"], float)
    ons = np.asarray(d["F"][:, 32], float)
    en = (lev - lev.mean()) / (lev.std() + 1e-9) + (ons - ons.mean()) / (ons.std() + 1e-9)
    phrases = []                                         # phrases of up to four eights inside each section
    for s in np.unique(sec_of):
        E = list(st[sec_of == s])
        phrases += [E[i:i + 4] for i in range(0, len(E), 4)]
    e_ph = []
    for g in phrases:
        k0, k1 = int(beats[g[0]] * fs), int(beats[min(g[-1] + EIGHT, len(beats) - 1)] * fs)
        e_ph.append(float(en[k0:k1].mean()))
    rank = np.argsort(np.argsort(e_ph)) / max(1, len(e_ph) - 1) if len(e_ph) > 1 else np.array([0.5])
    out = []
    if showcase:
        i = 0
        free = -1
        for e in st:
            if e < free:
                continue
            sc = SHOWCASE if showcase is True else list(showcase)
            name = sc[i % len(sc)]
            L = FIGURES[name][1]
            if e + L >= len(beats) or beats[e + L] > off + 2.0:
                continue
            k0, k1 = int(round(beats[e] * fs)), int(round(beats[e + L] * fs))
            if busy is not None and busy[k0:min(k1, len(busy))].any():
                continue
            out.append(dict(name=name, k=(k0, k1), e=int(e), mirror=False))
            free = e + L
            i += 1
        return out
    rng = np.random.default_rng([3000 + seed, int(100 * d["music_off"])])
    jitter = {n: 0.3 * rng.random() for n in FIGURES}  # seeded tie-break, so seeds differ
    used = {n: 0 for n in FIGURES}
    for g, r in zip(phrases, rank):
        c = 0 if r < 1 / 3 else 1 if r < 2 / 3 else 2
        score = {}
        for n, f in FIGURES.items():                    # energy class, tempo, genre, and variety
            sty = FIG_STYLE[n]
            tempo = 0.5 if sty["bpm"] is None else np.exp(-((d["bpm"] - sty["bpm"]) / 15.0) ** 2)
            seq = 1.2 * sum(used[m] for m in STEPSEQ) if n in STEPSEQ else 0.0   # one step sequence per dance
            score[n] = (-1.0 * abs(f[4] - c) + tempo + (0.7 if genre in sty["genres"] else 0.0)
                        - 1.2 * used[n] - seq + jitter[n])
        name = max(score, key=score.get)
        used[name] += 1
        L = FIGURES[name][1]
        for j, mir in ((0, False), (4 - L // EIGHT, True)):  # answer in the last eight(s) of the phrase
            if j >= len(g) or (L > EIGHT and j + L // EIGHT > len(g)):
                continue
            e = g[j]
            if e + L >= len(beats):
                continue
            k0, k1 = int(round(beats[e] * fs)), int(round(beats[e + L] * fs))
            if busy is not None and busy[k0:min(k1, len(busy))].any():
                continue
            out.append(dict(name=name, k=(k0, k1), e=int(e), mirror=mir))
    return out


def render(figs, d, T, fs=audio.FPS):
    """-> offsets F (T, 6) [deg] and mute M (T, 6) in [0, 1] (CPG accents off on the joints a figure uses)"""
    beats = np.asarray(d["beats_all"], float)
    t = np.arange(T) / fs
    pos = np.interp(t, beats, np.arange(len(beats)))
    F, M = np.zeros((T, 6)), np.zeros((T, 6))
    for f in figs:
        fn, L, use, share = FIGURES[f["name"]][:4]
        k0, k1 = f["k"]
        k1 = min(k1, T)
        u = pos[k0:k1] - f["e"]
        x = fn(np.clip(u, 0, L))
        period = float(np.median(np.diff(beats[f["e"]:f["e"] + L + 1])))
        v, a = _peaks(f["name"], period)
        g = np.minimum(1.0, np.minimum(share * robot.V_MAX / np.maximum(v, 1e-9), share * robot.A_MAX / np.maximum(a, 1e-9)))
        x = x * g[None]
        if f["mirror"]:
            x = x * MIRROR
        F[k0:k1] += x
        r = max(2, int(0.5 * period * fs))                # accents fade out/in over half a beat around the figure
        m = np.zeros(T)
        m[k0:k1] = 1.0
        m = np.convolve(m, np.ones(r) / r, mode="same")
        M = np.maximum(M, m[:, None] * use[None])
    return F, np.clip(M, 0, 1)
