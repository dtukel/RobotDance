"""Synthetic test music (no copyright, made by this script).

    python examples/make_test_music.py [out.wav] [--bpm 120] [--seed 0]              # pop: drums, bass, chords
    python examples/make_test_music.py ballet_waltz.wav --style ballet [--bpm 138]  # ballet waltz, no drums
    python examples/make_test_music.py hiphop.wav --style hiphop [--bpm 92]         # hip-hop: swung drums, sub bass

pop, bars of 4 beats: intro 4 | verse 8 | chorus 8 | verse 8 | chorus 8 | outro 2.
ballet waltz, bars of 3 beats: intro 4 | A 16 | B 16 | A 16 | coda 4; bass on beat 1, chords on beats 2 and 3, a
legato melody with vibrato. Put "ballet" in the file name: the generator then picks its ballet style by itself.
hip-hop, bars of 4 beats: intro 4 | verse 8 | hook 8 | verse 8 | hook 8 | outro 2; boom-bap drums with swung
sixteenths, sub bass, minor chord stabs (a brighter lead in the hook).
"""
import argparse
import wave
from pathlib import Path

import numpy as np

FS = 22050


def tone(f, n, decay=None):
    t = np.arange(n) / FS
    y = np.sin(2 * np.pi * f * t)
    return y * (np.exp(-t / decay) if decay else 1.0)


def kick(n):
    t = np.arange(n) / FS
    return np.sin(2 * np.pi * (45 + 90 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.12)


def snare(n, rng):
    t = np.arange(n) / FS
    return (0.6 * rng.standard_normal(n) + 0.4 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t / 0.07)


def hat(n, rng):
    t = np.arange(n) / FS
    x = rng.standard_normal(n)
    x = np.diff(x, prepend=0.0)                                   # brighter noise
    return x * np.exp(-t / 0.02)


def make(bpm=120.0, seed=0):
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    form = [("intro", 4), ("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8), ("outro", 2)]
    nbars = sum(n for _, n in form)
    N = int((nbars * 4 * beat + 1.5) * FS)
    y = np.zeros(N)
    # chord roots (Hz) per bar: verse A minor - F - C - G, chorus F - G - C - A minor
    verse, chorus = [110.0, 87.31, 130.81, 98.0], [87.31, 98.0, 130.81, 110.0]
    minor = {110.0}
    bar = 0
    for part, nb in form:
        for b in range(nb):
            t0 = bar * 4 * beat
            root = (chorus if part == "chorus" else verse)[b % 4]
            third = root * (2 ** (3 / 12) if root in minor else 2 ** (4 / 12))
            loud = {"intro": 0.5, "verse": 0.8, "chorus": 1.0, "outro": 0.6}[part]
            # pad: three-note chord over the bar (louder and brighter in the chorus)
            n = int(4 * beat * FS)
            s = int(t0 * FS)
            env = np.minimum(1, np.arange(n) / (0.05 * FS)) * np.minimum(1, (n - np.arange(n)) / (0.1 * FS))
            pad = sum(tone(2 * f, n) for f in (root, third, root * 1.5)) / 3
            if part == "chorus":
                pad += 0.4 * tone(4 * root, n)
            y[s:s + n] += 0.10 * loud * env * pad
            for k in range(8):                                    # eighth notes
                tk = t0 + k * beat / 2
                s = int(tk * FS)
                if part != "intro" or k % 2 == 0:
                    y[s:s + int(0.05 * FS)] += 0.12 * loud * hat(int(0.05 * FS), rng)
                if k % 2 == 0:
                    q = k // 2                                    # beat in the bar
                    if part != "intro" and (q in (0, 2) or (part == "chorus" and k == 6)):
                        y[s:s + int(0.35 * FS)] += 0.9 * loud * kick(int(0.35 * FS))
                    if q in (1, 3) and part not in ("intro",):
                        y[s:s + int(0.2 * FS)] += 0.45 * loud * snare(int(0.2 * FS), rng)
                    if part in ("verse", "chorus", "outro"):     # bass on every beat (octave jump in the chorus)
                        fb = root / 2 * (2 if part == "chorus" and q % 2 else 1)
                        y[s:s + int(0.9 * beat * FS)] += 0.35 * loud * tone(fb, int(0.9 * beat * FS), 0.25)
            bar += 1
    end = int(bar * 4 * beat * FS)                                 # final chord ringing out
    y[end:end + int(1.4 * FS)] += 0.2 * tone(220.0, int(1.4 * FS), 0.5)
    return (0.9 * y / np.max(np.abs(y))).astype(np.float32)


def note(f, n, vib=True):
    """soft legato tone with vibrato and a few harmonics (string/flute-like)"""
    t = np.arange(n) / FS
    ph = 2 * np.pi * f * t + (0.004 * f / 5.5 * np.sin(2 * np.pi * 5.5 * t) if vib else 0.0) * np.minimum(1, t / 0.3)
    y = np.sin(ph) + 0.3 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)
    env = np.minimum(1, t / 0.08) * np.minimum(1, (n - np.arange(n)) / (0.12 * FS))
    return y * env


def make_ballet(bpm=138.0, seed=0):
    beat = 60.0 / bpm
    hz = lambda m: 440.0 * 2 ** ((m - 69) / 12)                    # noqa: E731  MIDI note -> Hz
    # chords per bar (MIDI roots, minor flag): A in D major, B in B minor
    A = [(50, 0), (55, 0), (57, 0), (50, 0), (52, 1), (57, 0), (50, 0), (50, 0)]
    B = [(47, 1), (54, 0), (47, 1), (54, 0), (43, 0), (50, 0), (52, 1), (57, 0)]
    mel_A = [[74, 78, 81], [79, 78, 76], [73, 76, 81], [78, 74, 74], [76, 79, 83], [81, 79, 76], [78, 76, 73], [74, 74, 74]]
    mel_B = [[71, 74, 78], [78, 76, 73], [71, 74, 79], [78, 73, 73], [71, 74, 79], [78, 76, 74], [76, 79, 76], [73, 76, 81]]
    form = [("intro", A[:4], None, 0.5), ("A", A * 2, mel_A * 2, 0.85), ("B", B * 2, mel_B * 2, 1.0),
            ("A", A * 2, mel_A * 2, 0.85), ("coda", [(50, 0)] * 4, [[74, 0, 0], [78, 0, 0], [81, 0, 0], [86, 0, 0]], 0.7)]
    nbars = sum(len(c) for _, c, _, _ in form)
    N = int((nbars * 3 * beat + 2.5) * FS)
    y = np.zeros(N)
    bar = 0
    for part, chords, mel, loud in form:
        for b, (root, minor) in enumerate(chords):
            t0 = bar * 3 * beat
            third = root + (3 if minor else 4)
            s = int(t0 * FS)
            n = int(0.95 * beat * FS)
            y[s:s + n] += 0.45 * loud * tone(hz(root - 12), n, 0.45)            # "oom"
            for k in (1, 2):                                                  # "pah pah"
                sk = int((t0 + k * beat) * FS)
                ch = sum(tone(hz(m), int(0.5 * beat * FS), 0.18) for m in (root + 12, third + 12, root + 19)) / 3
                y[sk:sk + len(ch)] += 0.22 * loud * ch
            if mel is not None:                                               # melody, one note per beat
                for k, m in enumerate(mel[b]):
                    if m:
                        sk = int((t0 + k * beat) * FS)
                        L = int((0.98 * beat if k < 2 else 1.1 * beat) * FS)
                        L = min(L, N - sk)
                        y[sk:sk + L] += 0.30 * loud * note(hz(m), L)
            bar += 1
    end = int(bar * 3 * beat * FS)
    y[end:end + int(2.0 * FS)] += 0.4 * sum(note(hz(m), int(2.0 * FS)) for m in (50, 62, 66, 69)) / 4
    return (0.9 * y / np.max(np.abs(y))).astype(np.float32)


def make_hiphop(bpm=92.0, seed=0):
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    hz = lambda m: 440.0 * 2 ** ((m - 69) / 12)                    # noqa: E731
    form = [("intro", 4), ("verse", 8), ("hook", 8), ("verse", 8), ("hook", 8), ("outro", 2)]
    roots = [45, 45, 41, 43]                                       # A minor - A minor - F - G
    nbars = sum(n for _, n in form)
    N = int((nbars * 4 * beat + 1.5) * FS)
    y = np.zeros(N)
    sw = 0.62                                                      # swing: second sixteenth of each pair late

    def add(t, x, g):
        s = int(t * FS)
        L = min(len(x), N - s)
        y[s:s + L] += g * x[:L]
    bar = 0
    for part, nb in form:
        loud = {"intro": 0.55, "verse": 0.85, "hook": 1.0, "outro": 0.6}[part]
        for b in range(nb):
            t0 = bar * 4 * beat
            r = roots[b % 4]
            for k in range(16):                                    # sixteenths, swung in pairs
                tk = t0 + (k // 2) * beat / 2 + (k % 2) * sw * beat / 2
                if part != "intro" and k in (0, 7, 10) or (part == "hook" and k == 14):
                    add(tk, kick(int(0.4 * FS)), 1.0 * loud)
                if part != "intro" and k in (4, 12):
                    add(tk, snare(int(0.25 * FS), rng), 0.7 * loud)
                if k % 2 == 0 or part == "hook":
                    add(tk, hat(int(0.04 * FS), rng), (0.16 if k % 4 == 0 else 0.10) * loud)
            if part != "intro":                                    # sub bass following the kick
                for k, L in ((0, 1.4), (7, 0.5), (10, 1.2)):
                    tk = t0 + (k // 2) * beat / 2 + (k % 2) * sw * beat / 2
                    add(tk, tone(hz(r - 12), int(L * beat * FS), 0.6), 0.5 * loud)
            for k in (2, 6):                                       # minor chord stabs on the off-beats
                tk = t0 + k * beat / 2
                st = sum(tone(hz(m), int(0.3 * beat * FS), 0.12) for m in (r + 12, r + 15, r + 19)) / 3
                add(tk, st, 0.25 * loud)
            if part == "hook":                                     # lead riff in the hook
                for k, m in enumerate((r + 24, r + 27, r + 31, r + 27)):
                    add(t0 + k * beat, note(hz(m), int(0.8 * beat * FS), vib=False), 0.18)
            bar += 1
    return (0.9 * y / np.max(np.abs(y))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="test_music_120bpm.wav")
    ap.add_argument("--style", choices=("pop", "hiphop", "ballet"), default="pop")
    ap.add_argument("--bpm", type=float, default=None, help="default 120 (pop), 92 (hip-hop), 138 (ballet waltz)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    bpm = a.bpm or dict(pop=120.0, hiphop=92.0, ballet=138.0)[a.style]
    y = dict(pop=make, hiphop=make_hiphop, ballet=make_ballet)[a.style](bpm, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes((y * 32767).astype(np.int16).tobytes())
    print(f"written {out} ({len(y) / FS:.1f} s, {bpm:g} BPM, {a.style})")


if __name__ == "__main__":
    main()
