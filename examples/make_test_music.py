"""Synthetic test music (no copyright, made by this script): drums, bass and chords with a verse-chorus form,
so that the beat tracker, the section detection and the chorus repetition have something to work on.

    python examples/make_test_music.py [out.wav] [--bpm 120] [--seed 0]

Form (bars of 4 beats): intro 4 | verse 8 | chorus 8 | verse 8 | chorus 8 | outro 2.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="test_music_120bpm.wav")
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    y = make(a.bpm, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes((y * 32767).astype(np.int16).tobytes())
    print(f"written {out} ({len(y) / FS:.1f} s, {a.bpm:g} BPM)")


if __name__ == "__main__":
    main()
