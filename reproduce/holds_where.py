"""Where in the music do the dancers hold? (all 1363 dances, extremity speed < 0.4 x median for >= 0.2 s)"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import json, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import pause_analysis as P

HERE, FS = P.HERE, P.FS
Z = np.load(HERE / "cache" / "dataset_v5.npz")
meta, off, FT = json.loads(str(Z["meta"])), Z["off"], Z["feat"]


def holds(s):
    m = np.median(s[int(2 * FS):-int(2 * FS)])
    low = s < 0.4 * m
    low[:int(2 * FS)] = False; low[-int(2 * FS):] = False
    out, k = [], 0
    while k < len(low):
        if low[k]:
            j = k
            while j < len(low) and low[j]:
                j += 1
            if j - k >= int(0.2 * FS):
                out.append((k, j))
            k = j
        else:
            k += 1
    return out


start_beat, start_bar, start_phr, dur_beats, onset_in, onset_all, lev_in, lev_all, nov_near, nov_all = ([] for _ in range(10))
before, after = [], []
nh, T = 0, 0
for j, x in enumerate(meta):
    if off[j + 1] - off[j] < 200:
        continue
    s = P.sig_dancer(P.aist.load_keypoints(x["seq"]))["extrem"]
    F = FT[off[j]:off[j + 1]]
    n = min(len(s), len(F)); s, F = s[:n], F[:n]
    H = holds(s)
    nh += len(H); T += n / FS
    beat_ph = (np.arctan2(F[:, 34], F[:, 35]) / (2 * np.pi)) % 1
    bar_ph = (np.arctan2(F[:, 38], F[:, 39]) / (2 * np.pi)) % 1
    phr_ph = (np.arctan2(F[:, 40], F[:, 41]) / (2 * np.pi)) % 1
    per = 60 / max(30, (F[0, 37] + 1) * 120)
    onset_all.append(F[:, 32].mean()); lev_all.append(F[:, 33].mean()); nov_all.append(F[:, 42].mean())
    for a, b in H:
        start_beat.append(beat_ph[a]); start_bar.append(bar_ph[a]); start_phr.append(phr_ph[a])
        dur_beats.append((b - a) / FS / per)
        onset_in.append(F[a:b, 32].mean()); lev_in.append(F[a:b, 33].mean())
        nov_near.append(F[max(0, a - 15):b + 15, 42].max())
        before.append(s[max(0, a - 15):a].max() / np.median(s)); after.append(s[b:b + 15].max() / np.median(s))
print(f"dancer holds: {nh} in {T / 60:.0f} min = {nh / (T / 60):.1f}/min")
print(f"duration: median {np.median(dur_beats):.2f} beats, 90% {np.percentile(dur_beats, 90):.2f} beats")
h, _ = np.histogram(start_beat, bins=8, range=(0, 1))
print("start beat phase (8 bins, 0 = on the beat):", np.round(h / h.sum(), 3))
h, _ = np.histogram(start_bar, bins=4, range=(0, 1))
print("start bar position (beat 1..4):", np.round(h / h.sum(), 3))
h, _ = np.histogram(start_phr, bins=8, range=(0, 1))
print("start phrase position (8 bins of 4 beats):", np.round(h / h.sum(), 3))
print(f"onset strength in hold {np.mean(onset_in):.3f} vs dance mean {np.mean(onset_all):.3f}")
print(f"loudness z in hold {np.mean(lev_in):.3f} vs dance mean {np.mean(lev_all):.3f}")
print(f"novelty max near hold {np.mean(nov_near):.3f} vs dance mean {np.mean(nov_all):.3f}")
print(f"peak speed 0.5 s before / after a hold: {np.median(before):.2f} / {np.median(after):.2f} x median")
