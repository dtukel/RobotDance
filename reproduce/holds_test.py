import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import pause_analysis as P
import generate as G
from dg import audio, robot

HERE, FS = P.HERE, P.FS


def stats(s):
    s = s[int(2 * FS):len(s) - int(2 * FS)]
    m = np.median(s)
    low = s < 0.4 * m
    runs, k = [], 0
    while k < len(low):
        if low[k]:
            j = k
            while j < len(low) and low[j]:
                j += 1
            if j - k >= int(0.2 * FS):
                runs.append(j - k)
            k = j
        else:
            k += 1
    return np.array([np.percentile(s, 10) / m, np.percentile(s, 90) / m, s.std() / s.mean(),
                     60 * len(runs) / (len(s) / FS), (np.median(runs) / FS) if runs else 0.0])


NAMES = ["p10/med", "p90/med", "CV", "holds/min", "len s"]
_, C = G.load_model()
R = {"model+cpg": [], "model+cpg+holds": []}
L = {k: [] for k in R}
ok = True
nh = []
for i, m in enumerate(P.TEST):
    d = audio.file_features(HERE.parent / "data" / "aist_audio" / f"{m}.wav")
    Fo = audio.file_features(HERE.parent / "data" / "aist_audio" / f"{P.TEST[(i + 1) % 10]}.wav")["F"]
    bt = G.cpg_phase(d["F"], d["bpm"])
    for s in range(3):
        q, mean, fast = G.generate_from_features(d["F"], seed=s, return_fast=True)
        home = mean.astype(float).copy(); home[[0, 3, 5]] = 0
        b = (*bt, G.learned_amp(fast, C["fast_ref"]))
        hw = G.hold_windows(b[0], b[1], d["music_on"], d["music_off"], s, b[2])
        nh.append(len(hw) / ((d["music_off"] - d["music_on"]) / 60))
        on, of = int(d["music_on"] * FS), int(d["music_off"] * FS)
        for k, h in (("model+cpg", None), ("model+cpg+holds", hw)):
            x = G.postprocess(q.astype(float), home, music=d, beat=b, holds=h)
            R[k].append(stats(P.sig_robot(x[on:of])["joints"]))
            c = robot.check(x, 1 / FS)
            ok &= bool(c["in_range"] and max(c["v_use"]) <= 1 and max(c["a_use"]) <= 1 and c["z_min"] >= robot.Z_MIN - 1e-3)
            L[k].append((G.beat_lock(x, d["F"], harm=2), G.beat_lock(x, Fo, harm=2), G.joint_speed(x, FS).mean()))
    print(m, flush=True)
print("planned holds/min", np.mean(nh))
print(f"{'':18s}" + "".join(f"{n:>10s}" for n in NAMES) + "     lock2  other  speed")
for k in R:
    print(f"{k:18s}" + "".join(f"{y:10.2f}" for y in np.mean(R[k], 0)) + "   " + "  ".join(f"{y:.3f}" for y in np.mean(L[k], 0)))
print("dancers (extremities)      p10/med 0.50  p90/med 2.08  CV 0.46  holds 6.0/min; teacher joints 0.56 1.73 0.37 3.4/min")
print("all limits ok:", ok)
