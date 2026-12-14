"""Chorus repetition (dg.repeat) on the ten held-out songs, three seeds: how similar is the motion on a repeated
passage to the motion on its source (Pearson over joints, mapped beat by beat), before / after; beat locking, holds,
limits. Writes results/chorus_test.log via stdout.

    py -3.12 chorus_test.py
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import numpy as np

import generate as G
import pause_analysis as P
from dg import audio, repeat, robot

FS = audio.FPS


def rep_corr(q, src):
    on = src >= 0
    if not on.any():
        return np.nan
    k = np.clip(np.round(src[on]).astype(int), 0, len(q) - 1)
    a, b = q[on] - q[on].mean(0), q[k] - q[k].mean(0)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def run(d, s, chorus, C, bt):
    q, mean, fast = G.generate_from_features(d["F"], seed=s, return_fast=True)
    rp = repeat.passages(d["F"], d["beats_all"], d["downbeat"], d["music_on"], d["music_off"])
    src = repeat.src_frames(rp, d["beats_all"], len(q))
    if chorus:
        ramp = int(round(60.0 / d["bpm"] * FS))
        q, fast = repeat.apply(q, src, ramp), repeat.apply(fast, src, ramp)
    home = mean.astype(float).copy()
    home[[0, 3, 5]] = 0
    b = (*bt, G.learned_amp(fast, C["fast_ref"]))
    hw = G.hold_windows(b[0], b[1], d["music_on"], d["music_off"], s, b[2])
    if chorus:
        hw = repeat.map_holds(hw, src)
    x = G.postprocess(q.astype(float), home, music=d, beat=b, holds=hw)
    return x, src, hw


def main():
    _, C = G.load_model()
    R = {False: [], True: []}
    ok = True
    for i, m in enumerate(P.TEST):
        d = audio.file_features(P.HERE.parent / "data" / "aist_audio" / f"{m}.wav")
        Fo = audio.file_features(P.HERE.parent / "data" / "aist_audio" / f"{P.TEST[(i + 1) % 10]}.wav")["F"]
        bt = G.cpg_phase(d["F"], d["bpm"])
        for s in range(3):
            for ch in (False, True):
                x, src, hw = run(d, s, ch, C, bt)
                c = robot.check(x, 1 / FS)
                ok &= bool(c["in_range"] and max(c["v_use"]) <= 1 and max(c["a_use"]) <= 1 and c["z_min"] >= robot.Z_MIN - 1e-3)
                R[ch].append(dict(song=m, corr=rep_corr(x, src), share=float((src >= 0).mean()),
                                  lock2=G.beat_lock(x, d["F"], harm=2), other=G.beat_lock(x, Fo, harm=2),
                                  speed=float(G.joint_speed(x, FS).mean()), holds=len(hw), j1=float(np.ptp(x[:, 0]))))
        r = [x for x in R[True] if x["song"] == m]
        print(m, f"copied {100 * r[0]['share']:.0f}%  corr without {np.nanmean([x['corr'] for x in R[False] if x['song'] == m]):.2f}"
              f" with {np.nanmean([x['corr'] for x in r]):.2f}", flush=True)
    for ch in (False, True):
        r = R[ch]
        print(f"chorus {'on ' if ch else 'off'}: repeat corr {np.nanmean([x['corr'] for x in r]):.2f}  lock2 "
              f"{np.mean([x['lock2'] for x in r]):.3f} (other {np.mean([x['other'] for x in r]):.3f})  speed "
              f"{np.mean([x['speed'] for x in r]):.0f}  J1 {np.mean([x['j1'] for x in r]):.0f}  holds {np.mean([x['holds'] for x in r]):.1f}")
    print("all limits ok:", ok)


if __name__ == "__main__":
    main()
