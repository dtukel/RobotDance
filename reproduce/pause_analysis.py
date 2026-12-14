"""Pauses (holds, freezes) in the dance: do the dancers stop, does the teacher keep the stops, does the model make them?

    py -3.12 pause_analysis.py [--seeds 1]

Speed signal s(t), low-passed at 6 Hz, first and last 2 s excluded:
  dancer   mean speed of all 17 AIST++ keypoints (body + travel) [m/s]; also the extremities only (wrists, nose)
  robot    flange speed [m/s] and joint-speed norm [deg/s]
A pause is a stretch of at least TMIN with s < THR x median(s) of the same dance (relative, so units do not matter).
Per dance: share of time in pauses, pauses per minute, mean pause length. Writes results/pause_analysis.json.
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

import generate as G
from dg import audio, robot

HERE = Path(__file__).resolve().parents[1]                # repository root
sys.path.insert(0, str(HERE / "reproduce"))
from dancesim import aist  # noqa: E402

FS = audio.FPS
TEST = ["mBR0", "mPO1", "mLO2", "mMH3", "mLH4", "mKR2", "mJS3", "mJB5", "mHO5", "mWA0"]
DEFS = [(0.25, 0.3), (0.25, 0.5), (0.15, 0.5)]          # (THR, TMIN [s])


def lp(x, fc=6.0):
    return filtfilt(*butter(2, fc / (FS / 2)), x, axis=0)


def pauses(s, thr, tmin, margin=2.0):
    s = s[int(margin * FS):len(s) - int(margin * FS)]
    if len(s) < 3 * FS:
        return None
    low = s < thr * np.median(s)
    runs, k = [], 0
    while k < len(low):
        if low[k]:
            j = k
            while j < len(low) and low[j]:
                j += 1
            if j - k >= tmin * FS:
                runs.append(j - k)
            k = j
        else:
            k += 1
    T = len(s) / FS
    return dict(share=sum(runs) / len(s), per_min=60 * len(runs) / T, mean_len=(np.mean(runs) / FS) if runs else 0.0)


def sig_dancer(K):
    K = lp(np.asarray(K, float)[::2].reshape(-1, 51)).reshape(-1, 17, 3)
    v = np.linalg.norm(np.gradient(K, 1 / FS, axis=0), axis=-1)
    return dict(body=v.mean(1), extrem=v[:, [9, 10, 0]].mean(1))


def sig_robot(q):
    q = lp(np.asarray(q, float))
    F = robot.flange_xyz(q)
    return dict(flange=np.linalg.norm(np.gradient(F, 1 / FS, axis=0), axis=1),
                joints=np.linalg.norm(np.gradient(q, 1 / FS, axis=0), axis=1))


def summ(rows):
    out = {}
    for sig in rows[0]:
        for thr, tm in DEFS:
            key = f"{sig} thr{thr} t{tm}"
            r = [x[sig][key] for x in rows if x[sig][key] is not None]
            out[key] = {k: float(np.mean([x[k] for x in r])) for k in ("share", "per_min", "mean_len")}
            out[key]["dances_with_pause"] = float(np.mean([x["per_min"] > 0 for x in r]))
    return out


def measure(sigs):
    return {n: {f"{n} thr{thr} t{tm}": pauses(s, thr, tm) for thr, tm in DEFS} for n, s in sigs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    Z = np.load(HERE / "cache" / "dataset_v5.npz")
    meta, off, Q = json.loads(str(Z["meta"])), Z["off"], Z["q"]
    R = {"dancer": [], "teacher_v4": [], "dancer_test": [], "teacher_test": []}
    for j, x in enumerate(meta):
        if off[j + 1] - off[j] < 200:
            continue
        d = measure(sig_dancer(aist.load_keypoints(x["seq"])))
        t = measure(sig_robot(Q[off[j]:off[j + 1]]))
        R["dancer"].append(d), R["teacher_v4"].append(t)
        if x["music"] in TEST:
            R["dancer_test"].append(d), R["teacher_test"].append(t)
    print("dancers and teacher done", len(R["dancer"]), flush=True)
    G.CKPT = HERE / "checkpoints" / "dance_diffusion.pt"
    _, C = G.load_model()
    for k in ("model raw", "model", "model+cpg", "cpg only"):
        R[k] = []
    for m in TEST:
        d = audio.file_features(HERE.parent / "data" / "aist_audio" / f"{m}.wav")
        bt = G.cpg_phase(d["F"], d["bpm"])
        for s in range(a.seeds):
            q, mean, fast = G.generate_from_features(d["F"], seed=s, return_fast=True)
            home = mean.astype(float).copy()
            home[[0, 3, 5]] = 0.0
            on, of = int(d["music_on"] * FS), int(d["music_off"] * FS)
            R["model raw"].append(measure(sig_robot(q[on:of].astype(float))))
            R["model"].append(measure(sig_robot(G.postprocess(q.astype(float), home, music=d)[on:of])))
            R["model+cpg"].append(measure(sig_robot(G.postprocess(q.astype(float), home, music=d, beat=(*bt, G.learned_amp(fast, C["fast_ref"])))[on:of])))
            if s == 0:
                R["cpg only"].append(measure(sig_robot(G.postprocess(np.tile(home, (len(q), 1)), home, music=d, beat=bt)[on:of])))
        print(m, flush=True)
    S = {k: summ(v) for k, v in R.items()}
    for k, v in S.items():
        print(f"\n== {k}")
        for key, x in v.items():
            print(f"  {key:28s} share {100 * x['share']:5.1f} %  {x['per_min']:5.1f}/min  len {x['mean_len']:.2f} s  "
                  f"dances with a pause {100 * x['dances_with_pause']:.0f} %")
    (HERE / "results" / "pause_analysis.json").write_text(json.dumps(S, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
