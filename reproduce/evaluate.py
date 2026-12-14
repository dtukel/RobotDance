"""Evaluate the trained model on the ten held-out songs (never heard in training).

    py -3.12 evaluate.py [--seeds 3]

For each test song:
  model     generated dance (several seeds): beat score vs the song's beats, mean joint speed, limits
  teacher   the real AIST++ dances to that song, retargeted the same way (upper reference; sFM sequences)
  shifted   the generated dance scored against the beats shifted by half a beat (chance level of the score)
  swapped   the generated dance of song i scored against the beats of song i+1 (other music)
Writes results/evaluation.json and prints a table.
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

import generate as G
from dg import audio, robot

HERE = Path(__file__).resolve().parents[1]                # repository root
TEST = ["mBR0", "mPO1", "mLO2", "mMH3", "mLH4", "mKR2", "mJS3", "mJB5", "mHO5", "mWA0"]
DATA = HERE.parent / "data"


def j1_stats(q, d, fs=audio.FPS):
    """J1 use: range, slow sweep (< 0.3 Hz) std, and how much of the slow J1 travel happens near the phrase starts
    (8-bar phrase phase within +-1 bar of 0) or section boundaries, vs the share of time those windows cover"""
    j1 = q[:, 0]
    slow = filtfilt(*butter(2, 0.3 / (fs / 2)), j1) if j1.size > 30 else j1
    sp = np.abs(np.gradient(slow)) * fs
    ph = (np.arctan2(d["F"][: q.shape[0], 40], d["F"][: q.shape[0], 41]) / (2 * np.pi)) % 1.0
    near = (ph < 1 / 8) | (ph > 7 / 8)
    t = np.arange(q.shape[0]) / fs
    for b in d.get("sections", []):
        near |= np.abs(t - b) < 2.0
    share = float(sp[near].sum() / max(sp.sum(), 1e-9))
    return dict(j1_ptp=float(np.ptp(j1)), j1_std=float(j1.std()), j1_slow_std=float(slow.std()),
                j1_move_near_phrase=share, time_near_phrase=float(near.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--guidance", type=float, default=2.0)
    a = ap.parse_args()
    Z = np.load(HERE / "cache" / "dataset.npz")
    meta, off, Q = json.loads(str(Z["meta"])), Z["off"], Z["q"]
    fs = audio.FPS
    rows, gen = {}, {}
    for m in TEST:
        d = audio.file_features(DATA / "aist_audio" / f"{m}.wav")
        qs = []
        for s in range(a.seeds):
            q, mean = G.generate_from_features(d["F"], seed=s, guidance=a.guidance)
            home = mean.astype(float).copy()
            home[[0, 3, 5]] = 0.0
            qs.append(G.postprocess(q.astype(float), home))
        gen[m] = (qs, d)
        t = np.arange(qs[0].shape[0]) / fs
        bt = d["beats"][(d["beats"] > 2) & (d["beats"] < t[-1] - 2.5)]
        P = 60.0 / d["bpm"]
        sc, sh, sp, ok, js = [], [], [], [], []
        for q in qs:
            js.append(j1_stats(q, d))
            kin = G.mins(t, G.joint_speed(q, fs), fs)
            sc.append(G.beat_score(bt, kin))
            sh.append(G.beat_score(bt + P / 2, kin))
            sp.append(G.joint_speed(q, fs).mean())
            c = robot.check(q, 1 / fs)
            ok.append(c["in_range"] and max(c["v_use"]) <= 1.0 and max(c["a_use"]) <= 1.0 and c["z_min"] >= robot.Z_MIN - 1e-3)
        tsc, tsp, tjs = [], [], []
        for i, x in enumerate(meta):
            if x["music"] == m and x["situation"] == "sFM":
                qt = Q[off[i]:off[i + 1]].astype(float)
                tt = np.arange(qt.shape[0]) / fs
                b2 = d["beats"][(d["beats"] > 2) & (d["beats"] < tt[-1] - 2)]
                tsc.append(G.beat_score(b2, G.mins(tt, G.joint_speed(qt, fs), fs)))
                tsp.append(G.joint_speed(qt, fs).mean())
                tjs.append(j1_stats(qt, d))
        div = np.mean([np.abs(qs[i] - qs[j]).mean() for i in range(len(qs)) for j in range(i + 1, len(qs))]) if len(qs) > 1 else 0
        rows[m] = dict(bpm=round(d["bpm"], 1), model_beat=round(float(np.mean(sc)), 3), shifted_beat=round(float(np.mean(sh)), 3),
                       teacher_beat=round(float(np.mean(tsc)), 3) if tsc else None, n_teacher=len(tsc),
                       model_speed=round(float(np.mean(sp)), 1), teacher_speed=round(float(np.mean(tsp)), 1) if tsp else None,
                       seed_diversity_deg=round(float(div), 1), all_limits_ok=bool(all(ok)),
                       model_j1={k: round(float(np.mean([x[k] for x in js])), 2) for k in js[0]},
                       teacher_j1={k: round(float(np.mean([x[k] for x in tjs])), 2) for k in tjs[0]} if tjs else None)
        print(m, rows[m], flush=True)
    # swapped music: dance of song i against the beats of song i+1
    sw = []
    for i, m in enumerate(TEST):
        qs, _ = gen[m]
        d2 = gen[TEST[(i + 1) % len(TEST)]][1]
        t = np.arange(qs[0].shape[0]) / fs
        bt = d2["beats"][(d2["beats"] > 2) & (d2["beats"] < t[-1] - 2.5)]
        sw.append(np.mean([G.beat_score(bt, G.mins(t, G.joint_speed(q, fs), fs)) for q in qs]))
    mean = lambda k: round(float(np.mean([r[k] for r in rows.values() if r[k] is not None])), 3)   # noqa: E731
    sp_m = [r["model_speed"] for r in rows.values() if r["teacher_speed"]]
    sp_t = [r["teacher_speed"] for r in rows.values() if r["teacher_speed"]]
    summ = dict(model_beat=mean("model_beat"), teacher_beat=mean("teacher_beat"), shifted_beat=mean("shifted_beat"),
                swapped_beat=round(float(np.mean(sw)), 3), model_speed=mean("model_speed"), teacher_speed=mean("teacher_speed"),
                speed_corr_over_songs=round(float(np.corrcoef(sp_m, sp_t)[0, 1]), 2) if len(sp_m) > 2 else None,
                all_limits_ok=all(r["all_limits_ok"] for r in rows.values()), seeds=a.seeds, guidance=a.guidance,
                model_j1={k: round(float(np.mean([r["model_j1"][k] for r in rows.values()])), 2) for k in rows[TEST[0]]["model_j1"]},
                teacher_j1={k: round(float(np.mean([r["teacher_j1"][k] for r in rows.values() if r["teacher_j1"]])), 2)
                            for k in rows[TEST[0]]["model_j1"]})
    print("summary", summ)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(dict(songs=rows, summary=summ), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
