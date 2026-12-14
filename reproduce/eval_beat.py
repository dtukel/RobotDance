"""Beat locking with and without the CPG beat layer on the ten held-out songs.

    py -3.12 eval_beat.py [--seeds 2]

For each song and seed the same model output is post-processed twice (model only / + CPG beat layer). Scores:
  lock       phase locking of the joint speed to the song's beat grid (generate.beat_lock; lock2: 2nd harmonic)
  lock_other the same motion against the beat grid of the next test song (chance level)
  j1_ptp     J1 range (the spatial sweeps must survive the beat layer)
Writes results/eval_beat.json.
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import json
from pathlib import Path

import numpy as np

import generate as G
from dg import audio, robot

HERE = Path(__file__).resolve().parents[1]                # repository root
TEST = ["mBR0", "mPO1", "mLO2", "mMH3", "mLH4", "mKR2", "mJS3", "mJB5", "mHO5", "mWA0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    D = {m: audio.file_features(HERE.parent / "data" / "aist_audio" / f"{m}.wav") for m in TEST}
    Z = np.load(HERE / "cache" / "dataset.npz")
    meta, off, Q = json.loads(str(Z["meta"])), Z["off"], Z["q"]
    R = {k: [] for k in ("model", "model+cpg", "teacher")}
    for i, m in enumerate(TEST):
        Fo = D[TEST[(i + 1) % len(TEST)]]["F"]
        bt = G.cpg_phase(D[m]["F"], D[m]["bpm"])
        for s in range(a.seeds):
            q, mean = G.generate_from_features(D[m]["F"], seed=s)
            home = mean.astype(float).copy()
            home[[0, 3, 5]] = 0.0
            for key, beat in (("model", None), ("model+cpg", bt)):
                qq = G.postprocess(q.astype(float), home, beat=beat)
                c = robot.check(qq, 1 / audio.FPS)
                R[key].append(dict(song=m, lock=G.beat_lock(qq, D[m]["F"]), lock_other=G.beat_lock(qq, Fo),
                                   lock2=G.beat_lock(qq, D[m]["F"], harm=2), lock2_other=G.beat_lock(qq, Fo, harm=2),
                                   j1_ptp=float(np.ptp(qq[:, 0])), speed=float(G.joint_speed(qq, audio.FPS).mean()),
                                   ok=bool(c["in_range"] and max(c["v_use"]) <= 1 and max(c["a_use"]) <= 1
                                           and c["z_min"] >= robot.Z_MIN - 1e-3)))
        for j, x in enumerate(meta):
            if x["music"] == m and off[j + 1] - off[j] > 200:
                qt = Q[off[j]:off[j + 1]].astype(float)
                R["teacher"].append(dict(song=m, lock=G.beat_lock(qt, D[m]["F"]), lock_other=G.beat_lock(qt, Fo),
                                         lock2=G.beat_lock(qt, D[m]["F"], harm=2), lock2_other=G.beat_lock(qt, Fo, harm=2),
                                         j1_ptp=float(np.ptp(qt[:, 0])), speed=float(G.joint_speed(qt, audio.FPS).mean()), ok=True))
        print(m, {k: round(float(np.mean([r["lock"] for r in v if r["song"] == m])), 3) for k, v in R.items()}, flush=True)
    S = {k: dict(n=len(v), lock=round(float(np.mean([r["lock"] for r in v])), 3),
                 lock_other=round(float(np.mean([r["lock_other"] for r in v])), 3),
                 lock2=round(float(np.mean([r["lock2"] for r in v])), 3),
                 lock2_other=round(float(np.mean([r["lock2_other"] for r in v])), 3),
                 j1_ptp=round(float(np.mean([r["j1_ptp"] for r in v])), 1), speed=round(float(np.mean([r["speed"] for r in v])), 1),
                 all_ok=all(r["ok"] for r in v)) for k, v in R.items()}
    print(json.dumps(S, indent=1))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "eval_beat.json").write_text(json.dumps(dict(summary=S, runs=R), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
