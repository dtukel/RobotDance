"""Music-feature ablation of the two-stream model (explainability): which music features does the network use?

    py -3.12 ablate_features.py [--seeds 3]

At test time one group of the 44 music features is replaced by its mean over the 50 training songs (no retraining);
"no music" is the null embedding (guidance 0). Ten held-out songs x seeds, same seeds as the full model.
Per condition:
  effort rho   Spearman correlation of the song means of the raw output's Laban Effort descriptors with the dancers'
  speed~tempo  correlation over the ten songs of the mean joint speed (model, post-processed) with the tempo
  speed~level  correlation of the joint speed with the music level (as eval_paper.coupling), mean over runs
  change       mean |q - q_full| per joint [deg] of the raw output, same seed; seed-to-seed difference for scale
Writes results/ablate_features.json.
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import evaluate as E
import generate as G
from dg import audio, laban
from eval_paper import coupling

HERE = Path(__file__).resolve().parents[1]                # repository root
GROUPS = {
    "full": [],
    "mel (32)": list(range(0, 32)),
    "onset + RMS (2)": [32, 33],
    "beat phase + pulse (3)": [34, 35, 36],
    "tempo (1)": [37],
    "bar + phrase phase (4)": [38, 39, 40, 41],
    "novelty + section (2)": [42, 43],
    "all structure (6)": list(range(38, 44)),
    "no music (null)": None,
}
EFF = ["effort_weight", "effort_time", "effort_flow", "effort_space"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    L = np.load(HERE / "results" / "laban_seq.npz")
    names = list(L["names"])
    dmean = {s: L["dancer"][L["songs"] == s].mean(0) for s in np.unique(L["songs"])}
    train = sorted(s for s in dmean if s not in E.TEST)
    adir = HERE.parent / "data" / "aist_audio"
    fmean = np.mean([audio.file_features(adir / f"{m}.wav")["F"].mean(0) for m in train], 0).astype(np.float32)
    print("feature means from", len(train), "training songs", flush=True)
    feats = {m: audio.file_features(adir / f"{m}.wav") for m in E.TEST}
    raw, lab, speed, lvl = {g: {} for g in GROUPS}, {g: [] for g in GROUPS}, {g: {} for g in GROUPS}, {g: [] for g in GROUPS}
    for g, idx in GROUPS.items():
        for m in E.TEST:
            d = feats[m]
            F = d["F"].copy()
            if idx:
                F[:, idx] = fmean[idx]
            for s in range(a.seeds):
                q, mean = G.generate_from_features(F, seed=s, guidance=0.0 if idx is None else 2.0)
                q = q.astype(float)
                raw[g][(m, s)] = q
                lab[g].append((m, laban.vec(laban.robot_desc(q))))
                home = mean.astype(float).copy()
                home[[0, 3, 5]] = 0.0
                x = G.postprocess(q, home, music=d)
                speed[g].setdefault(m, []).append(float(G.joint_speed(x, audio.FPS).mean()))
                lvl[g].append(coupling(x, d["level"]))
        print(g, round(time.time() - t0), "s", flush=True)
    bpm = [feats[m]["bpm"] for m in E.TEST]
    out = {}
    for g in GROUPS:
        r = {}
        for n in EFF + ["space_kinesphere"]:
            i = names.index(n)
            gm = [np.mean([v[i] for mm, v in lab[g] if mm == m]) for m in E.TEST]
            r[n] = float(spearmanr(gm, [dmean[m][i] for m in E.TEST])[0])
        sp = [np.mean(speed[g][m]) for m in E.TEST]
        r["speed_tempo"] = float(np.corrcoef(sp, bpm)[0, 1])
        r["speed_level"] = float(np.mean(lvl[g]))
        r["mean_speed"] = float(np.mean(sp))
        r["change_deg"] = float(np.mean([np.abs(raw[g][k] - raw["full"][k]).mean() for k in raw[g]]))
        out[g] = r
    out["seed_diff_full_deg"] = float(np.mean([np.abs(raw["full"][(m, x)] - raw["full"][(m, y)]).mean()
                                              for m in E.TEST for x in range(a.seeds) for y in range(x + 1, a.seeds)]))
    (HERE / "results" / "ablate_features.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
