"""Laban descriptors of the generated dances: does the model keep the music dependence of Effort / Space / Shape?

    py -3.12 laban_model.py [--ckpt dance_diffusion.pt] [--tag v3] [--seeds 3]

Ten held-out songs x seeds (and the 50 training songs x 1 seed, in-sample) are generated; for each descriptor
  r_song_dancer   Spearman correlation of the song means with the real dancers' song means (results/laban_seq.npz)
  eta2_song       share of the variance (ranks) explained by the song over all generated runs (test songs; seeds vary)
Variants: raw network output (no post-processing) and the proposed method (model + CPG, post-processed).
Writes results/laban_model_<tag>.json.
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import evaluate as E
import generate as G
from dg import audio, laban
from laban_analysis import eta2

HERE = Path(__file__).resolve().parents[1]                # repository root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="dance_diffusion.pt")
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--train-songs", action="store_true", help="also the 50 training songs (1 seed, in-sample)")
    a = ap.parse_args()
    G.CKPT = HERE / "checkpoints" / a.ckpt
    _, C = G.load_model()
    L = np.load(HERE / "results" / "laban_seq.npz")
    names = list(L["names"])
    dmean = {s: L["dancer"][L["songs"] == s].mean(0) for s in np.unique(L["songs"])}
    tmean = {s: L["teacher_" + (a.tag if a.tag in ("v3", "v4", "v5") else "v4")][L["songs"] == s].mean(0) for s in np.unique(L["songs"])}
    sets = {"test": (E.TEST, a.seeds)}
    if a.train_songs:
        sets["train"] = (sorted(s for s in dmean if s not in E.TEST), 1)
    out = {}
    for name, (songs, ns) in sets.items():
        runs = {"raw": [], "proposed": []}
        lab = []
        for m in songs:
            d = audio.file_features(HERE.parent / "data" / "aist_audio" / f"{m}.wav")
            bt = G.cpg_phase(d["F"], d["bpm"])
            for s in range(ns):
                q, mean, fast = G.generate_from_features(d["F"], seed=s, return_fast=True)
                home = mean.astype(float).copy()
                home[[0, 3, 5]] = 0.0
                if fast is not None:
                    bt_ = (*bt, G.learned_amp(fast, C["fast_ref"]))
                else:
                    bt_ = bt
                x = G.postprocess(q.astype(float), home, beat=bt_, music=d)
                runs["raw"].append(laban.vec(laban.robot_desc(q.astype(float))))
                runs["proposed"].append(laban.vec(laban.robot_desc(x)))
                lab.append(m)
            print(name, m, flush=True)
        lab = np.array(lab)
        R = {}
        for v, X in runs.items():
            X = np.array(X)
            R[v] = {}
            for i, n in enumerate(names):
                gm = [X[lab == m, i].mean() for m in songs]
                R[v][n] = dict(r_song_dancer=float(spearmanr(gm, [dmean[m][i] for m in songs])[0]),
                               r_song_teacher=float(spearmanr(gm, [tmean[m][i] for m in songs])[0]),
                               eta2_song=eta2(X[:, i], lab) if ns > 1 else None)
        out[name] = R
        print(name, json.dumps({v: {n: round(R[v][n]["r_song_dancer"], 2) for n in names} for v in R}), flush=True)
    # reference on the same ten songs: teacher vs dancer (song means of the real dances)
    out["teacher_test_r_song_dancer"] = {n: float(spearmanr([tmean[m][i] for m in E.TEST], [dmean[m][i] for m in E.TEST])[0])
                                         for i, n in enumerate(names)}
    (HERE / "results" / f"laban_model_{a.tag}.json").write_text(json.dumps(out, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
