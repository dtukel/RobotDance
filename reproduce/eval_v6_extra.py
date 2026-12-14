"""Extra numbers for Table VII of paper v26: median stop, chorus-repeat correlation and final pose for the "full"
setting (layers + figures + stage), and J1 range / stage sectors for the ballet setting. Same songs and seeds as
eval_choreo.py.  -> results/eval_v6_extra.json"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import json

import numpy as np

import generate as G
from dg import audio, stage
from eval_choreo import TEST, FS, SET, holds, rep_corr
from eval_v6_layers import L

R = dict(full=[], ballet=[])
for m in TEST:
    path = G.HERE.parent / "data" / "aist_audio" / f"{m}.wav"
    d = audio.file_features(path)
    for s in range(3):
        for k, opt in (("full", dict(L, figures=True, stage=True)), ("ballet", SET["ballet"])):
            r = G.generate(path, seed=s, **opt)
            q, rep = np.asarray(r["q"]), r["report"]
            hm, hl = holds(q, d["music_on"], d["music_off"])
            rc, share = rep_corr(q, d)
            cov = stage.coverage(q, on=d["music_on"], off=d["music_off"])
            fp = rep.get("final_pose_s")
            R[k].append(dict(song=m, seed=s, hold_len=hl, rep_corr=rc, rep_share=share,
                             fp_before_end=(d["music_off"] - fp[0]) if fp else None, **cov))
    print(m, flush=True)
out = {}
for k, rr in R.items():
    rc = [x["rep_corr"] for x in rr if x["rep_corr"] is not None]
    fp = [x["fp_before_end"] for x in rr if x["fp_before_end"] is not None]
    out[k] = dict(hold_len=float(np.median([x["hold_len"] for x in rr if x["hold_len"] > 0] or [0])),
                  rep_corr=float(np.mean(rc)) if rc else None, fp_before_end=[min(fp), max(fp)] if fp else None,
                  j1_range=float(np.mean([x["j1_range"] for x in rr])), j1_slow_std=float(np.mean([x["j1_slow_std"] for x in rr])),
                  sectors=float(np.mean([x["sectors"] for x in rr])))
print(json.dumps(out, indent=1))
(G.HERE / "results" / "eval_v6_extra.json").write_text(json.dumps(dict(summary=out, runs=R), indent=1), encoding="utf8")
