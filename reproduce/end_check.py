"""Does the robot stay still before the music starts and after it ends? Ten held-out songs, seed 0, model + CPG
(the proposed method of Table IV, without the choreographic layers; the final pose moves the arm home after the music).
Writes results/end_check.json (used by the paper)."""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import json
from pathlib import Path

import numpy as np

import evaluate as E
import generate as G

HERE = Path(__file__).resolve().parents[1]                # repository root
rows = {}
for m in E.TEST:
    r = G.generate(HERE.parent / "data" / "aist_audio" / f"{m}.wav", holds=False, chorus=False, final_pose=False,
                   motifs=False, turns=False, style="other")
    q, home = np.array(r["q"]), np.array(r["home"])
    t = np.arange(len(q)) / 30
    on, off = r["report"]["music_s"]
    v = G.joint_speed(q, 30)
    out = (t < on - 0.04) | (t > off + 0.04)
    mv = np.where(v > 1.0)[0]
    rows[m] = dict(file_s=float(t[-1]), on=on, off=off, max_speed_outside=float(v[out].max()) if out.any() else 0.0,
                   max_offset_outside=float(np.abs(q[out] - home).max()) if out.any() else 0.0,
                   settle_before_end_s=float(off - t[mv[-1]]))
    print(m, rows[m], flush=True)
S = dict(mean_gap_s=float(np.mean([x["file_s"] - x["off"] for x in rows.values()])),
         max_speed_outside=max(x["max_speed_outside"] for x in rows.values()),
         max_offset_outside=max(x["max_offset_outside"] for x in rows.values()),
         mean_settle_before_end_s=float(np.mean([x["settle_before_end_s"] for x in rows.values()])), songs=rows)
(HERE / "results" / "end_check.json").write_text(json.dumps(S, indent=1), encoding="utf8")
print({k: v for k, v in S.items() if k != "songs"})
