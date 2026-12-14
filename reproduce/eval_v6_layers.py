"""Figure and stage layers (v6) in the setting of Table VII: ten held-out songs, three seeds, style "other".
  base     all layers off (= the proposed method of Table IV)
  layers   holds, chorus, motifs, final pose (= "Layers" of Table VII)
  full     the same + named dance figures (dg/figures.py) + use of the whole stage (dg/stage.py)
Writes results/eval_v6_layers.json.     py -3.12 eval_v6_layers.py
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import collections
import json

import numpy as np

import generate as G
from dg import audio, figures as F, robot, stage
from eval_choreo import TEST, FS, holds, beat_band

L = dict(holds=True, chorus=True, final_pose=True, motifs=True, turns=True, style="other")
SET = {"base": dict(holds=False, chorus=False, final_pose=False, motifs=False, turns=False, style="other"),
       "layers": L, "full": dict(L, figures=True, stage=True)}


def main():
    R = {k: [] for k in SET}
    for i, m in enumerate(TEST):
        path = G.HERE.parent / "data" / "aist_audio" / f"{m}.wav"
        d = audio.file_features(path)
        Fo = audio.file_features(G.HERE.parent / "data" / "aist_audio" / f"{TEST[(i + 1) % 10]}.wav")["F"]
        for s in range(3):
            for name, opt in SET.items():
                r = G.generate(path, seed=s, **opt)
                q, rep = np.asarray(r["q"]), r["report"]
                c = robot.check(q, 1 / FS)
                cov = stage.coverage(q, on=d["music_on"], off=d["music_off"])
                figs = [f["name"] for f in rep.get("figures", [])]
                fig_s = sum(f["t_s"][1] - f["t_s"][0] for f in rep.get("figures", []))
                R[name].append(dict(song=m, seed=s, lock2=G.beat_lock(q[:len(d["F"])], d["F"], harm=2),
                                    lock2_other=G.beat_lock(q[:len(Fo)], Fo, harm=2), speed=float(G.joint_speed(q, FS).mean()),
                                    bb=beat_band(q, d["bpm"]).tolist(), holds_min=holds(q, d["music_on"], d["music_off"])[0],
                                    motifs=len(rep.get("motifs", [])), figs=figs, fig_share=fig_s / (d["music_off"] - d["music_on"]),
                                    stepseq=sum(f in F.STEPSEQ for f in figs), facings=len(rep.get("stage_turns", [])), **cov,
                                    ok=bool(c["in_range"] and max(c["v_use"]) <= 1 and max(c["a_use"]) <= 1 and c["z_min"] >= robot.Z_MIN - 1e-3),
                                    v_use=max(c["v_use"]), a_use=max(c["a_use"]), z_min=c["z_min"]))
        print(m, " | ".join(f"{k}: lock2 {np.mean([x['lock2'] for x in R[k] if x['song'] == m]):.3f} J1 "
                            f"{np.mean([x['j1_range'] for x in R[k] if x['song'] == m]):.0f} sect "
                            f"{np.mean([x['sectors'] for x in R[k] if x['song'] == m]):.1f}" for k in SET), flush=True)
    S = {}
    for k, rr in R.items():
        mean = lambda key: float(np.mean([x[key] for x in rr]))
        cnt = collections.Counter(f for x in rr for f in x["figs"])
        S[k] = dict(lock2=mean("lock2"), lock2_other=mean("lock2_other"), speed=mean("speed"), holds_min=mean("holds_min"),
                    motifs=mean("motifs"), j1_range=mean("j1_range"), j1_range_minmax=[min(x["j1_range"] for x in rr), max(x["j1_range"] for x in rr)],
                    j1_slow_std=mean("j1_slow_std"), sectors=mean("sectors"), all5=float(np.mean([x["sectors"] == 5 for x in rr])),
                    figs_per_run=float(np.mean([len(x["figs"]) for x in rr])), figs_range=[min(len(x["figs"]) for x in rr), max(len(x["figs"]) for x in rr)],
                    distinct_figs_per_run=float(np.mean([len(set(x["figs"])) for x in rr])), fig_share=mean("fig_share"),
                    stepseq_runs=int(sum(x["stepseq"] > 0 for x in rr)), facings=mean("facings"), fig_count=dict(cnt),
                    bb=np.mean([x["bb"] for x in rr], 0).tolist(), all_ok=all(x["ok"] for x in rr),
                    v_use=max(x["v_use"] for x in rr), a_use=max(x["a_use"] for x in rr), z_min=min(x["z_min"] for x in rr), runs=len(rr))
    print(json.dumps(S, indent=1))
    (G.HERE / "results" / "eval_v6_layers.json").write_text(json.dumps(dict(summary=S, runs=R), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
