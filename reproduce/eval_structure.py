"""Music structure: learned vs rule-based (paper v27). Ten held-out songs, three seeds, all choreographic layers off
unless stated. Variants:
  standard    Model + CPG, standard window-by-window sampling (= proposed method of Table IV)
  structure   Model + CPG, structure-aware sampling (generate_structured): new noise at every section boundary and
              at the start/end of repeated passages, a repeated passage sampled from the noise of its source, 1 s
              known prefix for continuity; same trained network
  rule        Model + CPG with the rule-based chorus repetition and motif development (copy of the source motion)
Measures (repeated passages from dg.repeat, as in Section V-D):
  chorus_pos      correlation of the joint positions of a repeated passage with its source (beat-mapped)
  chorus_speed    correlation of the joint-speed profiles (dynamics), low-passed at 3 Hz
  chorus_rhythm   correlation of the mean joint speed over 16 bins of the beat phase (rhythmic pattern)
  boundary_ratio  posture change across section boundaries (mean pose 2 s after - 2 s before) / the same at random
                  times inside the music (1 = no relation to the sections)
  raw_jump        network output, before post-processing: frame-to-frame change at segment cuts / median elsewhere
  acc_cut         peak joint acceleration (share of the limit) within 0.5 s of a cut, after the limit filter
  lock2, v/a use, diversity (mean |q_i - q_j| over seed pairs, deg)
-> results/eval_structure.json        py -3.12 eval_structure.py
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import json

import numpy as np
from scipy.signal import butter, filtfilt

import generate as G
from dg import audio, repeat, robot
from eval_choreo import TEST, FS, SET, rep_corr

BASE = SET["base"]
VAR = {"standard": dict(BASE), "structure": dict(BASE, sampling="structure"),
       "rule": dict(BASE, chorus=True, motifs=True)}


def mapped(q, d):
    P = repeat.passages(d["F"], d["beats_all"], d["downbeat"], d["music_on"], d["music_off"])
    src = repeat.src_frames(P, d["beats_all"], len(d["F"]))
    on = np.nonzero(src >= 0)[0]
    on = on[on < len(q)]
    return on, np.clip(np.round(src[on]).astype(int), 0, len(q) - 1)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def chorus(q, d):
    on, k = mapped(q, d)
    if on.size < 60:
        return None, None, None
    sp = filtfilt(*butter(2, 3.0 / (FS / 2)), np.linalg.norm(np.gradient(q, 1 / FS, axis=0), axis=1))
    ph = np.mod(np.arctan2(d["F"][:, 34], d["F"][:, 35]), 2 * np.pi)[:len(q)]
    bins = np.minimum((ph / (2 * np.pi) * 16).astype(int), 15)
    h_d = np.array([sp[on][bins[on] == i].mean() if (bins[on] == i).any() else 0 for i in range(16)])
    h_s = np.array([sp[k][bins[on] == i].mean() if (bins[on] == i).any() else 0 for i in range(16)])
    return rep_corr(q, d)[0], corr(sp[on], sp[k]), corr(h_d, h_s)


def boundary_ratio(q, d, rng):
    on, off = d["music_on"] + 2.5, d["music_off"] - 2.5
    sec = [s for s in d.get("sections", []) if on <= s <= off]
    if not sec:
        return None
    w = int(2 * FS)
    chg = lambda t: float(np.abs(q[int(t * FS):int(t * FS) + w].mean(0) - q[int(t * FS) - w:int(t * FS)].mean(0)).mean())
    at = np.mean([chg(s) for s in sec])
    rnd = np.mean([chg(t) for t in rng.uniform(on, off, 200)])
    return at / max(rnd, 1e-9)


def main():
    R = {k: [] for k in VAR}
    div = {k: [] for k in VAR}
    rng = np.random.default_rng(0)
    for i, m in enumerate(TEST):
        path = G.HERE.parent / "data" / "aist_audio" / f"{m}.wav"
        d = audio.file_features(path)
        Fo = audio.file_features(G.HERE.parent / "data" / "aist_audio" / f"{TEST[(i + 1) % 10]}.wav")["F"]
        qs = {k: [] for k in VAR}
        for s in range(3):
            for name, opt in VAR.items():
                r = G.generate(path, seed=s, **opt)
                q, rep = np.asarray(r["q"]), r["report"]
                c = robot.check(q, 1 / FS)
                cp, cs, cr = chorus(q, d)
                x = dict(song=m, seed=s, chorus_pos=cp, chorus_speed=cs, chorus_rhythm=cr,
                         boundary_ratio=boundary_ratio(q, d, rng), lock2=G.beat_lock(q[:len(d["F"])], d["F"], harm=2),
                         lock2_other=G.beat_lock(q[:len(Fo)], Fo, harm=2), speed=float(G.joint_speed(q, FS).mean()),
                         v_use=max(c["v_use"]), a_use=max(c["a_use"]), z_min=c["z_min"],
                         ok=bool(c["in_range"] and max(c["v_use"]) <= 1 and max(c["a_use"]) <= 1 and c["z_min"] >= robot.Z_MIN - 1e-3))
                if name == "structure":                  # continuity across the cuts
                    raw, _, info = G.generate_structured(d["F"], d, s)
                    cuts = [int(round(a * FS)) for a, b, k in info["segments"][1:]]
                    dq = np.abs(np.diff(raw, axis=0)).max(1)
                    x["raw_jump"] = float(np.mean([dq[c_ - 1] for c_ in cuts]) / np.median(dq)) if cuts else None
                    acc = np.abs(np.gradient(np.gradient(q, 1 / FS, axis=0), 1 / FS, axis=0)) / robot.A_MAX
                    x["acc_cut"] = float(max(acc[max(0, c_ - 15):c_ + 15].max() for c_ in cuts)) if cuts else None
                    x["acc_else"] = float(np.median([acc[j].max() for j in range(len(acc))]))
                    x["segments"] = len(info["segments"])
                R[name].append(x)
                qs[name].append(q)
        for k in VAR:
            n = min(len(a) for a in qs[k])
            div[k] += [float(np.abs(qs[k][a][:n] - qs[k][b][:n]).mean()) for a in range(3) for b in range(a + 1, 3)]
        print(m, " | ".join(f"{k}: pos {np.nanmean([x['chorus_pos'] if x['chorus_pos'] is not None else np.nan for x in R[k] if x['song'] == m]):.2f} "
                            f"bnd {np.nanmean([x['boundary_ratio'] if x['boundary_ratio'] is not None else np.nan for x in R[k] if x['song'] == m]):.2f}"
                            for k in VAR), flush=True)
    S = {}
    for k, rr in R.items():
        mv = lambda key: float(np.mean([x[key] for x in rr if x.get(key) is not None]))
        S[k] = dict(chorus_pos=mv("chorus_pos"), chorus_speed=mv("chorus_speed"), chorus_rhythm=mv("chorus_rhythm"),
                    chorus_runs=int(sum(x["chorus_pos"] is not None for x in rr)), boundary_ratio=mv("boundary_ratio"),
                    lock2=mv("lock2"), lock2_other=mv("lock2_other"), speed=mv("speed"), v_use=max(x["v_use"] for x in rr),
                    a_use=max(x["a_use"] for x in rr), z_min=min(x["z_min"] for x in rr), all_ok=all(x["ok"] for x in rr),
                    diversity=float(np.mean(div[k])))
        if k == "structure":
            S[k].update(raw_jump=mv("raw_jump"), acc_cut=max(x["acc_cut"] for x in rr if x.get("acc_cut") is not None),
                        acc_else=mv("acc_else"), segments=mv("segments"))
    print(json.dumps(S, indent=1))
    (G.HERE / "results" / "eval_structure.json").write_text(json.dumps(dict(summary=S, runs=R), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
