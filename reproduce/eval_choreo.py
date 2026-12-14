"""Choreographic layers for the paper (Section V-D / VII-G): the ten held-out songs, three seeds, three settings
through generate.generate:
  base     all layers off, style "other" (= the proposed method of Table IV)
  layers   holds, chorus repetition, motif development, final pose on; style "other" (no turn)
  ballet   the same in the ballet style (no J2/J3/J5 beat accents, J4/J6 once per bar, turn about J1 in pieces >= 35 s)
Writes results/eval_choreo.json.

    py -3.12 eval_choreo.py
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import json

import numpy as np
from scipy.signal import butter, filtfilt

import generate as G
from dg import audio, repeat, robot

FS = audio.FPS
TEST = ["mBR0", "mPO1", "mLO2", "mMH3", "mLH4", "mKR2", "mJS3", "mJB5", "mHO5", "mWA0"]
SET = {"base": dict(holds=False, chorus=False, final_pose=False, motifs=False, turns=False, style="other"),
       "layers": dict(holds=True, chorus=True, final_pose=True, motifs=True, turns=True, style="other"),
       "ballet": dict(holds=True, chorus=True, final_pose=True, motifs=True, turns=True, style="ballet")}


def holds(q, on, off):
    """stops: joint-speed norm below 0.4 x its median for >= 0.2 s (as for the dancers), inside the music"""
    s = np.linalg.norm(np.gradient(filtfilt(*butter(2, 6.0 / (FS / 2)), q, axis=0), 1 / FS, axis=0), axis=1)
    s = s[int((on + 2) * FS):int((off - 2) * FS)]
    low, runs, k = s < 0.4 * np.median(s), [], 0
    while k < len(low):
        if low[k]:
            j = k
            while j < len(low) and low[j]:
                j += 1
            if j - k >= int(0.2 * FS):
                runs.append(j - k)
            k = j
        else:
            k += 1
    return 60 * len(runs) / (len(s) / FS), (np.median(runs) / FS if runs else 0.0)


def beat_band(q, bpm, joints=(1, 2)):
    f = bpm / 60
    x = filtfilt(*butter(2, [0.7 * f / (FS / 2), min(2.5 * f, 14) / (FS / 2)], "band"), q[:, list(joints)], axis=0)
    return np.sqrt((x[60:-60] ** 2).mean(0))


def rep_corr(q, d):
    P = repeat.passages(d["F"], d["beats_all"], d["downbeat"], d["music_on"], d["music_off"])
    src = repeat.src_frames(P, d["beats_all"], len(d["F"]))
    on = src >= 0
    if not on.any():
        return None, 0.0
    k = np.clip(np.round(src[on]).astype(int), 0, len(q) - 1)
    a, b = q[:len(on)][on] - q[:len(on)][on].mean(0), q[k] - q[k].mean(0)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())), float(on.mean())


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
                hm, hl = holds(q, d["music_on"], d["music_off"])
                rc, share = rep_corr(q, d)
                x = dict(song=m, seed=s, holds_min=hm, hold_len=hl, rep_corr=rc, rep_share=share,
                         lock2=G.beat_lock(q[:len(d["F"])], d["F"], harm=2), lock2_other=G.beat_lock(q[:len(Fo)], Fo, harm=2),
                         bb_j2j3=beat_band(q, d["bpm"]).tolist(), motifs=len(rep.get("motifs", [])),
                         kinds=[z["kind"] for z in rep.get("motifs", [])], speed=float(G.joint_speed(q, FS).mean()),
                         ok=bool(c["in_range"] and max(c["v_use"]) <= 1 and max(c["a_use"]) <= 1 and c["z_min"] >= robot.Z_MIN - 1e-3),
                         v_use=max(c["v_use"]), a_use=max(c["a_use"]), z_min=c["z_min"])
                fp = rep.get("final_pose_s")
                if fp:
                    b = np.asarray(d["beats_all"])
                    k0, k1 = int(fp[0] * FS), int(fp[1] * FS)
                    vmax = np.abs(np.gradient(q, 1 / FS, axis=0)).max(1)[k0:k1]
                    moving = np.nonzero(vmax >= 1.0)[0]
                    ks = int(moving[-1]) + 1 if moving.size else 0      # settled: every joint below 1 deg/s afterwards
                    x.update(fp_before_end=d["music_off"] - fp[0],
                             fp_eight=bool(np.min(np.abs(b[d["downbeat"] % 8::8] - fp[0])) < 0.04),
                             fp_settle=ks / FS, fp_max_speed=float(vmax[ks:].max()) if ks < len(vmax) else 0.0,
                             end_dev=float(np.abs(q[-1] - np.asarray(r["home"])).max()))
                tw = rep.get("turns_s", [])
                if tw:
                    kp, kt, kb, ke = [int(round(v * FS)) for v in tw[0]]
                    x.update(turn=dict(total_s=(ke - kp) / FS, turn_s=(kb - kt) / FS, j1=[float(q[kt, 0]), float(q[kb, 0])],
                                       peak_j1=float(np.abs(np.gradient(q[kt:kb, 0], 1 / FS)).max()),
                                       flange_z=float(robot.flange_xyz(q[kt:kb])[:, 2].mean())))
                R[name].append(x)
        print(m, " | ".join(f"{k}: lock2 {np.mean([x['lock2'] for x in R[k] if x['song'] == m]):.3f} holds "
                            f"{np.mean([x['holds_min'] for x in R[k] if x['song'] == m]):.1f}" for k in SET), flush=True)
    S = {}
    for k, rr in R.items():
        rc = [x["rep_corr"] for x in rr if x["rep_corr"] is not None]
        S[k] = dict(lock2=float(np.mean([x["lock2"] for x in rr])), lock2_other=float(np.mean([x["lock2_other"] for x in rr])),
                    holds_min=float(np.mean([x["holds_min"] for x in rr])),
                    hold_len=float(np.median([x["hold_len"] for x in rr if x["hold_len"] > 0] or [0])),
                    rep_corr=float(np.mean(rc)) if rc else None, rep_share=[float(min(x["rep_share"] for x in rr)), float(max(x["rep_share"] for x in rr))],
                    songs_with_repeats=int(len({x["song"] for x in rr if x["rep_share"] > 0})),
                    bb_j2j3=np.mean([x["bb_j2j3"] for x in rr], 0).tolist(), motifs_per_run=float(np.mean([x["motifs"] for x in rr])),
                    motifs_range=[int(min(x["motifs"] for x in rr)), int(max(x["motifs"] for x in rr))],
                    speed=float(np.mean([x["speed"] for x in rr])), all_ok=all(x["ok"] for x in rr),
                    v_use=max(x["v_use"] for x in rr), a_use=max(x["a_use"] for x in rr), z_min=min(x["z_min"] for x in rr))
        fp = [x for x in rr if "fp_before_end" in x]
        if fp:
            S[k].update(fp_before_end=[min(x["fp_before_end"] for x in fp), max(x["fp_before_end"] for x in fp)],
                        fp_on_eight=float(np.mean([x["fp_eight"] for x in fp])), fp_max_speed=max(x["fp_max_speed"] for x in fp),
                        fp_settle=[min(x["fp_settle"] for x in fp), max(x["fp_settle"] for x in fp)],
                        end_dev=max(x["end_dev"] for x in fp))
        tt = [x["turn"] for x in rr if "turn" in x]
        if tt:
            S[k].update(turn_runs=len(tt), turn_songs=sorted({x["song"] for x in rr if "turn" in x}),
                        turn_s=[min(t["turn_s"] for t in tt), max(t["turn_s"] for t in tt)],
                        turn_total_s=[min(t["total_s"] for t in tt), max(t["total_s"] for t in tt)],
                        turn_peak_j1=max(t["peak_j1"] for t in tt), turn_flange_z=float(np.mean([t["flange_z"] for t in tt])),
                        turn_j1=[float(np.mean([abs(t["j1"][1] - t["j1"][0]) for t in tt]))])
    S["dancers"] = dict(holds_min=4.9, hold_len_beats=0.53, note="results/pause_analysis + holds_where (extremity speed)")
    print(json.dumps(S, indent=1))
    (G.HERE / "results" / "eval_choreo.json").write_text(json.dumps(dict(summary=S, runs=R), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
