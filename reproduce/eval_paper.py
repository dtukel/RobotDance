"""All numbers and figure data for the IEEE Access paper, with the active model (v4 since 2026-12-12; v3 numbers in results/paper_eval_v3.json), on the ten held-out songs.

    py -3.12 eval_paper.py [--seeds 3]

Variants (same songs, same seeds):
  teacher     the real AIST++ dances to the held-out songs, retargeted to the RV-7FL (the targets the model never saw)
  model       diffusion model only (guidance 2), post-processed (fade, range, speed / acceleration, floor)
  model+cpg   the same samples with the CPG beat layer (the proposed method)
  cpg         CPG beat layer alone around the home posture (no learned motion)
  uncond      model with guidance 0 and the music dropped (no music information) + CPG
Metrics per run: beat locking lock1 / lock2 against the song's own beat grid and against the next song's grid
(chance), J1 range and slow sweep, share of the J1 travel near phrase starts / section boundaries, mean joint speed,
jitter (mean |second difference|), flange travel (std of the flange position), seed diversity, limit use.
Writes results/paper_eval.json and results/paper_example.npz (figure data).
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import json
import time
from pathlib import Path

import numpy as np

import evaluate as E
import generate as G
from dg import audio, robot

HERE = Path(__file__).resolve().parents[1]                # repository root
TEST = E.TEST
FS = audio.FPS


def coupling(q, level, margin=2.0):
    """correlation of the joint speed with the music level, both low-passed at 0.5 Hz (first / last 2 s excluded)"""
    from scipy.signal import butter, filtfilt
    n = min(len(q), len(level))
    b, a_ = butter(2, 0.5 / (FS / 2))
    v = filtfilt(b, a_, G.joint_speed(q[:n], FS))
    lv = filtfilt(b, a_, np.asarray(level[:n], float))
    m = slice(int(margin * FS), n - int(margin * FS))
    return float(np.corrcoef(v[m], lv[m])[0, 1])


def metrics(q, d, Fo, Lo=None):
    c = robot.check(q, 1 / FS)
    xyz = robot.flange_xyz(q)
    j = E.j1_stats(q, d)
    return dict(lock1=G.beat_lock(q, d["F"]), lock1_other=G.beat_lock(q, Fo),
                lock2=G.beat_lock(q, d["F"], harm=2), lock2_other=G.beat_lock(q, Fo, harm=2),
                j1_ptp=j["j1_ptp"], j1_slow_std=j["j1_slow_std"], j1_near=j["j1_move_near_phrase"],
                t_near=j["time_near_phrase"], speed=float(G.joint_speed(q, FS).mean()),
                jitter=float(np.abs(np.diff(q, 2, axis=0)).mean()),
                tcp_cm=float(100 * np.sqrt(xyz.var(0).sum())),
                coup=coupling(q, d["level"]), coup_other=coupling(q, Lo) if Lo is not None else float("nan"),
                v_use=float(max(c["v_use"])), a_use=float(max(c["a_use"])), z_min=float(c["z_min"]),
                ok=bool(c["in_range"] and max(c["v_use"]) <= 1 and max(c["a_use"]) <= 1 and c["z_min"] >= robot.Z_MIN - 1e-3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    D = {m: audio.file_features(HERE.parent / "data" / "aist_audio" / f"{m}.wav") for m in TEST}
    net, C = G.load_model()
    Z = np.load(HERE / "cache" / C.get("data", "dataset.npz"))          # the teacher the active model was trained on
    meta, off, Q = json.loads(str(Z["meta"])), Z["off"], Z["q"]
    R = {k: [] for k in ("teacher", "model", "model+cpg", "cpg", "uncond")}
    div, comp, songs = {"model": [], "model+cpg": []}, [], {}
    example = None
    for i, m in enumerate(TEST):
        d = D[m]
        Fo = D[TEST[(i + 1) % len(TEST)]]["F"]
        Lo = D[TEST[(i + 1) % len(TEST)]]["level"]
        bt = G.cpg_phase(d["F"], d["bpm"])
        qs = {"model": [], "model+cpg": []}
        for s in range(a.seeds):
            t0 = time.time()
            q, mean, fast = G.generate_from_features(d["F"], seed=s, return_fast=True)
            btm = bt if fast is None else (*bt, G.learned_amp(fast, C["fast_ref"]))     # v4: learned accent amplitudes
            home = mean.astype(float).copy()
            home[[0, 3, 5]] = 0.0
            q1 = G.postprocess(q.astype(float), home, music=d)
            q2 = G.postprocess(q.astype(float), home, beat=btm, music=d)
            comp.append((time.time() - t0) / (d["F"].shape[0] / FS))
            for k, x in (("model", q1), ("model+cpg", q2)):
                qs[k].append(x)
                R[k].append(dict(song=m, seed=s, **metrics(x, d, Fo, Lo)))
            qu, _, fu = G.generate_from_features(d["F"], seed=s, guidance=0.0, return_fast=True)
            btu = bt if fu is None else (*bt, G.learned_amp(fu, C["fast_ref"]))
            R["uncond"].append(dict(song=m, seed=s, **metrics(G.postprocess(qu.astype(float), home, beat=btu, music=d), d, Fo, Lo)))
            if s == 0:
                R["cpg"].append(dict(song=m, seed=s, **metrics(
                    G.postprocess(np.repeat(home[None], d["F"].shape[0], 0), home, beat=bt, music=d), d, Fo, Lo)))
            if m == "mJB5" and s == 0:
                example = dict(q_model=q1, q_cpg=q2, q_raw=q.astype(float) , beats=d["beats"], sections=np.array(d["sections"]),
                               F=d["F"], home=home, theta=bt[0], level=d["level"], music=np.array([d["music_on"], d["music_off"]]))
        for k in qs:
            div[k] += [float(np.abs(qs[k][x] - qs[k][y]).mean()) for x in range(a.seeds) for y in range(x + 1, a.seeds)]
        n_t = 0
        for j, x in enumerate(meta):
            if x["music"] == m and off[j + 1] - off[j] > 200:
                R["teacher"].append(dict(song=m, seed=-1, **metrics(Q[off[j]:off[j + 1]].astype(float), d, Fo, Lo)))
                n_t += 1
        songs[m] = dict(bpm=round(float(d["bpm"]), 1), dur=round(d["F"].shape[0] / FS, 1), n_teacher=n_t,
                        genre=m[1:3])
        print(m, {k: round(float(np.mean([r["lock2"] for r in v if r["song"] == m])), 3) for k, v in R.items()}, flush=True)

    keys = [k for k in R["model"][0] if k not in ("song", "seed", "ok")]
    S = {}
    for k, v in R.items():
        S[k] = dict(n=len(v), all_ok=all(r["ok"] for r in v),
                    **{x: float(np.mean([r[x] for r in v])) for x in keys},
                    **{x + "_sd": float(np.std([r[x] for r in v])) for x in ("lock1", "lock2", "j1_ptp", "speed", "tcp_cm")})
        # songs on which the own-grid locking beats the other-song grid
        own = {m: np.mean([r["lock2"] for r in v if r["song"] == m]) for m in TEST}
        oth = {m: np.mean([r["lock2_other"] for r in v if r["song"] == m]) for m in TEST}
        S[k]["songs_lock2_above_chance"] = int(sum(own[m] > oth[m] for m in TEST))
    S["diversity_deg"] = {k: float(np.mean(v)) for k, v in div.items()}
    S["compute_s_per_s"] = float(np.mean(comp))
    sp_m = [np.mean([r["speed"] for r in R["model"] if r["song"] == m]) for m in TEST]
    sp_t = [np.mean([r["speed"] for r in R["teacher"] if r["song"] == m]) for m in TEST]
    bpm = [songs[m]["bpm"] for m in TEST]
    S["speed_corr_model_teacher"] = float(np.corrcoef(sp_m, sp_t)[0, 1])
    S["speed_corr_model_bpm"] = float(np.corrcoef(sp_m, bpm)[0, 1])
    S["speed_corr_teacher_bpm"] = float(np.corrcoef(sp_t, bpm)[0, 1])
    S["params"] = int(sum(p.numel() for p in net.parameters()))
    S["train"] = dict(step=int(C["step"]), version=int(C.get("version", 0)), W=int(C["W"]), patch=int(C["patch"]))
    S["songs"] = songs
    print(json.dumps({k: (v if not isinstance(v, dict) else {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()})
                      for k, v in S.items()}, indent=1))
    (HERE / "results" / "paper_eval.json").write_text(json.dumps(dict(summary=S, runs=R), indent=1), encoding="utf8")
    np.savez_compressed(HERE / "results" / "paper_example.npz", **example)


if __name__ == "__main__":
    main()
