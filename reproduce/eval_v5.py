"""Music dependence of model v3 vs v5 on the ten held-out songs (does the generated beat-band motion follow the music?).

    py -3.12 eval_v5.py [--seeds 3]

Variants (same songs and seeds):
  v3 model+cpg        active model v3, fixed CPG accent amplitudes (the current method)
  v5 model            model v5 (two streams, teacher v5) post-processed, no CPG
  v5 model+cpg fixed  model v5 + CPG with the fixed amplitudes
  v5 model+cpg learn  model v5 + CPG with amplitudes from the learned fast-stream envelope (proposed v5)
Per run: beat-band share of the raw network output (J2..J6, 0.8 f_beat .. 4.5 Hz), beat-band RMS of the final motion,
lock2 and windowed lock2 (4 s windows) against the song's own and the next song's beat grid, mean speed, limits.
Per song: correlation of the beat-band RMS with the real dancers' beat-band share (AIST++ keypoints of the same song) and
a song-retrieval test: the 6 features (log beat-band RMS J2..J6, log speed) of a generated dance, z-scored over the ten
songs, matched to the teacher dances of the ten songs (same z-scoring); top-1 accuracy (chance 0.10) and mean rank
(chance 5.5). Writes results/eval_v5.json.
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

import evaluate as E
import generate as G
from dg import audio, robot

HERE = Path(__file__).resolve().parents[1]                # repository root
sys.path.insert(0, str(HERE / "reproduce"))
from dancesim import aist  # noqa: E402

TEST = E.TEST
FS = audio.FPS
CK = {"v3": HERE / "checkpoints" / "dance_diffusion_v3.pt", "v5": HERE / "checkpoints" / "dance_diffusion_v5.pt"}
DATA = {"v3": "dataset.npz", "v5": "dataset_v5.npz"}


def share(x, fb, fs=FS):
    x = x - x.mean(0)
    P = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return float(P[(f > 0.8 * fb) & (f < 4.5)].sum() / max(P[f > 0.05].sum(), 1e-12))


def band_rms(q, fb, fs=FS):
    b, a = butter(2, [0.8 * fb / (fs / 2), 4.5 / (fs / 2)], btype="band")
    return np.sqrt((filtfilt(b, a, q[:, 1:], axis=0) ** 2).mean(0))        # J2..J6 [deg]


def win_lock(q, F, harm=2, win=120, hop=60):
    n = min(len(q), len(F))
    v = G.joint_speed(q[:n], FS)
    ph = np.arctan2(F[:n, 34], F[:n, 35])
    out = []
    for s in range(60, len(v) - win - 60, hop):
        vv, pp = v[s:s + win], ph[s:s + win]
        if vv.sum() > 1e-6:
            out.append(np.abs((vv * np.exp(1j * harm * pp)).sum()) / vv.sum())
    return float(np.mean(out)) if out else float("nan")


def feats(q, fb):
    return np.concatenate([np.log(band_rms(q, fb) + 1e-3), [np.log(G.joint_speed(q, FS).mean() + 1e-3)]])


def retrieval(gen, ref):
    """gen: {song: [feature vectors]}, ref: {song: feature vector}; z-score each set over the songs"""
    R = np.array([ref[m] for m in TEST])
    R = (R - R.mean(0)) / (R.std(0) + 1e-9)
    G_ = np.array([np.mean(gen[m], 0) for m in TEST])
    mu, sd = G_.mean(0), G_.std(0) + 1e-9
    top1, ranks = [], []
    for i, m in enumerate(TEST):
        for g in gen[m]:
            z = (g - mu) / sd
            d = np.linalg.norm(R - z[None], axis=1)
            r = int((d < d[i]).sum()) + 1
            ranks.append(r)
            top1.append(r == 1)
    return dict(top1=float(np.mean(top1)), mean_rank=float(np.mean(ranks)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    D = {m: audio.file_features(HERE.parent / "data" / "aist_audio" / f"{m}.wav") for m in TEST}
    # real dancers and teachers of the held-out songs
    dancer, teacher = {}, {"v3": {}, "v5": {}}
    Z = {k: np.load(HERE / "cache" / v) for k, v in DATA.items()}
    for m in TEST:
        fb = D[m]["bpm"] / 60
        sh, tf = [], {"v3": [], "v5": []}
        meta = json.loads(str(Z["v3"]["meta"]))
        for k in ("v3", "v5"):
            mk, off, Q = json.loads(str(Z[k]["meta"])), Z[k]["off"], Z[k]["q"]
            for j, x in enumerate(mk):
                if x["music"] == m and off[j + 1] - off[j] > 200:
                    tf[k].append(feats(Q[off[j]:off[j + 1]].astype(float), fb))
            teacher[k][m] = np.mean(tf[k], 0)
        for j, x in enumerate(meta):
            if x["music"] == m and Z["v3"]["off"][j + 1] - Z["v3"]["off"][j] > 200:
                K = np.asarray(aist.load_keypoints(x["seq"]), float)[::2]
                rel = (K - 0.5 * (K[:, 11:12] + K[:, 12:13])).reshape(len(K), -1)
                sh.append(share(rel, fb))
        dancer[m] = float(np.mean(sh))
    V = ["v3 model+cpg", "v5 model", "v5 model+cpg fixed", "v5 model+cpg learn"]
    R = {k: [] for k in V}
    raw = {"v3": [], "v5": []}
    gen = {k: {m: [] for m in TEST} for k in V}
    graw = {k: {m: [] for m in TEST} for k in ("v3", "v5")}
    for i, m in enumerate(TEST):
        d = D[m]
        fb = d["bpm"] / 60
        Fo = D[TEST[(i + 1) % len(TEST)]]["F"]
        bt = G.cpg_phase(d["F"], d["bpm"])
        for ver in ("v3", "v5"):
            G.CKPT = CK[ver]
            _, C = G.load_model()
            for s in range(a.seeds):
                q, mean, fast = G.generate_from_features(d["F"], seed=s, return_fast=True)
                home = mean.astype(float).copy()
                home[[0, 3, 5]] = 0.0
                raw[ver].append(dict(song=m, seed=s, share=share(q[:, 1:].astype(float), fb)))
                graw[ver][m].append(feats(q.astype(float), fb))
                runs = {"v3 model+cpg": lambda: G.postprocess(q.astype(float), home, beat=bt, music=d)} if ver == "v3" else {
                    "v5 model": lambda: G.postprocess(q.astype(float), home, music=d),
                    "v5 model+cpg fixed": lambda: G.postprocess(q.astype(float), home, beat=bt, music=d),
                    "v5 model+cpg learn": lambda: G.postprocess(q.astype(float), home, music=d,
                                                                beat=(*bt, G.learned_amp(fast, C["fast_ref"])))}
                for k, f in runs.items():
                    x = f()
                    c = robot.check(x, 1 / FS)
                    gen[k][m].append(feats(x, fb))
                    R[k].append(dict(song=m, seed=s, bb_rms=float(band_rms(x, fb).mean()),
                                     lock2=G.beat_lock(x, d["F"], harm=2), lock2_other=G.beat_lock(x, Fo, harm=2),
                                     wlock2=win_lock(x, d["F"]), wlock2_other=win_lock(x, Fo),
                                     speed=float(G.joint_speed(x, FS).mean()),
                                     ok=bool(c["in_range"] and max(c["v_use"]) <= 1 and max(c["a_use"]) <= 1
                                             and c["z_min"] >= robot.Z_MIN - 1e-3)))
        print(m, f"{d['bpm']:.0f} BPM dancer {100 * dancer[m]:.1f}% |",
              " ".join(f"{k}: bb {np.mean([r['bb_rms'] for r in R[k] if r['song'] == m]):.2f}" for k in V), flush=True)
    dv = np.array([dancer[m] for m in TEST])
    S = dict(dancer_share={m: round(dancer[m], 4) for m in TEST})
    for ver in ("v3", "v5"):
        sh = np.array([np.mean([r["share"] for r in raw[ver] if r["song"] == m]) for m in TEST])
        S[f"{ver} raw"] = dict(beat_band_share=float(sh.mean()), corr_dancer=float(np.corrcoef(sh, dv)[0, 1]),
                               retrieval_vs_teacher=retrieval(graw[ver], teacher[ver]))
    for k in V:
        rr = R[k]
        bb = np.array([np.mean([r["bb_rms"] for r in rr if r["song"] == m]) for m in TEST])
        ver = k[:2]
        S[k] = dict(**{x: float(np.mean([r[x] for r in rr])) for x in ("bb_rms", "lock2", "lock2_other", "wlock2",
                                                                         "wlock2_other", "speed")},
                    bb_rms_spread=float(bb.max() / max(bb.min(), 1e-9)), corr_dancer=float(np.corrcoef(bb, dv)[0, 1]),
                    retrieval_vs_teacher=retrieval(gen[k], teacher[ver]), all_ok=all(r["ok"] for r in rr))
    print(json.dumps(S, indent=1))
    (HERE / "results" / "eval_v5.json").write_text(json.dumps(dict(summary=S, runs=R, raw=raw), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
