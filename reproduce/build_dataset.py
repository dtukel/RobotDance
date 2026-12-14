"""Training data: every AIST++ sequence (minus the ignore list) -> RV-7FL joints (teacher retargeting) + music features.

    py -3.12 build_dataset.py [--out dataset.npz] [--beat-fc 4.0] [--teacher5]
    (v4: --out dataset_v4.npz --beat-fc 4.0; v5: --out dataset_v5.npz --beat-fc 4.0 --teacher5)

The ten test songs (one per genre, the AIST++ cross-modal test music) are held out completely: no dance on them is
used for training, so they are music the model has never heard. Writes cache/dataset.npz (local only: derived from
AIST++ keypoints, CC BY 4.0, and the AIST Dance DB music features; do not redistribute the music).
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]                # repository root
sys.path.insert(0, str(HERE / "reproduce"))
from dancesim import aist  # noqa: E402
from dg import audio, retarget  # noqa: E402

TEST_MUSIC = ["mBR0", "mPO1", "mLO2", "mMH3", "mLH4", "mKR2", "mJS3", "mJB5", "mHO5", "mWA0"]
DATA = Path(aist.DATA_ROOT)
OUT = HERE / "cache"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset.npz", help="file name in cache/")
    ap.add_argument("--beat-fc", type=float, default=None, help="teacher v4: raise the cut-offs to this [Hz] (+ pelvis bounce)")
    ap.add_argument("--teacher5", action="store_true", help="teacher v5: arm levels (retarget.TEACHER5)")
    a = ap.parse_args()
    retarget.BEAT_FC = a.beat_fc
    retarget.TEACHER5 = a.teacher5
    print("teacher5" if a.teacher5 else "", "teacher", "v3" if a.beat_fc is None else f"v4 (cut-offs >= {a.beat_fc} Hz, pelvis bounce {retarget.BOUNCE})", flush=True)
    OUT.mkdir(exist_ok=True)
    ignore = set(x.strip() for x in (DATA / "aistpp" / "ignore_list.txt").read_text().split())
    seqs = sorted(p.stem for p in (DATA / "aistpp" / "keypoints3d").glob("*.pkl") if p.stem not in ignore)
    mus = {}
    t0 = time.time()
    for m in sorted({s.split("_")[4] for s in seqs}):
        d = audio.file_features(DATA / "aist_audio" / f"{m}.wav")
        mus[m] = d
        print(f"music {m}: {d['F'].shape[0] / audio.FPS:.0f} s, {d['bpm']:.1f} BPM (catalogue {aist.nominal_bpm(m):.0f})", flush=True)
    Q, Fm, meta, off = [], [], [], [0]
    for i, s in enumerate(seqs):
        m = s.split("_")[4]
        try:
            q = retarget.retarget(aist.load_keypoints(s))
        except Exception as e:                       # noqa: BLE001
            print("skip", s, e)
            continue
        n = min(q.shape[0], mus[m]["F"].shape[0])
        if n < 90:
            continue
        Q.append(q[:n].astype(np.float32))
        Fm.append(mus[m]["F"][:n])
        off.append(off[-1] + n)
        meta.append(dict(seq=s, music=m, genre=s[1:3], situation=s.split("_")[1], test=m in TEST_MUSIC))
        if i % 100 == 0:
            print(f"{i}/{len(seqs)} {s} {n / 30:.0f} s  ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(OUT / a.out, teacher_fc=-1.0 if a.beat_fc is None else a.beat_fc, q=np.concatenate(Q), feat=np.concatenate(Fm), off=np.array(off),
                        meta=json.dumps(meta), beats=json.dumps({m: d["beats"].tolist() for m, d in mus.items()}),
                        bpm=json.dumps({m: d["bpm"] for m, d in mus.items()}))
    ntr = sum(not x["test"] for x in meta)
    print(f"done: {len(meta)} sequences ({ntr} train, {len(meta) - ntr} test-music), "
          f"{off[-1] / 30 / 3600:.2f} h, {time.time() - t0:.0f} s -> {OUT / a.out}")


if __name__ == "__main__":
    main()
