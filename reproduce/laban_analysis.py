"""Which Laban elements (Body, Space, Effort, Shape) does the teacher retargeting keep, and how much do they depend on the
music? Dancer (AIST++ keypoints) vs teacher v3 (cache/dataset.npz) vs teacher v4 (cache/dataset_v4.npz) vs teacher v5
(cache/dataset_v5.npz, arm levels), all sequences.

    py -3.12 laban_analysis.py

Per descriptor (dg.laban):
  eta2_song   share of the variance (of the ranks) explained by the music: 0 = the same on every song, 1 = fixed by the song
  eta2_genre  the same for the genre
  r_seq       Spearman correlation dancer vs teacher over all sequences (is the dancer's quality kept, dance by dance?)
  r_song      Spearman correlation of the song means dancer vs teacher (60 songs)
Writes results/laban_seq.npz (per-sequence descriptors) and results/laban_analysis.json / .md.
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from dg import laban

HERE = Path(__file__).resolve().parents[1]                # repository root
sys.path.insert(0, str(HERE / "reproduce"))
from dancesim import aist  # noqa: E402


def eta2(x, g):
    r = rankdata(x)
    m = r.mean()
    tot = ((r - m) ** 2).sum()
    between = sum((g == k).sum() * (r[g == k].mean() - m) ** 2 for k in np.unique(g))
    return float(between / tot)


def main():
    Z3, Z4 = np.load(HERE / "cache" / "dataset.npz"), np.load(HERE / "cache" / "dataset_v4.npz")
    m3, m4 = json.loads(str(Z3["meta"])), json.loads(str(Z4["meta"]))
    i4 = {x["seq"]: j for j, x in enumerate(m4)}
    Z5 = np.load(HERE / "cache" / "dataset_v5.npz")
    i5 = {x["seq"]: j for j, x in enumerate(json.loads(str(Z5["meta"])))}
    rows, seqs, songs, genres = {"dancer": [], "teacher_v3": [], "teacher_v4": [], "teacher_v5": []}, [], [], []
    t0 = time.time()
    for j, x in enumerate(m3):
        if x["seq"] not in i4 or x["seq"] not in i5 or Z3["off"][j + 1] - Z3["off"][j] < 150:
            continue
        k = i4[x["seq"]]
        rows["dancer"].append(laban.vec(laban.dancer(aist.load_keypoints(x["seq"]))))
        rows["teacher_v3"].append(laban.vec(laban.robot_desc(Z3["q"][Z3["off"][j]:Z3["off"][j + 1]])))
        rows["teacher_v4"].append(laban.vec(laban.robot_desc(Z4["q"][Z4["off"][k]:Z4["off"][k + 1]])))
        k5 = i5[x["seq"]]
        rows["teacher_v5"].append(laban.vec(laban.robot_desc(Z5["q"][Z5["off"][k5]:Z5["off"][k5 + 1]])))
        seqs.append(x["seq"]), songs.append(x["music"]), genres.append(x["genre"])
        if len(seqs) % 200 == 0:
            print(len(seqs), f"{time.time() - t0:.0f} s", flush=True)
    X = {k: np.array(v) for k, v in rows.items()}
    songs, genres = np.array(songs), np.array(genres)
    np.savez_compressed(HERE / "results" / "laban_seq.npz", seqs=np.array(seqs), songs=songs, genres=genres,
                        names=np.array(laban.NAMES), **X)
    us = np.unique(songs)
    S = {}
    for i, n in enumerate(laban.NAMES):
        S[n] = {}
        for src, A in X.items():
            S[n][src] = dict(eta2_song=eta2(A[:, i], songs), eta2_genre=eta2(A[:, i], genres))
            if src != "dancer":
                S[n][src]["r_seq"] = float(spearmanr(X["dancer"][:, i], A[:, i])[0])
                S[n][src]["r_song"] = float(spearmanr([X["dancer"][songs == s, i].mean() for s in us],
                                                      [A[songs == s, i].mean() for s in us])[0])
    # cross check: does the teacher's descriptor follow a DIFFERENT dancer quality better? (mapping mix-ups)
    out = dict(n_seq=len(seqs), n_songs=len(us), descriptors=S)
    (HERE / "results" / "laban_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    L = ["| Laban | descriptor | η² song: dancer / T v3 / T v4 | η² genre: dancer / T v3 / T v4 | r seq dancer–T v3 / v4 | r song dancer–T v3 / v4 / v5 |",
         "|---|---|---|---|---|---|"]
    for g, names in laban.GROUPS.items():
        for n in names:
            s = S[n]
            L.append(f"| {g} | {n} | {s['dancer']['eta2_song']:.2f} / {s['teacher_v3']['eta2_song']:.2f} / "
                     f"{s['teacher_v4']['eta2_song']:.2f} | {s['dancer']['eta2_genre']:.2f} / "
                     f"{s['teacher_v3']['eta2_genre']:.2f} / {s['teacher_v4']['eta2_genre']:.2f} | "
                     f"{s['teacher_v3']['r_seq']:.2f} / {s['teacher_v4']['r_seq']:.2f} | "
                     f"{s['teacher_v3']['r_song']:.2f} / {s['teacher_v4']['r_song']:.2f} / {s['teacher_v5']['r_song']:.2f} |")
    txt = "\n".join(L)
    (HERE / "results" / "laban_analysis.md").write_text(
        f"# Laban descriptors: dancer vs teacher ({len(seqs)} sequences, {len(us)} songs)\n\n" + txt + "\n", encoding="utf8")
    print(txt)


if __name__ == "__main__":
    main()
