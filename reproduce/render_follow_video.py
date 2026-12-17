"""Video: an AIST++ dancer (3-D skeleton) and the RV-7FL following the same dance through the teacher mapping
(Section III of the paper), side by side. Needs the AIST++ keypoints and the AIST music on your computer (see
reproduce/README.md).

The AIST music is NOT put into the video (it may not be redistributed). Instead the sound track is a drum pattern made
here on the beats that the beat tracker finds in the original song, so dancer, robot and sound stay in time.

    python reproduce/render_follow_video.py gPO_sFM_cAll_d10_mPO1_ch02 out.mp4 [--mesh cad/local/rv7fl_mesh.js]
    python reproduce/render_follow_video.py SEQ out.mp4 --silent        # no sound at all
"""
import argparse
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "reproduce"), str(ROOT / "examples")]
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

import render_video as RV  # noqa: E402
from dancesim import aist  # noqa: E402
from dg import audio, retarget, robot  # noqa: E402
from make_test_music import FS as SFS, hat, kick, snare  # noqa: E402

BONES = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (0, 5), (0, 6), (0, 1), (0, 2), (1, 3), (2, 4)]                  # COCO 17


def bone_colour(u, v):
    """dancer's left side (odd COCO indices) blue, right side (even) red, the rest grey"""
    if u > 0 and v > 0 and u % 2 == 1 and v % 2 == 1:
        return "#1f77b4"
    if u > 0 and v > 0 and u % 2 == 0 and v % 2 == 0:
        return "#d62728"
    return "#555555"


GENRE = dict(BR="Break", PO="Pop", LO="Lock", MH="Middle Hip-hop", LH="LA Hip-hop", HO="House", WA="Waack",
             KR="Krump", JS="Street Jazz", JB="Ballet Jazz")


def beat_track(d, dur):
    """drums on the tracked beats of the original song: kick on 1 and 3, snare on 2 and 4, hi-hat on the eighths"""
    rng = np.random.default_rng(0)
    y = np.zeros(int((dur + 1.0) * SFS))
    b = np.asarray(d["beats_all"], float)
    db = int(d["downbeat"]) % 4

    def add(t, x, g):
        s = int(t * SFS)
        if 0 <= s < len(y):
            L = min(len(x), len(y) - s)
            y[s:s + L] += g * x[:L]
    for i, t in enumerate(b):
        if not (d["music_on"] <= t <= d["music_off"]):
            continue
        k = (i - db) % 4
        add(t, kick(int(0.35 * SFS)), 0.9 if k in (0, 2) else 0.0)
        add(t, snare(int(0.2 * SFS), rng), 0.5 if k in (1, 3) else 0.0)
        add(t, hat(int(0.04 * SFS), rng), 0.15)
        if i + 1 < len(b):
            add(0.5 * (t + b[i + 1]), hat(int(0.04 * SFS), rng), 0.1)
    return (0.9 * y / max(np.max(np.abs(y)), 1e-9)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq", help="AIST++ sequence, e.g. gPO_sFM_cAll_d10_mPO1_ch02")
    ap.add_argument("out")
    ap.add_argument("--mesh", default=str(ROOT / "web" / "rv7fl_simple_mesh.js"))
    ap.add_argument("--silent", action="store_true")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    retarget.BEAT_FC, retarget.TEACHER5 = 4.0, True                       # teacher of the paper (v5)
    K = np.asarray(aist.load_keypoints(a.seq), float)                     # (N, 17, 3) at 60 fps, z up, m
    q = retarget.retarget(K)                                               # (M, 6) deg at 30 fps
    K = K[::2][:len(q)]
    music = aist.music_of(a.seq)
    d = audio.file_features(aist.audio_path(music))
    dur = len(q) / retarget.OUT_FPS
    mesh = RV.load_mesh(Path(a.mesh))
    cad = "simple" not in Path(a.mesh).name
    chain = robot.CHAIN

    W, H = 1280, 680
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor("white")
    axs = [fig.add_axes([0.0, 0.0, 0.5, 0.9]), fig.add_axes([0.5, 0.0, 0.5, 0.9])]
    floor = K[:, [11, 12], :].mean(1)                                     # pelvis track: centre the dancer's floor
    c0 = np.array([np.median(floor[:, 0]), np.median(floor[:, 1]), 0.0])
    zmin = np.percentile(K[:, :, 2], 1)
    Ks = (K - c0) - np.array([0, 0, zmin])
    Ks = Ks * 0.78                                                         # dancer drawn at about the robot's size
    # camera following the dancer: the skeleton is drawn relative to its pelvis smoothed over 2 s; the floor grid
    # slides the other way, so the travel on the floor still shows
    pel = Ks[:, [11, 12], :2].mean(1)
    L = int(2.0 * retarget.OUT_FPS)
    pad = np.pad(pel, ((L, L), (0, 0)), mode="edge")
    cam = np.stack([np.convolve(pad[:, j], np.ones(2 * L + 1) / (2 * L + 1), "valid") for j in range(2)], 1)
    STEP = 0.2

    def grid(off):
        o = np.mod(off, STEP)
        g = np.arange(-1.0, 1.01, STEP)
        return [RV.project(np.array([[x - o[0], -0.9, 0], [x - o[0], 0.9, 0]])) for x in g if abs(x - o[0]) <= 0.9] + \
               [RV.project(np.array([[-0.9, y - o[1], 0], [0.9, y - o[1], 0]])) for y in g if abs(y - o[1]) <= 0.9]
    grids = []
    for ax in axs:
        ax.set_xlim(-0.95, 0.95)
        ax.set_ylim(-0.45, 1.45)
        ax.set_aspect("equal")
        ax.axis("off")
        gc = LineCollection(grid(np.zeros(2)), colors="#dddddd", linewidths=0.8, zorder=0)
        ax.add_collection(gc)
        grids.append(gc)
    sk = LineCollection([], linewidths=4.0, zorder=2, capstyle="round")
    axs[0].add_collection(sk)
    head = axs[0].scatter([], [], s=140, c="#444444", zorder=3)
    robot_pc = PolyCollection([], linewidths=0.6, zorder=2)
    axs[1].add_collection(robot_pc)
    fig.text(0.25, 0.955, "AIST++ dancer (3-D skeleton)", ha="center", fontsize=14)
    fig.text(0.75, 0.955, "RV-7FL following it (teacher mapping)", ha="center", fontsize=14)
    g = a.seq.split("_")[0][1:]
    fig.text(0.01, 0.015, f"Dancer: AIST++ {a.seq} ({GENRE.get(g, g)}), Li et al. 2021, CC BY 4.0. "
             f"Sound: drums on the beats of the original song (AIST music not included).", fontsize=8, color="#666666")
    fig.text(0.99, 0.015, "RV-7FL shape from Mitsubishi Electric CAD data" if cad else
             "simplified RV-7FL-like model (not Mitsubishi CAD)", ha="right", fontsize=8, color="#666666")
    tt = fig.text(0.5, 0.91, "", ha="center", fontsize=11, family="monospace")
    fig.canvas.draw()

    with tempfile.TemporaryDirectory() as tmp:
        cmd = [RV.ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
               "-r", str(a.fps), "-i", "-"]
        if not a.silent:
            wav = Path(tmp) / "beats.wav"
            y = beat_track(d, dur)
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SFS)
                w.writeframes((y * 32767).astype(np.int16).tobytes())
            cmd += ["-i", str(wav), "-map", "0:v", "-map", "1:a", "-af", "apad", "-c:a", "aac", "-ar", "44100",
                    "-ac", "2", "-b:a", "160k"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-t", f"{dur:.3f}", "-movflags", "+faststart",
                str(a.out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        n = int(dur * a.fps)
        for k in range(n):
            i = min(int(k * retarget.OUT_FPS / a.fps), len(q) - 1)
            P = RV.project(Ks[i] - np.array([cam[i, 0], cam[i, 1], 0.0]))
            grids[0].set_segments(grid(cam[i]))
            sk.set_segments([P[[u, v]] for u, v in BONES])
            sk.set_color([bone_colour(u, v) for u, v in BONES])
            head.set_offsets(P[[0]])
            frames, _ = RV.link_frames(chain, q[i])
            Pp, C = RV.frame_polys(mesh, frames)
            robot_pc.set_verts(Pp)
            robot_pc.set_facecolor(C)
            robot_pc.set_edgecolor(C)
            tt.set_text(f"t = {k / a.fps:5.1f} s   J = [{', '.join(f'{int(round(v)):4d}' for v in q[i])}] deg")
            fig.canvas.draw()
            proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            sys.exit("ffmpeg failed")
    print("written", a.out)


if __name__ == "__main__":
    main()
