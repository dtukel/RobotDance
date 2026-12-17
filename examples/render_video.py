"""Render a generated dance as an MP4 video with its music: the simplified RV-7FL-like robot (web/rv7fl_simple_mesh.js,
not Mitsubishi CAD data), a short TCP trace, and the beats.

    python examples/render_video.py results/test_s0/dance.json music.wav results/test_s0/dance.mp4 [--fps 30] [--size 720]

--mesh cad/local/rv7fl_mesh.js draws the real robot shape built locally by cad/make_cad_mesh.py from Mitsubishi's CAD
data that you downloaded yourself (check Mitsubishi's terms of use before you publish such a video).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

from dg.audio import ffmpeg_exe  # noqa: E402

AZ, EL = np.radians(35.0), np.radians(18.0)                    # view direction
E1 = np.array([np.cos(AZ), np.sin(AZ), 0.0])                    # screen right
E3 = np.array([np.sin(AZ) * np.cos(EL), -np.cos(AZ) * np.cos(EL), np.sin(EL)])   # towards the viewer
E2 = np.cross(E3, E1)                                           # screen up
LIGHT = np.array([0.3, -0.6, 0.75]) / np.linalg.norm([0.3, -0.6, 0.75])


def load_mesh(path=ROOT / "web" / "rv7fl_simple_mesh.js"):
    txt = path.read_text(encoding="utf8")
    parts = json.loads(txt[txt.index("["):txt.rindex("]") + 1])
    return [(p["link"], np.asarray(p["color"], float), np.asarray(p["V"], float).reshape(-1, 3),
             np.asarray(p["F"], int).reshape(-1, 3)) for p in parts]


def rot(ax, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if ax[2] == 1 else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def link_frames(chain, q_deg):
    R, p, out = np.eye(3), np.zeros(3), []
    for (off, ax), qi in zip(chain["joints"], np.radians(q_deg)):
        p = p + R @ np.asarray(off, float)
        R = R @ rot(ax, qi)
        out.append((R, p))
    tcp = p + R @ np.asarray(chain["tool"], float)
    return out, tcp


def project(P):
    return np.stack([P @ E1, P @ E2], -1)


def frame_polys(mesh, frames):
    polys, cols, depth = [], [], []
    for link, col, V, F in mesh:
        W = V if link < 0 else V @ frames[link][0].T + frames[link][1]
        T = W[F]                                                 # (m, 3, 3)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        n[(n @ E3) < 0] *= -1                                     # two-sided shading
        sh = 0.35 + 0.65 * np.clip(n @ LIGHT, 0, 1)
        polys.append(project(T.reshape(-1, 3)).reshape(-1, 3, 2))
        cols.append(np.clip(col[None] * sh[:, None], 0, 1))
        depth.append(T.mean(1) @ E3)
    polys, cols, depth = np.concatenate(polys), np.concatenate(cols), np.concatenate(depth)
    o = np.argsort(depth)                                         # far to near
    return polys[o], cols[o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dance")
    ap.add_argument("music")
    ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", type=int, default=720)
    ap.add_argument("--shift-ms", type=float, default=0.0, help="show the motion this much earlier (+) or later (-)")
    ap.add_argument("--t0", type=float, default=0.0, help="start of the clip [s]")
    ap.add_argument("--t1", type=float, default=None, help="end of the clip [s] (default: end of the dance)")
    ap.add_argument("--mesh", default=str(ROOT / "web" / "rv7fl_simple_mesh.js"), help="robot shapes (JS file of the viewer)")
    a = ap.parse_args()
    D = json.loads(Path(a.dance).read_text(encoding="utf8"))
    q, fs, chain = np.asarray(D["q"], float), float(D["fps"]), D["chain"]
    beats = np.asarray(D["beats"], float)
    mesh = load_mesh(Path(a.mesh))
    cad = "simple" not in Path(a.mesh).name
    t_end = len(q) / fs + 0.5 if a.t1 is None else a.t1           # + 0.5 s at rest at the end
    n = int((t_end - a.t0) * a.fps)
    t = a.t0 + np.arange(n) / a.fps
    ts = t + a.shift_ms / 1000.0                                  # time of the motion shown in each frame
    qi = np.stack([np.interp(ts * fs, np.arange(len(q)), q[:, j]) for j in range(q.shape[1])], 1)
    tcp = np.array([link_frames(chain, x)[1] for x in qi])

    px = a.size
    fig = plt.figure(figsize=(px / 100, px / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(-0.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    g = np.linspace(-0.9, 0.9, 10)                                # floor grid
    lines = [project(np.array([[x, -0.9, 0], [x, 0.9, 0]])) for x in g] + \
            [project(np.array([[-0.9, y, 0], [0.9, y, 0]])) for y in g]
    ax.add_collection(LineCollection(lines, colors="#dddddd", linewidths=0.8, zorder=0))
    trail = LineCollection([], linewidths=2.0, zorder=1)
    ax.add_collection(trail)
    robot = PolyCollection([], linewidths=0.6, zorder=2, antialiased=True)   # edges in the face colour hide seams
    ax.add_collection(robot)
    title = ax.text(0.03, 0.96, "", transform=ax.transAxes, fontsize=12, va="top", family="monospace")
    dot = ax.scatter([0.9], [0.93], s=260, c="#d62728", transform=ax.transAxes, zorder=3)
    ax.text(0.03, 0.03, "RV-7FL shape from Mitsubishi Electric CAD data" if cad else
            "simplified RV-7FL-like model (not Mitsubishi CAD)", transform=ax.transAxes, fontsize=8, color="#888888")
    fig.canvas.draw()

    cmd = [ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{px}x{px}",
           "-r", str(a.fps), "-i", "-", "-ss", f"{a.t0:.3f}", "-i", str(a.music), "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "23", "-af", "apad", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "160k",
           "-t", f"{n / a.fps:.3f}", "-movflags", "+faststart", str(a.out)]
    # the video runs to the end of the dance (final pose and return home after the music; silence is padded)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    L = int(1.0 * a.fps)                                          # 1 s TCP trace
    for k in range(n):
        frames, _ = link_frames(chain, qi[k])
        P, C = frame_polys(mesh, frames)
        robot.set_verts(P)
        robot.set_facecolor(C)
        robot.set_edgecolor(C)
        seg = project(tcp[max(0, k - L):k + 1])
        if len(seg) > 1:
            trail.set_segments(np.stack([seg[:-1], seg[1:]], 1))
            trail.set_color([(0.12, 0.47, 0.71, (i + 1) / len(seg)) for i in range(len(seg) - 1)])
        nb = np.min(np.abs(beats - t[k])) if len(beats) else 1.0
        dot.set_alpha(float(np.clip(1.0 - nb / 0.12, 0.08, 1.0)))
        title.set_text(f"t = {t[k]:5.1f} s   J = [{', '.join(f'{int(round(v)):4d}' for v in qi[k])}] deg")
        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        if k % (10 * a.fps) == 0:
            print(f"video {t[k]:.0f} / {t[-1]:.0f} s", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("ffmpeg failed")
    print("written", a.out)


if __name__ == "__main__":
    main()
