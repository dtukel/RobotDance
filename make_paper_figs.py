"""Figures for the IEEE Access paper (written to ../IEEE_Access/figs/). Needs results/paper_eval.json and
results/paper_example.npz from eval_paper.py. Fig. 5 uses the Mitsubishi CAD shapes (local only) if present.

    py -3.12 make_paper_figs.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "sim"))
from dg import audio, retarget, robot  # noqa: E402

OUT = HERE.parent / "IEEE_Access" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 400})
FS = audio.FPS
C = ["#1f4e79", "#c55a11", "#548235", "#7f6000", "#7030a0", "#595959"]


def box(ax, x, y, w, h, txt, fc="#eef3f8", ec="#1f4e79", fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.15)


def arrow(ax, p, q, txt=None, dy=0.02):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333", shrinkA=0, shrinkB=0))
    if txt:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, txt, ha="center", va="bottom", fontsize=6, color="#333")


def fig_architecture():
    f, ax = plt.subplots(figsize=(7.16, 3.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.04)
    ax.axis("off")
    ax.text(0.01, 0.97, "Training (offline)", fontsize=8, weight="bold", va="top")
    ax.text(0.01, 0.47, "Generation (any music or video soundtrack)", fontsize=8, weight="bold", va="top")
    # training row
    box(ax, 0.01, 0.62, 0.13, 0.24, "AIST++\n3-D keypoints\n1143 dances,\n50 songs", fc="#f2f2f2", ec="#595959")
    box(ax, 0.17, 0.62, 0.20, 0.24, "Teacher retargeting\nbody → 6 joints\nJ1: floor position + facing\nJ2–J6: arm, lean, head,\nbounce (to 4 Hz)")
    box(ax, 0.40, 0.62, 0.15, 0.24, "Robot limits\nrange, v, a, floor\n(forward–backward\ntracker)")
    box(ax, 0.59, 0.62, 0.16, 0.24, "Music features\n44 per frame\nmel, onset, beat,\nbar, phrase, section", fc="#fbe5d6", ec="#c55a11")
    box(ax, 0.80, 0.62, 0.19, 0.24, "Diffusion transformer\nx0-prediction, 1.48 M\nslow + fast streams,\n10 s windows, CFG", fc="#e2efda", ec="#548235")
    arrow(ax, (0.14, 0.74), (0.17, 0.74))
    arrow(ax, (0.37, 0.74), (0.40, 0.74))
    ax.annotate("", (0.86, 0.86), (0.475, 0.86), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333",
                                                                 connectionstyle="arc3,rad=-0.12"))
    ax.text(0.67, 0.935, "joint targets q (30 Hz)", fontsize=6, ha="center")
    arrow(ax, (0.75, 0.74), (0.80, 0.74))
    # generation row
    box(ax, 0.01, 0.10, 0.12, 0.26, "Music file or\nvideo\n(soundtrack)", fc="#f2f2f2", ec="#595959")
    box(ax, 0.17, 0.10, 0.13, 0.26, "Features +\nbeat tracker\n+ music start/end,\nloudness", fc="#fbe5d6", ec="#c55a11")
    box(ax, 0.34, 0.22, 0.15, 0.14, "Diffusion sampler\nDDIM 40, 3 s overlap", fc="#e2efda", ec="#548235", fs=6.5)
    box(ax, 0.34, 0.03, 0.15, 0.14, "CPG oscillator\nθ locked to beat phase", fc="#fff2cc", ec="#7f6000", fs=6.5)
    box(ax, 0.53, 0.22, 0.15, 0.14, "Posture: slow part,\n≤ 50–90 % of limits", fs=6.5)
    box(ax, 0.53, 0.03, 0.15, 0.14, "Beat accents A(t) cos θ\nA(t): fast-stream\nenvelope × loudness", fc="#fff2cc", ec="#7f6000", fs=5.8)
    box(ax, 0.72, 0.10, 0.13, 0.26, "Σ, fade with\nthe music,\nfull limit filter,\nfloor margin")
    box(ax, 0.88, 0.10, 0.11, 0.26, "RV-7FL\njoint CSV\n(30 Hz)\n+ CAD player", fc="#f2f2f2", ec="#595959")
    arrow(ax, (0.13, 0.23), (0.17, 0.23))
    arrow(ax, (0.30, 0.29), (0.34, 0.29))
    arrow(ax, (0.30, 0.13), (0.34, 0.10))
    arrow(ax, (0.49, 0.29), (0.53, 0.29))
    arrow(ax, (0.49, 0.10), (0.53, 0.10))
    arrow(ax, (0.49, 0.24), (0.53, 0.15))                      # learned fast stream sets the accent amplitude
    arrow(ax, (0.68, 0.29), (0.72, 0.26))
    arrow(ax, (0.68, 0.10), (0.72, 0.15))
    arrow(ax, (0.85, 0.23), (0.88, 0.23))
    ax.annotate("", (0.415, 0.36), (0.905, 0.62), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#548235", ls="--"))
    ax.text(0.73, 0.43, "trained weights (EMA)", fontsize=6, color="#548235")
    f.savefig(OUT / "fig1_architecture.png", bbox_inches="tight")
    plt.close(f)


def fig_teacher():
    from dancesim import aist
    import torch
    C_ = torch.load(HERE / "checkpoints" / "dance_diffusion.pt", map_location="cpu", weights_only=False)
    Z = np.load(HERE / "cache" / C_.get("data", "dataset.npz"))          # teacher of the active model
    meta, off, Q = json.loads(str(Z["meta"])), Z["off"], Z["q"]
    i = next(k for k, x in enumerate(meta) if x["seq"] == "gJB_sFM_cAll_d09_mJB5_ch10") if any(
        x["seq"] == "gJB_sFM_cAll_d09_mJB5_ch10" for x in meta) else next(
        k for k, x in enumerate(meta) if x["music"] == "mJB5" and x["situation"] == "sFM")
    K = np.asarray(aist.load_keypoints(meta[i]["seq"]), float)
    q = Q[off[i]:off[i + 1]].astype(float)
    pel = 0.5 * (K[:, 11] + K[:, 12])
    t = np.arange(q.shape[0]) / FS
    tk = np.arange(K.shape[0]) / retarget.KP_FPS
    f, axs = plt.subplots(2, 1, figsize=(3.5, 3.9), gridspec_kw=dict(height_ratios=[1.25, 1]))
    p = pel[:, :2] - pel[:, :2].mean(0)
    sc = axs[0].scatter(p[::6, 0], p[::6, 1], c=tk[::6], s=2, cmap="viridis")
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("floor x (m)")
    axs[0].set_ylabel("floor y (m)")
    axs[0].set_title("Dancer's floor path (pelvis)", fontsize=8)
    cb = f.colorbar(sc, ax=axs[0], fraction=0.05)
    cb.set_label("time (s)")
    axs[1].plot(t, q[:, 0], color=C[0], lw=0.9, label="J1 (base)")
    axs[1].plot(t, q[:, 1], color=C[1], lw=0.7, label="J2 (shoulder)")
    axs[1].plot(t, q[:, 2], color=C[2], lw=0.7, label="J3 (elbow)")
    axs[1].plot(t, q[:, 5], color=C[4], lw=0.6, alpha=0.8, label="J6 (flange)")
    axs[1].set_xlabel("time (s)")
    axs[1].set_ylabel("joint angle (deg)")
    axs[1].set_title("Teacher joint targets on the RV-7FL", fontsize=8)
    axs[1].legend(ncol=4, fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    f.tight_layout()
    f.savefig(OUT / "fig2_teacher.png", bbox_inches="tight")
    plt.close(f)
    return meta[i]["seq"]


def fig_example():
    E = dict(np.load(HERE / "results" / "paper_example.npz"))
    qm, qc, F = E["q_model"], E["q_cpg"], E["F"]
    t = np.arange(qm.shape[0]) / FS
    beats, secs = E["beats"], E["sections"]
    f, axs = plt.subplots(4, 1, figsize=(3.5, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[0.6, 1.3, 1.3, 0.8]))
    axs[0].plot(t, E["level"][: t.size], color="#595959", lw=0.6)
    axs[0].axvline(E["music"][1], color="k", lw=0.8, ls=":")
    axs[0].set_ylabel("level (dB)")
    axs[0].set_ylim(-60, 5)
    axs[0].text(E["music"][1], -55, " music ends", fontsize=6)
    for k, (nm, j) in enumerate((("J1", 0), ("J2", 1), ("J3", 2))):
        axs[1].plot(t, qc[:, j], color=C[k], lw=0.8, label=nm)
    axs[1].set_ylabel("angle (deg)")
    axs[1].legend(ncol=3, fontsize=6, frameon=False, loc="upper right")
    for k, (nm, j) in enumerate((("J4", 3), ("J5", 4), ("J6", 5))):
        axs[2].plot(t, qc[:, j], color=C[k + 3], lw=0.8, label=nm)
    axs[2].set_ylabel("angle (deg)")
    axs[2].legend(ncol=3, fontsize=6, frameon=False, loc="upper right")
    v_m = np.linalg.norm(np.gradient(qm, 1 / FS, axis=0), axis=1)
    v_c = np.linalg.norm(np.gradient(qc, 1 / FS, axis=0), axis=1)
    axs[3].plot(t, v_m, color="#9e9e9e", lw=0.6, label="model only")
    axs[3].plot(t, v_c, color=C[0], lw=0.7, label="model + CPG")
    axs[3].set_ylabel("|q̇| (deg/s)")
    axs[3].legend(ncol=2, fontsize=6, frameon=False, loc="upper right")
    axs[3].set_xlabel("time (s)")
    for a in axs[1:]:
        for b in beats:
            a.axvline(b, color="#d9d9d9", lw=0.3, zorder=0)
    for a in axs:
        for s in secs:
            a.axvline(s, color="#c00000", lw=0.6, ls="--", zorder=0)
    f.align_ylabels(axs)
    f.tight_layout(h_pad=0.3)
    f.savefig(OUT / "fig3_example.png", bbox_inches="tight")
    # zoom: speed vs beats
    f2, ax = plt.subplots(figsize=(3.5, 1.7))
    m = (t > 20) & (t < 26)
    ax.plot(t[m], v_m[m], color="#9e9e9e", lw=0.8, label="model only")
    ax.plot(t[m], v_c[m], color=C[0], lw=0.9, label="model + CPG")
    for b in beats[(beats > 20) & (beats < 26)]:
        ax.axvline(b, color="#c55a11", lw=0.5, ls=":")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("|q̇| (deg/s)")
    ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    f2.tight_layout()
    f2.savefig(OUT / "fig4_zoom.png", bbox_inches="tight")
    plt.close("all")


def fig_bars():
    S = json.load(open(HERE / "results" / "paper_eval.json", encoding="utf8"))["summary"]
    keys = [("teacher", "Teacher (real dances)"), ("model", "Model only"), ("cpg", "CPG only"),
            ("uncond", "Model without music + CPG"), ("model+cpg", "Model + CPG (proposed)")]
    f, axs = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
    y = np.arange(len(keys))[::-1]
    a = axs[0]
    a.barh(y + 0.18, [S[k]["lock2"] for k, _ in keys], 0.36, color=C[0], label="own beat grid")
    a.barh(y - 0.18, [S[k]["lock2_other"] for k, _ in keys], 0.36, color="#bfbfbf", label="other song (chance)")
    a.set_yticks(y, [n for _, n in keys], fontsize=6.5)
    a.set_xlabel("beat locking index Λ2")
    f.legend(fontsize=6, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.08))
    a = axs[1]
    a.barh(y, [S[k]["j1_ptp"] for k, _ in keys], 0.55, color=C[2])
    a.set_xlabel("J1 range (deg)")
    f.tight_layout(w_pad=0.4)
    f.savefig(OUT / "fig5_metrics.png", bbox_inches="tight")
    plt.close(f)


def fig_robot():
    E = dict(np.load(HERE / "results" / "paper_example.npz"))
    q = E["q_cpg"]
    try:
        from dancesim.rv7fl_mesh import RV7FLMesh
        mesh = RV7FLMesh()
    except Exception as e:                                   # noqa: BLE001
        print("no CAD:", e)
        return
    times = [3, 6.5, 10, 13.5, 17, 20.5, 24, 27]
    f, axs = plt.subplots(2, 4, figsize=(3.5, 2.2))
    axs = axs.ravel()
    az, el = -0.6, 0.25
    e1 = np.array([np.cos(az), -np.sin(az), 0.0])
    e2 = np.array([np.sin(az) * np.sin(el), np.cos(az) * np.sin(el), np.cos(el)])
    xyz = robot.flange_xyz(q)
    for a, tt in zip(axs, times):
        k = int(tt * FS)
        mesh.draw(a, np.radians(q[k]), az, el, max_tri=2500)
        w = slice(max(0, k - int(FS)), k + 1)
        a.plot(xyz[w] @ e1, xyz[w] @ e2, color="#c55a11", lw=0.7)
        a.set_xlim(-0.75, 0.75)
        a.set_ylim(-0.15, 1.35)
        a.set_aspect("equal")
        a.axis("off")
        a.set_title(f"{tt} s", fontsize=7, pad=1)
    f.subplots_adjust(wspace=0.02, left=0, right=1, top=0.88, bottom=0)
    f.savefig(OUT / "fig6_robot.png", bbox_inches="tight")
    plt.close(f)


if __name__ == "__main__":
    fig_architecture()
    print("teacher seq", fig_teacher())
    fig_example()
    fig_bars()
    fig_robot()
    print("figures ->", OUT)
