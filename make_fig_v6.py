"""Fig. for paper v26: base joint J1 of one dance with the choreographic layers, without and with the figure and stage
layers (mBR0, seed 0), the five stage sectors, and the placed figures.   -> IEEE_Access/figs/fig8_stage_figures.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import generate as G  # noqa: E402
from dg import audio, stage  # noqa: E402
from eval_v6_layers import L  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 400})
OUT = G.HERE.parent / "IEEE_Access" / "figs"
SONG = "mBR0"
EN = dict(grapevine="grapevine", kick="kick", circle="circle", huit="huit", appel="appel", whisk="whisk",
          natural_turn="natural turn", chasse_flick="chassé + flick", twizzle="twizzle", step_serpentine="serpentine",
          step_circular="circular", step_midline="midline", step_diagonal="diagonal")
path = G.HERE.parent / "data" / "aist_audio" / f"{SONG}.wav"
d = audio.file_features(path)
r0 = G.generate(path, seed=0, **L)
r1 = G.generate(path, seed=0, **dict(L, figures=True, stage=True))
q0, q1 = np.asarray(r0["q"]), np.asarray(r1["q"])
t0, t1 = np.arange(len(q0)) / audio.FPS, np.arange(len(q1)) / audio.FPS
f, ax = plt.subplots(figsize=(3.5, 2.0))
for s in stage.SECTORS:
    ax.axhline(s, color="#bbb", lw=0.5, ls=":", zorder=0)
for k, fg in enumerate(r1["report"]["figures"]):
    a, b = fg["t_s"]
    ax.axvspan(a, b, color="#dbe7f3" if k % 2 == 0 else "#c3d6ea", lw=0, zorder=0)
    ax.text((a + b) / 2, 147 if k % 2 == 0 else 165, EN[fg["name"]] + (" (m)" if fg["mirror"] else ""), ha="center",
            va="center", fontsize=6.5, color="#1f4e79", clip_on=False)
ax.plot(t0, q0[:, 0], color="#888", lw=0.8, label="layers")
ax.plot(t1, q1[:, 0], color="#d62728", lw=1.0, label="layers + figures + stage")
ax.set_xlim(0, t1[-1]); ax.set_ylim(-125, 140)
ax.set_yticks(stage.SECTORS); ax.set_xlabel("Time (s)"); ax.set_ylabel("J1 (°)")
ax.legend(loc="lower right", fontsize=6.5, frameon=False, ncol=1, borderaxespad=0.2)
f.savefig(OUT / "fig8_stage_figures.png", bbox_inches="tight")
c0 = stage.coverage(q0, on=d["music_on"], off=d["music_off"]); c1 = stage.coverage(q1, on=d["music_on"], off=d["music_off"])
print("saved", c0["j1_range"], c1["j1_range"], c0["sectors"], c1["sectors"], [(x["name"], x["t_s"]) for x in r1["report"]["figures"]])
