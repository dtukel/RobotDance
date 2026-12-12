"""Architecture of the two-stream diffusion model v4 (dg/model.py, checkpoints/dance_diffusion.pt): figs/arch_v4.png/.pdf

    py -3.12 paper/make_arch_fig.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).resolve().parent.parent / "figs"
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 6.5})

C_IN, C_EMB, C_TR, C_OUT, C_SAM = "#e8eef7", "#dbe7d4", "#f6e3c6", "#ead9ee", "#f2f2f2"
GREY = "#555555"
fig, ax = plt.subplots(figsize=(7.16, 3.3))
ax.set_xlim(-3, 103); ax.set_ylim(-1.5, 46); ax.axis("off")


def box(x, y, w, h, text, fc, size=6.5, ls="-", r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={r}", fc=fc, ec="#333333", lw=0.8,
                                ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.2)


def arrow(p, q, ls="-", color="#333333"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color, ls=ls, shrinkA=0,
                                 shrinkB=0))


def title(x, y, t):
    ax.text(x, y, t, ha="center", va="bottom", fontsize=7, weight="bold")


# ---------------------------------------------------------------- inputs and embeddings
X_IN, W_IN, X_EM, W_EM, H = 0, 17.5, 21, 20, 7.4
ys = [33.0, 23.5, 14.0, 4.5]
ins = ["Music features $\\mathbf{c}$\n300 × 44: mel, onset,\nbeat, bar, phrase, section",
       "Noisy motion $\\mathbf{x}_t$\n300 × 12\n6 slow + 6 fast joints",
       "Known prefix + mask\n300 × 13\n(continuation)",
       "Diffusion step $t$\n1000 steps,\ncosine schedule"]
emb = ["Conv1d k5, GELU,\nConv1d k9 stride 4 (266 k)\ndropped w.p. 0.15",
       "Patch of 4 frames,\nLinear 48 → 160   (7.8 k)",
       "Patch of 4 frames,\nLinear 52 → 160   (8.5 k)",
       "Sinusoidal 160,\nMLP 160 → 160 → 160\nSiLU   (52 k)"]
for y, a, b in zip(ys, ins, emb):
    box(X_IN, y, W_IN, H, a, C_IN, 6.0 if y == ys[0] else 6.5)
    box(X_EM, y, W_EM, H, b, C_EMB)
    arrow((X_IN + W_IN + 0.3, y + H / 2), (X_EM - 0.3, y + H / 2))
title(X_IN + W_IN / 2, 41.6, "Inputs (W = 300 frames, 10 s)")
title(X_EM + W_EM / 2, 41.6, "Embeddings (75 tokens)")

# ---------------------------------------------------------------- sum of the token embeddings
cx, cy = 45.0, 22.0
ax.add_patch(Circle((cx, cy), 1.5, fc="white", ec="#333333", lw=0.8))
ax.plot([cx - 0.8, cx + 0.8], [cy, cy], color="#333333", lw=0.8)
ax.plot([cx, cx], [cy - 0.8, cy + 0.8], color="#333333", lw=0.8)
for y in ys:
    p = (X_EM + W_EM + 0.3, y + H / 2)
    d = (cx - p[0], cy - p[1]); n = (d[0] ** 2 + d[1] ** 2) ** 0.5
    arrow(p, (cx - 1.6 * d[0] / n, cy - 1.6 * d[1] / n))

# ---------------------------------------------------------------- transformer encoder
TX, TW = 49, 21
ax.add_patch(FancyBboxPatch((TX, 3.0), TW, 37.5, boxstyle="round,pad=0.2,rounding_size=1.2", fc=C_TR, ec="#333333",
                            lw=0.9))
title(TX + TW / 2, 41.6, "Transformer encoder × 5")
ax.text(TX + TW / 2, 37.6, "75 tokens × 160, + position\npre-norm, 227 k per layer", ha="center", va="center", fontsize=6.3)
bx, bw = TX + 2, TW - 4
box(bx, 30.0, bw, 2.6, "LayerNorm", "white")
box(bx, 22.6, bw, 5.0, "Self-attention\n4 heads × 40", "white")
box(bx, 15.6, bw, 2.6, "LayerNorm", "white")
box(bx, 6.4, bw, 6.6, "Feed-forward\n160 → 384 → 160\nGELU", "white")
mx = TX + TW / 2
for y0, y1 in [(34.6, 32.9), (29.8, 27.9), (22.4, 18.5), (15.4, 13.3)]:
    arrow((mx, y0), (mx, y1))
ax.text(mx + 0.8, 20.4, "+ residual", ha="left", va="center", fontsize=6, color=GREY)
ax.text(mx, 4.6, "+ residual", ha="center", va="center", fontsize=6, color=GREY)
arrow((cx + 1.6, cy), (TX - 0.3, cy))

# ---------------------------------------------------------------- output head and prediction
OX, OW, PX, PW = 73, 13, 89, 12
box(OX, 18.3, OW, H, "LayerNorm,\nLinear 160 → 48,\nunpatch   (8 k)", C_OUT)
box(PX, 18.3, PW, H, "Clean motion\n$\\hat{\\mathbf{x}}_0$:  300 × 12\nslow + fast", C_OUT)
arrow((TX + TW + 0.3, cy), (OX - 0.3, cy))
arrow((OX + OW + 0.3, cy), (PX - 0.3, cy))
title((OX + PX + PW) / 2, 41.6, "Prediction")
ax.text((OX + PX + PW) / 2, 33.0, "Loss on $\\mathbf{e} = \\hat{\\mathbf{x}}_0 - \\mathbf{x}_0$:\n"
        "$\\|\\mathbf{e}\\|^2 + 30\\,\\|\\Delta\\mathbf{e}\\|^2 + 100\\,\\|\\Delta^2\\mathbf{e}\\|^2$",
        ha="center", va="center", fontsize=6.5)

# ---------------------------------------------------------------- sampling loop
SX, SW = 73, 28
box(SX, 4.5, SW, 9.6, "Sampling: DDIM, 40 steps\nguidance $\\hat{\\mathbf{x}}_0 = f_\\varnothing + w\\,(f_c - f_\\varnothing)$, $w$ = 2\n"
                      "then: slow stream + CPG accents\nscaled by the fast-stream envelope", C_SAM, 6.3, ls="--")
arrow((PX + PW / 2, 18.0), (PX + PW / 2, 14.4))
# x_{t-1} back to the noisy-motion input, routed below everything
lane_y, lane_x = 0.6, -2.0
ax.plot([SX + 4, SX + 4, lane_x, lane_x], [4.3, lane_y, lane_y, 23.5 + H / 2], color="#777777", lw=0.8, ls="--")
arrow((lane_x, 23.5 + H / 2), (X_IN - 0.3, 23.5 + H / 2), ls="--", color="#777777")
ax.text(35, lane_y + 0.4, "next step $\\mathbf{x}_{t-1}$ (repeated 40 times)", ha="center", va="bottom", fontsize=6,
        color=GREY)

ax.text(100, -1.4, "1.48 M trainable parameters", ha="right", va="bottom", fontsize=7, weight="bold")
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "arch_v4.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "arch_v4.pdf", bbox_inches="tight")
print("->", OUT / "arch_v4.png")
