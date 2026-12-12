"""Music-conditioned diffusion model for RV-7FL joint trajectories.

x0 = normalised joints (W frames x 6) at 30 fps. A transformer encoder denoises x_t given
  - the music features of the same frames (dg.audio, 38 per frame), through a small temporal convolution,
  - an optional known prefix (values + mask), so long dances are generated window by window and stay continuous,
  - the diffusion step.
v4: nj = 12 channels = slow (low-pass 1 Hz) + fast (rest, the beat band) stream of the 6 joints, each normalised by its
own std, so the beat band weighs as much as the posture in the loss (v3: nj = 6, the beat band was ~5 % of the loss).
The network predicts x0 (as EDGE, Tseng et al. 2023); sampling = DDIM with classifier-free guidance on the music.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fnn

NJ = 6


def cosine_alphas(T=1000, s=0.008):
    t = torch.linspace(0, T, T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    beta = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - beta, 0).float()          # alpha_bar[t], t = 0..T-1


def sinus(x, dim):
    half = dim // 2
    fr = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device) / half)
    a = x.float()[..., None] * fr
    return torch.cat([a.sin(), a.cos()], -1)


class DanceDiffusion(nn.Module):
    def __init__(self, feat_dim=44, d=160, layers=5, heads=4, ff=384, dropout=0.0, T=1000, patch=4, nj=NJ):
        super().__init__()
        self.d, self.T, self.P, self.nj = d, T, patch, nj
        self.register_buffer("ab", cosine_alphas(T))
        self.x_in = nn.Linear(nj * patch, d)                      # one token = `patch` frames
        self.k_in = nn.Linear((nj + 1) * patch, d)                # known prefix: values (0 elsewhere) + mask
        self.m_in = nn.Sequential(nn.Conv1d(feat_dim, d, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(d, d, 2 * patch + 1, stride=patch, padding=patch))
        self.null_m = nn.Parameter(torch.zeros(d))
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, nj * patch))

    def forward(self, xt, t, feat, known, kmask, drop_music=None):
        B, W, _ = xt.shape                                       # W must be a multiple of the patch
        n = W // self.P
        m = self.m_in(feat.transpose(1, 2)).transpose(1, 2)[:, :n]
        if drop_music is not None:
            m = torch.where(drop_music[:, None, None], self.null_m.expand_as(m), m)
        pos = sinus(torch.arange(n, device=xt.device), self.d)[None]
        kn = torch.cat([known * kmask, kmask], -1).reshape(B, n, -1)
        h = self.x_in(xt.reshape(B, n, -1)) + self.k_in(kn) + m + pos + self.t_mlp(sinus(t, self.d))[:, None]
        return self.out(self.enc(h)).reshape(B, W, self.nj)

    # ------------------------------------------------------------------ training
    def loss(self, x0, feat, valid=None, p_uncond=0.15, p_prefix=0.5, max_prefix=120):
        B, W, _ = x0.shape
        dev = x0.device
        t = torch.randint(0, self.T, (B,), device=dev)
        ab = self.ab[t][:, None, None]
        noise = torch.randn_like(x0)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        L = torch.randint(1, max_prefix + 1, (B,), device=dev) * (torch.rand(B, device=dev) < p_prefix)
        kmask = (torch.arange(W, device=dev)[None] < L[:, None]).float()[..., None]
        drop = torch.rand(B, device=dev) < p_uncond
        x0h = self(xt, t, feat, x0, kmask, drop)
        if valid is None:
            valid = torch.ones(B, W, device=dev)
        v = valid[..., None]

        def mse(a, b, m):
            return ((a - b) ** 2 * m).sum() / (m.sum() * self.nj + 1e-9)
        rec = mse(x0h, x0, v)
        vel = mse(x0h[:, 1:] - x0h[:, :-1], x0[:, 1:] - x0[:, :-1], v[:, 1:] * v[:, :-1]) * 30.0
        acc = mse(x0h[:, 2:] - 2 * x0h[:, 1:-1] + x0h[:, :-2], x0[:, 2:] - 2 * x0[:, 1:-1] + x0[:, :-2],
                  v[:, 2:] * v[:, :-2]) * 100.0
        return rec + vel + acc, dict(rec=rec.item(), vel=vel.item(), acc=acc.item())

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, feat, known=None, kmask=None, steps=40, guidance=2.0, generator=None):
        B, W, _ = feat.shape
        dev = feat.device
        if known is None:
            known = torch.zeros(B, W, self.nj, device=dev)
            kmask = torch.zeros(B, W, 1, device=dev)
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).round().long()
        x = torch.randn(B, W, self.nj, device=dev, generator=generator)
        cond = torch.zeros(B, dtype=torch.bool, device=dev)
        unc = torch.ones(B, dtype=torch.bool, device=dev)
        for i, t in enumerate(ts):
            tt = t.repeat(B)
            x0c = self(x, tt, feat, known, kmask, cond)
            if guidance == 1.0:
                x0 = x0c
            else:
                x0u = self(x, tt, feat, known, kmask, unc)
                x0 = x0u + guidance * (x0c - x0u)
            x0 = torch.where(kmask > 0, known, x0)
            ab = self.ab[t]
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            if i + 1 < len(ts):
                abn = self.ab[ts[i + 1]]
                x = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
            else:
                x = x0
        return x
