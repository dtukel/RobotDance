"""Train the music -> RV-7FL dance diffusion model on cache/dataset.npz (build_dataset.py first).

    py -3.12 train.py [--steps 15000] [--batch 64] [--threads 4]
    v4: py -3.12 train.py --data dataset_v4.npz --streams 2 --ckpt dance_diffusion_v4.pt

Windows of 10 s (300 frames, 30 fps; shorter sequences padded and masked) are drawn at random from the training sequences (test music held out);
left-right mirroring (J1, J4, J6 change sign) doubles the data. The checkpoint (model + normalisation) goes to
checkpoints/dance_diffusion.pt every 1000 steps; the loss on the held-out test music is logged.
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dg.model import DanceDiffusion

HERE = Path(__file__).resolve().parents[1]                # repository root
W = 300                     # 10 s: a whole 8-bar phrase at 96 BPM and more
MIN_LEN = 90
MIRROR = np.array([-1, 1, 1, -1, 1, -1], np.float32)


SLOW_FC = 1.0              # v4 two-stream split [Hz]: slow = posture / space, fast = the beat band


def split_streams(q, off, fc=SLOW_FC, fs=30.0):
    """per sequence: slow = zero-phase 2nd-order Butterworth low-pass at fc, fast = q - slow -> (T, 12)"""
    from scipy.signal import butter, filtfilt
    b, a_ = butter(2, fc / (fs / 2))
    slow = np.empty_like(q)
    for i in range(len(off) - 1):
        x = q[off[i]:off[i + 1]].astype(float)
        slow[off[i]:off[i + 1]] = filtfilt(b, a_, x, axis=0) if len(x) > 12 else x.mean(0)
    return np.concatenate([slow, q - slow], 1).astype(np.float32)


def envelope(fast, fs=30.0, win=0.6):
    """accent amplitude of the fast stream [deg]: sqrt(2 x moving mean of fast^2 over win seconds)"""
    k = max(1, int(win * fs))
    from scipy.ndimage import uniform_filter1d
    return np.sqrt(np.maximum(2.0 * uniform_filter1d(fast.astype(float) ** 2, k, axis=0, mode="nearest"), 0.0))


def load(data="dataset.npz", streams=1):
    Z = np.load(HERE / "cache" / data)
    meta = json.loads(str(Z["meta"]))
    q, f, off = Z["q"], Z["feat"], Z["off"]
    if streams == 2:
        q = split_streams(q, off)
    tr = [(off[i], off[i + 1]) for i, m in enumerate(meta) if not m["test"] and off[i + 1] - off[i] >= MIN_LEN]
    te = [(off[i], off[i + 1]) for i, m in enumerate(meta) if m["test"] and off[i + 1] - off[i] >= MIN_LEN]
    idx = np.concatenate([np.arange(a, b) for a, b in tr])
    mir = np.tile(MIRROR, streams)
    qq = np.concatenate([q[idx], q[idx] * mir])
    mean, std = qq.mean(0), qq.std(0) + 1e-3
    mean[[0, 3, 5]] = 0.0                                   # mirror-symmetric joints: zero mean
    extra = {}
    if streams == 2:
        mean[6:] = 0.0                                      # fast stream: zero mean
        std[6:] = np.maximum(std[6:], 0.2)                  # [deg] floor (J1 has almost no beat-band motion)
        extra["fast_ref"] = np.median(envelope(q[idx, 6:]), 0).astype(np.float32)
    return q, f, tr, te, mean.astype(np.float32), std.astype(np.float32), mir.astype(np.float32), extra


def batch(q, f, segs, mean, std, B, rng, mirror=True, mir=MIRROR):
    lens = np.array([max(b - a, W) for a, b in segs], float)
    s = rng.choice(len(segs), B, p=lens / lens.sum())
    X, Fb = np.empty((B, W, q.shape[1]), np.float32), np.empty((B, W, f.shape[1]), np.float32)
    V = np.zeros((B, W), np.float32)
    for i, k in enumerate(s):
        a, b = segs[k]
        st = rng.integers(a, max(a, b - W) + 1)
        n = min(W, b - st)
        x = q[st:st + n]
        if mirror and rng.random() < 0.5:
            x = x * mir
        x = (x - mean) / std
        X[i, :n], X[i, n:] = x, x[-1]
        Fb[i, :n], Fb[i, n:] = f[st:st + n], f[st + n - 1]
        V[i, :n] = 1.0
    return torch.from_numpy(X), torch.from_numpy(Fb), torch.from_numpy(V)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt", default="dance_diffusion.pt", help="checkpoint file name in checkpoints/")
    ap.add_argument("--data", default="dataset.npz", help="dataset file name in cache/")
    ap.add_argument("--streams", type=int, default=1, choices=(1, 2), help="2 = v4 slow + fast streams (12 channels)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    q, f, tr, te, mean, std, mir, extra = load(a.data, a.streams)
    print(f"train windows from {len(tr)} sequences, test-music sequences {len(te)}; std {np.round(std, 1)}", flush=True)
    net = DanceDiffusion(feat_dim=f.shape[1], nj=q.shape[1])
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    ck = HERE / "checkpoints" / a.ckpt
    ck.parent.mkdir(exist_ok=True)
    step0 = 0
    if a.resume and ck.exists():
        C = torch.load(ck, weights_only=False)
        net.load_state_dict(C["model"])
        opt.load_state_dict(C["opt"])
        step0 = C["step"]
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    log = []
    if a.resume and ck.exists():
        ema = {k: v.clone() for k, v in C["ema"].items()}
        log = C.get("log", [])
        print("resumed at step", step0, flush=True)
    sched = lambda s: min(1.0, s / 1000) * (0.5 + 0.5 * np.cos(np.pi * min(1.0, s / a.steps)))   # noqa: E731
    rte = np.random.default_rng(1)
    TX, TF, TV = batch(q, f, te, mean, std, 256, rte, mirror=False, mir=mir)    # fixed test-music batch
    t0, run = time.time(), []
    for s in range(step0, a.steps):
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(s)
        net.train()
        X, Fb, V = batch(q, f, tr, mean, std, a.batch, rng, mir=mir)
        L, parts = net.loss(X, Fb, V)
        opt.zero_grad()
        L.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(0.999).add_(v.detach(), alpha=0.001)
                else:
                    ema[k].copy_(v)
        run.append(L.item())
        if (s + 1) % 250 == 0:
            print(f"step {s + 1} loss {np.mean(run):.4f} {parts} {(time.time() - t0) / (s + 1 - step0):.2f} s/step", flush=True)
            run = []
        if (s + 1) % 1000 == 0 or s + 1 == a.steps:
            net.eval()
            with torch.no_grad():
                torch.manual_seed(0)
                vl = np.mean([net.loss(TX[i:i + 64], TF[i:i + 64], TV[i:i + 64], p_uncond=0.0)[0].item() for i in range(0, 256, 64)])
            log.append(dict(step=s + 1, test_music_loss=float(vl), time_s=round(time.time() - t0)))
            print("  test-music loss", round(float(vl), 4), flush=True)
            torch.save(dict(model=net.state_dict(), ema=ema, opt=opt.state_dict(), step=s + 1, mean=mean, std=std,
                            feat_dim=f.shape[1], W=W, patch=net.P, nj=net.nj, streams=a.streams, slow_fc=SLOW_FC,
                            data=a.data, version=4 if a.streams == 2 else 3, log=log, **extra), ck)
    print("done", ck)


if __name__ == "__main__":
    main()
