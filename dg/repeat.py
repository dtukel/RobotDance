"""Repeated passages of a song (a returning chorus, a repeated riff), counted in eights (8 beats from the downbeat).

Choreographers dance a returning chorus with the same phrase, so the audience recognises it (count in eights, mark the
verse / chorus structure, repeat the chorus phrase). Here the song is cut into eights from the downbeat; every eight
gets a beat-synchronous log-mel description, and an eight repeats an earlier eight at a lag of a whole number of eights
when their beat-by-beat cosine similarity is high for this song. A repeat is used only as part of a run of at least
MIN_RUN consecutive eights at the same lag, so single look-alike bars do not count.

passages(F, beats, downbeat, music_on, music_off) -> list of dict(src=(b0, b1), dst=(b0, b1), lag, score) in beats
src_frames(passages, beats, T) -> (T,) source frame of every frame (float), -1 where the motion is not copied
"""
import numpy as np

from . import audio

EIGHT = 8
MIN_RUN = 2             # eights
MIN_LAG = 2             # eights: a repeat at least 16 beats later
REL_THR = 0.6           # an eight repeats if its similarity is above this quantile-scaled level (see passages)
ABS_THR = 0.55          # ... and above this cosine similarity


def beat_sync(F, beats):
    """(nb, d) log-mel per beat (z-scored per band over the song), unit length after removing the mean"""
    kb = np.clip(np.round(np.asarray(beats) * audio.FPS).astype(int), 0, len(F) - 1)
    M = np.asarray(F[:, :audio.N_MEL], float)
    B = np.stack([M[kb[i]:max(kb[i] + 1, kb[min(i + 1, len(kb) - 1)])].mean(0) for i in range(len(kb))])
    B = B - B.mean(0)
    return B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)


def eight_scores(F, beats, downbeat):
    """D[m, l]: mean cosine similarity of eight m with eight m - l, beat by beat; starts of the eights (beat index)"""
    B = beat_sync(F, beats)
    S = B @ B.T
    starts = np.arange(downbeat % EIGHT, len(beats) - EIGHT + 1, EIGHT)
    n = len(starts)
    D = np.full((n, n), np.nan)
    for m in range(n):
        for l in range(MIN_LAG, m + 1):
            a, b = starts[m], starts[m - l]
            D[m, l] = np.mean([S[a + k, b + k] for k in range(EIGHT)])
    return D, starts


def passages(F, beats, downbeat, music_on, music_off, max_share=0.5):
    """repeated passages: for every lag of a whole number of bars (>= MIN_LAG eights), the beat-by-beat similarity
    along that diagonal, averaged over 8 beats, must stay above the song's threshold for at least MIN_RUN eights; the
    passage is snapped to bars (from the downbeat). Passages are taken greedily by length x similarity, destinations
    do not overlap, and at most max_share of the beats are copied, so verses stay free."""
    beats = np.asarray(beats, float)
    nb = len(beats)
    B = beat_sync(F, beats)
    S = B @ B.T
    bar = 4
    lags = range(MIN_LAG * EIGHT, nb - MIN_RUN * EIGHT + 1, bar)
    diag = {L: np.convolve([S[i, i - L] for i in range(L, nb)], np.ones(EIGHT) / EIGHT, "valid") for L in lags}
    allv = np.concatenate([v for v in diag.values() if len(v)]) if diag else np.zeros(0)
    if allv.size == 0:
        return []
    thr = max(ABS_THR, np.quantile(allv, 0.5) + REL_THR * (np.quantile(allv, 0.95) - np.quantile(allv, 0.5)))
    t_ok = (beats >= music_on + 2.0) & (beats <= music_off - 2.0)
    cand = []
    for L, v in diag.items():
        hi = v >= thr                                   # hi[k]: beats L+k .. L+k+7 match beats k .. k+7
        k = 0
        while k < len(hi):
            if not hi[k]:
                k += 1
                continue
            e = k
            while e + 1 < len(hi) and hi[e + 1]:
                e += 1
            b0 = L + k
            b1 = L + e + EIGHT                          # matched destination beats [b0, b1)
            while b0 < b1 and not (t_ok[b0] and t_ok[b0 - L]):      # inside the music (2 s margins)
                b0 += 1
            while b1 > b0 and not t_ok[min(b1, nb - 1)]:
                b1 -= 1
            b0 = b0 + (downbeat - b0) % bar             # snap inwards to bars
            b1 = b1 - (b1 - downbeat) % bar
            if b1 - b0 >= MIN_RUN * EIGHT:
                cand.append(dict(dst=(int(b0), int(b1)), src=(int(b0 - L), int(b1 - L)), lag=int(L),
                                 score=float(np.mean([S[i, i - L] for i in range(b0, b1)]))))
            k = e + 1
    cand.sort(key=lambda p: -(p["dst"][1] - p["dst"][0]) * p["score"] ** 4)     # exact repeats first
    used, out = np.zeros(nb, bool), []
    for p in cand:                                      # trim to free beats and to the remaining budget, in eights
        a, b = p["dst"]
        if used[a]:
            continue
        free = np.nonzero(used[a:b])[0]
        b = a + (free[0] if free.size else b - a)
        b = a + min(b - a, int(max_share * nb) - int(used.sum())) // EIGHT * EIGHT
        if b - a < MIN_RUN * EIGHT:
            continue
        used[a:b] = True
        out.append(dict(p, dst=(a, b), src=(a - p["lag"], b - p["lag"])))
    return sorted(out, key=lambda p: p["dst"][0])


def src_frames(P, beats, T, fs=audio.FPS):
    """frame -> source frame (float) through the beat positions, -1 where nothing is copied"""
    beats = np.asarray(beats, float)
    t = np.arange(T) / fs
    pos = np.interp(t, beats, np.arange(len(beats)))      # continuous beat index of every frame
    src = np.full(T, -1.0)
    for p in P:
        d = (pos >= p["dst"][0]) & (pos < p["dst"][1])
        src[d] = np.interp(pos[d] - p["lag"], np.arange(len(beats)), beats) * fs
    for _ in range(8):                                  # a source inside a copied passage: follow it to the original
        k = np.clip(np.round(src).astype(int), 0, T - 1)
        chain = (src >= 0) & (src[k] >= 0)
        if not chain.any():
            break
        src[chain] = src[k[chain]] + (src[chain] - k[chain])
    return src


def apply(x, src, ramp):
    """x (T, ...) with every copied frame replaced by x at its source frame (linear interpolation); cosine blend over
    `ramp` frames at both ends of each copied stretch"""
    x = np.asarray(x, float)
    T = len(x)
    on = src >= 0
    if not on.any():
        return x
    k = np.clip(np.floor(src).astype(int), 0, T - 2)
    f = np.clip(src - k, 0, 1).reshape((-1,) + (1,) * (x.ndim - 1))
    xs = x[k] * (1 - f) + x[k + 1] * f
    w = on.astype(float)
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):           # copied stretch [a, b)
        r = min(ramp, (b - a) // 2)
        s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, r + 1) / (r + 1))
        w[a:a + r] = s
        w[b - r:b] = s[::-1]
    w = w.reshape((-1,) + (1,) * (x.ndim - 1))
    return np.where(on.reshape(w.shape), (1 - w) * x + w * xs, x)


def map_holds(holds, src):
    """holds (k0, k1) inside copied stretches are replaced by the holds of their source, shifted into the copy"""
    on = src >= 0
    keep = [h for h in holds if not on[min(h[0], len(src) - 1)]]
    out = list(keep)
    for k0, k1 in holds:
        if on[min(k0, len(src) - 1)]:
            continue
        t = np.flatnonzero(on & (np.abs(src - k0) < 0.5))
        for g in np.split(t, np.flatnonzero(np.diff(t) > 1) + 1) if t.size else []:
            out.append((int(g[0]), int(g[0] + k1 - k0)))
    return sorted(out)
