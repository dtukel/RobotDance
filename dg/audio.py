"""Music input and per-frame music features (30 fps) for the dance generator.

Any audio or video file is decoded with the ffmpeg binary of imageio-ffmpeg to mono 22.05 kHz, so the training
music (AIST wav) and an unseen song or a video's soundtrack go through exactly the same path.

Features per 1/30 s frame (FEAT_DIM = 38):
  0..31  log-mel spectrum (32 bands, 30 Hz .. 8 kHz), z-scored per band over the song
  32     onset strength (spectral flux), / its 95th percentile
  33     loudness (frame RMS in dB, z-scored over the song)
  34,35  beat phase  sin(2 pi phi), cos(2 pi phi)   (phi = 0 at each tracked beat)
  36     beat pulse  exp(-(dt / 50 ms)^2)
  37     tempo       bpm / 120 - 1
  musical pattern (v2): the model sees where it is in the bar, the 8-bar phrase and the section of the song
  38,39  bar phase     sin, cos   (4 beats; the downbeat = the beat offset with the most low-frequency energy)
  40,41  phrase phase  sin, cos   (8 bars = 32 beats from the first downbeat)
  42     novelty       section change (Foote checkerboard kernel, 8 beats each side, on beat-synchronous log-mel)
  43     section phase progress through the current section (0 at a novelty peak -> 1 at the next)
"""
import os
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import stft

SR = 22050
FPS = 30.0
HOP = int(round(SR / FPS))      # 735
N_FFT = 2048
N_MEL = 32
FEAT_DIM = N_MEL + 12


def ffmpeg_exe():
    """ffmpeg of the imageio-ffmpeg package (pip), else an ffmpeg on the PATH"""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                                   # noqa: BLE001
        import shutil
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError("ffmpeg not found: pip install imageio-ffmpeg")
        return exe


def load_audio(path):
    """mono float32 at SR from any file ffmpeg reads (wav, mp3, flac, m4a, mp4, mov, mkv, webm ...)."""
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        r = subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                            "-sample_fmt", "s16", tmp], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg could not read the file: " + r.stderr.strip()[-400:])
        sr, x = wavfile.read(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    x = x.astype(np.float32) / 32768.0
    if x.size < SR:
        raise RuntimeError("the file has no (or less than 1 s of) audio")
    return x


def _mel_fb(n_fft=N_FFT, sr=SR, n_mel=N_MEL, fmin=30.0, fmax=8000.0):
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)       # noqa: E731
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)       # noqa: E731
    f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mel + 2))
    fb = np.zeros((n_mel, f.size))
    for i in range(n_mel):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
    return fb / np.maximum(fb.sum(1, keepdims=True), 1e-9)


_FB = _mel_fb()


def onset_envelope(x, hop=256):
    """spectral flux at SR/hop (86 fps) for the beat tracker (as dancesim.aist.onset_envelope)."""
    x = x / (np.max(np.abs(x)) + 1e-12)
    _, _, Z = stft(x, fs=SR, nperseg=N_FFT, noverlap=N_FFT - hop, boundary=None, padded=False)
    S = np.log1p(100 * np.abs(Z))
    flux = np.concatenate([[0.0], np.maximum(np.diff(S, axis=1), 0).sum(axis=0)])
    flux -= np.convolve(flux, np.ones(16) / 16, mode="same")
    flux = np.maximum(flux, 0)
    fs = SR / hop
    t = np.arange(flux.size) / fs + (N_FFT / 2) / SR
    return t, flux / (flux.max() + 1e-12), fs


def estimate_bpm(t, env, fs, lo=60.0, hi=180.0):
    """global tempo: autocorrelation of the onset envelope with a log-normal prior around 110 BPM, folded into [70, 140)."""
    e = env - env.mean()
    ac = np.correlate(e, e, mode="full")[e.size - 1:]
    lags = np.arange(int(fs * 60 / hi), int(fs * 60 / lo) + 1)
    bpm = 60.0 * fs / lags
    w = np.exp(-0.5 * (np.log2(bpm / 110.0) / 0.9) ** 2)
    b = float(bpm[np.argmax(ac[lags] * w)])
    while b >= 140.0:
        b /= 2.0
    while b < 70.0:
        b *= 2.0
    return b


def track_beats(t, env, fs, bpm0, tightness=100.0):
    """dynamic-programming beat tracker [Ellis 2007], as dancesim.aist.track_beats_dp"""
    o = np.convolve(env, np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2), mode="same")
    o = o / (o.std() + 1e-12)
    P = 60.0 * fs / bpm0
    lags = np.arange(int(round(P / 2)), int(round(2 * P)) + 1)
    pen = -tightness * np.log(lags / P) ** 2
    C = o.copy()
    back = np.full(o.size, -1)
    for i in range(lags[0], o.size):
        j = i - lags
        ok = j >= 0
        cand = C[j[ok]] + pen[ok]
        k = int(np.argmax(cand))
        if cand[k] > 0:
            C[i] = o[i] + cand[k]
            back[i] = j[ok][k]
    i = int(np.argmax(C[-int(P):])) + o.size - int(P)
    beats = [i]
    while back[i] >= 0:
        i = back[i]
        beats.append(i)
    return t[np.asarray(beats[::-1])]


def beat_phase(tf, beats):
    """phase in [0, 1) between tracked beats; extrapolated with the median period outside them"""
    if beats.size < 2:
        return np.zeros_like(tf)
    P = float(np.median(np.diff(beats)))
    b = np.concatenate([beats[0] - P * np.arange(int((beats[0] - tf[0]) / P) + 2, 0, -1), beats,
                        beats[-1] + P * np.arange(1, int((tf[-1] - beats[-1]) / P) + 3)])
    k = np.clip(np.searchsorted(b, tf, side="right") - 1, 0, b.size - 2)
    return np.clip((tf - b[k]) / (b[k + 1] - b[k]), 0.0, 0.999)


def features(x):
    """x: mono audio at SR -> dict(F (T, FEAT_DIM) float32, t (T,), beats, bpm)"""
    _, _, Z = stft(x, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="zeros", padded=True)
    P = np.abs(Z) ** 2
    T = int(np.floor(x.size / HOP))
    P = P[:, :T]
    tf = np.arange(T) / FPS
    mel = np.log(_FB @ P + 1e-8)
    mel = (mel - mel.mean(1, keepdims=True)) / (mel.std(1, keepdims=True) + 1e-6)
    lS = np.log1p(100 * np.sqrt(P))
    flux = np.concatenate([[0.0], np.maximum(np.diff(lS, axis=1), 0).sum(0)])
    flux /= np.percentile(flux, 95) + 1e-9
    rms = 10 * np.log10(P.mean(0) + 1e-10)
    rms = (rms - rms.mean()) / (rms.std() + 1e-6)
    t, env, fs = onset_envelope(x)
    bpm0 = estimate_bpm(t, env, fs)
    beats = track_beats(t, env, fs, bpm0)
    bpm = float(60.0 / np.median(np.diff(beats))) if beats.size > 2 else bpm0
    ph = beat_phase(tf, beats)
    k = np.clip(np.searchsorted(beats, tf), 1, max(beats.size - 1, 1))
    dtb = np.minimum(np.abs(tf - beats[k - 1]), np.abs(tf - beats[np.minimum(k, beats.size - 1)])) if beats.size else tf * 0 + 9
    S = structure(tf, beats, ph, mel)
    level, on, off = music_activity(P)
    F = np.column_stack([mel.T, np.clip(flux, 0, 4), rms, np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph),
                         np.exp(-(dtb / 0.05) ** 2), np.full(T, bpm / 120.0 - 1.0), S["F"]]).astype(np.float32)
    # F keeps the features as in training; the reported beats are only those while the music plays
    beats_music = beats[(beats >= on - 0.05) & (beats <= off + 0.05)]
    return dict(F=F, t=tf, beats=beats_music, beats_all=beats, bpm=bpm, downbeat=S["downbeat"], sections=S["sections"],
                level=level, music_on=on, music_off=off)


def music_activity(P, thr_db=-30.0, smooth_s=0.3):
    """loudness per frame (dB vs the song's 95th percentile, 0.3 s smoothing) and the first / last time it is above
    thr_db: where the music starts and ends (AIST songs end with ~2.5 s of digital silence)"""
    db = 10 * np.log10(P.mean(0) + 1e-12)
    db = db - np.percentile(db, 95)
    k = max(1, int(smooth_s * FPS))
    lev = np.convolve(db, np.ones(k) / k, mode="same")
    act = np.convolve(db > thr_db, np.ones(k) / k, mode="same") > 0.5
    if not act.any():
        return lev, 0.0, P.shape[1] / FPS
    on = np.argmax(act) / FPS
    off = (act.size - np.argmax(act[::-1])) / FPS
    return lev, float(on), float(off)


def structure(tf, beats, ph, mel, bar=4, phrase=32, half=8):
    """bar / phrase phase, novelty and section phase per frame (see the module doc)"""
    T = tf.size
    nb = beats.size
    if nb < 2 * half + 2:
        z = np.zeros(T)
        return dict(F=np.column_stack([z, z + 1, z, z + 1, z, z]), downbeat=0, sections=[])
    kb = np.clip(np.round(beats * FPS).astype(int), 0, T - 1)
    low = mel[:8].mean(0)                                        # bass energy (z-scored bands)
    e = np.array([low[np.clip(kb + d, 0, T - 1)] for d in range(-2, 3)]).max(0)
    k0 = int(np.argmax([e[k::bar].mean() for k in range(bar)]))
    # beat index (continuous) per frame: beat i at beats[i], phase ph in between
    bi = np.clip(np.searchsorted(beats, tf, side="right") - 1, -1, nb - 1)
    P = float(np.median(np.diff(beats)))
    pos = np.where(bi >= 0, bi + ph, (tf - beats[0]) / P)        # before the first beat: extrapolated
    bar_ph = ((pos - k0) / bar) % 1.0
    phr_ph = ((pos - k0) / phrase) % 1.0
    # novelty on beat-synchronous log-mel
    B = np.stack([mel[:, kb[i]:max(kb[i] + 1, kb[min(i + 1, nb - 1)])].mean(1) for i in range(nb)])
    B = (B - B.mean(0)) / (B.std(0) + 1e-6)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    Sm = Bn @ Bn.T
    g = np.exp(-0.5 * (np.linspace(-1.5, 1.5, 2 * half)) ** 2)
    Kc = np.outer(g, g) * np.outer(np.r_[-np.ones(half), np.ones(half)], np.r_[-np.ones(half), np.ones(half)])
    Sp = np.pad(Sm, half, mode="edge")
    nov = np.array([np.sum(Kc * Sp[i:i + 2 * half, i:i + 2 * half]) for i in range(nb)])
    nov = np.maximum(nov, 0)
    nov /= np.percentile(nov, 95) + 1e-9
    # section boundaries: novelty peaks >= 0.5, at least 16 beats apart
    peaks = [i for i in range(1, nb - 1) if nov[i] >= 0.5 and nov[i] >= nov[i - 1] and nov[i] >= nov[i + 1]]
    sel = []
    for i in sorted(peaks, key=lambda i: -nov[i]):
        if all(abs(i - j) >= 16 for j in sel):
            sel.append(i)
    bnd = np.array(sorted(set([0] + sel + [nb - 1])))
    tb = beats[bnd]
    j = np.clip(np.searchsorted(tb, tf, side="right") - 1, 0, tb.size - 2)
    sec_ph = np.clip((tf - tb[j]) / np.maximum(tb[j + 1] - tb[j], 1e-3), 0, 1)
    nov_f = np.interp(tf, beats, nov)
    F = np.column_stack([np.sin(2 * np.pi * bar_ph), np.cos(2 * np.pi * bar_ph), np.sin(2 * np.pi * phr_ph),
                         np.cos(2 * np.pi * phr_ph), np.clip(nov_f, 0, 3), sec_ph])
    return dict(F=F, downbeat=k0, sections=np.round(tb[1:-1], 2).tolist())


def file_features(path):
    x = load_audio(path)
    d = features(x)
    d["duration"] = x.size / SR
    return d
