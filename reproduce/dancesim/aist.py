"""Real-data scenarios from AIST++ (3D keypoints, CC BY 4.0) and the AIST Dance DB music.

Data are NOT redistributed with the code: download keypoints3d.zip from
https://google.github.io/aistplusplus_dataset/download.html and the music (*.wav) from
https://aistdancedb.ongaaccel.jp (Terms of Use: academic research, cite Tsuchida et al., ISMIR 2019).

Layout expected (DATA_ROOT):
  aistpp/keypoints3d/<seq>.pkl     (N, 17, 3) COCO-17, cm, y up, 60 FPS
  aistpp/ignore_list.txt
  aist_audio/m<GG><i>.wav
  video/<name>/{keypoints3d.npy, audio.wav}   sequences from a dance video (video_pose.py), seq = music id = "video_<name>"
"""
import io
import os
import pickle
import re

import numpy as np
from scipy.io import wavfile
from scipy.signal import stft

from .dancer import features_from_coco17, _intervals_mask

DATA_ROOT = os.environ.get("DANS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data"))
FPS = 60.0
TWO_PI = 2 * np.pi

# AIST Dance DB music tempi (database_structure page)
_TEMPI = {g: (80, 90, 100, 110, 120, 130) for g in ("BR", "PO", "LO", "MH", "LH", "WA", "KR", "JS", "JB")}
_TEMPI["HO"] = (110, 115, 120, 125, 130, 135)


def is_video(seq):
    return seq.startswith("video_")


def audio_path(music_id):
    if is_video(music_id):
        return os.path.join(DATA_ROOT, "video", music_id[6:], "audio.wav")
    return os.path.join(DATA_ROOT, "aist_audio", music_id + ".wav")


_TEMPO_CACHE = {}


def estimate_bpm(music_id, lo=60.0, hi=180.0):
    """global tempo of a recording without catalogue value: autocorrelation of the onset envelope, weighted by a
    log-normal prior around 110 BPM (prefers the beat level over its multiples)"""
    if music_id not in _TEMPO_CACHE:
        t, env, fs = onset_envelope(music_id)
        e = env - env.mean()
        ac = np.correlate(e, e, mode="full")[e.size - 1:]
        lags = np.arange(int(fs * 60 / hi), int(fs * 60 / lo) + 1)
        bpm = 60.0 * fs / lags
        w = np.exp(-0.5 * (np.log2(bpm / 110.0) / 0.9) ** 2)
        _TEMPO_CACHE[music_id] = float(bpm[np.argmax(ac[lags] * w)])
    return _TEMPO_CACHE[music_id]


def nominal_bpm(music_id):
    if is_video(music_id):                     # beat level: global estimate folded into [70, 140) BPM
        b = estimate_bpm(music_id)
        while b >= 140.0:
            b /= 2.0
        while b < 70.0:
            b *= 2.0
        return b
    m = re.fullmatch(r"m([A-Z]{2})(\d)", music_id)
    return float(_TEMPI[m.group(1)][int(m.group(2))])


# ------------------------------------------------------------------ safe pickle loading
class _NumpyOnly(pickle.Unpickler):
    """Allows only what is needed to rebuild numpy arrays and plain containers."""
    _OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"),
           ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
           ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("collections", "OrderedDict")}

    def find_class(self, module, name):
        if (module, name) in self._OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_keypoints(seq, optim=True):
    base, k = split_person(seq)
    if k is not None:
        return load_person(base, k)[0]
    if is_video(seq):
        return np.load(os.path.join(DATA_ROOT, "video", seq[6:], "keypoints3d.npy"))
    with open(os.path.join(DATA_ROOT, "aistpp", "keypoints3d", seq + ".pkl"), "rb") as fh:
        d = _NumpyOnly(io.BytesIO(fh.read())).load()
    kp = d.get("keypoints3d_optim") if optim else None
    if kp is None:
        kp = d["keypoints3d"]
    kp = np.asarray(kp, float) / 100.0                     # cm -> m
    return np.stack([kp[..., 0], -kp[..., 2], kp[..., 1]], axis=-1)   # y-up -> z-up (right-handed)


def list_sequences(situation="sFM"):
    folder = os.path.join(DATA_ROOT, "aistpp", "keypoints3d")
    ign_path = os.path.join(DATA_ROOT, "aistpp", "ignore_list.txt")
    ignore = set(open(ign_path).read().split()) if os.path.exists(ign_path) else set()
    seqs = sorted(f[:-4] for f in os.listdir(folder) if f.endswith(".pkl") and f"_{situation}_" in f)
    return [s for s in seqs if s not in ignore]


def split_person(seq):
    """'video_<name>@p<k>' = dancer k of a group video -> (base sequence, k); otherwise (seq, None)"""
    if "@p" in seq:
        b, k = seq.split("@p")
        return b, int(k)
    return seq, None


def music_of(seq):
    if is_video(seq):
        return split_person(seq)[0]
    return re.search(r"_(m[A-Z]{2}\d)_", seq).group(1)


# ------------------------------------------------------------------ beat tracking
def onset_envelope(music_id, hop=512):
    sr, x = wavfile.read(audio_path(music_id))
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x /= np.max(np.abs(x)) + 1e-12
    _, _, Z = stft(x, fs=sr, nperseg=2048, noverlap=2048 - hop, boundary=None, padded=False)
    S = np.log1p(100 * np.abs(Z))
    flux = np.maximum(np.diff(S, axis=1), 0).sum(axis=0)
    flux = np.concatenate([[0.0], flux])
    flux -= np.convolve(flux, np.ones(16) / 16, mode="same")          # local mean removal
    flux = np.maximum(flux, 0)
    fs = sr / hop
    t = np.arange(flux.size) / fs + (2048 / 2) / sr
    return t, flux / (flux.max() + 1e-12), fs


def track_beats_dp(music_id, dur=None, bpm0=None, tightness=100.0):
    """Variable-tempo beat tracker by dynamic programming [Ellis 2007]: maximises the onset strength at the beats
    minus tightness * (log(inter-beat interval / T0))^2, so the tempo may drift around T0 = 60 / bpm0.
    bpm0 defaults to the global estimate folded into [70, 140) BPM. Returns beat times [s] and the median bpm."""
    t, env, fs = onset_envelope(music_id)
    if dur is not None:
        m = t < dur + 2.0
        t, env = t[m], env[m]
    if bpm0 is None:
        bpm0 = nominal_bpm(music_id)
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
    # last beat: best score within the final period, then backtrack
    i = int(np.argmax(C[-int(P):])) + o.size - int(P)
    beats = [i]
    while back[i] >= 0:
        i = back[i]
        beats.append(i)
    bt = t[np.asarray(beats[::-1])]
    return bt, float(60.0 / np.median(np.diff(bt)))


def track_beats(music_id, dur=None):
    """Constant-tempo comb beat tracker: grid search of tempo (+-4 % around the catalogue value)
    and phase maximising the onset envelope at the beat grid; then each beat is snapped to the
    local onset maximum within +-35 ms. Returns beat times [s] and the fitted bpm.
    Video recordings (no catalogue tempo, possibly varying) use track_beats_dp."""
    if is_video(music_id):
        return track_beats_dp(music_id, dur)
    t, env, fs = onset_envelope(music_id)
    if dur is not None:
        m = t < dur + 2.0
        t, env = t[m], env[m]
    sm = np.convolve(env, np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2), mode="same")
    bpm0 = nominal_bpm(music_id)
    best = (-1, None, None)
    for bpm in bpm0 * np.linspace(0.96, 1.04, 161):
        T = 60.0 / bpm
        for ph in np.linspace(0, T, 60, endpoint=False):
            bt = np.arange(ph, t[-1], T)
            sc = np.interp(bt, t, sm).mean()
            if sc > best[0]:
                best = (sc, bpm, ph)
    _, bpm, ph = best
    bt = np.arange(ph, t[-1], 60.0 / bpm)
    w = int(0.035 * fs)
    snapped = []
    for b in bt:
        i = int(round((b - t[0]) * fs))
        i0, i1 = max(i - w, 0), min(i + w + 1, env.size)
        snapped.append(t[i0 + np.argmax(sm[i0:i1])] if i1 > i0 else b)
    return np.asarray(snapped), float(bpm)


# ------------------------------------------------------------------ features
def human_features(kp, fs=FPS, tau_detrend=3.0):
    """8 features per frame (dancer.py convention). Absolute offsets (pelvis height, facing
    direction, arm posture) are removed by a causal EWMA of time constant tau_detrend so that
    the signals have the same zero-mean form as the synthetic dancer; torso yaw is unwrapped
    and its deviation clipped to +-0.8 rad (spins)."""
    F = np.array([features_from_coco17(k) for k in kp])
    F[:, 1] = np.unwrap(F[:, 1])
    F[:, 5] = np.unwrap(F[:, 5])
    F[:, 7] = np.unwrap(F[:, 7])
    a = 1.0 / (tau_detrend * fs)
    m = F[0].copy()
    out = np.empty_like(F)
    for i in range(F.shape[0]):
        m += a * (F[i] - m)
        out[i] = F[i] - m
    out[:, 3] += 0.25                                  # nominal reach (FunctionalMap.rho_ref)
    out[:, 1] = np.clip(out[:, 1], -0.8, 0.8)
    out[:, 5:] = np.clip(out[:, 5:], -0.8, 0.8)
    return out


def _render_pulses(t, beats, rng, jitter, miss, sig=0.05):
    onset = np.zeros_like(t)
    for tb in beats + rng.normal(0.0, jitter, len(beats)):
        if rng.random() < miss:
            continue
        i0, i1 = np.searchsorted(t, [tb - 4 * sig, tb + 4 * sig])
        onset[i0:i1] += np.exp(-0.5 * ((t[i0:i1] - tb) / sig) ** 2)
    return onset + 0.05 * np.abs(rng.normal(size=t.size))


def _phase_from_beats(t, beats):
    k = np.arange(len(beats))
    Th = TWO_PI * np.interp(t, beats, k, left=np.nan, right=np.nan)
    # linear extrapolation outside the beat range
    T0 = beats[1] - beats[0]
    T1 = beats[-1] - beats[-2]
    lo, hi = t < beats[0], t > beats[-1]
    Th[lo] = TWO_PI * (t[lo] - beats[0]) / T0
    Th[hi] = TWO_PI * (k[-1] + (t[hi] - beats[-1]) / T1)
    bpm =np.gradient(Th, t) * 60.0 / TWO_PI
    return Th, bpm


def video_people(seq):
    """Number of dancers extracted from a group video (video_pose_multi.py); 1 for every other sequence."""
    if not is_video(seq):
        return 1
    n = 0
    while os.path.exists(os.path.join(DATA_ROOT, "video", seq[6:], f"keypoints3d_p{n}.npy")):
        n += 1
    return max(n, 1)


def load_person(seq, p):
    """keypoints [n, 17, 3] and validity [n] (0/1, 60 Hz) of dancer p of a group video"""
    d = os.path.join(DATA_ROOT, "video", seq[6:])
    return np.load(os.path.join(d, f"keypoints3d_p{p}.npy")), np.load(os.path.join(d, f"valid_p{p}.npy")).astype(bool)


def make_real_scenario(seq, dt=0.004, T=None, music_jitter=0.010, miss=0.0, silence=(), lost=(),
                       stretch=None, seed=0, beats_cache=None, people=None):
    """Scenario dict with the same layout as dancer.make_scenario, built from one AIST++ sequence.

    stretch: (t0, factor) -- from t0 the recording (motion and beats) is time-scaled by 1/factor,
             i.e. the tempo becomes factor x original (real tempo step, E2).
    people:  group video only -- list of dancer indices (video_pose_multi.py); every dancer is one teacher of the
             CPG (H, C stacked); frames where a dancer was not detected are tracker loss (C = 0, H = nan)."""
    base, kk = split_person(seq)
    if kk is not None:                         # dancer k of a group video: its own detections (tracker loss)
        seq = base
        people = [kk] if people is None else people
    rng = np.random.default_rng(seed)
    kp = load_keypoints(seq)
    mid = music_of(seq)
    dur = kp.shape[0] / FPS
    if beats_cache is not None and mid in beats_cache:
        beats, bpm_fit = beats_cache[mid]
    else:
        beats, bpm_fit = (track_beats_dp if is_video(mid) else track_beats)(mid, dur)
        if beats_cache is not None:
            beats_cache[mid] = (beats, bpm_fit)
    feats = human_features(kp)
    t_src = np.arange(kp.shape[0]) / FPS

    # time map tau(t): recording time played at simulation time t
    def tau_of(t):
        if stretch is None:
            return t
        t0, f = stretch
        return np.where(t < t0, t, t0 + f * (t - t0))

    def t_of(tau):
        if stretch is None:
            return tau
        t0, f = stretch
        return np.where(tau < t0, tau, t0 + (tau - t0) / f)

    T_max = t_of(np.array(dur - 0.05)).item()
    T = min(T or T_max, T_max)
    t = np.arange(0.0, T, dt)
    tau = tau_of(t)
    beats_sim = t_of(beats[beats < dur])
    Theta_m, _ = _phase_from_beats(t, beats_sim)
    # reference tempo: the fitted constant tempo (beat-to-beat jitter of the snapped beats is not tempo)
    bpm_t = np.full_like(t, bpm_fit)
    if is_video(mid) and beats_sim.size > 3:   # variable tempo: local tempo from the inter-beat intervals
        ibi = np.diff(beats_sim)
        bpm_t = np.interp(t, 0.5 * (beats_sim[1:] + beats_sim[:-1]), 60.0 / ibi)
    if stretch is not None:
        bpm_t[t >= stretch[0]] *= stretch[1]

    # pose stream: sample-and-hold at 60 FPS in recording time
    idx = np.clip(np.floor(tau * FPS).astype(int), 0, kp.shape[0] - 1)
    h = feats[idx]
    H = h.copy()[None]
    lost_m = _intervals_mask(t, lost)
    H[0, lost_m] = np.nan
    C = np.where(lost_m, 0.0, 1.0)[None]
    dancers = [dict(seq=seq)]
    if people is not None:                     # several dancers of one group video
        Hs, Cs, hs = [], [], []
        for p in people:
            kp_p, ok_p = load_person(seq, p)
            n_p = min(kp_p.shape[0], kp.shape[0])
            f_p = human_features(kp_p[:n_p])
            i_p = np.minimum(idx, n_p - 1)
            h_p = f_p[i_p]
            v_p = ok_p[i_p] & ~lost_m
            Hp = h_p.copy()
            Hp[~v_p] = np.nan
            Hs.append(Hp)
            Cs.append(v_p.astype(float))
            hs.append(h_p)
        H, C, h = np.stack(Hs), np.stack(Cs), np.stack(hs)
        dancers = [dict(seq=seq, person=p) for p in people]
    onset = _render_pulses(t, beats_sim, rng, music_jitter, miss)
    sil = _intervals_mask(t, silence)
    onset[sil] = 0.05 * np.abs(rng.normal(size=sil.sum()))
    theta_hat = np.repeat(Theta_m[None, None], 3, axis=1)
    # audio onset envelope (accents, loudness) in simulation time, for the phrase layer (travel); 0 in silences
    te, env, _ = onset_envelope(mid)
    music_env = np.interp(tau, te, env)
    music_env[sil] = 0.0
    N = H.shape[0]
    return dict(t=t, dt=dt, music=onset, music_env=music_env, H=H, C=C, kp_idx=np.repeat(idx[None], N, 0),
                truth=dict(H_clean=h if h.ndim == 3 else h[None], Theta_m=Theta_m, bpm=bpm_t,
                           theta_hat=np.repeat(theta_hat, N, 0), silence=sil,
                           dancers=dancers, beats=beats_sim, bpm_fit=bpm_fit, music_id=mid))
