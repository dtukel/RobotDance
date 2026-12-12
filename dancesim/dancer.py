"""Synthetic music + dancer generator (stand-in until AIST++ / AIOZ-GDANCE are loaded),
the human feature extractor for COCO-17 keypoints, and the functional mapping (eq. (1)).

Human feature vector h (8 channels):
  0 p     pelvis vertical displacement [m]           (rhythm layer R)
  1 psi   torso yaw [rad]                              (orientation layer O)
  2 tau   torso tilt [rad]                             (orientation layer O)
  3 rho   hand reach from the shoulder [m]             (expression layer E)
  4 zeta  hand height relative to the shoulder [m]     (expression layer E)
  5-7     hand roll, pitch, yaw [rad]                  (expression layer E)
Teaching signals: R <- p, O <- psi, E <- zeta.
"""
import numpy as np

TWO_PI = 2.0 * np.pi


def _intervals_mask(t, intervals):
    m = np.zeros_like(t, dtype=bool)
    for a, b in intervals:
        m |= (t >= a) & (t < b)
    return m


def make_scenario(T=40.0, dt=0.004, fs_pose=60.0, bpm=120.0, dancers=None, silence=(),
                  music_jitter=0.010, offbeat=0.0, miss=0.0, seed=0):
    """bpm: float or callable bpm(t). dancers: list of dicts, see DEFAULT_DANCER.

    The music channel is the output of a beat tracker [Ellis 2007] rendered as Gaussian pulses
    (sigma = 50 ms) at the detected beat times, with timing jitter, missed beats (probability
    ``miss``), optional off-beat pulses and silent intervals (no beats, noise only)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, T, dt)
    bpm_t = np.array([bpm(x) for x in t]) if callable(bpm) else np.full_like(t, float(bpm))
    Theta_m = TWO_PI * np.cumsum(bpm_t / 60.0) * dt

    # ---------- music: onset envelope with beats and weaker off-beats
    def crossings(step):
        k = np.floor(Theta_m / step)
        return t[1:][np.diff(k) > 0]
    beats = crossings(TWO_PI)
    halves = crossings(np.pi)
    offbeats = np.array([h for h in halves if np.min(np.abs(beats - h)) > 1e-6]) if len(beats) else halves
    onset = np.zeros_like(t)
    sig = 0.05
    for times, amp in ((beats, 1.0), (offbeats, offbeat)):
        for tb in times + rng.normal(0.0, music_jitter, len(times)):
            if amp == 0.0 or rng.random() < miss:
                continue
            i0, i1 = np.searchsorted(t, [tb - 4 * sig, tb + 4 * sig])
            onset[i0:i1] += amp * np.exp(-0.5 * ((t[i0:i1] - tb) / sig) ** 2)
    onset += 0.05 * np.abs(rng.normal(size=t.size))
    sil = _intervals_mask(t, silence)
    onset[sil] = 0.05 * np.abs(rng.normal(size=sil.sum()))

    # ---------- dancers
    dancers = dancers or [{}]
    N = len(dancers)
    H = np.full((N, t.size, 8), np.nan)
    H_clean = np.zeros((N, t.size, 8))
    C = np.zeros((N, t.size))
    theta_hat = np.zeros((N, 3, t.size))
    for k, dd in enumerate(dancers):
        d = dict(DEFAULT_DANCER)
        d.update(dd)
        lag_steps = int(round(d["lag"] / dt))
        Th = np.roll(Theta_m, lag_steps)
        if lag_steps > 0:
            Th[:lag_steps] = Theta_m[0] - (np.arange(lag_steps, 0, -1)) * TWO_PI * bpm_t[0] / 60 * dt
        elif lag_steps < 0:
            Th[lag_steps:] = Theta_m[-1] + np.arange(1, -lag_steps + 1) * TWO_PI * bpm_t[-1] / 60 * dt
        if d["drift"] is not None:                       # (t0, factor): own tempo from t0
            t0, fac = d["drift"]
            i0 = np.searchsorted(t, t0)
            Th[i0:] = Th[i0] + fac * (Th[i0:] - Th[i0])
        # human timing noise (Ornstein-Uhlenbeck on the phase)
        ou = np.zeros_like(t)
        a = dt / 0.5
        for i in range(1, t.size):
            ou[i] = ou[i - 1] - a * ou[i - 1] + d["timing_noise"] * np.sqrt(2 * a) * rng.normal()
        th = Th + ou
        chiR, chiO, chiE = d["chi"]
        chiE_t = np.full_like(t, chiE)
        for (ts, dchi) in d["chi_E_shift"]:              # change of coordination at ts (over 2 s)
            chiE_t += dchi * np.clip((t - ts) / 2.0, 0.0, 1.0)
        nO, nE = d["nO"], d["nE"]
        A = d["amp"]
        h = np.zeros((t.size, 8))
        h[:, 0] = A[0] * (0.05 * np.cos(th + chiR) + 0.01 * np.cos(2 * th + 0.3))
        h[:, 1] = A[1] * 0.35 * np.cos(nO * th + chiO)
        h[:, 2] = A[1] * 0.08 * np.cos(nO * th + chiO + 0.5)
        h[:, 3] = 0.25 + A[2] * (0.12 * np.sin(nE * th + chiE_t) + 0.03 * np.cos(2 * nE * th + 1.0))
        h[:, 4] = A[2] * (0.10 * np.cos(nE * th + chiE_t) + 0.03 * np.sin(2 * nE * th))
        h[:, 5] = A[2] * 0.30 * np.cos(nE * th + chiE_t + 1.0)
        h[:, 6] = A[2] * 0.20 * np.sin(nE * th + chiE_t)
        h[:, 7] = A[2] * 0.10 * np.cos(nE * th + chiE_t - 0.7)
        H_clean[k] = h
        theta_hat[k, 0] = th + chiR
        theta_hat[k, 1] = th + chiO / nO
        theta_hat[k, 2] = th + chiE_t / nE
        # sample-and-hold at the pose rate, add measurement noise, tracker loss
        idx = (np.floor(t * fs_pose) / fs_pose / dt).astype(int)
        idx = np.clip(idx, 0, t.size - 1)
        hs = h[idx] + rng.normal(0.0, 1.0, h.shape) * np.array([0.004, 0.01, 0.01, 0.005, 0.005, 0.02, 0.02, 0.02])
        lost = _intervals_mask(t, d["lost"])
        hs[lost] = np.nan
        H[k] = hs
        C[k] = np.where(lost, 0.0, 1.0)
    return dict(t=t, dt=dt, music=onset, H=H, C=C,
                truth=dict(H_clean=H_clean, Theta_m=Theta_m, bpm=bpm_t, theta_hat=theta_hat, silence=sil,
                           dancers=dancers, beats=beats))


DEFAULT_DANCER = dict(lag=0.0, chi=(0.0, np.pi / 2, 0.0), nO=0.5, nE=0.5, amp=(1.0, 1.0, 1.0),
                      timing_noise=0.03, lost=(), drift=None, chi_E_shift=())


# ---------------------------------------------------------------------------------------------
class FunctionalMap:
    """Eq. (1): six robot features in cylindrical coordinates from the human features."""

    # gains chosen so that the robot motion at 120 BPM stays near the joint acceleration limits
    def __init__(self, y_home=(0.0, 0.5, 0.4, 0.0, 0.0, 0.0), k_psi=0.6, k_r=0.5, k_z=0.6,
                 k_p=0.5, k_w=0.5, k_tau=0.5, rho_ref=0.25, scale=1.0):
        self.y_home = np.asarray(y_home, float)
        self.k = dict(psi=k_psi, r=k_r, z=k_z, p=k_p, w=k_w, tau=k_tau)
        self.rho_ref = rho_ref
        self.scale = scale

    def __call__(self, h):
        k, s = self.k, self.scale
        y = self.y_home.copy()
        y[0] += s * k["psi"] * h[1]
        y[1] += s * k["r"] * (h[3] - self.rho_ref)
        y[2] += s * (k["z"] * h[4] + k["p"] * h[0])
        y[3] += s * k["w"] * h[5]
        y[4] += s * (k["w"] * h[6] + k["tau"] * h[2])
        y[5] += s * k["w"] * h[7]
        return y


# feature -> layer (0 R, 1 O, 2 E): azimuth from the torso, the rest from the hand
FEATURE_LAYER = (1, 2, 2, 2, 2, 2)


def features_from_coco17(kp):
    """kp: (17, 3) keypoints in metres, z up (AIST++ keypoints3d after axis change).
    Returns the 8 human features of a single frame (right hand)."""
    l_sh, r_sh, l_hip, r_hip, r_wr, r_el = kp[5], kp[6], kp[11], kp[12], kp[10], kp[8]
    pelvis = 0.5 * (l_hip + r_hip)
    sh = 0.5 * (l_sh + r_sh)
    across = r_sh - l_sh
    psi = np.arctan2(across[1], across[0]) - np.pi / 2       # torso yaw (facing direction)
    up = sh - pelvis
    tau = np.arctan2(np.hypot(up[0], up[1]), up[2])          # torso tilt from vertical
    v = r_wr - r_sh
    rho = np.linalg.norm(v[:2])
    zeta = v[2]
    fore = r_wr - r_el
    roll = np.arctan2(fore[2], np.hypot(fore[0], fore[1]))
    yaw = np.arctan2(fore[1], fore[0]) - psi
    return np.array([pelvis[2], psi, tau, rho, zeta, roll, 0.0, yaw])   # pitch needs hand keypoints
