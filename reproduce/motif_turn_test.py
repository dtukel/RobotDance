"""Motif / development and turns through generate.generate on the ten held-out songs (seed 0) and the user's ballet
video: number and kinds of developments, the turns (J1 travel, duration, speed), beat locking and the limits.

    py -3.12 motif_turn_test.py
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import numpy as np

import generate as G
from dg import audio, robot

FS = audio.FPS
SONGS = [G.HERE.parent / "data" / "aist_audio" / f"{m}.wav" for m in
         ["mBR0", "mPO1", "mLO2", "mMH3", "mLH4", "mKR2", "mJS3", "mJB5", "mHO5", "mWA0"]]
SONGS += sorted((G.HERE.parent / "sim" / "results" / "player" / "SoloVideo").glob("Classical*.mp4"))
ok_all, locks = True, []
for p in SONGS:
    r = G.generate(p, seed=0)
    q, R = np.asarray(r["q"]), r["report"]
    ok = bool(R["in_range"] and max(R["v_use"]) <= 1 and max(R["a_use"]) <= 1 and R["z_min"] >= robot.Z_MIN - 1e-3)
    ok_all &= ok
    locks.append(R["beat_lock2"])
    tt = []
    for kp, kt, kb, ke in [[int(round(x * FS)) for x in t] for t in R["turns_s"]]:
        tt.append(f"turn {kp / FS:.1f}-{ke / FS:.1f} s: J1 {q[kt, 0]:.0f} -> {q[kb, 0]:.0f} deg in {(kb - kt) / FS:.1f} s "
                  f"(peak {np.abs(np.gradient(q[kt:kb, 0], 1 / FS)).max():.0f} deg/s)")
    kinds = [m["kind"] for m in R["motifs"]]
    print(f"{p.name[:24]:24s} dev {len(kinds)} {sorted(set(kinds))} | {'; '.join(tt) or 'no turn'} | lock2 "
          f"{R['beat_lock2']} | v {max(R['v_use']):.2f} a {max(R['a_use']):.2f} z {R['z_min']} | {'ok' if ok else 'FAIL'}",
          flush=True)
print("mean lock2", np.mean(locks), "| all limits ok:", ok_all)
