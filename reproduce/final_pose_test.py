"""Final pose (generate.postprocess_final) on the ten held-out songs: the pose beat, how still the robot is while it
holds it, the end at home, beat locking and limits, through generate.generate (holds and chorus on).

    py -3.12 final_pose_test.py
"""
import sys as _sys, pathlib as _pl  # noqa: E401  (run from anywhere: repo root and reproduce/ on the path)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import numpy as np

import generate as G
from dg import audio, robot

TEST = ["mBR0", "mPO1", "mLO2", "mMH3", "mLH4", "mKR2", "mJS3", "mJB5", "mHO5", "mWA0"]
FS = audio.FPS
ok_all = True
for m in TEST:
    r = G.generate(G.HERE.parent / "data" / "aist_audio" / f"{m}.wav", seed=0)
    q, R = np.asarray(r["q"]), r["report"]
    fp = R["final_pose_s"]
    sp = G.joint_speed(q, FS)
    k0, k1 = int((fp[0] + 0.15) * FS), int(fp[1] * FS)
    d = audio.file_features(G.HERE.parent / "data" / "aist_audio" / f"{m}.wav")
    bb = np.asarray(d["beats_all"])
    is_down = "1 of an eight" if np.min(np.abs(bb[d["downbeat"] % 8::8] - fp[0])) < 0.04 else ("downbeat" if np.min(np.abs(bb[d["downbeat"] % 4::4] - fp[0])) < 0.04 else "beat")
    ok = bool(R["in_range"] and max(R["v_use"]) <= 1 and max(R["a_use"]) <= 1 and R["z_min"] >= robot.Z_MIN - 1e-3)
    ok_all &= ok
    print(f"{m}: music ends {R['music_s'][1]:.2f} s, pose on {fp[0]:.2f} s ({is_down}, "
          f"{R['music_s'][1] - fp[0]:.2f} s before the end), held to {fp[1]:.2f}, home by {fp[2]:.2f} | max speed in "
          f"hold {sp[k0:k1].max():.2f} deg/s (dance mean {sp[:int(fp[0] * FS)].mean():.0f}) | end offset "
          f"{np.abs(q[-1] - np.asarray(r['home'])).max():.4f} deg | lock2 {R['beat_lock2']} | limits {'ok' if ok else 'FAIL'}",
          flush=True)
print("all limits ok:", ok_all)
