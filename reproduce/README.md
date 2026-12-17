# Reproducing the paper

Training and evaluation code of the paper. You only need it to retrain the model or to regenerate the numbers of
Section VII; the dance generator in the repository root does not use it.

## Data (not included)

Download the data yourself and place it **next to** the repository folder (or set `DANS_DATA` to the `data` folder):

```
<parent>/
  RobotDance/                      this repository
  data/
    aistpp/keypoints3d/*.pkl       AIST++ 3-D keypoints (https://google.github.io/aistplusplus_dataset/, CC BY 4.0)
    aistpp/ignore_list.txt         AIST++ ignore list
    aist_audio/mBR0.wav, ...       music of the AIST Dance Video Database (https://aistdancedb.ongaaccel.jp/),
                                   one WAV per music ID; obtain it from the provider, it is not redistributed
```

With the data in place, the web interface also offers the AIST songs as examples and shows the AIST++ dancers next to
the robot (after `build_dataset.py` has written `cache/dataset_v4.npz`).

## Commands (from the repository root)

```bash
python reproduce/build_dataset.py --out dataset_v5.npz --beat-fc 4.0 --teacher5   # teacher retargeting + music features
python reproduce/train.py --data dataset_v5.npz --streams 2       # 15 000 steps, about 2.4 h on four CPU threads
python reproduce/eval_paper.py --seeds 3                          # Table IV
python reproduce/eval_structure.py                                # Table VIII
```

| Script | Paper |
|---|---|
| `eval_paper.py`, `evaluate.py`, `eval_beat.py`, `end_check.py` | Table IV, Table VI, Figs. 4–6, Section VII-E |
| `laban_analysis.py`, `laban_model.py`, `eval_v4.py` | Table V (Laban analysis, single- vs. two-stream model) |
| `pause_analysis.py`, `holds_where.py`, `eval_choreo.py` | Holds of the dancers, Table VII |
| `eval_v6_layers.py`, `eval_v6_extra.py` | Table VII column "Fig. + stage" |
| `eval_structure.py` | Table VIII (standard vs. structure-aware sampling vs. rule-based layers) |
| `eval_v5.py`, `ablate_features.py` | Music dependence of the two-stream model, feature ablation |
| `chorus_test.py`, `holds_test.py`, `final_pose_test.py`, `motif_turn_test.py` | Checks of the individual layers |
| `render_follow_video.py` | Video: an AIST++ dancer (3-D skeleton) and the RV-7FL following it through the teacher mapping (Section III); sound = drums on the beats of the original song, no AIST music |
| `dancesim/aist.py` | AIST++ / AIST Dance DB loaders |

The ten AIST++ test songs (mBR0, mPO1, mLO2, mMH3, mLH4, mKR2, mJS3, mJB5, mHO5, mWA0) are held out from training.
DDIM sampling is deterministic for a given seed and number of threads; the paper uses seeds 0, 1 and 2. Results are
written to `results/` in the repository root.
