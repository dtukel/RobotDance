# RobotDance

Code for the paper **"AI-Based Choreography Generation for Industrial Robot Arms: Learning from Human Dancers with a
Diffusion Model and a Beat-Locked Oscillator"** (D. (Bilgin) Tükel, ORCID [0000-0001-5288-5996](https://orcid.org/0000-0001-5288-5996), submitted to IEEE
Access).

A music-conditioned diffusion model learns dance from the AIST++ database directly in the joint space of a six-axis
industrial arm (Mitsubishi RV-7FL). A beat-locked phase oscillator (central pattern generator) adds the accents on the
beat, a speed- and acceleration-limited tracker keeps every trajectory within the joint limits, and optional rule-based
layers from dance composition add holds, chorus repetition, motif development, a final pose and a ballet turn.
All results of the paper are in simulation.

## Contents

| Path | Purpose |
|---|---|
| `dg/retarget.py` | Teacher mapping: 17 COCO keypoints of the dancer → six robot joints (Section III) |
| `dg/audio.py` | 44 music features per frame, beat tracker, sections (Section IV-A) |
| `dg/model.py` | Two-stream diffusion transformer, 1.48 M parameters (Section IV-B) |
| `dg/robot.py` | RV-7FL kinematics, joint limits, limit filter (tracker of Proposition 1), floor check (Section V-C) |
| `dg/motif.py`, `dg/repeat.py` | Choreographic layers: motif development, final pose, turn; chorus repetition (Section V-D) |
| `dg/figures.py`, `dg/stage.py` | Choreographic layers: named dance figures; use of the whole stage (Section V-D) |
| `dg/laban.py` | Computable Laban descriptors (Section VI) |
| `dancesim/aist.py` | AIST++ / AIST Dance DB loaders |
| `build_dataset.py` | Retargets all AIST++ dances and extracts the music features → `cache/` |
| `train.py` | Trains the diffusion model → `checkpoints/` |
| `generate.py` | Generates a dance for any music or video file (CPG, limits, layers; standard or structure-aware sampling) |
| `app.py`, `web/` | Local web interface (http://localhost:8770) |
| `eval_paper.py`, `evaluate.py`, `eval_beat.py`, `end_check.py` | Table IV, Table VI, Figs. 4–6, Section VII-E |
| `laban_analysis.py`, `laban_model.py`, `eval_v4.py` | Table V (Laban analysis, single- vs two-stream model) |
| `pause_analysis.py`, `holds_where.py`, `eval_choreo.py` | Holds of the dancers, Table VII (choreographic layers) |
| `eval_v6_layers.py`, `eval_v6_extra.py`, `make_fig_v6.py` | Table VII column "Fig. + stage", Fig. 8 |
| `eval_structure.py` | Table VIII: musical structure, standard vs. structure-aware sampling vs. rule-based (Section VII-H) |
| `eval_v5.py`, `ablate_features.py` | Music dependence of the two-stream model, feature ablation |
| `chorus_test.py`, `holds_test.py`, `final_pose_test.py`, `motif_turn_test.py` | Checks of the individual layers |
| `make_paper_figs.py`, `make_fig_v6.py`, `paper/make_arch_fig.py` | Figures of the paper |

## Data (not included)

The repository contains code only. Download the data yourself and place it **next to** the repository folder:

```
<parent>/
  RobotDance/                      this repository
  data/
    aistpp/keypoints3d/*.pkl       AIST++ 3-D keypoints
    aistpp/ignore_list.txt         AIST++ ignore list
    aist_audio/mBR0.wav, ...       music of the AIST Dance Video Database, one WAV per music ID
```

or set the environment variable `DANS_DATA` to the `data` folder.

- AIST++ annotations: https://google.github.io/aistplusplus_dataset/ (CC BY 4.0).
- AIST Dance Video Database music: https://aistdancedb.ongaaccel.jp/ (obtain it from the provider; it is not
  redistributed here).

The Mitsubishi CAD shapes used for the robot drawings are not included; the web interface and Fig. 7 fall back to a
stick model (or skip the figure) without them. The trained model and generated trajectories are available from the
author on reasonable request.

## Usage

Python 3.12, CPU only (`pip install -r requirements.txt`; `ffmpeg` on the PATH for non-WAV files and videos).

```bash
python build_dataset.py --out dataset_v5.npz --beat-fc 4.0 --teacher5   # teacher retargeting + music features
python train.py --data dataset_v5.npz --streams 2              # 15 000 steps, about 2.4 h on four CPU threads
python generate.py song.mp3 --seed 0 --guidance 2              # results/song_s0/dance_joints_30Hz.csv, dance_tcp_30Hz.csv
python app.py                                                  # local web interface
python eval_paper.py --seeds 3                                 # numbers of Table IV
python eval_structure.py                                       # numbers of Table VIII
```

The ten AIST++ test songs (mBR0, mPO1, mLO2, mMH3, mLH4, mKR2, mJS3, mJB5, mHO5, mWA0) are held out from training.
Sampling is deterministic for a given seed and number of threads; the paper uses seeds 0, 1 and 2.

No robot controller program is generated; the joint trajectories (30 Hz) have not been executed on a physical robot.

## Citation

If you use this code, please cite the paper (citation details will be added after publication) and the AIST++ and
AIST Dance Video Database papers:

- R. Li, S. Yang, D. A. Ross, and A. Kanazawa, "AI choreographer: Music conditioned 3D dance generation with AIST++,"
  ICCV 2021.
- S. Tsuchida, S. Fukayama, M. Hamasaki, and M. Goto, "AIST Dance Video Database: Multi-genre, multi-dancer, and
  multi-camera database for dance information processing," ISMIR 2019.

## License

MIT (see `LICENSE`).
