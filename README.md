# RobotDance

Dance generator of the paper

> D. (Bilgin) Tükel, "From Human Dancers to Industrial Robot Arms: Learning Dance via Diffusion and a Beat-Locked
> Oscillator," *IEEE Access*, submitted, 2026. ORCID [0000-0001-5288-5996](https://orcid.org/0000-0001-5288-5996)

Give it a piece of music (or a video with sound) and it generates a dance for a six-axis industrial arm (Mitsubishi
RV-7FL) and shows the robot dancing to the music in your browser. A music-conditioned diffusion model, trained on the
AIST++ dances, gives the movement; a beat-locked oscillator (central pattern generator) adds the accents on the beat;
a speed- and acceleration-limited filter keeps every joint within its limits; optional rule-based layers add holds,
chorus repetition, motifs, figures, use of the stage and a final pose. Everything runs locally, on the CPU.

## Quick start (Windows)

1. Install Python 3.12 (https://www.python.org). The packages below include an ffmpeg build (`imageio-ffmpeg`).
2. Download this repository (green **Code** button → *Download ZIP*, or `git clone`) and, in its folder, run once:
   ```
   py -3.12 -m pip install -r requirements.txt
   ```
3. Double-click **`DansGenerator_baslat.cmd`**. The browser opens http://localhost:8770 ; choose a music or video file,
   press generate, then play. The interface is in Turkish or English.

On Linux or macOS: `python3 app.py`.

Each dance is saved in `results/<job>/`: the joint trajectory `dance_joints_30Hz.csv` (deg, 30 Hz), the TCP path
`dance_tcp_30Hz.csv` (mm, base frame) and a report. The trajectories respect the joint, speed and acceleration limits
of the RV-7FL used in the paper; they have **not** been run on a physical robot, and no robot controller program is
generated. Check any trajectory in the robot maker's simulator before using it on a real robot.

## Without the web interface (command line, Code Ocean)

```
python examples/make_test_music.py test_music_120bpm.wav      # synthetic test music, free of copyright
python examples/make_test_music.py hiphop.wav --style hiphop       # synthetic hip-hop
python examples/make_test_music.py ballet_waltz.wav --style ballet   # synthetic ballet waltz
python generate.py test_music_120bpm.wav --seed 0 --out results/test_s0          # add --stage: use the whole stage (J1)
python examples/render_video.py results/test_s0/dance.json test_music_120bpm.wav results/test_s0/dance.mp4
```

`./run` does these steps for a pop piece, a hip-hop piece (`--style hiphop`) and a ballet waltz (`--style ballet`;
the word "ballet" in the file name selects the ballet style of the generator) and writes everything to `../results` (or `$RESULTS_DIR`),
including a video `dance.mp4` of the simplified robot dancing to the music. It is the entry point of the Code Ocean capsule (PyTorch
starter environment with Python 3.12, plus `scipy`, `imageio-ffmpeg` and `matplotlib` from pip). The test music has a verse-chorus form, so the beat tracker, the section detection
and the chorus repetition can all be seen at work.

## The robot in the viewer

The repository draws a **simplified RV-7FL-like robot** made only from the link dimensions (`web/rv7fl_simple_mesh.js`,
made by `cad/make_simple_mesh.py`). It is not Mitsubishi's CAD data.

To see the real robot shape, download the RV-7FL 3-D CAD data (STEP) yourself from Mitsubishi Electric (FA product
site, or the RT ToolBox3 package: `3D CAD/F Series/rv-7fl_rev_B_step.zip`), unzip it into `cad/local/` and run

```
py -3.12 -m pip install cadquery-ocp
py -3.12 cad/make_cad_mesh.py
```

This builds `cad/local/rv7fl_mesh.js` on your computer, and the viewer uses it from then on. The CAD data and the
converted shapes are Mitsubishi's: they are ignored by git and must not be redistributed.

## Contents

| Path | Purpose |
|---|---|
| `DansGenerator_baslat.cmd`, `app.py`, `web/` | Launcher and local web interface (binds 127.0.0.1 only) |
| `generate.py` | Generates a dance for a music or video file (`python generate.py song.mp3 --seed 0`) |
| `checkpoints/dance_diffusion.pt` | Trained two-stream diffusion model of the paper (v5, 15 000 steps; weights and normalisation only) |
| `dg/` | Music features and beat tracker, diffusion model, robot kinematics and limit filter, choreographic layers |
| `run`, `examples/` | Command-line demo and Code Ocean entry point; synthetic test music; video of a dance |
| `cad/` | Simplified robot shapes; converter for your own Mitsubishi CAD download |
| `reproduce/` | Training and evaluation code of the paper (needs the AIST++ data; see `reproduce/README.md`) |

## Model and data licences

The model was trained on the 3-D keypoints of **AIST++** (CC BY 4.0) with music of the **AIST Dance Video Database**.
The model is provided for research and education only. No AIST++ data and no AIST music are included in this
repository. If you use the model or the code, please cite the paper above and:

- R. Li, S. Yang, D. A. Ross, and A. Kanazawa, "AI choreographer: Music conditioned 3D dance generation with AIST++,"
  in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 13401–13412.
- S. Tsuchida, S. Fukayama, M. Hamasaki, and M. Goto, "AIST Dance Video Database: Multi-genre, multi-dancer, and
  multi-camera database for dance information processing," in *Proc. 20th Int. Soc. Music Inf. Retrieval Conf.
  (ISMIR)*, 2019, pp. 501–510.

Use music that you have the right to use. Mitsubishi, MELFA and RV-7FL are names of Mitsubishi Electric Corporation;
this project is not affiliated with or endorsed by Mitsubishi Electric.

## Citation

```bibtex
@article{tukel_robotdance,
  author  = {Dilek (Bilgin) T{\"u}kel},
  title   = {From Human Dancers to Industrial Robot Arms: Learning Dance via Diffusion and a Beat-Locked Oscillator},
  journal = {IEEE Access},
  note    = {submitted},
  year    = {2026}
}
```

## License

Code: MIT (see `LICENSE`). The trained model: research and education use, with the attribution above.
