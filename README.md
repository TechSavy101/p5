# P5 starter pack

The race page is the specification.

```
p5_starter/
├── install.md              set up first
├── scene/                  the training course, a5_train: the map for the race
│   └── course.json         the race as scored: the windows, the run back, the finish line
├── Code/                   yours: copy into your own folder and edit
│   ├── Wrapper.py          flies your policy through the race in the simulator (the file we run)
│   ├── policy_template.py  the race, one leg at a time: fill in the TODOs
│   ├── course_map.py       the training map: every leg in race order, and where it stood
│   └── fpv.py              records what the camera saw, for FPVVideo.mp4
└── tools/                  ours: use them, do not submit them
    ├── check_setup.py      checks your setup
    ├── make_contract.py    writes p5_contract.json: your camera and action
    ├── make_course.py      writes a scene's course.json
    ├── fly.py              ros_node with 3-minute runs: fly with this
    ├── render_views.py     renders the camera's view at poses you pick
    ├── cpu_renderer.py     renders the splat without a GPU, slowly
    └── splat_cpu.py        the maths behind it
```

## Steps

Keep this folder next to your own (`~/rbe595/p5_starter`, `~/rbe595/p5_Group1`).
In this folder:

```bash
python3 tools/make_contract.py    # 1. write p5_contract.json; --width sets the resolution
python3 tools/check_setup.py      # 2. check the setup
```

Copy `Code/` into your folder, bring in your P3 detector, your P4 gap finder
and your P2b controller, fill in the TODOs, and in your folder fly the race in
the simulator with one of:

```bash
python3 Code/Wrapper.py --worker-port 7790        # 3. on the lab PC, with the render server running
python3 Code/Wrapper.py --worker-python PYTHON    #    on your own GPU (Turing: install.md)
python3 Code/Wrapper.py --cpu                     #    anywhere, at seconds per frame
```

It prints the stages you completed, your points and your time, and writes
`run.json`, `run.png` and `fpv/<run>/`.

To fly, in the lab container, with the render server running: first the hover
dry run `check_setup.py` prints, then this from your folder, then again without
`--dry-run` (full procedure: the course site's Deployment page):

```bash
PYTHONPATH=Code:$PYTHONPATH python3 ../p5_starter/tools/fly.py \
  --topic       /vicon/<object>/<object> \
  --contract    ../p5_starter/p5_contract.json \
  --transform   ../p5_starter/scene/vicon_transform.json \
  --gates       ../p5_starter/scene/course.json \
  --esdf        ../p5_starter/scene/a5_train_esdf.npy \
  --clearance-m 0.05 \
  --worker-port 7790 \
  --policy      policy_template:FinalRacer \
  --hold-altitude-m 0.7 \
  --log         run.json \
  --dry-run
```

`fly.py` is `ros_node` with one change: a run ends after 3 minutes
(`--max-duration-s`, default 180) instead of 2. Every other flag is
`ros_node`'s.

## Notes

- **The race.** `scene/course.json` lists every leg in order: `gate_1`,
  `gate_2`, `gate_3` (stage 1), `window` (stage 2), then the run back (stage 3):
  `window_back`, `gate_3_back`, `gate_2_back`, `gate_1_back`, and the `finish`
  line, 0.25 m in front of the start and 1.5 m wide. A leg counts when the
  drone's centre crosses its opening in its direction, and only the next leg
  can count. `Wrapper.py` prints the points as the race page counts them.
- **The map.** `course_map.load_map()` gives you every leg and where it stood
  in this training scene, and your flight code may use it. On race day the
  windows are moved and turned and the unknown window's hole can change, so
  where each window is must come from your perception. Do not read the
  race-day scene's files, or the gate fields of `state`: `Wrapper.py` hands
  your policy a state without them, and `--gates` is only there to score the
  run.
- **The run back.** From behind, the windows are white boards with a few
  squares and sticky notes on them: your P3 detector has never seen that side.
  There is more than a metre of free space behind the unknown window to stop
  and turn round in.
- **Training data.** Anything you like, including renders of this training
  scene (`Wrapper.py`, `render_views.py`, the FPV frames). The race-day scene
  is a different capture, of the moved windows.
- **Frames.** `state.position_m` is in scene metres. Our scenes are stored in
  the Vicon frame: origin at the L tape, x down the course, z up from the
  floor. Your velocity goes out in the body frame.
- **Timing.** The loop runs at 15 Hz. On the lab PC, rendering and `act()`
  share each 66 ms frame; `Wrapper.py` prints how long `act()` took.
- **FPV video.** Each run leaves `fpv/<run>/frame_*.png`, also after `fly.py`.
  Make the video with
  `ffmpeg -framerate 15 -i fpv/<run>/frame_%05d.png -pix_fmt yuv420p FPVVideo.mp4`.
