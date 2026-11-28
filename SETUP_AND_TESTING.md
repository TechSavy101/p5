# Setup, testing, and what's left (not part of the submission)

Everything here follows the starter's `install.md` and the race page; nothing
extra is required.

## 1. Folders

```
~/rbe595/
├── splat_hitl/        git clone -b dev https://github.com/pearwpi/splat_hitl.git
├── p5_starter/        the starter zip (YourDirectoryID_p5), RENAMED to p5_starter
└── p5_GroupN/         this zip's p5_GroupN folder (put your group number in the name)
```

The code finds the starter pack at `../../p5_starter` from `Code/`. If you keep
it elsewhere: `export P5_PACK=/path/to/starter` (or `--pack` for `Wrapper.py`).

## 2. Python environment (once)

From the starter's `install.md`:

```bash
conda create -n aerial_robotics python=3.10
conda activate aerial_robotics
cd ~/rbe595
pip install -e splat_hitl
pip install matplotlib                 # run.png
pip install opencv-python-headless     # optional: perception is faster with it (numpy-only also works)
cd p5_starter
python3 tools/make_contract.py         # writes p5_contract.json, 320 x 213
python3 tools/check_setup.py --code ../p5_GroupN/Code
```

`check_setup.py` should end with "9. your policy runs one frame ... ok".

## 3. VS Code

1. Install the **Python** extension (Microsoft).
2. *File → Open Folder…* → `~/rbe595` (the parent, so both folders are visible).
3. *Ctrl/Cmd+Shift+P → Python: Select Interpreter* → `aerial_robotics`.
4. Copy `vscode/launch.json` from this zip into `~/rbe595/.vscode/launch.json`.
   The *Run and Debug* panel then has: check setup, check perception,
   Wrapper (CPU, quick), Wrapper (CPU, moved windows), Wrapper (GPU worker).
   You can set breakpoints in `policy.py` / `perception.py` and step through `act()`.

## 4. Test ladder (cheapest first)

| step | command (from `~/rbe595/p5_GroupN`) | time | what to look for |
|---|---|---|---|
| a | `python3 ../p5_starter/tools/check_setup.py --pack ../p5_starter --code Code` | seconds | all 9 steps ok |
| b | `cd ../p5_starter && python3 tools/render_views.py --cpu --out ../p5_GroupN/views && cd -` then `python3 Code/check_perception.py --views views` | ~1 min | every view found, errors ≲ 5 cm; look at `views/check_*.png` |
| c | quick CPU race at low resolution: `python3 ../p5_starter/tools/make_contract.py --width 160 --out ../p5_starter/p5_contract_160.json` once, then `python3 Code/Wrapper.py --cpu --contract ../p5_starter/p5_contract_160.json` | 20–60 min on a laptop | `points : 100 / 100`, no `collision` |
| d | same with moved windows: `P5_MAP_JITTER="0.3,20,1" python3 Code/Wrapper.py --cpu --contract ../p5_starter/p5_contract_160.json` (try a few seeds) | same | still 100, no collision |
| e | full resolution on a GPU: Turing (`--worker-python $(which python)`, see install.md) or the lab PC (`--worker-port 7790`) | ~1 min | 100 points; `your policy : ... ms worst` well under 66 ms minus rendering |

Use the 320-wide `p5_contract.json` for the real flight and the final sim run;
the 160 one is only to make CPU runs bearable.

## 5. In the lab (with a TA)

1. Hover dry run, then hover (`--policy policy:HoverHere`): the command
   `check_setup.py` prints.
2. Race dry run: README's `fly.py` command with `--dry-run`.
3. First real flight slow: `P5_SPEED_SCALE=0.5 PYTHONPATH=Code:$PYTHONPATH python3 ../p5_starter/tools/fly.py ...`
4. Raise to `0.75`, then `1.0`, as the runs stay clean. In simulation `1.2`
   still flies clean and saves ~2 s; only try it on the drone if the 1.0
   flights track the path well (look at run.png).
5. The lab container needs nothing extra: perception falls back to numpy if
   OpenCV is missing (about 15 ms per frame, still inside the 66 ms budget).

## 6. What to send back to me if something goes wrong

* the console output of the run (copy/paste or a `.txt`),
* `run.json` and `run.png`,
* a few `fpv/<run>/frame_*.png` around the failure (the third panel shows the
  detection; the coloured strip on top is the mode),
* for real flights: the `--log` json and the RunVideo clip if you have it.

## 7. Still to do for the submission (the race page, section 8)

* `FPVVideo.mp4`: `ffmpeg -framerate 15 -i fpv/<run>/frame_%05d.png -pix_fmt yuv420p FPVVideo.mp4`
  (RGB | depth | detection side by side, as required). Use the 320-wide contract or higher.
* `RunVideo.mp4`: the real flight, at least 1080p30.
* `Report.pdf`: IEEE LaTeX template from the course's Draft folder. Sections:
  perception (the 7 steps in README), estimate fusion and priors, state
  machine, control, simulation results (points, time, the moved-window runs),
  real-flight results and problems. No RL, so no system-ID section is needed.
* Fill in the group number: folder and zip `p5_GroupN` → e.g. `p5_Group3`.
* Zip only `p5_GroupN/` (Code, README.md, Report.pdf, the two videos).
  Do not include the starter, the scene, `views/`, `fpv/`, `run.json`.
