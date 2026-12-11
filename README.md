# P5: The Final Race (Group 3)

Two policies share one perception and estimation stack:

* **`policy:FinalRacer`** (the default): classical, built from our Projects
  2b–4: the training map as a prior, a depth-based opening detector (our P4
  gap finder, now fed the metric depth P5 gives us), a fused estimate per
  window, and a smooth path through every window that the drone follows
  without stopping (spline and speed-profile ideas from the public
  RBE595_Hands_On_Aerial_Robotics repo's `Group3_p5`, a previous year's
  group).
* **`policy:RLRacer`**: the same perception and estimates, with a PPO network
  (`train_racer.py`) choosing the velocity and yaw rate instead of the path
  follower. See [Reinforcement learning](#reinforcement-learning-rlracer).

FinalRacer, in our simulator runs (CPU renders of the training splat, the
official collision map, the drone's geofence), scores 100/100:

| drone model | time |
|---|---|
| the real drone (lab, `crazyfly_g3`, before the predictor) | 18.3 s |
| the real drone's measured response (`SYSID_RESULTS.md`), camera tilting with the drone as in the lab | 11.1 s |
| same, every window moved in the map by up to 0.4 m and 25° | 11.3 s |
| same, flown with the wrong `--yaw-sign` (the policy finds and flips it) | 10.9 s |
| follows commands exactly (as the course's Wrapper sim does) | 10.7 s |
| same, windows moved / a 0.25 s velocity lag | 10.5 s / 10.3 s |

At 1.5 m/s (the runtime's cap) the 13 m course takes 9–10 s at the least, so
what is left is in the turns: the place for RL.

On the real drone, start with `P5_SPEED_SCALE=0.6` and step up.

## Submission tree

```
p5_Group3/
├── Code/
│   ├── Wrapper.py            the file to run: the starter's, default --policy set to policy:FinalRacer
│   ├── policy.py             FinalRacer: the starter's policy_template.py with the TODOs filled;
│   │                         RLRacer: FinalRacer with the PPO network for the motion
│   ├── perception.py         ApertureFinder: the depth gap finder (our P4 one, rebuilt on depth)
│   ├── control.py            our P2b position PID and P3 yaw controller (unchanged from P4)
│   ├── trajectory.py         smooth path through the windows + speed profile
│   ├── imgops.py             image helpers for perception (OpenCV / scipy / numpy)
│   ├── check_perception.py   runs perception on render_views.py output (testing)
│   ├── course_map.py         the starter's, unchanged: the training map
│   ├── fpv.py                the starter's, unchanged: the FPV recorder
│   ├── policy_template.py    re-exports policy.py, so starter commands naming it still work
│   ├── perception_debug.py   perception debugging views (testing)
│   │   (RL: RLRacer and its training)
│   ├── race_obs.py           the network's observation and action, and RacerNet (numpy inference)
│   ├── rl_race_env.py        the training environment (vectorised race, rewards)
│   ├── train_racer.py        PPO training and --eval
│   ├── crazyflow_env.py      drone dynamics for training
│   ├── hover_dynamics.py     velocity-response model used in training
│   ├── splat_worlds.py, splat_view.py, unknown_panel.json   training worlds and renders
│   ├── *.sbatch              Turing jobs: training, evaluation, sim runs
│   └── weights/racer.npz     the trained network (tools/export_racer.py), needed by RLRacer only
├── Report.pdf
├── FPVVideo.mp4
├── RunVideo.mp4
└── README.md
```

All paths are relative. No data, scene or starter files beyond the three the
code imports (`Wrapper.py`, `course_map.py`, `fpv.py`); the only weights are
RLRacer's `weights/racer.npz`.

## Run it

Keep the starter pack next to this folder, named `p5_starter`:

```
~/rbe595/
├── p5_starter/        the starter pack (scene/, tools/, p5_contract.json)
└── p5_Group3/         this folder
```

(Or point to it from anywhere: `--pack PATH` or `export P5_PACK=PATH`.)

**Simulator:** `Code/Wrapper.py`. From this folder:

```bash
python3 Code/Wrapper.py --worker-port 7790          # lab PC, render server running
python3 Code/Wrapper.py --worker-python PYTHON      # a GPU on this machine (Turing)
python3 Code/Wrapper.py --cpu                       # anywhere, slow (seconds per frame)
python3 Code/Wrapper.py --cpu --scene PATH/TO/race_day_scene     # another scene
```

Every argument has a default. `--scene` defaults to the starter's training
scene; the policy always reads the *training* map (`course_map.py`) and never
the scene it is flown in. Output: `run.json`, `run.png`, `fpv/<run>/`.

**Drone:** `tools/fly.py` from the starter flies class **`policy:FinalRacer`**.
From this folder, in the lab container, with the render server running:

```bash
PYTHONPATH=Code:$PYTHONPATH python3 ../p5_starter/tools/fly.py \
  --topic       /vicon/<object>/<object> \
  --contract    ../p5_starter/p5_contract.json \
  --transform   ../p5_starter/scene/vicon_transform.json \
  --gates       ../p5_starter/scene/course.json \
  --esdf        ../p5_starter/scene/a5_train_esdf.npy \
  --clearance-m 0.05 \
  --worker-port 7790 \
  --policy      policy:FinalRacer \
  --hold-altitude-m 0.7 \
  --yaw-sign    -1 \
  --log         run.json \
  --dry-run
```

then the same without `--dry-run`. **`--yaw-sign -1`**: our Crazyflies turn
the opposite way with the default +1 (`SYSID_RESULTS.md`), which swings the
camera away from the windows. The policy also checks this itself: if the drone
turns opposite to its commands it flips them and prints `YAW SIGN: ...` (then
use the other `--yaw-sign` next run). `policy_template:FinalRacer` is the same
class. `policy:HoverHere` is the hover check.

Options, by environment variable so the commands above do not change:

| variable | default | what |
|---|---|---|
| `P5_SPEED_SCALE` | `1.0` | multiplies every speed (and the acceleration limits, down to half). Use `0.5` for the first real flights. |
| `P5_MAP_JITTER` | off | `"0.3,20,1"`: move every window *in the map the policy reads* by up to 0.3 m and turn it up to 20°, seed 1. The windows in the scene stay put, so this tests that the policy flies to what it sees, not to the map. |
| `P5_PACK` | `../../p5_starter` from `Code/` | the starter pack (where the training map is read from). |

The camera resolution is the contract's (`tools/make_contract.py`, default
320 × 213). Perception subsamples to about 160 px wide, so any width works.

## Check perception alone

```bash
cd ../p5_starter && python3 tools/render_views.py --cpu --out ../p5_Group3/views && cd -
python3 Code/check_perception.py --views views
```

prints, for the start and 1 m before every leg (front and back), how far the
found opening is from the training map's, and writes `views/check_NN.png`
(RGB | depth | detection).

## How the code is arranged

`policy.py` is the starter's `policy_template.py` with its TODOs filled; the
starter's text, helpers and comments are kept as they were, and everything we
added is marked "ours". Where each TODO went:

| starter TODO | what we put there |
|---|---|
| `__init__`: LOAD YOUR NETWORKS | no networks: builds the `ApertureFinder` (`perception.py`) |
| `detect_window()`: YOUR P3 DETECTOR | the same depth gap finder, for the racing windows, front and back |
| `find_gap()`: YOUR P4 GAP FINDER | the depth gap finder: the hole with the largest inscribed circle |
| `locate()`: WHERE IS IT | checks each detection against our estimate of the leg and folds it in |
| `velocity_to()`: YOUR P2B CONTROLLER | our P2b PID (`control.py`), used to hover in place |
| `act()`: THE RACE | the state machine and the path following (below) |

The modes are the starter's names: `search` (window not yet seen) →
`approach` (seen, estimate locked) → `through` (estimate frozen, committed) →
next leg; `turn` behind the unknown window; `finish`; `done`. `align` is part
of the path: its last straight, square-on stretch before each window.

### Perception (`perception.py`)

One detector for all nine legs, steps numbered as in the code:

1–2. Back-project the depth image (subsampled to ~160 px wide) to world
   points using the drone's pose (camera model and conventions as in the
   starter's helpers). The camera rolls and pitches with the drone, but the
   runtime reports only the yaw, so `policy.TiltEstimate` estimates the roll and
   pitch. A hover controller tilts its thrust along the acceleration it makes,
   so the estimate comes from the last measured acceleration and the last two
   velocity errors commanded. On randomized HoverPlant drones its error is
   3.5° median and 6.9° p90; assuming a level camera gives 14.4° and 20.9°.
   Without it, a 10° nose-down pitch puts a gate 0.85 m ahead about 13 cm too
   high. Training renders the tilted camera too (`rl_race_env`).
3. Keep points near the expected window (a box around the prior along its
   normal, sideways and in height; tighter once locked), above the floor.
4. RANSAC a near-vertical plane (|n_z| < 0.3), refit by SVD: the board.
   Board pixels = plane inliers.
5. Hull = the filled convex hull of the board pixels.
6. Holes = pixels inside the hull more than 0.20 m **behind** the plane, or
   empty (no depth), or very dark. (The splat fills some openings with black
   floaters at the board's depth, mostly seen from behind; the boards are not
   black, so dark pixels inside the hull are treated as opening.)
7. Distance transform of the holes.
8. Each hole's largest inscribed circle in metres; the hole with the biggest
   circle wins, and anything under 0.10 m is rejected. This is P4's rule: fly
   the gap the drone fits through, not the decoys.
9. The circle centre (or the hole's centroid when they agree, i.e. a square
   opening), intersected with the plane, is the opening centre; the plane
   normal, flipped to point along the flight, is the direction to fly.

It needs no texture, so it works on the printed fronts and on the white backs
our P3 network never saw. On renders of the training scene from 48 poses
(0.7–1.6 m, up to 0.25 m sideways, up to 12° of yaw, every window, front and
back) the found centre was within 5.4 cm of the map's in every case where the
window was in view (44 of 48); where the view was blocked it returned nothing
rather than a wrong answer. It takes about 5–15 ms per frame.

### Estimation (`policy.py`: `estimate()`, `locate()`)

* **Priors.** Outbound windows start from the training map. On the run back,
  each window starts from the pose *we measured* on the way out (the windows
  do not move during a run), and detections from behind may move it by at
  most 0.12 m.
* **Fusion.** A detection is kept if its normal is within 40° of the estimate
  and its centre within 0.55 m (first detection) or 0.25 m (locked) of it.
  If the image frame cuts the hole, perception says which image axes it still
  trusts (`_clip_trust`: a cut axis never; the other only if the visible hole
  is a rectangle whose centroid a further crop does not move), and only those
  are used. The map is replaced only when two detections agree (centres
  within 0.08 m + 0.04 m per metre of range, normals within 10°), by their
  average. After that, a running average with weight max(0.25, 1/(n+1)).
  Once there are 3 whole-hole (unclipped) detections, the estimate is their
  median (the last 12): the unknown window's inscribed circle jumps about as
  the view changes, and a running average followed the jumps. Locked after 2 detections, frozen 0.30 m before the opening.

### Motion (`policy.py`: `follow_leg()`, `trajectory.py`)

* **Path.** Every tick, a cubic Hermite spline from the drone (starting
  tangent = its current velocity, so rebuilding the path never kinks it)
  through: the exit point of the window just flown (until we are past it),
  the next window's pre-point, its centre and its exit, with the window's
  normal as the tangent at all three, so the drone crosses square on. The
  pre-point is 0.55 m before a racing window (0.70 m for the unknown window),
  pulled in to as little as 0.40 m so that it stays 0.30 m past the board just
  flown through (the course zig-zags).
* **Speed.** Pure pursuit on the path (the command points at a point 0.2–0.55 m
  ahead along it), at min(cruise 1.5 m/s, also near a window, 0.8 m/s
  while the next window has not been seen, the bend limit √(a_lat/κ) with
  a_lat = 3 m/s², and braking limits so every bend and stop ahead can still
  be made), never above the runtime's 1.5 m/s envelope (commands are capped
  at 1.45 m/s). An S-curve profile: the acceleration chases the speed error, is
  capped at 3 m/s², and may itself change by at most 20 m/s³ (jerk limit).
* **Delay predictor.** The real drone follows a velocity command 0.2 s late
  and then with a 0.15 s lag (0.6 s in height), and reaches 0.886 of it
  (`SYSID_RESULTS.md`). `predict()` runs that model over the commands already
  sent, and every motion decision (path, speed, guard, fence) is made for the
  predicted position and velocity, not the measured one (a Smith predictor);
  horizontal commands are divided by 0.886. `choose_model()` checks every
  frame which model, this one or "exactly as commanded" (the Wrapper sim),
  predicted the measured velocity better, and uses that one. Without the
  predictor the drone overshot every zig-zag and wobbled into each window.
* **Board guard.** Near a window, if the drone is outside the opening's tube
  (opening radius from the detections minus 0.10 m drone radius), its speed
  towards the board falls to zero 0.15 m before the board's plane; just past a
  board it is pushed to 0.30 m clear before it may turn back across it. This
  is what lets the drone fly fast at the windows.
  Yaw acceleration is capped at 5 rad/s².
* **Run-in.** Once past the pre-point, a cross-track term (1.2 /s, capped at
  0.3 m/s) pulls the drone onto the window's axis, and the speed drops (to as
  little as 35%) while it is more than 4 cm off it, so it crosses centred.
* **Yaw.** Looks at a point 1 m beyond the next window: towards the window
  from afar, square with it close in. Once the current window's estimate is
  frozen, it already turns towards the next one. The about-turn after the
  unknown window ends as soon as the drone has slowed (the run back uses the
  windows measured on the way out). Within the runtime's cap (1.5 rad/s).
* **Flight box.** The drone's own geofence lands it if it leaves
  x −0.50…5.25 m, y −1.20…1.20 m, z 0…1.80 m (Vicon frame). Every waypoint is
  kept 0.30 m inside that box (behind the unknown window the stop point moves
  from 0.60 m to about 0.32 m past it), and a fence on every command cuts the
  speed towards any face in proportion to the distance left, stopping the
  drone 0.12 m inside it. The height target the runtime builds from our
  vertical speed is kept between 0.22 and 1.68 m. In tests with a drone up to
  0.6 s slower to respond than commanded, and the unknown window 0.30 m
  further back, it never came closer than 9 cm to the box.
* **Camera tilt.** The lab renders the camera at the drone's real attitude,
  and the drone tilts 15–25° when it accelerates hard. The state has no roll
  or pitch, so `tilt_pose()` estimates them from the measured acceleration
  (thrust along acceleration + gravity) and perception back-projects with
  that camera pose (`ApertureFinder.camera_pose`).
* **search fallback.** If a window is still not seen at its pre-point, the
  drone stops there and sweeps the yaw for up to 6 s in all (the time adds
  up if it drifts in and out of the stop point), then flies on the prior.
  For the unknown window it stops 1.10 m out instead, where its irregular
  hole fits in the image whole (cut by the frame, perception rejects it).
* **turn.** Behind the unknown window it brakes 0.6 m past it, turns round,
  and carries on once slow (it turns on the way back).
* **finish.** The line is fixed relative to the start: no perception needed.

Ideas taken from `Group3_p5` in the public RBE595_Hands_On_Aerial_Robotics repo: a spline through the
waypoints instead of point-to-point moves, and trapezoidal speed profiles
with an acceleration cap tracked with velocity feedforward. We make both
receding-horizon because our waypoints move as perception refines them, and
add a jerk limit (S-curve instead of trapezoid).

## Reinforcement learning (`RLRacer`)

```bash
python3 Code/Wrapper.py --policy policy:RLRacer       # needs Code/weights/racer.npz
```

Every frame, in the order `rl_race_env.RaceVecEnv` trains it in:

1. leg bookkeeping (`race_obs.advance_legs`): next leg past the estimated
   plane, frozen 0.30 m before the opening, mode set;
2. perception and `locate()`, exactly as FinalRacer;
3. the observation (`race_obs.build_obs`: the estimates in body frame, the
   last 0.5 s of actions and motion), the network's mean action, scaled to
   m/s and rad/s;
4. FinalRacer's flight-box fence on the velocity (a safety layer the network
   never had in training).

The finish leg is flown by FinalRacer's scripted path (`last_leg_command`):
training ends at the last board, so the network never saw it. If the last
window is flown past its side, it goes back and flies it again (twice at
most). Weights: train on Turing (`train_racer.py`, `*.sbatch`), then
`python tools/export_racer.py runs/<run>/best.pkl`; or set `P5_RL_WEIGHTS`.
`SYSID_RESULTS.md` has the real drone's measured velocity response, for the
training dynamics.

### Rules

The policy reads `obs`, `state.position_m`, `state.yaw_rad`, `state.t_s` and
the training map through `course_map.py`. It never reads `state.gate_index`,
`gate_distance_m`, `gate_bearing_rad` or any file of the scene being flown.

## References

* Our Projects 2b (PID position loop), 3 (yaw controller, mode-based state
  machine) and 4 (plane fit, holes behind the plane inside the hull, largest
  gap by inscribed circle).
* A. M. Andrew, "Another efficient algorithm for convex hulls in two
  dimensions," 1979 (monotone chain, numpy fallback in `imgops.py`).
* `Group3_p5` (a previous year's group), RBE595_Hands_On_Aerial_Robotics
  public repository: B-spline trajectory through waypoints, trapezoidal velocity
  profiles. Ideas adapted, no code copied.
* OpenCV (`connectedComponents`, `distanceTransform`, `convexHull`), when installed.
