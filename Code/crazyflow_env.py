#!/usr/bin/env python3
"""The P5 race course as a batched crazyflow simulation, with the windows moved per world.

    python Code/crazyflow_env.py                       # 8 worlds, viewer on world 0, flyby
    python Code/crazyflow_env.py --world 3 --cycle     # start at world 3, show each world in turn
    python Code/crazyflow_env.py --headless            # no window: layouts + perception check only
    python Code/crazyflow_env.py --snapshot shots      # one PNG per world, offscreen
    python Code/crazyflow_env.py --shift 0.3 --yaw 20  # race-day sized perturbations

WHAT THIS IS
------------
The ENVIRONMENT half of an RL setup: the scene, the randomisation, the reference
and the sensors. There is no RL step here (no action space, no reward, no
step()). That is the next stage, and every piece it needs is exposed:
`world_race(w)` / `course_spec(w)` for scoring, `render_depth(w)` for the
observation, `reference_paths(w)` for shaping or imitation, `reset(mask=...)`
for per-world resets, and `sim.contacts("drone:0")` for crashes.

WHERE THE COURSE COMES FROM
---------------------------
* `course_map.load_map()`: every leg in race order (gate_1..3, window, the run
  back, finish), exactly as `policy.py` reads it. The legs a world hands out are
  `course_map.Leg` / `RaceMap` objects, so policy code can consume them as is.
* `scene/gates.json`: the boards' real sizes. A racing window is a plate with
  a 0.47 m square hole whose bottom is `plate_bottom_above_floor_m` up, so the
  border round the hole is 0.22 m. The unknown window is a 1.01 x 1.51 m panel
  whose bottom is 0.25 m up, with an irregular hole and a few smaller decoy holes.

The boards are rebuilt from boxes (MuJoCo geoms). The splat is not used here:
crazyflow's splat camera needs splax and a CUDA GPU, so this env runs on any
machine. Depth comes from MJX ray casting against the same boxes.

HOW EACH WORLD IS DIFFERENT
---------------------------
Every board is a MuJoCo MOCAP body. The MJX model is shared by all worlds, but
mocap poses are per world, so each world gets its own layout without
rebuilding anything. Per world, each window is:
    * moved on the floor by up to `shift_m` (uniform in a disc),
    * raised or lowered by up to `dz_m`,
    * turned about the vertical by up to `yaw_deg`, so the angles BETWEEN
      windows change too (they are drawn independently),
    * optionally tilted by up to `tilt_deg`,
    * in a share `mirror_prob` of worlds, first mirrored across the x axis (y -> -y) on
      a coin flip of its own: 16 base courses, all flown in the same order.
The unknown window, by `unknown_hole`:
    "measured" (default)  the real panel, from Code/unknown_panel.json
            (tools/measure_panel.py, from the scene's ESDF): its outline, its
            irregular hole and its decoy holes, as boxes. The same shape the
            splat shows and Wrapper.py's ESDF collides with.
    "random"  its hole cannot change per world (the geometry is shared), so
            `hole_variants` panels with different random holes are built. Each
            world shows one of them and parks the others under the floor.
A layout is kept only
if it is flyable:
    * every opening sits inside the flight box,
    * the boards keep `min_gap_m` apart,
    * every run-in starts past the board before it,
    * there is room behind the unknown window to stop and turn round.

Perturbations reuse the policy's conventions (policy.py's P5_MAP_JITTER moves
the map the policy READS; this moves the world the drone FLIES in). The flight
box, run-in and exit lengths are policy.py's.

USING THE P5 STACK
------------------
* trajectory.py: `reference_paths()` threads a cubic Hermite spline (its
  `hermite`) through each world's pre-point / centre / exit of every leg, with
  the window normal as the tangent, as policy.py's `waypoints()` does. Its
  `Path.curvature()` sets the flyby's speed profile.
* perception.py: during the flyby, the drone looks at each window from about
  1.3 m out. `ApertureFinder.find()` runs on the MJX depth image with the
  TRAINING map as its prior, as on race day. The output is how far the window
  it found is from where this world really put it.

The flyby is not a controller under test. It is crazyflow's own state
(Mellinger) controller tracking the reference path, so you can watch each world
being flown.

CONVENTIONS
-----------
Scene metres = Vicon metres (vicon_transform.json is identity plus a scale), z up.
A board's body frame is x = the direction to fly through it, y = left, z = up.
Quaternions are xyzw in crazyflow states and wxyz in MuJoCo mocap.
The depth camera is the drone's onboard fpv_cam (the one crazyflow's splat
sensor renders from): fixed to the body, so its pose carries the drone's full
roll, pitch and yaw. Its intrinsics are perception.camera_matrix's (the
contract's field of view), not the XML's fovy. A pose you pass in instead
(render_depth(w, position, yaw)) is a level camera at that point, yaw only.
Depth is metres along the optical axis; no hit reads 4.0.
"""
from __future__ import annotations

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")       # crazyflow wants scipy's array API

import argparse
import json
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from crazyflow.control import Control
from crazyflow.sim import Sim
from crazyflow.sim.sim import sync_sim2mjx

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)                    # this repo is the starter pack: it has scene/
sys.path.insert(0, HERE)

from course_map import Leg, RaceMap, load_map              # noqa: E402  the race, leg by leg
from perception import ApertureFinder, camera_matrix       # noqa: E402  the P4 gap finder
from trajectory import Path, hermite                       # noqa: E402  the spline

# --------------------------------------------------------------------------- #
# Constants mirrored from policy.py (imported there with splat_hitl, which this
# file does not need). Keep them in step if policy.py changes.
# --------------------------------------------------------------------------- #
BOX_MIN = np.array([-0.50, -1.20, 0.10])        # the drone's flight box (geofence), m
BOX_MAX = np.array([5.25, 1.20, 1.80])
BOX_MARGIN_M = 0.30                             # waypoints stay this far inside it
D_PRE = {"racing": 0.55, "unknown": 0.70, "unknown_back": 0.45}
D_PRE_MIN = 0.40
PREV_CLEAR_M = 0.30
D_EXIT = {"racing": 0.35, "unknown": 0.60, "unknown_back": 0.35, "finish": 0.30}
D_EXIT_MIN = 0.20
D_PRE_BOX_MIN = 0.25
Z_MIN, Z_MAX = 0.25, 1.70

# the camera (policy_contract.json) and the depth convention of the P5 renderer
FOV_X_DEG = 60.656255852364644
EMPTY_DEPTH_M = 4.0
FAR_M = 4.0

# boards (scene/gates.json, scene/README.md)
PLATE_T = 0.02                                  # board thickness, m
PANEL_W, PANEL_H = 1.01, 1.51                   # the unknown window's panel
PANEL_BOTTOM_M = 0.25                           # its bottom above the floor
LEG_R = 0.015                                   # half-width of a stand's post
# the easiest course (PerturbConfig.spread 0): the windows in race order on one straight line
# along +x, square on and at one height. 0.6 m apart is the least _flyable() allows
LINE_START = np.array([0.75, 0.0, 1.0])         # the first opening's centre
LINE_STEP_M = 0.65                              # between one opening and the next
PARK = np.array([-30.0, 0.0, -5.0])             # where unused hole variants wait, below the floor

RACING_RGBA = "0.95 0.55 0.12 1"
PANEL_RGBA = "0.92 0.92 0.88 1"
STAND_RGBA = "0.25 0.25 0.25 1"


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class PerturbConfig:
    """How different the worlds are. All bounds are uniform and symmetric.

    The defaults are modest: about half of what policy.py's P5_MAP_JITTER test
    uses (0.3 m, 20 deg). Race day moves the windows by an unknown amount, so
    widen these as training goes on (a curriculum).
    """
    shift_m: float = 0.15           # horizontal move of each window, in a disc
    dz_m: float = 0.05              # vertical move
    yaw_deg: float = 10.0           # turn about the vertical, per window
    tilt_deg: float = 0.0           # roll/pitch of the board about its own axes
    spread: float = 1.0             # where the windows are before they are moved and turned: 1 the
                                    # training map, 0 one straight line, close together (LINE_START),
                                    # in between a blend of the two (the curriculum's difficulty)
    mirror_prob: float = 0.0        # share of worlds that are mirrored: in those, each window is, on a
                                    # coin flip, reflected across the x axis (y -> -y, facing too)
                                    # before it is moved and turned. The race order stays the same.
    unknown_hole: str = "measured"  # the unknown window: "measured" (the real panel) or "random"
    hole_variants: int = 4          # "random": unknown-window hole shapes built into the model
    decoys: Tuple[int, int] = (2, 4)    # decoy holes per panel (min, max)
    min_gap_m: float = 0.30         # horizontal clearance between boards
    turn_room_m: float = 0.45       # free space needed behind the unknown window
    start_jitter_m: float = 0.0     # drone start position jitter
    start_yaw_deg: float = 0.0      # drone start heading jitter
    max_tries: int = 500            # rejection-sampling budget per world


# --------------------------------------------------------------------------- #
# Small geometry helpers
# --------------------------------------------------------------------------- #
def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def board_frame(normal, up) -> np.ndarray:
    """Rotation whose columns are the board's x (normal), y (left), z (up) in the world."""
    x = _unit(normal)
    z = _unit(np.asarray(up, float) - np.dot(up, x) * x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


MIRROR_X = np.array([1.0, -1.0, 1.0])           # reflection across the x axis (the course's length)


def mirrored_pose(o, R):
    """A board's pose reflected across the x axis: its place and the way it faces. The
    board itself is turned, not reflected (R stays a rotation), so its holes keep their shape."""
    return o * MIRROR_X, board_frame(R[:, 0] * MIRROR_X, R[:, 2] * MIRROR_X)


def in_box(p, margin):
    p = np.asarray(p, float)
    return bool(np.all(p >= BOX_MIN + margin) and np.all(p <= BOX_MAX - margin))


def seg_dist_2d(a0, a1, b0, b1) -> float:
    """Shortest distance between two segments on the floor plane (xy)."""
    a0, a1, b0, b1 = (np.asarray(p, float)[:2] for p in (a0, a1, b0, b1))

    def pt_seg(p, s0, s1):
        d = s1 - s0
        t = np.clip(np.dot(p - s0, d) / max(np.dot(d, d), 1e-12), 0.0, 1.0)
        return np.linalg.norm(p - (s0 + t * d))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1, d2 = cross(b0, b1, a0), cross(b0, b1, a1)
    d3, d4 = cross(a0, a1, b0), cross(a0, a1, b1)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return 0.0                                          # they cross
    return float(min(pt_seg(a0, b0, b1), pt_seg(a1, b0, b1),
                     pt_seg(b0, a0, a1), pt_seg(b1, a0, a1)))


# --------------------------------------------------------------------------- #
# Board geometry, in the board's body frame
# --------------------------------------------------------------------------- #
@dataclass
class Board:
    """One mocap body's geometry.

    boxes            (centre, half_size) pairs in the body frame, the solid board
    stands           the same, for posts down to the floor
    opening_offset   body origin -> centre of the flyable opening, body frame
    opening_wh       that opening's width and height (largest rectangle we know fits)
    half_width       horizontal half extent of the board (for spacing checks)
    holes            unknown window only: the hole rectangles (y0, z0, y1, z1), for plots
                     (measured: each hole's bounding box)
    measured         the real panel (unknown_panel.json), not a made-up one
    """
    name: str
    kind: str
    boxes: List[Tuple[np.ndarray, np.ndarray]]
    stands: List[Tuple[np.ndarray, np.ndarray]]
    opening_offset: np.ndarray
    opening_wh: Tuple[float, float]
    half_width: float
    rgba: str
    holes: List[Tuple[float, float, float, float]] = field(default_factory=list)
    measured: bool = False


def racing_board(name, w, h, border, bottom_above_floor, slack) -> Board:
    """A plate with a w x h hole, border wide all round; body origin at the hole's centre."""
    t = PLATE_T / 2
    side_hz = h / 2 + border
    boxes = [
        (np.array([0.0, +(w / 2 + border / 2), 0.0]), np.array([t, border / 2, side_hz])),   # left
        (np.array([0.0, -(w / 2 + border / 2), 0.0]), np.array([t, border / 2, side_hz])),   # right
        (np.array([0.0, 0.0, +(h / 2 + border / 2)]), np.array([t, w / 2, border / 2])),     # top
        (np.array([0.0, 0.0, -(h / 2 + border / 2)]), np.array([t, w / 2, border / 2])),     # bottom
    ]
    # one post from the plate's bottom to (below) the floor, slack covers dz
    L = bottom_above_floor + slack
    stands = [(np.array([-(t + LEG_R), 0.0, -side_hz - L / 2]), np.array([LEG_R, LEG_R, L / 2]))]
    return Board(name, "racing", boxes, stands, np.zeros(3), (w, h), w / 2 + border, RACING_RGBA)


def _solid_boxes(W, H, holes):
    """The panel [-W/2, W/2] x [-H/2, H/2] minus the hole rectangles, as few boxes as
    a coordinate-compressed grid allows: cells between all hole edges, solid runs
    merged along each row, identical runs merged across rows. Returns (y0, z0, y1, z1)."""
    ys = sorted({-W / 2, W / 2, *[np.clip(v, -W / 2, W / 2) for h in holes for v in (h[0], h[2])]})
    zs = sorted({-H / 2, H / 2, *[np.clip(v, -H / 2, H / 2) for h in holes for v in (h[1], h[3])]})
    ys, zs = np.array(ys), np.array(zs)
    yc, zc = 0.5 * (ys[:-1] + ys[1:]), 0.5 * (zs[:-1] + zs[1:])
    solid = np.ones((len(zc), len(yc)), bool)
    for (y0, z0, y1, z1) in holes:
        solid &= ~((zc[:, None] > z0) & (zc[:, None] < z1) & (yc[None, :] > y0) & (yc[None, :] < y1))
    out, active = [], {}                                    # run (i0, i1) -> first row
    for j in range(len(zc) + 1):
        runs = set()
        if j < len(zc):
            i = 0
            while i < len(yc):
                if solid[j, i]:
                    k = i
                    while k + 1 < len(yc) and solid[j, k + 1]:
                        k += 1
                    runs.add((i, k))
                    i = k + 1
                else:
                    i += 1
        for r in list(active):
            if r not in runs:                               # the run ended at row j - 1
                j0 = active.pop(r)
                out.append((ys[r[0]], zs[j0], ys[r[1] + 1], zs[j]))
        for r in runs:
            active.setdefault(r, j)
    return out


PANEL_JSON = os.path.join(HERE, "unknown_panel.json")


def measured_board(name, spec, slack) -> Board:
    """The unknown window's real panel (tools/measure_panel.py). Body origin at the
    opening's centre (gates.json), so opening_offset is zero."""
    t = PLATE_T / 2
    boxes = [(np.array([0.0, (y0 + y1) / 2, (z0 + z1) / 2]),
              np.array([t, (y1 - y0) / 2, (z1 - z0) / 2])) for (y0, z0, y1, z1) in spec["boxes"]]
    py0, pz0, py1, _ = spec["panel"]
    L = float(spec["panel_bottom_above_floor_m"]) + slack   # two legs under the panel's ends
    stands = [(np.array([-(t + LEG_R), y, pz0 - L / 2]), np.array([LEG_R, LEG_R, L / 2]))
              for y in (py0 + 0.05, py1 - 0.05)]
    o = spec["opening"]
    return Board(name, "unknown", boxes, stands, np.zeros(3), (o["width_m"], o["height_m"]),
                 max(-py0, py1), PANEL_RGBA, [tuple(h["bbox"]) for h in spec["holes"]],
                 measured=True)


def _overlaps(a, b, gap=0.0):
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


def unknown_board(name, rng, core_centre_z, decoys, slack) -> Board:
    """The unknown window: a 1.01 x 1.51 m panel with one irregular flyable hole and a
    few decoys. Body origin at the panel's centre.

    The hole is a core rectangle (the opening we report: it certainly fits) with
    2-3 lobes stuck to its edges, so its outline is irregular and its largest
    inscribed circle need not sit at the core's centre. Decoys are squares of
    0.06-0.12 m: an inscribed radius under perception.MIN_RADIUS_M (0.10 m), so a
    correct gap finder must refuse them.
    """
    W, H = PANEL_W, PANEL_H
    m = 0.07                                                # solid rim kept round the panel edge
    # never tighter than the measured opening (0.54 x 0.35 m): crazyflow's collision
    # sphere is 0.086 m in radius, 2 cm above the centre, so a 0.33 m hole leaves ~6 cm
    w, h = rng.uniform(0.50, 0.62), rng.uniform(0.35, 0.45)
    cy = rng.uniform(-(W / 2 - m - w / 2), W / 2 - m - w / 2) * 0.5
    cz = float(np.clip(core_centre_z + rng.uniform(-0.12, 0.12), -H / 2 + m + h / 2, H / 2 - m - h / 2))
    core = (cy - w / 2, cz - h / 2, cy + w / 2, cz + h / 2)
    holes = [core]
    for _ in range(int(rng.integers(2, 4))):                # lobes, overlapping the core by 2 cm
        side = rng.integers(4)
        a, b = rng.uniform(0.08, 0.20), rng.uniform(0.05, 0.12)
        if side in (0, 1):                                  # top / bottom: a wide, b deep
            y0 = rng.uniform(core[0], core[2] - a)
            lobe = ((y0, core[3] - 0.02, y0 + a, core[3] + b) if side == 0 else
                    (y0, core[1] - b, y0 + a, core[1] + 0.02))
        else:                                               # left / right: b wide, a tall
            z0 = rng.uniform(core[1], core[3] - a)
            lobe = ((core[2] - 0.02, z0, core[2] + b, z0 + a) if side == 2 else
                    (core[0] - b, z0, core[0] + 0.02, z0 + a))
        lobe = (max(lobe[0], -W / 2 + m), max(lobe[1], -H / 2 + m),
                min(lobe[2], W / 2 - m), min(lobe[3], H / 2 - m))
        holes.append(lobe)
    n_dec = int(rng.integers(decoys[0], decoys[1] + 1))
    tries = 0
    while n_dec > 0 and tries < 200:                        # decoys well clear of everything
        tries += 1
        s = rng.uniform(0.06, 0.12)
        y0 = rng.uniform(-W / 2 + m, W / 2 - m - s)
        z0 = rng.uniform(-H / 2 + m, H / 2 - m - s)
        d = (y0, z0, y0 + s, z0 + s)
        if not any(_overlaps(d, o, gap=0.06) for o in holes):
            holes.append(d)
            n_dec -= 1
    t = PLATE_T / 2
    boxes = []
    for (y0, z0, y1, z1) in _solid_boxes(W, H, holes):
        boxes.append((np.array([0.0, (y0 + y1) / 2, (z0 + z1) / 2]),
                      np.array([t, (y1 - y0) / 2, (z1 - z0) / 2])))
    L = PANEL_BOTTOM_M + slack                              # two legs under the panel
    stands = [(np.array([-(t + LEG_R), s * (W / 2 - 0.1), -H / 2 - L / 2]),
               np.array([LEG_R, LEG_R, L / 2])) for s in (-1, 1)]
    return Board(name, "unknown", boxes, stands, np.array([0.0, cy, cz]), (w, h), W / 2,
                 PANEL_RGBA, holes)


# --------------------------------------------------------------------------- #
# Scene XML
# --------------------------------------------------------------------------- #
def _fmt(v):
    return " ".join("%.6g" % x for x in np.ravel(v))


def scene_xml(boards: Sequence[Board], floor_z: float, finish: Leg) -> str:
    """crazyflow's scene.xml (floor, light, sky) with the boards as mocap bodies, plus
    the flight box and the finish line as visual-only, ray-invisible geoms (group 2)."""
    root = ET.Element("mujoco", model="P5 course")
    ET.SubElement(root, "option", integrator="RK4", density="1.225", viscosity="1.8e-5",
                  timestep="0.002")
    ET.SubElement(root, "compiler", inertiafromgeom="false", autolimits="true")
    ET.SubElement(root, "statistic", center="2.4 0 0.8", extent="3.5")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", diffuse="0.6 0.6 0.6", ambient="0.5 0.5 0.5", specular="0 0 0")
    ET.SubElement(vis, "global", azimuth="-140", elevation="-30", offwidth="1920", offheight="1080")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.3 0.5 0.7",
                  rgb2="0 0 0", width="512", height="3072")
    ET.SubElement(asset, "texture", type="2d", name="groundplane", builtin="checker", mark="edge",
                  rgb1="0.2 0.3 0.4", rgb2="0.1 0.2 0.3", markrgb="0.8 0.8 0.8",
                  width="512", height="512")
    ET.SubElement(asset, "material", name="groundplane", texture="groundplane", texuniform="true",
                  texrepeat="2 2", reflectance="0.2")
    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", pos="2.4 0 4", dir="0 0 -1", directional="true")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="0 0 0.05", pos=_fmt([0, 0, floor_z]),
                  material="groundplane", group="0", contype="0", conaffinity="0")
    # (the floor still stops rays; it takes no part in contacts, so a contact means a board)

    # the flight box: 12 thin edges
    lo, hi = BOX_MIN.copy(), BOX_MAX.copy()
    corners = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    k = 0
    for i, a in enumerate(corners):
        for b in corners[i + 1:]:
            if np.sum(np.abs(a - b) > 1e-9) == 1:
                ET.SubElement(wb, "geom", name="flight_box:%d" % k, type="capsule",
                              fromto=_fmt(np.r_[a, b]), size="0.004", rgba="0.3 0.9 1 0.5",
                              group="2", contype="0", conaffinity="0")
                k += 1
    # the finish line, painted on the floor
    R = board_frame(finish.normal, [0, 0, 1])
    q = Rotation.from_matrix(R).as_quat()
    ET.SubElement(wb, "geom", name="finish_line", type="box",
                  pos=_fmt([finish.centre[0], finish.centre[1], floor_z + 0.002]),
                  quat=_fmt([q[3], q[0], q[1], q[2]]),
                  size=_fmt([0.02, finish.width_m / 2, 0.001]), rgba="0.1 0.9 0.2 1",
                  group="2", contype="0", conaffinity="0")

    for b in boards:
        body = ET.SubElement(wb, "body", name="board:%s" % b.name, mocap="true", pos=_fmt(PARK))
        for i, (c, hs) in enumerate(b.boxes):
            ET.SubElement(body, "geom", name="%s:plate:%d" % (b.name, i), type="box", pos=_fmt(c),
                          size=_fmt(hs), rgba=b.rgba, group="0", contype="1", conaffinity="1")
        for i, (c, hs) in enumerate(b.stands):
            ET.SubElement(body, "geom", name="%s:stand:%d" % (b.name, i), type="box", pos=_fmt(c),
                          size=_fmt(hs), rgba=STAND_RGBA, group="0", contype="1", conaffinity="1")
    return ET.tostring(root, encoding="unicode")


# --------------------------------------------------------------------------- #
# One world's layout
# --------------------------------------------------------------------------- #
@dataclass
class WorldLayout:
    """Where everything is in one world.

    poses     board name -> (origin (3,), rotation (3, 3)); unused variants parked
    variant   which unknown-window hole variant this world shows
    race      the race as flown in this world (course_map.RaceMap)
    start     drone start position and yaw
    """
    poses: Dict[str, Tuple[np.ndarray, np.ndarray]]
    variant: int
    race: RaceMap
    start: np.ndarray
    start_yaw: float
    deltas: Dict[str, Tuple[float, float, float]]   # name -> (shift m, dz m, yaw deg), for the log
    mirrored: frozenset = frozenset()               # the windows mirrored across the x axis
    # spread < 1: window name -> (opening centre, normal) before it was moved and turned, what
    # the racer's map says in this world (empty: the training map, mirrored windows mirrored)
    nominal: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# The environment
# --------------------------------------------------------------------------- #
class P5CourseEnv:
    """n_worlds copies of the P5 course in one crazyflow Sim, each laid out differently."""

    def __init__(self, n_worlds: int = 8, seed: int = 0, perturb: PerturbConfig = PerturbConfig(),
                 pack: str = PACK, device: str = "cpu", sim_freq: int = 500,
                 depth_width: int = 160, state_freq: int = 100, control: Control = Control.state,
                 **sim_kwargs):
        self.n_worlds = int(n_worlds)
        self.cfg = perturb
        if perturb.unknown_hole not in ("measured", "random"):
            raise ValueError("unknown_hole %r: measured or random" % perturb.unknown_hole)
        self.rng = np.random.default_rng(seed)
        self.pack = pack
        self.base = load_map(pack)                                  # the training map
        with open(os.path.join(pack, "scene", "gates.json")) as fh:
            self.gates_meta = {g["name"]: g for g in json.load(fh)["gates"]}
        self.front = [l for l in self.base.legs if not l.back and l.kind != "finish"]
        self.finish = next(l for l in self.base.legs if l.kind == "finish")
        self.floor_z = float(np.mean([l.centre[2] - self.gates_meta[l.name]["vicon"]["opening_centre_above_floor_m"]
                                      for l in self.front]))

        # --- the boards: racing plates, and the unknown window's hole variants -------------
        slack = perturb.dz_m + 0.05
        self.boards: Dict[str, Board] = {}
        self.train_pose: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for leg in self.front:
            meta = self.gates_meta[leg.name]["vicon"]
            R0 = board_frame(leg.normal, leg.up)
            if leg.kind == "racing":
                w, h = leg.width_m, leg.height_m
                border = meta["opening_centre_above_floor_m"] - h / 2 - meta["plate_bottom_above_floor_m"]
                self.boards[leg.name] = racing_board(leg.name, w, h, border,
                                                     meta["plate_bottom_above_floor_m"], slack)
                self.train_pose[leg.name] = (leg.centre.copy(), R0)
            elif perturb.unknown_hole == "measured":
                if not os.path.isfile(PANEL_JSON):
                    raise FileNotFoundError("no %s: run python tools/measure_panel.py, or use "
                                            "PerturbConfig(unknown_hole='random')" % PANEL_JSON)
                with open(PANEL_JSON) as fh:
                    spec = json.load(fh)
                self.unknown_name = leg.name
                self.variants = [measured_board("%s:measured" % leg.name, spec, slack)]
                self.boards[self.variants[0].name] = self.variants[0]
                self.train_pose[leg.name] = (leg.centre.copy(), R0)
            elif perturb.unknown_hole == "random":
                # the panel's centre is PANEL_H/2 above its bottom; the measured opening sits
                # core_z above that (laterally centred: gates.json does not say otherwise)
                panel_c_above = PANEL_BOTTOM_M + PANEL_H / 2
                core_z = meta["opening_centre_above_floor_m"] - panel_c_above
                self.unknown_name = leg.name
                self.variants = [unknown_board("%s:v%d" % (leg.name, k), self.rng, core_z,
                                               perturb.decoys, slack)
                                 for k in range(max(1, perturb.hole_variants))]
                for b in self.variants:
                    self.boards[b.name] = b
                self.train_pose[leg.name] = (leg.centre - R0 @ np.array([0.0, 0.0, core_z]), R0)

        # --- the Sim, built from a generated scene file ------------------------------------
        self._tmp = tempfile.TemporaryDirectory(prefix="p5_course_")
        xml_path = os.path.join(self._tmp.name, "p5_course.xml")
        with open(xml_path, "w") as fh:
            fh.write(scene_xml(list(self.boards.values()), self.floor_z, self.finish))
        from pathlib import Path as _P
        self.sim = Sim(n_worlds=self.n_worlds, n_drones=1, control=control,
                       freq=sim_freq, state_freq=state_freq, device=device,
                       xml_path=_P(xml_path), **sim_kwargs)
        # False: the boards are never moved in MJX (no rendering, no MJX contacts); the
        # layouts still hold where they are. RaceVecEnv(images="noise") turns it off.
        self.mjx_boards = True
        self.mocap_id = {n: int(self.sim.mj_model.body("board:%s" % n).mocapid[0]) for n in self.boards}
        self.layouts: List[Optional[WorldLayout]] = [None] * self.n_worlds

        # --- the depth camera ----------------------------------------------------------------
        self.depth_wh = (int(depth_width), int(round(depth_width * 2 / 3)))   # the contract's 3:2
        self.cam_id = int(mujoco.mj_name2id(self.sim.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "fpv_cam:0"))
        if self.cam_id < 0:
            raise RuntimeError("the drone model has no fpv_cam:0 camera")
        self._depth_fn, self._depth_cam_fn = self._build_depth_fn(*self.depth_wh)
        self._depth_all_fn = jax.jit(jax.vmap(self._depth_fn))      # every world at once, given poses
        self._depth_cam_all_fn = jax.jit(jax.vmap(self._depth_cam_fn))   # every world, onboard camera

    # ------------------------------------------------------------------ sampling
    def _nominal_pose(self, i: int, mirrored: bool):
        """Front leg i's board pose (origin, rotation) before the random move and turn:
        self.cfg.spread of the way from the straight line to the training map."""
        leg, s = self.front[i], self.cfg.spread
        o, R = self.train_pose[leg.name]
        if mirrored:
            o, R = mirrored_pose(o, R)
        if s >= 1.0:
            return o, R
        c = leg.centre * MIRROR_X if mirrored else leg.centre
        off = R.T @ (c - o)                                     # the opening's centre, board frame
        R_s = Slerp([0.0, 1.0], Rotation.from_matrix([np.eye(3), R]))(s).as_matrix()
        c_s = (1.0 - s) * (LINE_START + [i * LINE_STEP_M, 0.0, 0.0]) + s * c
        return c_s - R_s @ off, R_s

    def _sample_world(self) -> WorldLayout:
        """Rejection-sample one flyable layout. Falls back to the training layout."""
        c = self.cfg
        # drawn once, not per try: rejection must not favour the courses that fit easily
        mirrored = frozenset()
        if c.mirror_prob > 0 and self.rng.random() < c.mirror_prob:
            mirrored = frozenset(l.name for l in self.front if self.rng.random() < 0.5)
        for _ in range(c.max_tries):
            variant = int(self.rng.integers(len(self.variants)))
            poses, deltas, openings = {}, {}, []
            for i, leg in enumerate(self.front):
                o0, R0 = self._nominal_pose(i, leg.name in mirrored)
                yaw = math.radians(self.rng.uniform(-c.yaw_deg, c.yaw_deg))
                tilt = np.radians(self.rng.uniform(-c.tilt_deg, c.tilt_deg, 2)) if c.tilt_deg > 0 else (0.0, 0.0)
                R = rot_z(yaw) @ R0 @ Rotation.from_euler("xy", tilt).as_matrix()
                ang = self.rng.uniform(0, 2 * math.pi)
                r = c.shift_m * math.sqrt(self.rng.uniform())              # uniform in the disc
                dz = self.rng.uniform(-c.dz_m, c.dz_m)
                o = o0 + np.array([r * math.cos(ang), r * math.sin(ang), dz])
                board = (self.boards[leg.name] if leg.kind == "racing" else self.variants[variant])
                poses[leg.name] = (o, R)
                deltas[leg.name] = (r, dz, math.degrees(yaw))
                centre = o + R @ board.opening_offset
                openings.append((leg, board, o, R, centre))
            if self._flyable(openings):
                break
        else:
            print("warning: no flyable layout in %d tries; using the unmoved layout" % c.max_tries)
            variant, mirrored = 0, frozenset()
            poses = {l.name: tuple(x.copy() for x in self._nominal_pose(i, False))
                     for i, l in enumerate(self.front)}
            deltas = {n: (0.0, 0.0, 0.0) for n in poses}
            openings = [(l, self.boards.get(l.name, self.variants[0]), *poses[l.name],
                         poses[l.name][0] + poses[l.name][1] @ self.boards.get(l.name, self.variants[0]).opening_offset)
                        for l in self.front]
        # map board names to mocap bodies: the variant shown takes the unknown window's pose
        mocap_poses = {}
        for leg, board, o, R, _ in openings:
            mocap_poses[board.name] = (o, R)
        for b in self.variants:
            mocap_poses.setdefault(b.name, (PARK + np.array([3.0 * self.variants.index(b), 0, 0]), np.eye(3)))
        start = self.base.start.copy()
        if c.start_jitter_m > 0:
            start = start + self.rng.uniform(-c.start_jitter_m, c.start_jitter_m, 3) * np.array([1, 1, 0.5])
        start_yaw = self.base.start_yaw_rad + math.radians(self.rng.uniform(-c.start_yaw_deg, c.start_yaw_deg))
        race = self._race_from(openings, start, start_yaw)
        nominal = {}
        if c.spread < 1.0:
            for i, leg in enumerate(self.front):
                o0, R0 = self._nominal_pose(i, leg.name in mirrored)
                o1, R1 = self.train_pose[leg.name]
                nominal[leg.name] = (o0 + R0 @ (R1.T @ (leg.centre - o1)), R0[:, 0].copy())
        return WorldLayout(mocap_poses, variant, race, start, start_yaw, deltas, mirrored, nominal)

    def _flyable(self, openings) -> bool:
        """The checks a layout must pass; see the module docstring."""
        c = self.cfg
        segs = []
        for leg, board, o, R, centre in openings:
            n = R[:, 0]
            if not in_box(centre, BOX_MARGIN_M - 0.05):
                return False
            left = R[:, 1] * board.half_width
            a, b = o + left, o - left
            if not (in_box(np.r_[a[:2], 1.0], 0.05) and in_box(np.r_[b[:2], 1.0], 0.05)):
                return False
            if leg.kind == "unknown" and not in_box(centre + c.turn_room_m * n, 0.10):
                return False                                    # no room to stop and turn
            segs.append((a, b, centre, n))
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                if seg_dist_2d(segs[i][0], segs[i][1], segs[j][0], segs[j][1]) < c.min_gap_m:
                    return False
        for i in range(1, len(segs)):                           # each run-in starts past the last board
            _, _, cp, n_prev = segs[i - 1]
            _, _, ci, n_i = segs[i]
            if np.dot((ci - D_PRE_MIN * n_i) - cp, n_prev) < PREV_CLEAR_M - 0.1:
                return False
        return True

    def _race_from(self, openings, start, start_yaw) -> RaceMap:
        """The base race's legs, with each window's opening moved to this world's."""
        by_name = {leg.name: (centre, R, board) for leg, board, o, R, centre in openings}
        legs = []
        for base in self.base.legs:
            front = base.name[:-len("_back")] if base.back else base.name
            if base.kind == "finish" or front not in by_name:
                legs.append(base)
                continue
            centre, R, board = by_name[front]
            n = R[:, 0] if not base.back else -R[:, 0]
            legs.append(Leg(base.index, base.name, base.stage, base.kind, centre.copy(), n.copy(),
                            R[:, 2].copy(), float(board.opening_wh[0]), float(board.opening_wh[1])))
        return RaceMap(legs, start, float(start_yaw), self.base.scene)

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: Optional[int] = None, mask: Optional[np.ndarray] = None) -> None:
        """Draw new layouts (for the worlds in `mask`, default all), move the boards and put
        the drones at their starts, hovering."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.sim.seed(seed)
        mask = np.ones(self.n_worlds, bool) if mask is None else np.asarray(mask, bool)
        for w in np.flatnonzero(mask):
            self.layouts[w] = self._sample_world()
        self.sim.reset(mask=jnp.asarray(mask))
        if self.mjx_boards:
            self._write_mocap()
        self._place_drones(mask)

    def _write_mocap(self):
        pos = np.array(self.sim.mjx_data.mocap_pos)
        quat = np.array(self.sim.mjx_data.mocap_quat)
        for w, lay in enumerate(self.layouts):
            if lay is None:
                continue
            for name, (o, R) in lay.poses.items():
                q = Rotation.from_matrix(R).as_quat()                   # xyzw
                pos[w, self.mocap_id[name]] = o
                quat[w, self.mocap_id[name]] = (q[3], q[0], q[1], q[2])  # MuJoCo: wxyz
        self.sim.mjx_data = self.sim.mjx_data.replace(mocap_pos=jnp.asarray(pos),
                                                      mocap_quat=jnp.asarray(quat))
        self._mark_unsynced()

    def _place_drones(self, mask):
        st = self.sim.data.states
        pos, quat = np.array(st.pos), np.array(st.quat)
        vel, ang = np.array(st.vel), np.array(st.ang_vel)
        for w in np.flatnonzero(mask):
            lay = self.layouts[w]
            pos[w, 0] = lay.start
            quat[w, 0] = Rotation.from_euler("z", lay.start_yaw).as_quat()
            vel[w, 0] = 0.0                             # these worlds only: the rest are in flight
            ang[w, 0] = 0.0
        self.sim.data = self.sim.data.replace(states=st.replace(
            pos=jnp.asarray(pos), quat=jnp.asarray(quat), vel=jnp.asarray(vel), ang_vel=jnp.asarray(ang)))
        self._mark_unsynced()

    def place_drones(self, worlds, positions, yaws):
        """Put world worlds[i]'s drone at positions[i], level at yaws[i], at rest
        (e.g. a start partway along the course instead of the layout's start)."""
        st = self.sim.data.states
        pos, quat = np.array(st.pos), np.array(st.quat)
        vel, ang = np.array(st.vel), np.array(st.ang_vel)
        for w, p, y in zip(worlds, positions, yaws):
            pos[w, 0] = np.asarray(p, float)
            quat[w, 0] = Rotation.from_euler("z", float(y)).as_quat()
            vel[w, 0] = 0.0
            ang[w, 0] = 0.0
        self.sim.data = self.sim.data.replace(states=st.replace(
            pos=jnp.asarray(pos), quat=jnp.asarray(quat), vel=jnp.asarray(vel), ang_vel=jnp.asarray(ang)))
        self._mark_unsynced()

    def _mark_unsynced(self):
        self.sim.data = self.sim.data.replace(core=self.sim.data.core.replace(mjx_synced=False))

    def _sync(self):
        if not self.sim.data.core.mjx_synced:
            self.sim.data, self.sim.mjx_data = sync_sim2mjx(self.sim.data, self.sim.mjx_data,
                                                            self.sim.mjx_model)

    def close(self):
        self.sim.close()
        self._tmp.cleanup()

    # ------------------------------------------------------------------ what a world looks like
    def world_race(self, w: int) -> RaceMap:
        """World w's race, leg by leg, as course_map.RaceMap. Ground truth: use it to
        score and to shape rewards, never as a policy input on race day."""
        return self.layouts[w].race

    def course_spec(self, w: int) -> dict:
        """World w's race in course.json's format, for splat_hitl.gates.GateCourse scoring."""
        with open(os.path.join(self.pack, "scene", "course.json")) as fh:
            spec = json.load(fh)
        for g, leg in zip(spec["gates"], self.world_race(w).legs):
            g.update(centre=leg.centre.tolist(), normal=leg.normal.tolist(), up=leg.up.tolist(),
                     width_m=leg.width_m, height_m=leg.height_m)
        spec["scene"] = "%s_crazyflow_w%d" % (spec.get("scene", ""), w)
        return spec

    def drone_pose(self, w: int) -> Tuple[np.ndarray, float]:
        p = np.asarray(self.sim.data.states.pos[w, 0])
        yaw = float(Rotation.from_quat(np.asarray(self.sim.data.states.quat[w, 0])).as_euler("xyz")[2])
        return p, yaw

    # ------------------------------------------------------------------ reference (trajectory.py)
    def reference_paths(self, w: int) -> Tuple[Path, Path]:
        """(outbound, return): Hermite splines through each leg's pre-point, centre and exit,
        tangent along the window's normal there, as policy.py's waypoints() lays them out.
        They are split at the unknown window, where the drone stops and turns round."""
        race = self.world_race(w)
        outbound = [l for l in race.legs if not l.back and l.kind != "finish"]
        back = [l for l in race.legs if l.back or l.kind == "finish"]

        def kind(l):
            return "unknown_back" if (l.kind == "unknown" and l.back) else l.kind

        def fit(c, n, d, d_min):
            while d > d_min and not in_box(c + d * n, BOX_MARGIN_M):
                d -= 0.05
            return max(d, d_min)

        def leg_points(legs, prev):
            pts, tans = [], []
            for leg in legs:
                c, n = leg.centre, _unit(np.r_[leg.normal[:2], 0.0])
                if leg.kind == "finish":
                    D, dx = 0.4, D_EXIT["finish"]
                else:
                    D = D_PRE.get(kind(leg), 0.55)
                    same = prev is not None and prev.name.replace("_back", "") == leg.name.replace("_back", "")
                    if prev is not None and not same and prev.kind != "finish":
                        while D > D_PRE_MIN and np.dot((c - D * n) - prev.centre, prev.normal) < PREV_CLEAR_M:
                            D -= 0.05
                    dx = D_EXIT.get(kind(leg), 0.35)
                D = fit(c, -n, D, D_PRE_BOX_MIN)
                dx = fit(c, n, dx, D_EXIT_MIN)
                for d in (-D, 0.0, dx):
                    q = c + d * n
                    if d != 0.0:
                        q = np.clip(q, BOX_MIN + BOX_MARGIN_M, BOX_MAX - BOX_MARGIN_M)
                    if leg.kind == "finish":
                        q[2] = float(np.clip(race.start[2], 0.5, 1.3))
                    q[2] = float(np.clip(q[2], Z_MIN, Z_MAX))
                    pts.append(q)
                    tans.append(n)
                prev = leg
            return pts, tans

        p0 = race.start.copy()
        pts, tans = leg_points(outbound, None)
        out = Path(hermite([p0] + pts, [np.zeros(3)] + tans))
        turn = out.pts[-1]
        pts, tans = leg_points(back, outbound[-1])
        ret = Path(hermite([turn] + pts, [np.zeros(3)] + tans))
        return out, ret

    # ------------------------------------------------------------------ depth (perception input)
    def _build_depth_fn(self, W, H):
        """Two jitted depth renderers, by MJX ray casting, each -> (depth, cam_pos, cam_R):
            depth(d, pos, yaw)   a level camera at a pose you give (yaw only)
            depth_cam(d)         the drone's onboard fpv_cam, at its full attitude
        cam_R is camera -> world in the OpenCV basis (x right, y down, z forward), the
        one perception back-projects with.

        The pixel rays are perception.camera_matrix's, through pixel centres, so a
        detection back-projects exactly. mjx.ray returns the distance ALONG THE RAY;
        the P5 depth image is along the optical axis, hence the division by |ray|.
        Groups 0-1 only: the boards and the floor, not the drone or the overlays.
        """
        K = camera_matrix(W, H, FOV_X_DEG)
        v, u = np.mgrid[0:H, 0:W].astype(float)
        r = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
        norm = np.linalg.norm(r, axis=-1)
        rays = jnp.asarray((r / norm[..., None]).reshape(-1, 3))
        inv = jnp.asarray(1.0 / norm.reshape(-1))
        model = self.sim.mjx_model
        group = (1, 1, 0, 0, 0, 0)
        cam = self.cam_id
        # MuJoCo cameras look along -z with +y up; OpenCV's look along +z with +y down
        # (the same column flip as crazyflow.sim.sensors.splat.viewmats)
        flip = jnp.array([1.0, -1.0, -1.0])

        def cast(d, pos, Rcw):
            dirs = rays @ Rcw.T
            dist, _ = jax.vmap(lambda v_: mjx.ray(model, d, pos, v_, geomgroup=group))(dirs)
            z = jnp.where(dist < 0, EMPTY_DEPTH_M, dist * inv)
            return jnp.minimum(z, FAR_M).reshape(H, W), pos, Rcw

        @jax.jit
        def depth(d, pos, yaw):
            c, s = jnp.cos(yaw), jnp.sin(yaw)
            fwd = jnp.array([c, s, 0.0])
            left = jnp.array([-s, c, 0.0])
            Rcw = jnp.stack([-left, jnp.array([0.0, 0.0, -1.0]), fwd], axis=1)   # cam -> world
            return cast(d, pos, Rcw)

        @jax.jit
        def depth_cam(d):
            # one world's d.cam_xmat / cam_xpos: (n_cams, 3, 3) / (n_cams, 3)
            return cast(d, d.cam_xpos[cam], d.cam_xmat[cam] * flip)

        @jax.jit
        def depth_rot(d, pos, Rcw):
            return cast(d, pos, Rcw)

        self._depth_rot_all_fn = jax.jit(jax.vmap(depth_rot))      # every world, given poses
        return depth, depth_cam

    def render_depth_all(self, positions=None, yaws=None, return_pose=False, rotations=None):
        """Every world's depth image at once, (n_worlds, H, W).

        No pose given: from each drone's onboard camera, roll, pitch and yaw
        included. Given positions and/or yaws (the rest from the drones): a level
        camera there. Given positions and rotations (n, 3, 3), camera -> world in
        the OpenCV basis: that camera. With return_pose, also the camera positions
        (n, 3) and camera -> world rotations (n, 3, 3) to hand to ApertureFinder.find().
        """
        self._sync()
        if rotations is not None:
            if positions is None:
                positions = np.asarray(self.sim.data.states.pos[:, 0])
            out = self._depth_rot_all_fn(self.sim.mjx_data, jnp.asarray(positions, jnp.float32),
                                         jnp.asarray(rotations, jnp.float32))
        elif positions is None and yaws is None:
            out = self._depth_cam_all_fn(self.sim.mjx_data)
        else:
            st = self.sim.data.states
            if positions is None:
                positions = np.asarray(st.pos[:, 0])
            if yaws is None:
                yaws = Rotation.from_quat(np.asarray(st.quat[:, 0])).as_euler("xyz")[:, 2]
            out = self._depth_all_fn(self.sim.mjx_data, jnp.asarray(positions, jnp.float32),
                                     jnp.asarray(yaws, jnp.float32))
        depth, pos, R = (np.asarray(x) for x in out)
        return (depth, pos, R) if return_pose else depth

    def render_depth(self, w: int, position=None, yaw=None, return_pose=False):
        """World w's depth image (H, W): from the drone's onboard camera, or from a
        level camera at a pose you give. return_pose as in render_depth_all."""
        self._sync()
        d = jax.tree.map(lambda x: x[w], self.sim.mjx_data)
        if position is None and yaw is None:
            out = self._depth_cam_fn(d)
        else:
            p, y = self.drone_pose(w)
            p = p if position is None else np.asarray(position, float)
            y = y if yaw is None else float(yaw)
            out = self._depth_fn(d, jnp.asarray(p, jnp.float32), jnp.float32(y))
        depth, pos, R = (np.asarray(x) for x in out)
        return (depth, pos, R) if return_pose else depth

    # ------------------------------------------------------------------ summary
    def describe(self, w: int) -> str:
        lay = self.layouts[w]
        lines = ["world %d (unknown-window hole variant %d)" % (w, lay.variant)]
        for leg in self.front:
            r, dz, yd = lay.deltas[leg.name]
            nl = lay.race.legs[leg.index]
            lines.append("  %-7s moved %.2f m, dz %+.2f m, turned %+5.1f deg -> centre (%.2f, %.2f, %.2f), "
                         "heading %+6.1f deg" % (leg.name, r, dz, yd, *nl.centre, math.degrees(nl.heading_rad)))
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Visualisation: the reference flown by crazyflow's state controller
# --------------------------------------------------------------------------- #
def speed_profile(path: Path, v_max, a_lat=1.0, a_acc=0.8, a_dec=0.8) -> np.ndarray:
    """Speed allowed at each sample of `path`: the bend limit sqrt(a_lat / kappa) with
    braking ahead of each bend (trajectory.Path.speed_limit's rule, over the whole
    path), from rest at the start and to rest at the end."""
    s = path.cum
    v = np.full(len(s), float(v_max))
    sm, k = path.curvature()
    if len(sm):
        lim = np.sqrt(a_lat / np.maximum(k, 1e-6))                   # each bend's own limit
        for i, si in enumerate(s):
            ahead = sm >= si
            if ahead.any():
                v[i] = min(v[i], float(np.min(np.sqrt(lim[ahead] ** 2 + 2 * a_dec * (sm[ahead] - si)))))
    v = np.minimum(v, np.sqrt(2 * a_dec * np.maximum(s[-1] - s, 0.0)))   # stop at the end
    for i in range(1, len(s)):                                       # accelerate from rest
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_acc * (s[i] - s[i - 1])))
    return np.maximum(v, 0.05)


LOOK_BEYOND = 1.0              # policy.py: yaw at a point this far past the next window


@dataclass
class _Flight:
    paths: Tuple[Path, Path]
    vprof: Tuple[np.ndarray, np.ndarray]
    phase: int = 0              # 0 hover, 1 outbound, 2 turn, 3 return, 4 done
    s: float = 0.0
    t_phase: float = 0.0
    yaw: float = 0.0
    leg: int = 0                # index of the next leg to cross
    checked: set = field(default_factory=set)
    found: list = field(default_factory=list)
    contacts: list = field(default_factory=list)   # (t, geom name) of first touches


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def flyby(env: P5CourseEnv, view_world: int = 0, speed: float = 0.8, render: bool = True,
          perception: bool = True, fps: int = 30, verbose: bool = True) -> Dict[int, dict]:
    """Every world flies its own reference at once; world `view_world` is drawn.

    Returns per world: whether it finished, whether it touched a board, and the
    perception errors (m) at each window it looked at.
    """
    sim = env.sim
    n = env.n_worlds
    cf = sim.control_freq
    dt = 1.0 / cf
    flights = []
    for w in range(n):
        paths = env.reference_paths(w)
        flights.append(_Flight(paths, tuple(speed_profile(p, speed) for p in paths),
                               yaw=env.layouts[w].start_yaw))
    finder = ApertureFinder(seed=0) if perception else None
    errors = {w: [] for w in range(n)}
    hover_s, turn_rate = 1.0, 1.2
    k = 0
    while not all(f.phase == 4 for f in flights):
        cmd = np.zeros((n, 1, 16))
        for w, f in enumerate(flights):
            f.t_phase += dt
            pos, vel = None, np.zeros(3)
            race = env.world_race(w)
            p_now, _ = env.drone_pose(w)
            while f.leg < len(race.legs) and race.legs[f.leg].along(p_now) > 0.0:
                f.leg += 1                                           # crossed it: next leg
            nxt = race.legs[f.leg] if f.leg < len(race.legs) else None
            if f.phase == 0:                                         # settle at the start
                pos = env.layouts[w].start
                if f.t_phase >= hover_s:
                    f.phase, f.t_phase = 1, 0.0
            elif f.phase in (1, 3):                                  # follow a path
                path, vp = (f.paths[0], f.vprof[0]) if f.phase == 1 else (f.paths[1], f.vprof[1])
                v = float(np.interp(f.s, path.cum, vp))
                f.s = min(f.s + v * dt, path.length)
                pos = path.at(f.s)
                tan = path.at(min(f.s + 0.05, path.length)) - path.at(max(f.s - 0.05, 0.0))
                tan = _unit(tan)
                vel = tan * v
                # look as policy.py does: at a point LOOK_BEYOND past the next window
                # (at the window from afar, square with it close in)
                look = None
                if nxt is not None:
                    look = nxt.centre + LOOK_BEYOND * nxt.normal - pos
                elif np.linalg.norm(tan[:2]) > 0.3:
                    look = tan
                if look is not None and np.linalg.norm(look[:2]) > 0.2:
                    want = math.atan2(look[1], look[0])
                    f.yaw += float(np.clip(_wrap(want - f.yaw), -1.5 * dt, 1.5 * dt))
                if f.s >= path.length - 1e-6:
                    f.phase, f.t_phase, f.s = (2 if f.phase == 1 else 4), 0.0, 0.0
            elif f.phase == 2:                                       # stop behind the window, turn round
                pos = f.paths[0].pts[-1]
                want = math.atan2(*(-env.world_race(w).legs[env.front[-1].index].normal[[1, 0]]))
                err = _wrap(want - f.yaw)
                f.yaw += float(np.clip(err, -turn_rate * dt, turn_rate * dt))
                if abs(err) < 0.05:
                    f.phase, f.t_phase = 3, 0.0
            else:
                pos = f.paths[1].pts[-1]
            cmd[w, 0, :3] = pos
            cmd[w, 0, 3:6] = vel
            cmd[w, 0, 9:13] = Rotation.from_euler("z", f.yaw).as_quat()
        sim.state_control(cmd)
        sim.step(sim.freq // cf)
        env._mark_unsynced()

        if perception and k % max(1, cf // 15) == 0:                 # look at 15 Hz
            for w, f in enumerate(flights):
                if f.phase not in (1, 3):
                    continue
                p, yaw = env.drone_pose(w)
                race = env.world_race(w)
                i = f.leg
                if i >= len(race.legs) or i in f.checked or race.legs[i].kind == "finish":
                    continue
                leg, base = race.legs[i], env.base.legs[i]
                a = leg.along(p)
                to_c = leg.centre - p
                in_view = abs(_wrap(math.atan2(to_c[1], to_c[0]) - yaw)) < math.radians(20)
                # clear of the board just flown (it would fill the view), and 0.8-1.6 m out
                clear = i == 0 or race.legs[i - 1].along(p) > 0.3 or \
                    race.legs[i - 1].name.replace("_back", "") == leg.name.replace("_back", "")
                if not (-1.6 < a < -0.8 and in_view and clear):
                    continue
                f.checked.add(i)
                depth, cam_p, cam_R = env.render_depth(w, return_pose=True)
                # the prior is the TRAINING map (flipped on the run back), as on race day; a mirrored window's is mirrored
                m = MIRROR_X if leg.name.replace("_back", "") in env.layouts[w].mirrored else np.ones(3)
                det = finder.find(depth, p, yaw, base.centre * m, base.normal * m, rgb=None,
                                  dark_is_hole=False, cam_R=cam_R, cam_pos=cam_p)
                talk = verbose and (w == view_world or not render)
                if det is None:
                    errors[w].append((leg.name, None))
                    if talk:
                        print("  w%d %-12s perception: nothing found" % (w, leg.name))
                else:
                    e = float(np.linalg.norm(det["centre"] - leg.centre))
                    errors[w].append((leg.name, e))
                    f.found.append(det["centre"])
                    if talk:
                        print("  w%d %-12s perception: found it %.3f m from the truth "
                              "(hole radius %.2f m, %.2f m away)"
                              % (w, leg.name, e, det["radius_m"], det["range_m"]))
        if k % max(1, cf // 15) == 0:                                # touches, by geom
            env._sync()
            hit = np.asarray(sim.contacts("drone:0"))
            g1 = np.asarray(sim.mjx_data._impl.contact.geom1)
            g2 = np.asarray(sim.mjx_data._impl.contact.geom2)
            for w in np.flatnonzero(hit.any(axis=-1)):
                names = {sim.mj_model.geom(int(g)).name for j in np.flatnonzero(hit[w])
                         for g in (g1[w, j], g2[w, j])}
                names = sorted(x for x in names if x and (":plate:" in x or ":stand:" in x))
                seen = {nm for _, nm in flights[w].contacts}
                for nm in names:
                    if nm not in seen:
                        flights[w].contacts.append((round(k * dt, 2), nm))
        if render and k % max(1, cf // fps) == 0:
            draw(env, view_world, flights[view_world])
        k += 1
    return {w: {"touched": flights[w].contacts, "perception": errors[w]} for w in range(n)}


def _add_markers(viewer, env: P5CourseEnv, w: int, flight: Optional[_Flight], paths: bool = True):
    """Overlays (drawn only, never seen by the depth camera): the reference path,
    outbound blue and return orange (unless paths is False), and the openings
    perception found, magenta."""
    out, ret = (env.reference_paths(w) if flight is None else flight.paths) if paths else (None, None)
    for path, rgba in ((out, (0.2, 0.5, 1.0, 0.9)), (ret, (1.0, 0.55, 0.1, 0.9))) if paths else ():
        for s in np.arange(0.0, path.length, 0.07):
            viewer.add_marker(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=path.at(s),
                              size=np.full(3, 0.008), rgba=np.array(rgba))
    for leg in env.world_race(w).legs:                              # true opening centres, green
        if leg.kind != "finish":
            viewer.add_marker(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=leg.centre,
                              size=np.full(3, 0.02), rgba=np.array([0.1, 0.9, 0.2, 1.0]))
    if flight is not None:
        for c in flight.found:
            viewer.add_marker(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=np.asarray(c),
                              size=np.full(3, 0.025), rgba=np.array([1.0, 0.1, 0.9, 1.0]))


CAM = {"lookat": np.array([2.3, 0.0, 0.7]), "distance": 5.5, "azimuth": -30.0, "elevation": -28.0}


def draw(env: P5CourseEnv, w: int, flight: Optional[_Flight] = None, mode: str = "human",
         width: int = 1280, height: int = 720, markers: Optional[list] = None,
         lookat=None, distance: Optional[float] = None, paths: bool = True,
         time_s: Optional[float] = None, text: Optional[dict] = None):
    """Render world w (the viewer is created on the first call; overlays from the second).
    markers: extra overlays, each a dict of add_marker() arguments (type, pos, size, mat, rgba).
    lookat, distance: move the camera (e.g. to follow the drone); CAM's angles are kept.
    paths: draw the reference path.
    time_s: the run's time. sim.render() copies poses but not the clock, so without it
    the viewer's "Step" stays at 0. text: {label: value} shown top right."""
    sim = env.sim
    env._sync()
    if time_s is not None:
        sim.mj_data.time = float(time_s)
    if sim.viewer is not None:
        viewer = sim.viewer._get_viewer(mode)
        if lookat is not None:
            viewer.cam.lookat[:] = lookat
        if distance is not None:
            viewer.cam.distance = distance
        _add_markers(viewer, env, w, flight, paths)
        for m in markers or ():
            viewer.add_marker(**m)
        env._last_markers = list(viewer._markers)       # for redraw(): a render clears them
        _set_text(viewer, text)
    return sim.render(mode=mode, world=w, cam_config=CAM, width=width, height=height)


def _set_text(viewer, text: Optional[dict]):
    viewer._overlays.clear()                    # the offscreen viewer never clears them itself
    for label, value in (text or {}).items():
        viewer.add_overlay(mujoco.mjtGridPos.mjGRID_TOPRIGHT, label, value)


def redraw(env: P5CourseEnv, mode: str = "human", text: Optional[dict] = None):
    """Render the scene of the last draw() again, with new text: the poses draw() copied,
    not the simulation's current ones (a world that ended is already on a new layout).
    None if nothing has been drawn."""
    if env.sim.viewer is None:
        return None
    viewer = env.sim.viewer._get_viewer(mode)
    viewer._markers[:] = getattr(env, "_last_markers", [])
    _set_text(viewer, text)
    return env.sim.viewer.render(mode)


def snapshots(env: P5CourseEnv, out_dir: str, width=1280, height=720):
    """One offscreen PNG per world, with the overlays, plus that world's depth image."""
    import imageio.v2 as imageio
    os.makedirs(out_dir, exist_ok=True)
    draw(env, 0, mode="rgb_array", width=width, height=height)     # create the viewer
    for w in range(env.n_worlds):
        img = draw(env, w, mode="rgb_array", width=width, height=height)
        imageio.imwrite(os.path.join(out_dir, "world_%02d.png" % w), np.asarray(img))
        d = env.render_depth(w, position=env.layouts[w].start, yaw=env.layouts[w].start_yaw)
        imageio.imwrite(os.path.join(out_dir, "world_%02d_depth.png" % w),
                        (255 * (1 - np.clip(d / FAR_M, 0, 1))).astype(np.uint8))
    print("wrote %d worlds to %s" % (env.n_worlds, out_dir))


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", type=int, default=8, help="parallel worlds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--world", type=int, default=0, help="the world the viewer shows")
    ap.add_argument("--cycle", action="store_true", help="show every world in turn, re-drawing layouts each lap")
    ap.add_argument("--shift", type=float, default=PerturbConfig.shift_m, help="window move, m")
    ap.add_argument("--dz", type=float, default=PerturbConfig.dz_m, help="window height change, m")
    ap.add_argument("--yaw", type=float, default=PerturbConfig.yaw_deg, help="window turn, deg")
    ap.add_argument("--tilt", type=float, default=PerturbConfig.tilt_deg, help="window tilt, deg")
    ap.add_argument("--mirror_prob", type=float, default=PerturbConfig.mirror_prob,
                    help="share of worlds whose windows are mirrored across the x axis")
    ap.add_argument("--hole", choices=("measured", "random"), default=PerturbConfig.unknown_hole,
                    help="the unknown window: the real panel, or random hole variants")
    ap.add_argument("--variants", type=int, default=PerturbConfig.hole_variants,
                    help="unknown-window hole shapes")
    ap.add_argument("--speed", type=float, default=0.8, help="flyby cruise speed, m/s")
    ap.add_argument("--no-flyby", action="store_true", help="just show the layout, drone hovering")
    ap.add_argument("--no-perception", action="store_true", help="skip the ApertureFinder check")
    ap.add_argument("--headless", action="store_true", help="no viewer window")
    ap.add_argument("--snapshot", default=None, metavar="DIR", help="write one PNG per world and exit")
    a = ap.parse_args(argv)

    cfg = PerturbConfig(shift_m=a.shift, dz_m=a.dz, yaw_deg=a.yaw, tilt_deg=a.tilt,
                        mirror_prob=a.mirror_prob,
                        hole_variants=a.variants, unknown_hole=a.hole)
    env = P5CourseEnv(n_worlds=a.worlds, seed=a.seed, perturb=cfg)
    env.reset(seed=a.seed)
    print("crazyflow P5 course: %d worlds, %d boards, %d hole variants, depth %dx%d"
          % (env.n_worlds, len(env.boards), len(env.variants), *env.depth_wh))
    for w in range(env.n_worlds):
        print(env.describe(w))
    try:
        if a.snapshot:
            snapshots(env, a.snapshot)
            return 0
        w = a.world % env.n_worlds
        while True:
            if a.no_flyby:
                if a.headless:
                    return 0
                while True:                                          # hover, until the window is closed
                    cmd = np.zeros((env.n_worlds, 1, 16))
                    for i, lay in enumerate(env.layouts):
                        cmd[i, 0, :3] = lay.start
                        cmd[i, 0, 9:13] = Rotation.from_euler("z", lay.start_yaw).as_quat()
                    env.sim.state_control(cmd)
                    env.sim.step(env.sim.freq // env.sim.control_freq)
                    env._mark_unsynced()
                    draw(env, w)
            print("\nflyby, viewing world %d" % w)
            res = flyby(env, view_world=w, speed=a.speed, render=not a.headless,
                        perception=not a.no_perception)
            for i, r in res.items():
                errs = [e for _, e in r["perception"] if e is not None]
                miss = sum(e is None for _, e in r["perception"])
                touched = ", ".join("%s at %.1f s" % (nm, t) for t, nm in r["touched"][:3])
                print("  world %d: %s, perception %d/%d found, mean error %s"
                      % (i, ("touched " + touched) if touched else "clean",
                         len(errs), len(r["perception"]),
                         "%.3f m" % np.mean(errs) if errs else "-") + ("" if not miss else ", %d missed" % miss))
            if not a.cycle:
                break
            w = (w + 1) % env.n_worlds
            env.reset()
            print(env.describe(w))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
