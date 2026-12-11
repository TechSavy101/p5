#!/usr/bin/env python3
"""Your P5 policy: the whole race, one leg at a time. Fill in the TODOs.

    python3 Code/Wrapper.py                                    # in the simulator
    tools/fly.py ... --policy policy_template:FinalRacer        # on the drone

act(obs, state) is called 15 times a second with

    obs.rgb          (H, W, 3) float32 in [0, 1]
    obs.depth_m      (H, W) float32, metres along the camera axis. Far walls
                     read more than 4 m; pixels where the splat has nothing
                     read 4.0
    state.t_s        seconds since the run started
    state.position_m, state.velocity_ms
                     scene metres and m/s (our scenes are stored in Vicon metres)
    state.yaw_rad    heading, counter-clockwise from +x

and returns Action("velocity", "body_flu", [vx, vy, vz], yaw_rate_rad_s=w):
m/s in the body frame (x forward, y left, z up) and a counter-clockwise yaw
rate in rad/s. The camera sits at the drone's centre, looks along body +x and
turns with it.

self.race is the training map (course_map.py): every leg of the race in order,
with where it stood in the training scene. Use it as a prior. On race day the
windows are moved and turned, so where they are must come from obs. Do not
read the race-day scene's files, or state.gate_index, state.gate_distance_m or
state.gate_bearing_rad.

Our approach (this file is the starter's policy_template.py with the TODOs
filled, saved as policy.py as the submission tree asks; policy_template.py
re-exports it, so both names fly the same class):

    python3 Code/Wrapper.py                                    # simulator (default policy:FinalRacer)
    tools/fly.py ... --policy policy:FinalRacer                # on the drone
    python3 Code/Wrapper.py --policy policy:RLRacer            # the RL version (class RLRacer,
                                                               # needs Code/weights/racer.npz)

  perception   One detector for every leg (perception.py, ApertureFinder): our
               P4 gap finder rebuilt on the metric depth P5 gives us. Depth ->
               world points near where we expect the window -> RANSAC board
               plane -> holes behind the plane inside the board's hull -> the
               hole with the largest inscribed circle. It works on the printed
               fronts, the unknown window and the white backs alike, so
               detect_window() and find_gap() both call it. No networks.
  locate       Folds each detection into one estimate per leg (centre, normal,
               how many detections): gated against the estimate, averaged,
               frozen 0.30 m before the opening. Outbound legs start from the
               training map; on the run back each window starts from what we
               measured on the way out (windows do not move during a run).
  motion       A smooth path (trajectory.py: cubic Hermite spline) from the
               drone through the window's pre-point, centre and exit, rebuilt
               every tick, followed by pure pursuit with a speed profile
               (cruise / bend / braking limits, acceleration and jerk caps).
               Spline + speed-profile idea from Group3_p5 (public course repo).
  board guard  A barrier on every command near the window just flown and the one
               ahead: off the opening's axis the drone may not reach the board
               (board_guard()). This is what lets it fly at the 1.5 m/s envelope.
  flight box   The drone's geofence (x -0.50..5.25, y -1.20..1.20, z 0..1.80 m)
               lands it if it leaves. Waypoints are kept 0.30 m inside it, and
               fence() cuts every command's speed towards a face it is close to.
  modes        search (window not yet seen; stop and sweep the yaw if still
               blind at its pre-point, 1.10 m out for the unknown window) -> approach (seen) -> through (frozen,
               committed) -> next leg; turn behind the unknown window; finish;
               done. The same mode names as the TODO list in act().
  control      Our P2b position PID (control.py) holds position when hovering;
               our P3 yaw controller turns the camera.

Environment variables (so the commands above do not change):
  P5_SPEED_SCALE=0.5     every speed x 0.5: the first real flights
  P5_MAP_JITTER=0.3,20,1 move every window in the map we read by up to 0.3 m
                         and 20 deg (seed 1): tests that we fly to what we see
"""
import math
import os

import numpy as np

from splat_hitl.commands import Action
from splat_hitl.policy import Policy

from course_map import load_map
from fpv import FpvRecorder

# ours
from control import PositionController, YawController   # P2b position PID, P3 yaw controller
from perception import ApertureFinder                    # the depth gap finder (P4, rebuilt)
from trajectory import SpeedShaper, build_path           # smooth path + speed profile

HERE = os.path.dirname(os.path.abspath(__file__))
FOV_X_DEG = 60.656255852364644         # fixed: the drone camera's field of view

# --- ours ------------------------------------------------------------------------
# speeds. P5_SPEED_SCALE=0.5 halves every speed: fly the real drone slowly
# first, then raise it as the runs stay clean (the race page, section 7.2, tip 10)
SPEED = float(os.environ.get("P5_SPEED_SCALE", "1.0"))
V_CRUISE = 1.50 * SPEED                 # m/s between windows, window located
V_GATE = 1.50 * SPEED                   # m/s from 0.8 m before a window to just past it
                                        # (the board guard, not this cap, keeps it off the boards)
V_UNLOCKED = 0.80 * SPEED               # m/s while the next window has not been seen yet
A_MAX = 5.522 * max(SPEED, 0.5)           # tuned. m/s^2, how fast the commanded velocity may change
A_LAT = 5.686 * max(SPEED, 0.5)           # tuned. m/s^2, sideways acceleration allowed in bends
J_MAX = 31.674                            # tuned. m/s^3 jerk limit: S-curve speed profile (None: trapezoid)
VZ_MAX = 0.50                           # m/s vertical
# the runtime's envelope (splat_hitl Limits): 1.5 m/s horizontal, 0.6 m/s vertical,
# 90 deg/s yaw, altitude 0.10-1.80 m. FinalRacer's commands stay just inside it.
# The numbers marked "tuned" were found by a random search over ~600 races in a
# simulator with the drone's measured response, then checked over 40 more (response
# gain 0.8-1.0, delay 2-4 frames, windows moved, and the exact-following Wrapper sim)
# and in renders with the camera tilting as in the lab.
V_CMD_MAX = 1.49                        # m/s, horizontal speed of any FinalRacer command
# the drone's measured velocity response (SYSID_RESULTS.md): each axis follows our
# command K x u after a delay of D frames, with a first-order lag TAU. predict()
# runs this model over the commands already sent, so every motion decision is
# made for where the drone will be when the new command starts to act (a Smith
# predictor), instead of where it was; on the real drone that is 0.35 s (xy) and
# 0.6 s (z) ahead, about half a metre at full speed.
# Which model, the real drone's or "follows the command exactly" (the course's
# Wrapper sim), is picked online: whichever predicted the measured velocity
# better over the last second or so (choose_model()).
PREDICT = True
MODEL_K = np.array([0.886, 0.886, 1.11])
MODEL_TAU = np.array([0.153, 0.153, 0.33])   # s
MODEL_D = (3, 3, 4)                     # frames at 15 Hz
PRED_EXTRA_S = np.array([0.116, 0.116, 0.233])  # tuned. s: plus this, along the predicted velocity (the lag)
GAIN_COMP = 1.0                         # horizontal commands are divided by K^GAIN_COMP
                                        # (the drone flies 0.886 x what it is told)
MODEL_FORGET = 0.93                     # per frame: the model errors' memory (~1 s)
K_LAT = 1.59                             # tuned. 1/s, pull onto the window's axis on the run-in
LAT_OK = 0.088                           # tuned. m off the axis: full speed through the window
LAT_LEAD_S = np.array([0.067, 0.067, 0.106])   # tuned. s: the cross-track pull uses where the (predicted)
                                        # drone will be this much later, so it does not overshoot
LAT_SLOW = 0.479                         # tuned. m: speed falls to 35% this far beyond LAT_OK
CORR_MAX = 0.337                         # tuned. m/s, cap on that pull
YAW_RATE_MAX = 1.5                      # rad/s (the runtime caps 90 deg/s = 1.57)
YAW_ACC_MAX = 5.0                       # rad/s^2, smooths the yaw command
# yaw-sign check (yaw_out()): if the drone turns the opposite way to our yaw-rate
# commands (fly.py run without the --yaw-sign this drone needs), the camera swings
# away from the windows and nothing is ever detected. We compare each command with
# the turn measured a little later and, if they disagree, send the opposite sign.
YAW_CHECK_MIN = 0.4                     # rad/s: only commands at least this big are compared
YAW_CHECK_N = 6                         # ... and this many of them before deciding
# camera tilt (tilt_pose()): the lab renders the camera at the drone's real attitude,
# and a drone that accelerates tilts (about 15-25 deg at our accelerations). Our
# state has no roll or pitch, so we estimate them from the measured acceleration
# (the thrust points along acceleration + gravity) and tell perception.
TILT_COMP = True
TILT_A_MAX = 8.0                        # m/s^2: a larger measured acceleration is a glitch: level
YAW_CHECK_GAIN = 0.3                    # response/command below -this: flip; above +this (2N): fine
TURN_EXIT_DEG = 180.0                   # leave the about-turn once slow, whatever the heading:
                                        # the run back needs no camera to start (the
                                        # windows were measured on the way out)
EARLY_YAW = True                        # once a window is committed, turn the camera to the next
# geometry of each leg, all along the window's normal (negative = before it)
D_PRE = {"racing": 0.461, "unknown": 0.732, "unknown_back": 0.491}   # straight run-in, m
D_PRE_MIN = 0.40                        # the run-in is never shorter than this
PREV_CLEAR_M = 0.30                     # a pre-point lies this far past the board just flown
D_COMMIT = 0.30                         # estimate frozen this far before the opening
D_EXIT = {"racing": 0.335, "unknown": 0.577, "unknown_back": 0.263, "finish": 0.30}  # exit point, m
                                        # (shortened where the flight box needs it: exit_distance())
GATE_ZONE = (-0.80, 0.30)               # along-normal span where speed is capped at V_GATE
LOOK_BEYOND = 1.0                       # yaw at a point this far past the window: at it from
                                        # afar, square with it close in
Z_MIN, Z_MAX = 0.25, 1.70               # waypoint heights are kept inside the net
# the flight box: where the drone may be (Vicon metres = scene metres), the same box
# as our P3 policy. Leaving it ends the run, so every waypoint is kept BOX_MARGIN_M
# inside it, and near a face the velocity towards that face is cut (fence()).
BOX_MIN = np.array([-0.50, -1.20, 0.10])
BOX_MAX = np.array([5.25, 1.20, 1.80])
BOX_MARGIN_M = 0.30                     # waypoints stay this far inside the box
FENCE_MARGIN_M = 0.12                   # the fence stops the drone this far inside the box
K_FENCE = 2.0                           # 1/s: allowed speed towards a face = K_FENCE x distance left
# The runtime turns our vz into a height target by adding it up tick by tick
# (z_distance). It must stay inside the box too, even when the drone itself
# cannot follow it (e.g. while the drone's safety system is landing it).
Z_TARGET_MIN = BOX_MIN[2] + FENCE_MARGIN_M
Z_TARGET_MAX = BOX_MAX[2] - FENCE_MARGIN_M
# the last window and the finish leg after it (last_leg_command)
OPENING_TOL_M = 0.115                   # a crossing this far outside the estimated opening still counts:
                                        # halfway to the board's edge (opening 0.47 m, board 0.94 m)
RETRY_BACK_M = 0.55                     # flown past the window's side: back to this far before it
RETRY_OUT_M = 0.08                      # ... passing its side this much further out than we came
RETRY_BOX_M = 0.15                      # ... and this far inside the flight box
RETRIES_MAX = 2                         # times it is flown again before giving up and hovering
V_JUMP_MAX = 1.0                        # m/s: a measured velocity further than this from the command is bad
# the board guard (board_guard()): a barrier on every command near the window
# just flown and the one being flown to, so going fast never means touching a board
R_DRONE_M = 0.10                        # drone radius (props) + a margin, m
R_OPEN_DEFAULT = {"racing": 0.22, "unknown": 0.15}   # opening's inscribed radius until measured, m
GUARD_STOP_M = 0.15                     # off the opening's axis, stop this far from the board's plane
GUARD_PREV_M = 0.30                     # past a board, get at least this far from it before turning
GUARD_PUSH_MAX = 0.6                    # m/s, the most the guard pushes away from a board
K_GUARD = 3.31                           # tuned. 1/s: allowed speed towards a board = K_GUARD x distance left
D_EXIT_MIN = 0.20                       # an exit point is never closer than this past a window
D_PRE_BOX_MIN = 0.25                    # a run-in shortened by the box is never shorter than this
# estimate fusion
HITS_LOCK = 2                           # detections before the estimate is trusted ("locked")
NO_DETECT_RANGE = 0.45                  # closer than this the hole is clipped: stop detecting
JUMP_UNLOCKED = 0.55                    # max jump from the map prior to a first detection, m
JUMP_LOCKED = 0.25                      # max jump once locked, m
CONFIRM_M = 0.08                        # the map is replaced only when two detections agree: within
CONFIRM_PER_M = 0.04                    # ... this + this per metre of range (in-plane + half along), m
SAMPLES_N = 12                          # whole-hole centres kept for the median (locate())
CONFIRM_DEG = 10.0                      # ... and their normals within this
BACK_SHIFT_MAX = 0.12                   # run back: max move of the outbound measurement, m
# camera tilt: the runtime reports the yaw only, but its camera rolls and pitches with the
# drone (the HITL renders at the full attitude). A hover controller points its thrust along
# the acceleration it makes, so TiltEstimate guesses the thrust axis from the last measured
# acceleration and the last two velocity errors it was commanded to close
G_MS2 = 9.81
TILT_W = (0.72, 0.55, 0.34)             # a = w0 * dv/dt + w1 * (u[k-1] - v) + w2 * (u[k-2] - v): fit to
                                        # HoverPlant, 16 random drones: 3.5 deg median error, 6.9 at p90
                                        # (assuming a level camera: 14.4 and 20.9)
TILT_MAX_DEG = 35.0                     # an estimate is never tilted further than this
SCAN_S = 6.0                            # seconds of yaw sweep before flying on the prior alone
D_LOOK_UNKNOWN = 1.10                   # unknown window still unseen: stop and look from this far
                                        # out (closer, the frame cuts its irregular hole, and
                                        # perception does not trust a cut irregular hole)


# --------------------------------------------------------------------------- #
# Geometry helpers (starter)
# --------------------------------------------------------------------------- #
def camera_matrix(width, height, fov_x_deg=FOV_X_DEG):
    """Pinhole intrinsics of the drone camera: square pixels, centre at the middle."""
    f = 0.5 * width / math.tan(math.radians(fov_x_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])


def pixel_to_camera(u, v, depth_m, K):
    """Pixel (u, v) at depth z -> camera frame (x right, y down, z forward).

    Pixel (i, j) covers [i, i + 1) x [j, j + 1): its centre is (i + 0.5, j + 0.5).
    """
    u, v, z = (np.asarray(a, float) for a in (u, v, depth_m))
    return np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1)


class TiltEstimate:
    """The camera's roll and pitch, which the runtime does not report (TILT_W).

    Each frame: update(v, t) with the measured velocity before perception, and
    command(v_world) with the velocity sent after it. camera_R(yaw) is then the
    camera -> world rotation (x right, y down, z forward) for ApertureFinder.find().
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.v = None                   # the last measured velocity (xy) and its time
        self.t = None
        self.a = np.zeros(2)            # measured acceleration (xy)
        self.u = [None, None]           # the last two world velocity commands (xy), newest first

    def update(self, v_world, t_s):
        v = np.asarray(v_world, float)[:2].copy()
        t = float(t_s)
        if self.v is None or self.t is None:
            self.a = np.zeros(2)
        elif t > self.t:
            self.a = (v - self.v) / float(np.clip(t - self.t, 1.0 / 60.0, 0.2))
        else:
            return                      # the same frame again: keep what we had
        self.v, self.t = v, t

    def command(self, v_world):
        self.u = [np.asarray(v_world, float)[:2].copy(), self.u[0]]

    def accel(self) -> np.ndarray:
        """The horizontal acceleration the thrust is tilted for (m/s^2, world xy)."""
        if self.v is None:
            return np.zeros(2)
        a = TILT_W[0] * self.a
        for w, u in zip(TILT_W[1:], self.u):
            if u is not None:
                a = a + w * (u - self.v)
        lim = G_MS2 * math.tan(math.radians(TILT_MAX_DEG))
        n = float(np.linalg.norm(a))
        return a * (lim / n) if n > lim else a

    def camera_R(self, yaw) -> np.ndarray:
        a = self.accel()
        return tilted_cam_rot(yaw, np.array([a[0], a[1], G_MS2]))


def tilted_cam_rot(yaw, up):
    """Camera -> world rotation (x right, y down, z forward) of a camera looking along the
    body's x, for a body R = Rz(yaw) Ry(pitch) Rx(roll) (the yaw Vicon reports) whose z axis
    (thrust) points along `up`."""
    z = np.asarray(up, float) / max(np.linalg.norm(up), 1e-12)
    c, s = math.cos(yaw), math.sin(yaw)
    zh = np.array([c * z[0] + s * z[1], -s * z[0] + c * z[1], z[2]])     # in the heading frame
    roll = -math.asin(float(np.clip(zh[1], -1.0, 1.0)))
    pitch = math.atan2(zh[0], zh[2])
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rb = np.array([[c * cp, c * sp * sr - s * cr, c * sp * cr + s * sr],
                   [s * cp, s * sp * sr + c * cr, s * sp * cr - c * sr],
                   [-sp, cp * sr, cp * cr]])
    return np.stack([-Rb[:, 1], -Rb[:, 2], Rb[:, 0]], axis=1)


def camera_to_world(p_cam, state):
    """Camera frame -> world, level camera (yaw only). The finder itself uses the
    estimated tilt (TiltEstimate) instead."""
    p = np.asarray(p_cam, float)
    body = np.stack([p[..., 2], -p[..., 0], -p[..., 1]], axis=-1)        # FLU
    c, s = math.cos(state.yaw_rad), math.sin(state.yaw_rad)
    world = np.stack([c * body[..., 0] - s * body[..., 1],
                      s * body[..., 0] + c * body[..., 1], body[..., 2]], axis=-1)
    return np.asarray(state.position_m, float) + world


class _Predicted:
    """(ours) A state with its position and velocity replaced (predict())."""
    def __init__(self, state, p, v):
        self._s, self.position_m, self.velocity_ms = state, p, v
    def __getattr__(self, name):
        return getattr(self._s, name)


def world_to_body(v_world, yaw_rad):
    """World velocity -> body (x forward, y left, z up)."""
    v = np.asarray(v_world, float)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_towards(point_world, state, gain=1.0, max_rate=1.0):
    """A yaw rate (rad/s) that turns the camera towards a world point."""
    d = np.asarray(point_world, float) - np.asarray(state.position_m, float)
    err = wrap_pi(math.atan2(d[1], d[0]) - state.yaw_rad)
    return float(np.clip(gain * err, -max_rate, max_rate))


def heading(vec):
    """(ours) The yaw (rad, counter-clockwise from +x) of a world direction."""
    return math.atan2(float(vec[1]), float(vec[0]))


def horiz_unit(n):
    """(ours) A direction with its height part removed, made unit length.
    Window normals are horizontal: the boards stand upright."""
    n = np.asarray(n, float).copy()
    n[2] = 0.0
    return n / max(np.linalg.norm(n), 1e-9)


def in_box(p, margin=BOX_MARGIN_M):
    """(ours) Is world point p inside the flight box, `margin` metres in from every face?"""
    p = np.asarray(p, float)
    return bool(np.all(p >= BOX_MIN + margin) and np.all(p <= BOX_MAX - margin))


def clamp_box(p, margin=BOX_MARGIN_M):
    """(ours) The nearest point to p inside the flight box, `margin` metres in."""
    return np.clip(np.asarray(p, float), BOX_MIN + margin, BOX_MAX - margin)


def fit_along(c, n, d, d_min, margin=BOX_MARGIN_M):
    """(ours) Shorten a distance d along direction n from point c (in 5 cm steps,
    never below d_min) until c + d n is inside the flight box. Used for exit
    points and run-ins near the box's ends, e.g. behind the unknown window."""
    while d > d_min and not in_box(np.asarray(c, float) + d * np.asarray(n, float), margin):
        d -= 0.05
    return max(d, d_min)


# --------------------------------------------------------------------------- #
# Estimation helpers (ours)
# --------------------------------------------------------------------------- #
class Estimate:
    """Where we think one leg's opening is.

    c       the opening's centre, world metres
    n       the direction to fly through it (horizontal, unit)
    hits    how many detections have been folded in (HITS_LOCK or more: locked)
    anchor  run back only: the centre measured on the way out; detections from
            behind may move c at most BACK_SHIFT_MAX away from it
    frozen  True once committed: no more updates
    pending (centre, normal) of a first detection waiting for a second that agrees
            with it before it replaces the map (locate()); None: no such detection
    detections  detections actually folded into c (hits can also be set by hand,
            e.g. "flying on the prior"); 0: c is still the prior
    r       the opening's inscribed radius, m (None until a detection)
    """

    def __init__(self, centre, normal, hits=0, anchor=None, r=None):
        self.c = np.asarray(centre, float).copy()
        self.n = horiz_unit(normal)
        self.hits = int(hits)
        self.anchor = None if anchor is None else np.asarray(anchor, float).copy()
        self.frozen = False
        self.pending = None
        self.detections = 0
        self.r = r                  # the opening's inscribed radius (m), from detections
        self.samples = []           # (ours) whole-hole detection centres, for the median

    def agrees(self, c1, n1, c2, n2, tol_m):
        """Do two detections (centre, horizontal normal) measure the same opening: centres
        within tol_m (in-plane distance + half the distance along this estimate's normal)
        and normals within CONFIRM_DEG?"""
        d = np.asarray(c2, float) - np.asarray(c1, float)
        along = float(np.dot(d, self.n))
        apart = float(np.linalg.norm(d - along * self.n)) + 0.5 * abs(along)
        return apart <= tol_m and float(np.dot(n1, n2)) >= math.cos(math.radians(CONFIRM_DEG))

    def along(self, p):
        """Signed distance of p along the normal: negative before the opening,
        positive once through it."""
        return float(np.dot(np.asarray(p, float) - self.c, self.n))

    def lateral(self, p):
        """In-plane offset of p from the centre (3-vector: sideways and height)."""
        e = np.asarray(p, float) - self.c
        return e - np.dot(e, self.n) * self.n


# --------------------------------------------------------------------------- #
# The policy (starter class, TODOs filled)
# --------------------------------------------------------------------------- #
class FinalRacer(Policy):
    """Your P3 detector, your P4 gap finder and your P2b controller, one leg at a time.

    (ours) No P3 network: our P4 gap finder, rebuilt on depth, finds every
    window (front, unknown, back). See the module docstring for the outline.
    """

    name = "p5_final_racer"
    # Once your networks are fixed at one resolution, set this to your contract's
    # PolicyContract.load("p5_contract.json").observation.sensor.fingerprint()
    # and the runtime will refuse to fly it through any other camera.
    sensor_fingerprint = None
    # ours: advance_legs() counts the last window only when crossed inside its opening
    # (RLRacer and train_racer.py --eval; off in training)
    check_last_window = False

    def __init__(self, record_fpv=True, verbose=True):
        ######## TODO - LOAD YOUR NETWORKS ########
        # Your P3 window detector, and whatever your P4 gap finder needs. Keep
        # the weights next to this file and load them by a path built from HERE,
        # e.g. onnxruntime.InferenceSession(os.path.join(HERE, "weights",
        # "window.onnx")). Load once, here: never inside act().
        self.net = None
        # ours: no networks and no weights. Perception is geometry on the depth
        # image (perception.py), so the only thing to build once is the finder.
        self.finder = ApertureFinder()
        ######## END TODO ########
        self.race = load_map()          # the training map: a prior, not the truth
        self.fpv = FpvRecorder(max_frames=2700) if record_fpv else None   # ours: 3 min at 15 Hz
        self.K = None
        # ours
        self.verbose = verbose          # print mode changes and window crossings
        self.yawc = YawController(kp=2.5, max_rate=YAW_RATE_MAX)           # P3 yaw controller
        self.hold_ctrl = PositionController(max_speed=0.3, max_climb=0.3)   # P2b PID, for hovering
        self.priors = self._make_priors()   # {window name: (centre, normal)}: the map, maybe jittered
        # the camera rolls and pitches with the drone (the HITL and training render it so):
        # back-project with TiltEstimate. False for a level camera (Wrapper.py's SimDrone)
        self.camera_tilt = True
        self.reset()

    def reset(self):
        """Called once before each run. Reset the state machine here."""
        self.leg = 0                # index into self.race.legs: what you fly through next
        self.mode = "search"
        self.target = None          # your estimate of where that leg really is
        # ours
        self.est = {}               # leg index -> Estimate; made from the prior on first use
        self.n_detections = 0       # this run's detections (frames an opening was found in) ...
        self.n_accepted = 0         # ... and those locate() folded into an estimate
        self.prev_exit = None       # (point, direction) just past the window flown last:
                                    # the first waypoint of the next path, until passed
        self.hold = None            # where to hover while braking / done
        self.scan_t0 = None         # when the yaw sweep (search fallback) started
        self.yaw_rate_prev = 0.0    # last yaw-rate command, for the yaw-acceleration limit
        self.yaw_flip = 1.0         # -1 once the drone is found to turn the opposite way (yaw_out)
        self.yaw_ok = False         # the drone was found to turn the way we ask: stop checking
        self.yaw_hist = []          # our last yaw-rate commands (before any flip), newest last
        self.yaw_seen = None        # (yaw, t) at the last act()
        self.yaw_sum = [0.0, 0.0, 0]  # sum of command x measured rate, of command^2, and count
        self.v_seen = None          # (velocity, t) at the last act(), for the camera tilt
        self.u_sent = []            # world velocity commands sent (after the gain compensation)
        self.lagged = True          # True: the real drone's response model; False: exact
        self.model_err = [0.0, 0.0] # recent squared velocity errors: [lagged, exact]
        self.v_meas_prev = None     # measured velocity at the last act()
        self.t_prev = None          # time of the last act() call
        self.z_target = None        # our copy of the runtime's height target (see fence())
        self.shaper = SpeedShaper(a_max=A_MAX, a_lat=A_LAT, vz_max=VZ_MAX, j_max=J_MAX)
        self.hold_ctrl.reset()
        # the network's handoff (last_leg_command)
        self.scripted = None        # None: the network flies; else "finish", "back", "again" or "give_up"
        self.missed_at = None       # where the last window's plane was crossed outside its opening
        self.n_missed = 0           # how often that happened
        self.p_last = None          # the position advance_legs() last saw
        self.tilt = TiltEstimate()  # the camera's roll and pitch (TILT_W)

    @property
    def next_leg(self):
        """The leg you are flying to (a course_map.Leg), or None when the race is over."""
        return self.race.legs[self.leg] if self.leg < len(self.race.legs) else None

    # -- bookkeeping (ours) -----------------------------------------------------
    def log(self, state, msg):
        if self.verbose:
            print("%6.2f s  [policy] %s" % (state.t_s, msg))

    def set_mode(self, mode, state):
        """Change self.mode, printing the change once."""
        if mode != self.mode:
            leg = self.next_leg
            self.log(state, "%-8s -> %-8s (%s)" % (self.mode, mode, leg.name if leg else "-"))
        self.mode = mode

    def _make_priors(self):
        """{window name: (centre, normal)} from the training map: the prior for
        each window on the way out. With P5_MAP_JITTER="shift_m,deg[,seed]" each
        window is moved by up to shift_m and turned by up to deg, to test that
        the policy flies to the windows it sees, not to the map."""
        pri = {l.name: (l.centre.copy(), l.normal.copy()) for l in self.race.legs
               if not l.back and l.kind != "finish"}
        spec = os.environ.get("P5_MAP_JITTER")
        if spec:
            parts = [float(x) for x in spec.split(",")]
            shift, deg = parts[0], parts[1]
            rng = np.random.default_rng(int(parts[2]) if len(parts) > 2 else 0)
            for k, (c, n) in pri.items():
                a = math.radians(rng.uniform(-deg, deg))                  # turn
                ca, sa = math.cos(a), math.sin(a)
                n2 = np.array([ca * n[0] - sa * n[1], sa * n[0] + ca * n[1], n[2]])
                d = rng.uniform(-1, 1, 2)                                 # shift, on the floor
                d = d / max(np.linalg.norm(d), 1e-9) * rng.uniform(0, shift)
                pri[k] = (c + np.array([d[0], d[1], 0.0]), n2)
            print("policy: map jittered by up to %.2f m / %.0f deg (seed %s)" % (shift, deg, parts[2:] or 0))
        return pri

    @staticmethod
    def _kind(leg):
        """The leg's kind, with the unknown window's back told apart (its own
        run-in and exit lengths)."""
        return "unknown_back" if (leg.kind == "unknown" and leg.back) else leg.kind

    def estimate(self, i):
        """The estimate for leg i, made from its prior on first use:
        outbound -> the (training) map; run back -> what we measured on the way
        out, flipped (anchored); finish -> the map (it is fixed to the start)."""
        if i in self.est:
            return self.est[i]
        leg = self.race.legs[i]
        if leg.kind == "finish":
            e = Estimate(leg.centre, leg.normal, hits=99)
        elif leg.back:
            front = leg.name[:-len("_back")]
            j = next(k for k, l in enumerate(self.race.legs) if l.name == front)
            if j in self.est and self.est[j].hits > 0:
                f = self.est[j]                     # what we measured on the way out
                e = Estimate(f.c, -f.n, hits=HITS_LOCK, anchor=f.c, r=f.r)
            else:                                   # never seen it: fall back on the map
                c, n = self.priors[front]
                e = Estimate(c, -np.asarray(n), hits=0)
        else:
            c, n = self.priors[leg.name]
            e = Estimate(c, n, hits=0)
        self.est[i] = e
        return e

    # -- perception ----------------------------------------------------------
    def detect_window(self, rgb, depth_m, state=None):
        """Project 3: the closest racing window in the image, or None.

        Return a dict with whatever your network gives, e.g.
        {"mask": (H, W) bool, "corners": (4, 2) pixel array}; the FPV recorder
        draws "mask" and "corners" if present. On the run back you see the
        windows' unprinted side, which your P3 network has never seen.

        (ours) state added: the finder works in the world, so it needs the pose.
        """
        ######## TODO - YOUR P3 DETECTOR ########
        # ours: the same depth gap finder as find_gap(), front and back alike
        return self._find_opening(rgb, depth_m, state)
        ######## END TODO ########

    def find_gap(self, rgb, depth_m, state):
        """Project 4: the gap in the unknown window that the drone fits through, or None.

        The panel has a few smaller holes as well, too small to fly: find the one
        the drone fits through, not any dark region. Same dict as detect_window.
        """
        ######## TODO - YOUR P4 GAP FINDER ########
        # ours: the hole with the largest inscribed circle wins, and holes whose
        # circle is under 0.10 m are rejected: the decoys are too small to fly
        return self._find_opening(rgb, depth_m, state)
        ######## END TODO ########

    def _find_opening(self, rgb, depth_m, state):
        """(ours) Run the ApertureFinder for the current leg, near its estimate.

        Only while flying to a window (search / approach), before the estimate is
        frozen, and while the opening is more than NO_DETECT_RANGE ahead: closer
        than that the hole no longer fits in the image. Returns the finder's dict
        ("centre", "normal", "radius_m", "clip", "mask", "corners", ...) or None.
        """
        leg = self.next_leg
        if leg is None or leg.kind == "finish" or state is None:
            return None
        if self.mode not in ("search", "approach", "through"):
            return None                     # turning or done: nothing to look for
        e = self.estimate(self.leg)
        p = np.asarray(state.position_m, float)
        if e.frozen or -e.along(p) <= NO_DETECT_RANGE:
            return None
        locked = e.hits >= HITS_LOCK
        # search box around the estimate: wide until the window is locked, then tight,
        # so the next board down the course is never picked up
        # the camera tilts with the drone: back-project with the estimated attitude
        # (TiltEstimate), unless a sim that knows the true one set finder.camera_pose
        cam_R = (self.tilt.camera_R(float(state.yaw_rad))
                 if self.camera_tilt and self.finder.camera_pose is None else None)
        return self.finder.find(depth_m, p, float(state.yaw_rad), e.c, e.n, rgb=rgb, cam_R=cam_R, cam_pos=p,
                                gate_along=0.35 if locked else 0.6,
                                gate_side=0.8 if locked else 1.0,
                                gate_up=0.7 if locked else 0.9)

    def locate(self, det, depth_m, state):
        """Detection + depth -> where the opening is in the world, or None."""
        ######## TODO - WHERE IS IT ########
        # Back-project its pixels with their depths (pixel_to_camera), move them
        # to the world (camera_to_world) and find the opening's centre. A plane
        # through the board's points gives the direction it faces.
        # ours: the finder already did the back-projection and the plane fit
        # (perception.py, steps 1-9) and returns the centre and the normal.
        # Here the detection is checked against our estimate of this leg and
        # folded into it. Returns the updated centre, or None if rejected.
        self.n_detections += 1
        e = self.estimate(self.leg)
        if e.frozen:
            return None
        # A hole cut off by the image frame has an unknown extent along the cut
        # axis, and an irregular hole's centre moves along the other axis too.
        # The finder says which image axes it still trusts (perception._clip_trust)
        # and which world directions on the board they are: the detection is used
        # along those only, our estimate along the rest. Nothing trusted: rejected.
        u_ok, v_ok = det.get("trust", (True, True))
        accepted = u_ok or v_ok
        if accepted:
            if u_ok and v_ok:
                cd = np.asarray(det["centre"], float).copy()
            else:
                # write centroid - estimate in the basis (au, av, plane normal), then
                # keep the normal part (the plane is seen whatever the clip) and the
                # trusted in-plane parts; the rest stays where we had it
                au, av = det["axes"]
                pn = np.asarray(det["normal"], float)
                B = np.column_stack([au, av, pn])
                x = np.linalg.solve(B, np.asarray(det["centroid"], float) - e.c)
                cd = e.c + x[2] * pn + (x[0] * au if u_ok else 0.0) + (x[1] * av if v_ok else 0.0)
            nd = horiz_unit(det["normal"])
            # gates: the board must face roughly the way we expect, and the centre
            # must not jump (a big jump means another board or a bad plane)
            jump = np.linalg.norm(e.lateral(cd)) + 0.5 * abs(e.along(cd))
            whole = u_ok and v_ok
            # a whole hole may jump further once locked: its centre goes into the
            # median below, where a few bad looks cannot move the estimate
            accepted = np.dot(nd, e.n) >= math.cos(math.radians(40.0)) and \
                jump <= (JUMP_LOCKED if e.hits >= HITS_LOCK and not whole else JUMP_UNLOCKED)
            if not det.get("normal_ok", True):
                # a partial view (perception.SEEN_FRAC): the plane was fitted on a thin
                # strip of board. Its position counts, its direction does not
                nd = e.n.copy()
        if not accepted:
            det["mask"] = None                                  # only accepted detections in the FPV
            det["corners"] = None
            return None
        if e.anchor is not None:
            # run back: the outbound measurement is better (textured front);
            # nudge it, but never more than BACK_SHIFT_MAX away
            c = 0.85 * e.c + 0.15 * cd
            dc = c - e.anchor
            if np.linalg.norm(dc) > BACK_SHIFT_MAX:
                c = e.anchor + dc / np.linalg.norm(dc) * BACK_SHIFT_MAX
            e.c = c
        elif e.hits == 0:
            # the first sighting replaces the map, but only once a second one agrees with it:
            # a single poor look (a hole clipped by the frame up close) must not move the
            # target. Until then the map stays and the detection waits (not counted as seen);
            # one that disagrees takes its place
            rng = det.get("range_m")
            if rng is None:
                rng = 0.0 if state is None else float(np.linalg.norm(cd - np.asarray(state.position_m, float)))
            tol = CONFIRM_M + CONFIRM_PER_M * float(rng)
            if e.pending is None or not e.agrees(e.pending[0], e.pending[1], cd, nd, tol):
                e.pending = (cd, nd)
                det["mask"] = None                              # not accepted (yet): not in the FPV
                det["corners"] = None
                return None
            pc, pn_ = e.pending
            e.c, e.n = 0.5 * (pc + cd), horiz_unit(pn_ + nd)  # the pair replaces the map
            e.pending = None
            if whole:
                e.samples = [pc.copy(), cd.copy()]
            e.hits += 1                                         # the first of the pair
            e.detections += 1
            self.n_accepted += 1
        else:
            a = max(0.25, 1.0 / (e.hits + 1))                   # running average, never below 25%
            e.n = horiz_unit((1 - a) * e.n + a * nd)
            if whole:
                e.samples = (e.samples + [cd.copy()])[-SAMPLES_N:]
            if len(e.samples) >= 3:
                # ours: the median of the recent whole-hole centres: an irregular
                # hole's inscribed circle jumps about as the view changes, and a
                # running average follows every jump (and the gate then locks out
                # the true centre); the median ignores the outliers
                e.c = np.median(np.array(e.samples), axis=0)
            else:
                e.c = (1 - a) * e.c + a * cd
        # the opening's size, for the board guard: running average of the circles
        r_det = float(det.get("radius_m", 0.0))
        if r_det > 0.0 and e.anchor is None:
            e.r = r_det if e.r is None else 0.7 * e.r + 0.3 * r_det
        e.hits += 1
        e.detections += 1
        self.n_accepted += 1
        return e.c.copy()
        ######## END TODO ########

    # -- control -------------------------------------------------------------
    def velocity_to(self, target_world, state):
        """Your P2b position loop: a world target -> a world velocity in m/s."""
        ######## TODO - YOUR P2B CONTROLLER ########
        # ours: our P2b PID (control.py), slow limits: used to hover in place.
        # Flying between windows uses the path follower (follow_leg) instead.
        return self.hold_ctrl.step(state.position_m, target_world)
        ######## END TODO ########

    def pre_distance(self, i, e):
        """(ours) Length of the straight run-in to leg i: D_PRE, but pulled in
        (down to D_PRE_MIN) until the pre-point lies PREV_CLEAR_M past the board
        we just flew through. The course zig-zags: a long run-in to gate_2 would
        start inside gate_1's board."""
        leg = self.race.legs[i]
        D = D_PRE.get(self._kind(leg), 0.55)
        prev = self.est.get(i - 1) if i > 0 else None
        same_board = prev is not None and \
            self.race.legs[i - 1].name.replace("_back", "") == leg.name.replace("_back", "")
        if prev is not None and not same_board and self.race.legs[i - 1].kind != "finish":
            while D > D_PRE_MIN and prev.along(e.c - D * e.n) < PREV_CLEAR_M:
                D -= 0.05
        return D

    def exit_distance(self, leg, e):
        """(ours) How far past leg's opening the exit point is: D_EXIT, shortened
        until the exit point lies inside the flight box. Behind the unknown window
        this is where the drone stops and turns round, so it matters most there."""
        return fit_along(e.c, e.n, D_EXIT.get(self._kind(leg), 0.35), D_EXIT_MIN)

    def waypoints(self, i, e, p, through=True):
        """(ours) The waypoints still ahead of the drone for leg i, with their
        unit tangents: the exit of the window just flown (until passed), the
        pre-point, the centre and the exit. Through the window the tangent is the
        normal, so the drone crosses square on. through=False: the pre-point only."""
        leg = self.race.legs[i]
        pts, tans = [], []
        if self.prev_exit is not None:
            x, nx = self.prev_exit
            if np.dot(p - x, nx) < -0.05:
                pts.append(x)
                tans.append(nx)
        D = self.pre_distance(i, e) if leg.kind != "finish" else 0.4
        D = fit_along(e.c, -e.n, D, D_PRE_BOX_MIN)              # the run-in starts inside the box
        d_exit = self.exit_distance(leg, e)
        for d in (-D, 0.0, d_exit) if through else (-D,):
            q = e.c + d * e.n
            if d != 0.0:
                q = clamp_box(q)                                # pre-point and exit inside the box
            if leg.kind == "finish":
                q[2] = float(np.clip(p[2], 0.5, 1.3))           # any height crosses the line
            ahead = e.along(p) < d - 0.05
            if d < 0.0 and not ahead:
                # the pre-point only counts as reached when we are near it (or
                # clearly beyond it): where the course zig-zags we can pass its
                # depth while still well off to the side
                ahead = np.linalg.norm(p - q) > 0.20 and e.along(p) < d + 0.15
            if ahead:
                pts.append(q)
                tans.append(e.n.copy())
        for q in pts:
            q[2] = float(np.clip(q[2], Z_MIN, Z_MAX))
        return pts, tans

    def follow_leg(self, leg, e, state):
        """(ours) One tick of flying the path through leg's window.
        Returns the world velocity command."""
        p = np.asarray(state.position_m, float)
        locked = e.hits >= HITS_LOCK
        a = e.along(p)
        if a > -D_COMMIT and not e.frozen:
            e.frozen = True                                     # committed: no more updates
        pts, tans = self.waypoints(self.leg, e, p)
        # speed cap: slower until the window is seen, and near every window
        v_cap = V_CRUISE if locked else V_UNLOCKED
        if GATE_ZONE[0] < a < GATE_ZONE[1]:
            v_cap = min(v_cap, V_GATE)
        # stop at the end of the path: behind the unknown window (to turn round) and
        # after the finish line (to hover); both lie near an end of the flight box
        stop = (leg.kind == "unknown" and not leg.back) or leg.kind == "finish"
        corr = None
        on_run_in = len(pts) <= 2 and (self.prev_exit is None or
                                       np.dot(p - self.prev_exit[0], self.prev_exit[1]) >= -0.05)
        if leg.kind != "finish" and on_run_in and a < 0.3:
            # past the pre-point: pull straight onto the window's axis, and slow
            # down while still off it (the run-in can be short where the course
            # zig-zags, and pure pursuit cuts the inside of the bend before it)
            lat = float(np.linalg.norm(e.lateral(p)))
            if a < 0.0:
                v_cap = min(v_cap, V_GATE * float(np.clip(1.0 - (lat - LAT_OK) / LAT_SLOW, 0.35, 1.0)))
            v_meas = np.asarray(state.velocity_ms, float)
            p_lead = p + LAT_LEAD_S * v_meas if np.all(np.isfinite(v_meas)) else p
            corr = -K_LAT * e.lateral(p_lead)
            nc = float(np.linalg.norm(corr))
            if nc > CORR_MAX:
                corr *= CORR_MAX / nc
        if not pts:
            return self.brake(state)
        path = build_path(p, self.shaper.v_prev, pts, tans)    # rebuilt every tick
        return self.shaper.command(path, p, v_cap, float(state.t_s), stop_at_end=stop, v_extra=corr)

    def yaw_command(self, yaw, yaw_des, t_s):
        """(ours) Our P3 yaw controller, with the change of the yaw rate limited
        to YAW_ACC_MAX per second so the camera turns smoothly."""
        dt = 1.0 / 15.0 if self.t_prev is None else float(np.clip(t_s - self.t_prev, 1e-3, 0.2))
        r = self.yawc.step(yaw, yaw_des)
        r = float(np.clip(r, self.yaw_rate_prev - YAW_ACC_MAX * dt, self.yaw_rate_prev + YAW_ACC_MAX * dt))
        r = float(np.clip(r, -YAW_RATE_MAX, YAW_RATE_MAX))
        self.yaw_rate_prev = r
        return r

    def predict(self, state):
        """(ours) The state the drone will be in when the command we are about
        to send starts to act: the measured state run forward through the
        drone's response model (MODEL_*) with the commands already sent. Same
        time, yaw and everything else; only position and velocity change."""
        if not PREDICT:
            return state
        p = np.asarray(state.position_m, float).copy()
        v = np.asarray(state.velocity_ms, float).copy()
        if not np.all(np.isfinite(v)):
            return state
        self.choose_model(v)
        if not self.lagged:
            return state                                        # it already did what we said
        dt = 1.0 / 15.0
        for ax in range(3):
            d = MODEL_D[ax]
            for i in range(d):
                j = d - i                                       # the command sent j frames ago
                u = self.u_sent[-j][ax] if len(self.u_sent) >= j else v[ax] / MODEL_K[ax]
                v[ax] += (dt / MODEL_TAU[ax]) * (MODEL_K[ax] * u - v[ax])
                p[ax] += v[ax] * dt
        p = p + PRED_EXTRA_S * v
        return _Predicted(state, p, v)

    def choose_model(self, v):
        """(ours) Score both models on how well they predicted the horizontal
        velocity just measured from the one measured a frame before, and keep
        the better one (with a margin, so it does not flicker)."""
        vp, self.v_meas_prev = self.v_meas_prev, v.copy()
        if vp is None or len(self.u_sent) < 4:
            return
        dt = 1.0 / 15.0
        u_lag = self.u_sent[-1 - MODEL_D[0]][:2]                # what reached the drone last frame
        v_lag = vp[:2] + (dt / MODEL_TAU[:2]) * (MODEL_K[:2] * u_lag - vp[:2])
        v_exact = self.u_sent[-1][:2]                           # exact: last frame's command
        for i, vh in enumerate((v_lag, v_exact)):
            self.model_err[i] = MODEL_FORGET * self.model_err[i] + float(np.sum((v[:2] - vh) ** 2))
        if self.lagged and self.model_err[1] < 0.5 * self.model_err[0]:
            self.lagged = False
        elif not self.lagged and self.model_err[0] < 0.5 * self.model_err[1]:
            self.lagged = True

    def tilt_pose(self, state):
        """(ours) (camera position, camera -> world rotation) for perception,
        with the drone's roll and pitch estimated from its acceleration; None:
        level (the first frame, or a glitch). The thrust, and so the body's z
        axis, points along acceleration + gravity; the body's x axis is the
        heading tipped onto the plane square to it. The camera looks along body
        x (x right, y down, z forward, as perception's cam_to_world_rot)."""
        v, t = np.asarray(state.velocity_ms, float), float(state.t_s)
        prev, self.v_seen = self.v_seen, (v.copy(), t)
        if not TILT_COMP or prev is None or not np.all(np.isfinite(v)):
            return None
        dt = t - prev[1]
        if not 1e-3 < dt < 0.3:
            return None
        a = (v - prev[0]) / dt
        if not np.all(np.isfinite(a)) or np.linalg.norm(a) > TILT_A_MAX:
            return None
        zb = np.array([a[0], a[1], a[2] + 9.81])
        zb /= np.linalg.norm(zb)
        yaw = float(state.yaw_rad)
        f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        xb = f - (f @ zb) * zb
        xb /= np.linalg.norm(xb)
        yb = np.cross(zb, xb)
        R_cam = np.column_stack([-yb, -zb, xb])                 # camera x, y, z in the world
        return np.asarray(state.position_m, float).copy(), R_cam

    def yaw_out(self, yaw_rate, state):
        """(ours) The yaw rate to send for the yaw rate we want, after the
        yaw-sign check. The runtime multiplies our yaw rate by its --yaw-sign
        before the drone gets it; with the wrong sign for this drone the yaw
        loop runs away (the camera ends up facing backwards and no window is
        ever seen). So: compare each command with the turn measured two frames
        later (the drone's yaw responds after about 0.1-0.25 s); if the drone
        clearly turns the other way, flip the sign of everything we send."""
        yaw, t = float(state.yaw_rad), float(state.t_s)
        if self.yaw_seen is not None and not self.yaw_ok and len(self.yaw_hist) >= 2:
            dt = t - self.yaw_seen[1]
            cmd = self.yaw_hist[-2]
            if 1e-3 < dt < 0.3 and abs(cmd) >= YAW_CHECK_MIN:
                meas = wrap_pi(yaw - self.yaw_seen[0]) / dt
                self.yaw_sum[0] += cmd * meas
                self.yaw_sum[1] += cmd * cmd
                self.yaw_sum[2] += 1
                g = self.yaw_sum[0] / self.yaw_sum[1]
                if self.yaw_sum[2] >= YAW_CHECK_N and g < -YAW_CHECK_GAIN:
                    self.yaw_flip = -self.yaw_flip
                    self.yaw_sum = [0.0, 0.0, 0]
                    self.yaw_hist = []
                    self.log(state, "YAW SIGN: the drone turns opposite to our commands "
                                    "(gain %.2f): flipping them. Next run, fly with the "
                                    "other --yaw-sign" % g)
                elif self.yaw_sum[2] >= 2 * YAW_CHECK_N and g > YAW_CHECK_GAIN:
                    self.yaw_ok = True
        self.yaw_hist = (self.yaw_hist + [float(yaw_rate)])[-3:]
        self.yaw_seen = (yaw, t)
        return float(yaw_rate) * self.yaw_flip

    def brake(self, state):
        """(ours) Slow down at the acceleration limit, then hold the spot with
        velocity_to (our P2b PID). Keeps the path follower's memory in step."""
        p = np.asarray(state.position_m, float)
        v = self.shaper.v_prev
        dt = 1.0 / 15.0 if self.t_prev is None else float(np.clip(state.t_s - self.t_prev, 1e-3, 0.2))
        sp = float(np.linalg.norm(v))
        if sp > 0.08:
            self.shaper.v_prev = v * max(sp - A_MAX * dt, 0.0) / sp
            self.shaper.a_prev = np.zeros(3)
            self.hold = p.copy()
            return self.shaper.v_prev.copy()
        if self.hold is None:
            self.hold = p.copy()
        out = self.velocity_to(self.hold, state)
        self.shaper.v_prev = np.asarray(out, float)
        self.shaper.a_prev = np.zeros(3)
        return out

    def _guard_one(self, v, p, e, kind, approaching):
        """One board's barrier on velocity v (see board_guard)."""
        a = e.along(p)
        lat = float(np.linalg.norm(e.lateral(p)))
        r_open = e.r if e.r is not None else R_OPEN_DEFAULT.get(kind, 0.15)
        tube = max(r_open - R_DRONE_M, 0.04)                # where the drone's centre may cross
        vn = float(v @ e.n)                                 # speed along the window's normal
        if approaching:
            # before the board: off the tube, the speed towards it falls to zero
            # GUARD_STOP_M before its plane
            if a < 0.0 and lat > tube:
                lim = K_GUARD * max(-a - GUARD_STOP_M, 0.0)
                if vn > lim:
                    v = v + e.n * (lim - vn)
        else:
            # past the board and off its opening: move away until GUARD_PREV_M
            # clear of it, and never head back faster than the distance allows
            # (at speed, the turn to the next window would otherwise swing the
            # drone sideways along the board's back, or back into it)
            if 0.0 < a < 1.0 and lat > tube:
                lim = min(K_GUARD * (GUARD_PREV_M - a), GUARD_PUSH_MAX)
                if vn < lim:
                    v = v + e.n * (lim - vn)
        return v

    def board_guard(self, v_world, state):
        """(ours) A barrier on every command around the two boards that matter:
        the window just flown (the drone may not head back towards it while near
        it) and the window being flown to (away from the tube through its opening,
        the speed towards it falls to zero GUARD_STOP_M before its plane). The
        tube is the opening's inscribed radius (measured by perception) minus the
        drone's radius, so the drone can only reach the plane where it fits.
        Lets the path follower go fast without being the last line of defence.
        The path follower is told, so its next command starts from here."""
        p = np.asarray(state.position_m, float)
        v = np.asarray(v_world, float).copy()
        leg = self.next_leg
        if leg is not None and leg.kind != "finish" and self.leg in self.est:
            v = self._guard_one(v, p, self.est[self.leg], leg.kind, approaching=True)
        if self.leg > 0 and (self.leg - 1) in self.est:
            prev = self.race.legs[self.leg - 1]
            same_board = leg is not None and prev.name.replace("_back", "") == leg.name.replace("_back", "")
            if prev.kind != "finish" and not same_board:
                v = self._guard_one(v, p, self.est[self.leg - 1], prev.kind, approaching=False)
        if not np.allclose(v, v_world):
            self.shaper.v_prev = v.copy()
        return v

    def fence(self, v_world, state):
        """(ours) The flight-box fence, applied to every velocity command.

        Towards each face of the box the speed may be at most K_FENCE times the
        distance left to a line FENCE_MARGIN_M inside that face (and nothing at
        all past it), so the drone slows smoothly to a stop before the face
        whatever the path asked for. Away from a face nothing changes. The path
        follower is told, so its next command starts from the fenced one."""
        p = np.asarray(state.position_m, float)
        v = np.asarray(v_world, float).copy()
        room_hi = (BOX_MAX - FENCE_MARGIN_M) - p                # distance left to each upper face
        room_lo = p - (BOX_MIN + FENCE_MARGIN_M)                # ... and to each lower face
        v = np.minimum(v, K_FENCE * np.maximum(room_hi, 0.0))
        v = np.maximum(v, -K_FENCE * np.maximum(room_lo, 0.0))
        # the height target the runtime builds from our vz: started at the height
        # the drone hovers at when we take over, never let past the box's floor or
        # ceiling ("clamped: altitude" in the runtime's log otherwise)
        dt = 1.0 / 15.0 if self.t_prev is None else float(np.clip(state.t_s - self.t_prev, 1e-3, 0.2))
        if self.z_target is None:
            self.z_target = float(p[2])
        v[2] = float(np.clip(v[2], (Z_TARGET_MIN - self.z_target) / dt, (Z_TARGET_MAX - self.z_target) / dt))
        self.z_target += v[2] * dt
        if not np.allclose(v, v_world):
            self.shaper.v_prev = v.copy()
        return v

    # -- after the network (ours): the last window's check and the finish leg -----
    def missed_last_window(self, e, p):
        """advance_legs() found p past leg self.leg's plane (estimate e). True if that leg
        is the last window and the plane was crossed outside its opening, so it must be
        flown again; the crossing point is kept in missed_at until the drone is back."""
        legs = self.race.legs
        if self.leg + 1 >= len(legs) or legs[self.leg + 1].kind != "finish":
            return False
        if self.missed_at is None:
            p1 = np.asarray(p, float)
            p0 = p1 if self.p_last is None else self.p_last
            a0, a1 = e.along(p0), e.along(p1)
            x = p0 + np.clip(-a0 / max(a1 - a0, 1e-9), 0.0, 1.0) * (p1 - p0)   # on the plane
            lat, leg = e.lateral(x), legs[self.leg]
            if math.hypot(lat[0], lat[1]) <= leg.width_m / 2 + OPENING_TOL_M and \
                    abs(lat[2]) <= leg.height_m / 2 + OPENING_TOL_M:
                return False
            self.missed_at = x
            self.n_missed += 1
        return True

    def note_command(self, v_world, yaw_rate, t_s):
        """The network's command this frame: where the scripted flight takes over from."""
        self.shaper.v_prev = np.asarray(v_world, float).copy()
        self.yaw_rate_prev = float(yaw_rate)
        self.t_prev = float(t_s)

    def last_leg_command(self, state):
        """The scripted end of a race the network flies: (world velocity, yaw rate), or
        None while the network is to fly. Call once a frame, after advance_legs() and
        perception; RLRacer and train_racer.py --eval both do.

        finish    past the last window: across the line, then stop (done: hover)
        back      past the last window's plane but not through its opening: stop, and
                  go back to before the board the way we came
        again     fly the last window, on the estimate, with perception looking again
        give_up   missed it RETRIES_MAX times more: hover
        The first frame starts from the MEASURED velocity, not the network's last
        command: the drone lags its commands, so the path must start along its motion."""
        leg = self.next_leg
        if leg is None:
            want = "finish"
        elif leg.kind == "finish":
            want = "finish"
        elif self.missed_at is not None:
            want = "give_up" if self.n_missed > RETRIES_MAX else "back"
        elif self.scripted is not None:
            want = "again"
        else:
            return None
        p, yaw, t = np.asarray(state.position_m, float), float(state.yaw_rad), float(state.t_s)
        if want != self.scripted:
            if self.scripted is None:
                v, cmd = np.asarray(state.velocity_ms, float), self.shaper.v_prev
                ok = np.all(np.isfinite(v)) and np.linalg.norm(v - cmd) <= V_JUMP_MAX
                self.shaper.reset(v if ok else cmd)
            self.log(state, {"finish": "finish leg: scripted flight takes over from the network",
                             "back": "missed the last window's opening: going back to fly it again",
                             "again": "flying the last window again",
                             "give_up": "missed the last window again: hovering"}[want])
            self.hold = None
            self.scripted = want
            self.stopped = False                                # back: not yet
        if leg is None:
            v_world, yaw_des = self.brake(state), heading(self.race.legs[-1].normal)
        else:
            e = self.estimate(self.leg)
            self.target = e.c.copy()
            yaw_des = heading(leg.normal if leg.kind == "finish" else e.n)
            if want == "back":
                v_world = self.fly_back(e, p, state)
            elif want == "give_up":
                v_world = self.brake(state)
            else:
                v_world = self.follow_leg(leg, e, state)
            self.mode = want
        return self.fence(v_world, state), self.yaw_command(yaw, yaw_des, t)

    def fly_back(self, e, p, state):
        """One tick of "back": brake, then slowly in straight lines, stopping at each point:
        level with where we crossed the plane, back past the board's side there (a little
        further out), and in front of the opening. Only the first two pass the board, and
        both run along its normal, so neither cuts its corner."""
        if not self.stopped and np.linalg.norm(self.shaper.v_prev) > 0.10:
            return self.brake(state)
        if not self.stopped:
            self.stopped = True
            lat = e.lateral(self.missed_at)
            x = clamp_box(self.missed_at + RETRY_OUT_M * lat / max(np.linalg.norm(lat), 1e-9), RETRY_BOX_M)
            # shorter near the box's side, where clamping the point moves it towards the board
            d = fit_along(x, -e.n, RETRY_BACK_M, 0.25, RETRY_BOX_M)
            self.back_pts = [clamp_box(q, RETRY_BOX_M) for q in         # the fence stops short of the box
                             (x + 0.20 * e.n, x - d * e.n, e.c - RETRY_BACK_M * e.n)]
        if np.linalg.norm(p - self.back_pts[0]) < 0.07:
            self.back_pts.pop(0)
        if not self.back_pts:
            self.missed_at = None                               # back: next frame, "again"
            e.frozen = False                                    # and look at it again
            return self.brake(state)
        path = build_path(p, np.zeros(3), self.back_pts[:1], [np.zeros(3)])
        return self.shaper.command(path, p, V_UNLOCKED, float(state.t_s), stop_at_end=True)

    # -- the race --------------------------------------------------------------
    def act(self, obs, state) -> Action:
        if self.K is None:
            h, w = obs.depth_m.shape
            self.K = camera_matrix(w, h)
        self.tilt.update(state.velocity_ms, state.t_s)       # before perception

        leg = self.next_leg
        det = None
        self.finder.camera_pose = self.tilt_pose(state)                 # ours: the camera's tilt
        if leg is not None and leg.kind == "racing":
            det = self.detect_window(obs.rgb, obs.depth_m, state)       # ours: + state
        elif leg is not None and leg.kind == "unknown":
            det = self.find_gap(obs.rgb, obs.depth_m, state)
        self.finder.camera_pose = None
        seen = None if det is None else self.locate(det, obs.depth_m, state)

        v_world, yaw_rate = np.zeros(3), 0.0
        state_meas = state                                      # ours: perception used this;
        state = self.predict(state)                             # all motion uses the prediction
        ######## TODO - THE RACE ########
        # Fly self.race.legs in order. For each leg:
        # search    look where the map says it is (leg.centre) until your
        #           perception finds it -- on race day it will have moved
        # align     face it, and move to a point in front of its opening
        # approach  fly at the opening, keeping it centred
        # through   commit: carry on until you are past it, then self.leg += 1
        # turn      after the window (stage 2), stop and turn round: the run
        #           back starts behind it, at window_back
        # finish    the last leg (kind "finish"): fly across the line in front
        #           of the start
        # done      after the finish: hover
        # Keep self.target on the leg you are flying to, and stop updating it
        # once committed. Change self.mode when a step is done.
        #
        # ours: search, approach and through share one motion: follow the path
        # through the window (follow_leg), never stopping. The mode only says how
        # much we trust the estimate: search = not seen yet, approach = locked,
        # through = frozen. align is folded into the path: its run-in is the
        # straight, square-on part before the window. search stops and sweeps the
        # yaw only if the window is still unseen at its pre-point.
        p = np.asarray(state.position_m, float)
        yaw, t = float(state.yaw_rad), float(state.t_s)
        yaw_des = yaw                                           # hold the heading by default

        if leg is None and self.mode != "done":
            self.set_mode("done", state)

        if leg is not None and self.mode in ("search", "approach", "through", "finish"):
            e = self.estimate(self.leg)
            self.target = e.c.copy()
            locked = e.hits >= HITS_LOCK
            a = e.along(p)

            d_look = self.pre_distance(self.leg, e)
            if leg.kind == "unknown" and not leg.back:
                d_look = max(d_look, D_LOOK_UNKNOWN)            # ours: see all of it
            if not locked and -a < d_look + 0.05:
                # still blind at the run-in: stop at the pre-point (the look
                # point, for the unknown window), sweep the yaw
                if self.scan_t0 is None:
                    self.scan_t0 = t
                    self.log(state, "%s not seen yet: stopping to look" % leg.name)
                pts, tans = self.waypoints(self.leg, e, p, through=False)
                if d_look > self.pre_distance(self.leg, e) + 1e-6:
                    pts, tans = [clamp_box(e.c - d_look * e.n)], [e.n.copy()]
                if pts:
                    path = build_path(p, self.shaper.v_prev, pts[-1:], tans[-1:])
                    v_world = self.shaper.command(path, p, V_UNLOCKED, t, stop_at_end=True)
                else:
                    v_world = self.brake(state)
                yaw_des = heading(e.c - p) + 0.45 * math.sin(2 * math.pi * (t - self.scan_t0) / 3.0)
                if t - self.scan_t0 > SCAN_S:
                    self.log(state, "%s not found: flying on the prior" % leg.name)
                    e.hits = HITS_LOCK                          # trust the prior from here on
            else:
                if locked:
                    self.scan_t0 = None                         # ours: a sweep ends only once
                                                                # the window is seen (or the leg
                                                                # changes), so its 6 s add up
                v_world = self.follow_leg(leg, e, state)
                nxt_leg = self.race.legs[self.leg + 1] if self.leg + 1 < len(self.race.legs) else None
                if leg.kind == "finish":
                    yaw_des = heading(leg.normal)
                elif e.frozen and nxt_leg is not None and EARLY_YAW:
                    # committed: this window needs the camera no more, so start
                    # turning to the next one now (behind the unknown window this
                    # starts the about-turn before the drone even gets there)
                    e_n = self.estimate(self.leg + 1)
                    yaw_des = heading(e_n.n) if nxt_leg.kind == "finish" or \
                        (nxt_leg.name.replace("_back", "") == leg.name.replace("_back", "")) \
                        else heading(e_n.c + LOOK_BEYOND * e_n.n - p)
                else:
                    # look at a point past the window: towards it from afar,
                    # square with it close in (keeps it in view all the way)
                    yaw_des = heading(e.c + (LOOK_BEYOND if locked else 0.3) * e.n - p)
                if leg.kind == "finish":
                    self.set_mode("finish", state)
                else:
                    self.set_mode("through" if e.frozen else ("approach" if locked else "search"), state)

                if a > 0.02:                                    # crossed the opening's plane
                    self.prev_exit = (clamp_box(e.c + self.exit_distance(leg, e) * e.n), e.n.copy())
                    self.log(state, "through %s at %.2f m/s (est. centre %s, %d detections)"
                             % (leg.name, float(np.linalg.norm(self.shaper.v_prev)),
                                np.round(e.c, 3), e.hits))
                    self.leg += 1
                    self.scan_t0 = None
                    if leg.kind == "finish":
                        self.set_mode("done", state)
                    elif leg.kind == "unknown" and not leg.back:
                        self.set_mode("turn", state)            # stage 2 done: turn round
                    else:
                        nxt = self.estimate(self.leg)
                        self.set_mode("approach" if nxt.hits >= HITS_LOCK else "search", state)

        elif self.mode == "turn":
            # behind the unknown window: brake to the exit point, face the way
            # back, and leave once slow and within TURN_EXIT_DEG (the rest of the
            # turn happens on the way)
            x, nx = self.prev_exit
            path = build_path(p, self.shaper.v_prev, [x], [np.zeros(3)])
            if path.length > 0.03:
                v_world = self.shaper.command(path, p, V_GATE, t, stop_at_end=True)
            else:
                v_world = self.brake(state)
            e2 = self.estimate(self.leg)                        # window_back
            self.target = e2.c.copy()
            yaw_des = heading(e2.n)
            if abs(wrap_pi(yaw_des - yaw)) < math.radians(TURN_EXIT_DEG) and \
                    np.linalg.norm(self.shaper.v_prev) < 0.3:
                self.hold = None
                self.prev_exit = None                           # reached: not a waypoint any more
                self.set_mode("approach" if e2.hits >= HITS_LOCK else "search", state)

        elif self.mode == "done":
            v_world = self.brake(state)                         # stop, then hover where we are

        v_world = self.board_guard(v_world, state)              # never into a board
        v_world = self.fence(v_world, state)                    # never out of the flight box
        v_world = np.asarray(v_world, float).copy()
        if PREDICT and self.lagged:
            v_world[:2] /= MODEL_K[:2] ** GAIN_COMP             # the drone flies 0.886 x the command
        h = math.hypot(v_world[0], v_world[1])                  # the runtime's speed envelope
        if h > V_CMD_MAX:
            v_world[:2] *= V_CMD_MAX / h
        self.u_sent = (self.u_sent + [v_world.copy()])[-6:]
        yaw_rate = self.yaw_command(yaw, yaw_des, t)
        self.tilt.command(v_world)
        self.t_prev = t
        state = state_meas
        ######## END TODO ########

        if self.fpv is not None:
            self.fpv.add(obs.rgb, obs.depth_m,
                         mask=None if det is None else det.get("mask"),
                         points=None if det is None else det.get("corners"),
                         mode=self.mode)
        return Action("velocity", "body_flu", world_to_body(v_world, state.yaw_rad),
                      yaw_rate_rad_s=self.yaw_out(yaw_rate, state))   # ours: after the yaw-sign check


def body_to_world(v_body, yaw_rad):
    """Body velocity (x forward, y left, z up) -> world: world_to_body's inverse."""
    v = np.asarray(v_body, float)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


FACE_TOL_DEG = 5.0          # RLRacer's take-off turn: done once the heading is this close ...
FACE_TIMEOUT_S = 4.0        # ... or after this long, whatever the heading
FACE_GAIN = 2.0             # yaw rate per rad of heading error, 1/s (capped at MAX_YAW_RATE)


class RLRacer(FinalRacer):
    """FinalRacer's perception, train_racer.py's PPO network for the motion.

        python3 Code/Wrapper.py --policy policy:RLRacer
        tools/fly.py ... --policy policy:RLRacer

    The weights are Code/weights/racer.npz (tools/export_racer.py makes it from
    a checkpoint), or the file P5_RL_WEIGHTS names. Every frame, in the order
    rl_race_env.RaceVecEnv trains it in:
      1. the leg bookkeeping (race_obs.advance_legs): move on past the
         estimated plane, freeze D_COMMIT before the opening, set the mode;
      2. perception, as FinalRacer: detect_window / find_gap, then locate();
      3. the observation (race_obs.build_obs, with the last 0.5 s of
         actions sent and motion measured: MotionHistory), the network's mean action, and
         its scaling to m/s and rad/s (race_obs.raw_to_command): the runtime
         takes our Action as m/s, it does not scale it;
      4. FinalRacer's flight-box fence on the velocity, as a safety layer the
         network never had in training. After the finish: brake and hover.
    The finish leg is flown by FinalRacer's scripted path (last_leg_command), not
    the network: training ends an episode at the last board (gate_1_back,
    RewardConfig.finish_at_last_board), so the network never saw that leg. It takes
    over once that board's opening is flown through; flown past its side instead, it
    goes back and flies it again. train_racer.py --eval flies the same code.
    The network sees the measured velocity (state.velocity_ms: the change in
    position over the last frame), as it did in training.
    Before the network flies, the take-off turn (face_command): holding the start
    position, the drone yaws to face LOOK_BEYOND_M past the first window, as every
    training episode starts (+- START_YAW_JITTER_DEG). On the course the first
    window is 27 deg off the start heading, at the edge of the view: turned to it,
    the camera sees its whole opening, and perception has it before the run starts.
    """

    name = "p5_rl_racer"
    check_last_window = True

    def __init__(self, weights=None, record_fpv=True, verbose=True):
        import race_obs
        self.ro = race_obs
        path = weights or os.environ.get("P5_RL_WEIGHTS") or os.path.join(HERE, "weights", "racer.npz")
        if not os.path.exists(path):
            raise FileNotFoundError("%s: export a checkpoint first, python tools/export_racer.py "
                                    "runs/<run>/best.pkl" % path)
        self.policy_net = race_obs.RacerNet(path)
        self.t_seen = None
        self.history = race_obs.MotionHistory(1)    # recent actions and motion, in the observation
        super().__init__(record_fpv=record_fpv, verbose=verbose)
        if verbose:
            m = self.policy_net.meta
            print("[policy] RLRacer: %s (%s training steps, %s images)"
                  % (path, m.get("steps", "?"), m.get("images", "?")))

    def reset(self):
        super().reset()
        if hasattr(self, "history"):        # FinalRacer.__init__ calls reset() before it exists
            self.history.reset()
            self.t_seen = None
        self.facing = True                  # the take-off turn is still to do
        self.face_t0 = None                 # ... started at this time, holding this position
        self.face_hold = None

    def act(self, obs, state) -> Action:
        if self.K is None:
            h, w = obs.depth_m.shape
            self.K = camera_matrix(w, h)
        p = np.asarray(state.position_m, float)
        v = np.asarray(state.velocity_ms, float)
        yaw, t = float(state.yaw_rad), float(state.t_s)
        self.history.observe(p, v, yaw, 1.0 / 15.0 if self.t_seen is None else t - self.t_seen)
        self.t_seen = t
        self.tilt.update(v, t)                                  # before perception

        # 1. leg bookkeeping and mode, before perception (as in training)
        mode_was, leg_was = self.mode, self.leg
        leg = self.ro.advance_legs(self, p)
        if self.leg != leg_was:
            self.log(state, "past %s: %d detections so far, %d accepted"
                     % (self.race.legs[self.leg - 1].name, self.n_detections, self.n_accepted))
        if self.mode != mode_was:
            self.log(state, "%-8s -> %-8s (%s)" % (mode_was, self.mode, leg.name if leg else "-"))

        # 2. perception: FinalRacer's (with its camera-tilt estimate, as in training)
        det, seen = None, False
        self.finder.camera_pose = self.tilt_pose(state)
        if leg is not None and leg.kind == "racing":
            det = self.detect_window(obs.rgb, obs.depth_m, state)
        elif leg is not None and leg.kind == "unknown":
            det = self.find_gap(obs.rgb, obs.depth_m, state)
        if det is not None:
            seen = self.locate(det, obs.depth_m, state) is not None
        self.finder.camera_pose = None

        # 3. the take-off turn, the scripted end of the race (fenced already), or
        # the network and 4. the fence
        out = self.face_command(state, p, yaw, t)
        if out is None:
            out = self.last_leg_command(state)
        if out is not None:
            v_world, yaw_rate = out
            self.t_prev = t
            self.tilt.command(v_world)
            self.history.push([*(world_to_body(v_world, yaw) / self.ro.ACTION_SCALE),
                               yaw_rate / self.ro.MAX_YAW_RATE])
        else:
            o = self.ro.build_obs(self, p, v, yaw, seen, self.history.features()[0])
            raw = self.policy_net(o)
            v_body, yaw_rate = self.ro.raw_to_command(raw)
            v_net = body_to_world(v_body, yaw)
            v_world = self.fence(v_net, state)
            # seen next frame, as in training: the raw action, or what the fence let through
            sent = np.array(raw, float)
            if not np.allclose(v_world, v_net):
                sent[:3] = world_to_body(v_world, yaw) / self.ro.ACTION_SCALE
            self.history.push(sent)
            self.target = self.estimate(self.leg).c.copy()
            self.note_command(v_world, yaw_rate, t)
            self.tilt.command(v_world)

        if self.fpv is not None:
            self.fpv.add(obs.rgb, obs.depth_m,
                         mask=None if det is None else det.get("mask"),
                         points=None if det is None else det.get("corners"),
                         mode=self.mode)
        return Action("velocity", "body_flu", world_to_body(v_world, yaw),
                      yaw_rate_rad_s=self.yaw_out(yaw_rate, state))   # after the yaw-sign check


    def face_command(self, state, p, yaw, t):
        """The take-off turn: (world velocity, yaw rate) holding the start position and
        yawing to face LOOK_BEYOND_M past the first window's estimate, or None once
        done (heading within FACE_TOL_DEG, FACE_TIMEOUT_S over, or past the first leg).
        The estimate is the map until perception has the window, then the detections."""
        if not self.facing:
            return None
        if self.leg != 0 or self.next_leg is None:
            self.facing = False
            return None
        if self.face_t0 is None:
            self.face_t0, self.face_hold = t, p.copy()
        e = self.estimate(self.leg)
        look = e.c + self.ro.LOOK_BEYOND_M * e.n - p
        if math.hypot(look[0], look[1]) < 0.2:
            look = e.n
        err = wrap_pi(math.atan2(look[1], look[0]) - yaw)
        if abs(err) <= math.radians(FACE_TOL_DEG) or t - self.face_t0 >= FACE_TIMEOUT_S:
            self.facing = False
            self.log(state, "take-off turn done: %.0f deg off, %.1f s, %s detections of %s"
                     % (math.degrees(err), t - self.face_t0, e.hits, self.next_leg.name))
            return None
        yaw_rate = float(np.clip(FACE_GAIN * err, -self.ro.MAX_YAW_RATE, self.ro.MAX_YAW_RATE))
        return self.fence(self.velocity_to(self.face_hold, state), state), yaw_rate


class HoverHere(Policy):
    """Zero velocity, camera recorded. Fly it first each session to check the loop."""

    name = "p5_hover"
    sensor_fingerprint = None

    def __init__(self):
        self.fpv = FpvRecorder()

    def act(self, obs, state) -> Action:
        self.fpv.add(obs.rgb, obs.depth_m)
        return Action("velocity", "body_flu", np.zeros(3))
