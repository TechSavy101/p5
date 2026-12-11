#!/usr/bin/env python3
"""A batched RL environment for the P5 race: crazyflow physics, FinalRacer's eyes, Wrapper's score.

    from rl_race_env import RaceVecEnv
    env = RaceVecEnv(n_worlds=16, seed=0)
    obs = env.reset()                                   # (n_worlds, OBS_DIM)
    obs, reward, terminated, truncated, info = env.step(actions)   # actions (n_worlds, 4) in [-1, 1]
    cobs = env.critic_obs()                             # (n_worlds, PRIV_DIM): the critic's extra inputs

Worlds that end are reset automatically, onto a NEW random layout: every
episode flies a course nobody has flown before (with PerturbConfig.mirror_prob, some
with windows mirrored across the x axis, on the racer's map as well). `info["final_obs"]` holds
the last observation of a world that ended, for bootstrapping a truncation.
(Gymnasium's vector API calls this same-step autoreset.)

WHAT EACH STEP DOES (15 Hz, the P5 loop rate)
---------------------------------------------
1. ACTION -> WRAPPER'S COMMAND. The network's 4 numbers in [-1, 1] go through
   the path Wrapper.py's runtime uses (hover_dynamics.WrapperCommander):
     * action_from_raw (x 1.5 with the norm limited) with yaw rate x 90 deg/s;
     * VelocityPassthrough (the speed / climb / yaw-rate Limits);
     * to_hover(), which integrates vz onto an absolute altitude.
   Out comes HoverCommand(vx, vy body, yaw_rate, z_distance): exactly what
   Wrapper.py flies and what the radio sends.
2. PHYSICS. hover_dynamics.HoverPlant flies that command for one 66.7 ms frame
   on crazyflow's built-in dynamics (first-principles rotors, Mellinger
   attitude loop, 600 Hz). It puts the Crazyflie firmware's hover-mode outer
   loop in front at 100 Hz: velocity PID -> tilt (<= 20 deg), altitude PID ->
   thrust, yaw rate -> yaw setpoint. The drone therefore lags, tilts and
   overshoots, where Wrapper.py's SimDrone follows the command exactly.
   With `dynamics` (hover_dynamics.DynamicsConfig) every episode draws a new
   drone: command latency (with late frames) and lag, gains, thrust, drag (with dyn ideal_prob, some can be SimDrone).
3. SCORING. splat_hitl's GateCourse, built from this world's course_spec, is
   the same object Wrapper.py scores with. It sees the drone's segment over the
   frame, and Wrapper.score() turns the windows passed into race points.
4. PERCEPTION. Exactly FinalRacer.act()'s perception lines, with nothing from
   its motion half:
        det  = racer.detect_window(...) or racer.find_gap(...)   # by leg kind
        seen = racer.locate(det, depth, state)
   The camera tilts with the drone but the racer is told the yaw only, as in flight:
   it back-projects with its own guess of the roll and pitch (policy.TiltEstimate,
   from the measured acceleration and the commands sent). In "noise" the guess's
   error moves the measurement, and a board it makes look tilted is not detected.
   They run on this world's camera image, by `images`:
     "mjx"    depth only, MJX rays against the MuJoCo boards
              (crazyflow_env.render_depth_all, depth_width wide, default 96 x 64),
              from the camera at the drone's position with its full attitude, roll
              and pitch included, as the HITL renders it;
     "splat"  RGB + depth from the Gaussian splat with this world's boards moved
              to its layout (splat_worlds.py), rendered as Wrapper.py renders,
              at the contract's size (p5_contract.json: 320 x 213);
     "noise"  NO image and no finder: the racer's estimates come from the
              world's TRUE layout plus noise (LayoutNoise). Each board gets one
              large random offset per episode (centre and yaw, shared by its
              front and back legs) and each update a little jitter on top. An
              opening is detected when the finder would detect it (_sight: the
              true hole in the tilted camera, the contract's FOV and aspect, put
              to the finder's own tests; a racing window cut on one image axis
              still counts along the other, and other boards block the view),
              within NOISE_RANGE_M, ahead of its plane, and the racer would
              look (not frozen, farther than NO_DETECT_RANGE). FinalRacer's own
              locate() then accepts or rejects it and blends it in. Until a leg is
              first seen the racer keeps its prior (the training map), as in
              flight. Seen frames count as hits, so locked / frozen / seen mean
              what they do on race day. MJX is skipped entirely (crashes come
              from the boxes, _gaps(), in every mode): ~40x an "mjx" step's speed. Train
              on it, evaluate on "mjx" or "splat".
   The result is the racer's estimate of
   each window, the world points locate() folds in, and that is what the
   network sees.
   The two pieces of FinalRacer bookkeeping perception depends on are kept:
     * the current leg moves on when the drone crosses its ESTIMATED plane
       (act(): `a > 0.02`);
     * an estimate freezes D_COMMIT before its opening (follow_leg()).
   The waypoints, paths, speed shaping and yaw commands are NOT used: the
   network replaces all of them.

WHAT THE NETWORK SEES (OBS_DIM numbers, all things the policy may know on race day)
-------------------------------------------------------------------------
(built by race_obs.build_obs, which policy.RLRacer uses in flight too)
    velocity in the body frame / 1.5: MEASURED, the change in position   3
              over the last frame (zero on a run's first frame), as
              splat_hitl's runtime measures it, not the true velocity
    position in the flight box, -1..1 (the geofence is fixed, known)    3
    cos, sin of yaw                                                     2
    next leg: estimated opening centre, body frame / 2                  3
              estimated normal, body frame (x, y)                       2
              signed distance through its plane / 2                     1
              locked (>= HITS_LOCK detections), frozen, seen now        3
              kind one-hot (racing, unknown, finish), run back          4
    the leg after: estimated centre (body / 2) and normal (body x, y)   5
    progress: legs done / legs                                          1
    the last 8 frames, newest first: the action sent and the motion    72
              measured after it (velocity, yaw rate, height), so the
              network can tell which drone it is flying
The world's TRUE layout (course_spec) is never an input to the policy. Neither
are the gate fields of state, which Wrapper.py hides. With state_noise (StateNoise)
the position, yaw and velocity above, the history and where perception places its
detections all come from the pose as Vicon would report it (truth + noise and drift),
not the simulator's exact pose.

WHAT ONLY THE CRITIC SEES (critic_obs(), PRIV_DIM numbers)
----------------------------------------------------------
Training-only privileged inputs (an asymmetric actor-critic, as in "Learning to
Fly in Seconds"): the value function is learned from the truth, the policy
still acts on what it may know on race day.
    TRUE velocity (the simulator's), body frame / 1.5                   3
    the next leg, as the actor sees it (racer.leg) but TRUE, not estimated:
              opening centre, body frame / 2 (clip +-2)                 3
              direction of flight through it, body frame (x, y)         2
              signed distance through its plane / 2 (clip +-2)          1
              (zeros once the race is done)
    FinalRacer's reference trajectory (crazyflow_env.reference_paths: the
    spline through each TRUE opening's pre-point, centre and exit, outbound
    then the run back), at the drone's place on it (see below):
              share of the whole path still to fly                      1
              drone - its point on the path, body frame / 0.5 (+-2)     3
              path points REF_AHEAD_M further on - drone, body / 2      9
              path direction there, body frame (x, y)                   2
    the drone's true parameters (HoverPlant.params(), DynamicsConfig)   9
  The drone's place on the path is matched within the stretch of the leg it is
  flying to (from the previous opening to the next one, by the course's next
  gate), then tracked: each frame it may move only REF_BACK_M back or REF_FWD_M
  on. The outbound and return paths run through the same boards, and behind the
  unknown window the stretch doubles back on itself; a plain nearest point would
  jump between them. Progress is still paid on the straight-line distance.
The ESTIMATED normal of that leg (locate()'s, or images="noise"'s) is already in
the actor's observation (next leg: estimated normal, body x, y), which the
critic sees too: its x is the cosine the align reward pays.

THE REWARD (RewardConfig; change it in one place and say so)
------------------------------------------------------------
Each term is computed separately (REWARD_TERMS) and their sum is the reward;
info["reward_terms"] holds every term's sum over the episode so far, which
train_racer.py logs per finished episode.
    score       Wrapper.score() points gained this step x score_weight. The
                stage points are 30 / 25 / 35; take-off's 10 is free and is
                not counted.
    gates       gate_bonus x k for the course's k-th window (k = 1, 2, ...: 250,
                500, 750 ... at gate_bonus 250; 0 turns it off), so each window is worth more
                than the last and a crash late forfeits more; flat gate_bonus
                per window with gate_bonus_ramp=False. k is the window's place
                in the COURSE, so a random start's first window still pays its
                own k (the stages are sparse: stage 1 pays only after three
                windows).
    progress    progress_weight x metres closer to the next TRUE opening
                (potential-based, so it only guides). On the frame a window
                is passed it pays the approach to that window and re-bases
                on the next one: the jump between the two is not charged.
    crash       crash_penalty (-50, half a gate's bonus), and the
                episode ends. A crash is:
                  * the drone's CENTRE within crash_clearance_m of a board or
                    stand surface, anywhere on the straight line it flew this
                    frame: Wrapper.py's rule (splat_hitl's CollisionMonitor,
                    --clearance-m, 0.05 there), on the TRUE geometry, openings cut out;
                  * leaving the flight box, which the real geofence answers by
                    landing the drone;
                  * dropping under 0.10 m.
    miss        miss_penalty for crossing a window's plane outside its
                opening. GateCourse calls this MISSED; scoring goes on.
    close call  every frame the drone comes within close_call_padding_m of that
                crash boundary (d: the gap left to it, so d < 0 is the crash and
                the boundary itself is crash_clearance_m off the surface):
                close_call_penalty x (1 - d / padding), 0 at the padding's outer
                edge, the full penalty at the crash boundary.
    smooth      every frame, against jerky flight (both weights <= 0, 0: off):
                  accel_penalty x |dv / dt|^2, dv the change in MEASURED velocity
                  over the frame (m/s^2, so ~13 at the 20 deg tilt limit), plus
                  action_rate_penalty x |a_t - a_t-1|^2, the change in the
                  network's clipped output (each axis in [-1, 1], so 0..16).
                  Not charged on an episode's first frame (nothing before it).
    slow        every frame the MEASURED speed |v| is under slow_speed_ms:
                slow_penalty x (1 - |v| / slow_speed_ms), the full penalty
                when stopped, 0 at the threshold, so hovering costs.
    align       every frame, align_weight x cos(angle between the drone's body
                x axis (forward, the camera's heading) and the ESTIMATED normal
                of the leg the racer is flying to (racer.leg's estimate after
                this frame's perception: locate()'s, or images="noise"'s)),
                horizontal: +align_weight facing along it, -align_weight
                facing back. 0 once the race is done.
    look        every frame the finder would NOT detect the next opening (_finder_sees, the
                rule images="noise" detects by) but would if the drone turned to it and
                flew at its height: look_penalty x how far off it is. Nothing is charged
                while it is detected (one trusted image axis is enough), where no turn or
                climb would help (too near, too oblique, behind another board), or where
                perception would not look (frozen, within NO_DETECT_RANGE). The TRUE
                opening, as detections are. Sideways: the horizontal angle off the body's
                x axis, rising to LOOK_EDGE_COST at the image's side (30 deg), then on to
                1 at 180 deg (straight behind, as the next opening is at the turnaround:
                every degree turned pays). Height: the angle above or below the level
                camera, rising to 1 at the image's top or bottom (21 deg). The two combine
                as 1 - (1 - side)(1 - height): at most 1, and either still pays while the
                other is large. A cost for not seeing, not pay for seeing, so hovering in
                front of an opening earns nothing.
    info        every frame, info_weight x how much this frame's perception brought the
                ESTIMATE of the leg the racer flies to closer to the TRUE opening:
                error = |centre error| + info_yaw_m_per_rad x facing error (rad).
                Over a leg it adds up to (error before the first look - error at the
                commit), so it pays for looks that improve the estimate (nearer,
                squarer, more: LayoutNoise) and cannot be farmed by looking again.
    stall       the episode ends (as a failure, not a time-out) when the drone
                has gone stall_s without getting stall_min_m closer to the next
                opening than its best so far; passing a window starts afresh.
                stall_penalty is paid then (0 by default: losing the gates
                still to come is the cost), or crash_penalty with
                stall_as_crash, so stopping is no cheaper a failure than
                hitting a board.
    timeout     with timeout_as_failure, running out of time (max_time_s) ends
                the episode as a failure (terminated, not bootstrapped as a
                time-out) and pays crash_penalty: hovering until the clock runs
                out is no cheaper than a crash.
    blind       blind_penalty on passing an outbound board (a racing window or the
                unknown window) whose estimate no detection was folded into: flown on
                the map alone (a lone detection still waiting for a second to agree
                with it does not count, locate()). Never on the run back, whose legs
                start from the outbound measurement, nor at the finish. With
                blind_forfeit such a pass also earns no gate bonus, so a blind pass
                never pays more than looking would. info["blind_gates"] lists them.
    unseen      every frame the next leg would be flown blind (as above) and the drone is
                before its plane within unseen_range_m of the TRUE opening:
                unseen_penalty x (1 - distance / unseen_range_m). Unlike look, it is
                charged however close or oblique the drone is, so drifting up to a board
                unseen costs early: slowing, backing off or turning to look stops it.
    time        finishing pays max(finish_bonus_min, finish_bonus x (1 - t / max_time_s)), on top of
                the stage points, so a faster finish earns more; plus a small
                per-step penalty.
"""
from __future__ import annotations

import math
import time
import os
import sys
from dataclasses import dataclass, replace as dc_replace
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
os.environ.setdefault("P5_PACK", PACK)              # FinalRacer reads the training map from here
sys.path.insert(0, HERE)

import crazyflow_env as ce                                          # noqa: E402
from crazyflow.control import Control                               # noqa: E402
from hover_dynamics import DYN_DIM, DynamicsConfig, HoverPlant, WrapperCommander, hover_array   # noqa: E402
from crazyflow_env import P5CourseEnv, PerturbConfig                # noqa: E402
from scipy.spatial.transform import Rotation                        # noqa: E402
from splat_hitl.commands import Limits                              # noqa: E402
from splat_hitl.gates import PASSED, MISSED, Gate, GateCourse      # noqa: E402
from splat_hitl.policy import PolicyState                          # noqa: E402

import policy as racer_mod                                          # noqa: E402  FinalRacer
import perception                                                   # noqa: E402  the finder's thresholds
import race_obs                                                     # noqa: E402  obs / action, shared with RLRacer
from race_obs import ACT_DIM, KINDS, OBS_DIM                        # noqa: E402,F401  (train_racer imports these)
from Wrapper import score                                           # noqa: E402  the race's points

CONTROL_HZ = 15
NOISE_RANGE_M = perception.EMPTY_M   # images="noise": seen no farther than the depth image reaches
OCCLUDED_MAX = 0.10             # ... with at most this share of the visible hole behind another board
OCCLUSION_GRID = 6              # ... tested on this many rays a side
NOISE_ASPECT = 213.0 / 320.0    # ... in the contract's image (p5_contract.json), FOV policy.FOV_X_DEG
N_LEGS = 9                      # course_map: 3 gates, the window, its back, 3 gates back, finish
REF_AHEAD_M = (0.5, 1.0, 2.0)   # critic: reference path points this far on (arc length)
REF_BACK_M = 0.3                # the drone's place on the path moves at most this far back per frame
REF_FWD_M = 0.25                # ... and this far on (1.5 m/s is 0.1 m a frame; behind the
                                # unknown window its stretch doubles back within ~0.6 m)
REF_ARC_COST = 0.1              # tie-break: per metre the match moves along the path in a frame
REF_MOVING_MS = 0.2             # moving faster than this (horizontal), the match must not
REF_WRONG_WAY_COST = 0.3        # ... point against the motion (cost added where it does)
REF_DIM = 1 + 3 + 3 * len(REF_AHEAD_M) + 2
# critic_obs(): true velocity, the next leg's true centre, normal and distance, the reference path,
# the drone's true parameters
PRIV_DIM = 3 + 6 + REF_DIM + DYN_DIM
# the reward's terms, in the order RaceVecEnv sums and logs them (info["reward_terms"])
REWARD_TERMS = ("score", "gate", "miss", "progress", "align", "look", "info", "close_call", "slow", "smooth",
                "step", "crash", "finish", "stall", "timeout", "blind", "unseen")
# random starts (RaceVecEnv(random_start=True)): a point on the world's reference path
# at least this far before the next opening's plane, by its kind: room to see a window
# on the way out; behind the unknown window (its run back) and before the finish the
# reference path leaves only ~0.25-0.4 m and ~0.4-0.6 m, so less is asked there
START_BEFORE_M = {"racing": 0.40, "unknown": 0.40, "unknown_back": 0.20, "finish": 0.25}
START_AFTER_M = 0.15            # at least this far past the previous opening's plane
START_CLEAR_M = 0.15            # drone centre at least this far from every board / stand
START_YAW_JITTER_DEG = 10.0     # +- on the yaw that faces the next window
START_TRIES = 50                # samples before falling back on the layout's start
# random_start_focus: the legs whose approach a focused start is placed before, where the
# racer crashes most: the unknown window, its run back (the turnaround), and the first
# gate back after it
FOCUS_LEG_NAMES = ("window", "window_back", "gate_3_back")
LOOK_BEYOND_M = race_obs.LOOK_BEYOND_M   # face a point this far past the next window (flyby's rule)
LOOK_EDGE_COST = 0.6            # look: the sideways cost with the opening at the image's side edge; the
                                # rest is spread over the turn from there to straight behind
DRONE_RADIUS_M = 0.086          # the drone's collision sphere (crazyflow_env)
SWEEP_STEP_M = 0.02             # spacing of the crash test's points along a frame's flight
SIM_FREQ = 600                  # 40 physics steps per P5 frame; the hover loop ticks every 6


@dataclass
class LayoutNoise:
    """images="noise": how far the racer's estimates are from the true layout.

    Each detection measures the opening as the truth plus this episode's offset for
    its board (a bias no number of looks removes; the run back shares it) plus noise
    that grows with range and with how obliquely the board is seen:
        sd = (jitter + jitter_per_m x range) / max(cos(view angle to the board's normal), 0.3)
    FinalRacer.locate() then treats it as a real detection: rejected if it jumps too far
    or faces the wrong way, else blended into the estimate (two that agree replace the map's
    prior; later ones are a running average; the run back only nudges the outbound
    measurement). Without fuse, each accepted whole-hole detection replaces the estimate.
    However far or oblique the look, a measured centre stays in the hole: at most
    (the hole's smaller side / 2 - DRONE_RADIUS_M) from the true one in the board's
    plane, so the drone fits through at it."""
    pos_m: float = 0.02             # per-episode offset of each board's centre, sd per horizontal axis
    z_m: float = 0.01               # ... vertical sd
    yaw_deg: float = 1.0            # ... of its facing, sd
    jitter_m: float = 0.02          # per-detection noise on the centre, sd per axis, at 0 m
    jitter_per_m: float = 0.02      # ... plus this per metre of range (1 m: 4 cm, 3 m: 8 cm)
    jitter_yaw_deg: float = 1.0     # ... on the facing, sd, at 0 m
    jitter_yaw_per_m_deg: float = 1.5   # ... plus this per metre (1 m: 2.5 deg, 3 m: 5.5 deg)
    fuse: bool = True               # blend detections as locate() does; False: each replaces


@dataclass
class StateNoise:
    """The drone's pose as Vicon reports it, not the simulator's truth.

    Everything the policy is told uses this pose: its position and yaw, the velocity
    measured from it (the change over the frame, as the runtime measures it), the
    yaw rate in its history, the leg bookkeeping and where perception puts what it
    detects (the camera's pose). Images are still taken from the TRUE pose, and
    physics, crashes, scoring and the critic use the truth.

    Per axis: white noise each frame, plus a slow drift (a first-order Gauss-Markov
    process with time constant drift_tau_s, drawn afresh each episode). Sized from
    SYSID_RESULTS.md's hover figures: position sd 2.3-3.7 mm, velocity sd
    0.010-0.015 m/s, yaw sd 0.96 deg. White position noise of 0.7 mm alone gives
    0.7 mm x sqrt(2) x 15 Hz = 0.015 m/s on the measured velocity; the drift is the
    rest of the position sd and barely touches the velocity."""
    pos_white_m: float = 0.0007     # sd per axis, each frame
    pos_drift_m: float = 0.003      # sd of the slow drift, per axis
    yaw_white_deg: float = 0.5
    yaw_drift_deg: float = 0.8
    drift_tau_s: float = 1.0

    def any(self) -> bool:
        return any(x > 0 for x in (self.pos_white_m, self.pos_drift_m, self.yaw_white_deg, self.yaw_drift_deg))


def world_boxes(env, w):
    """World w's boards and stands as world-frame boxes: centres (K, 3), rotations
    (K, 3, 3), half sizes (K, 3), the board each belongs to (K,). Ground truth: reward,
    crashes and images="noise"'s occlusion only."""
    cs, Rs, hss, owner = [], [], [], []
    for name, (o, R) in env.layouts[w].poses.items():
        board = env.boards[name]
        for c, hs in board.boxes + board.stands:
            cs.append(o + R @ c)
            Rs.append(R)
            hss.append(hs)
            owner.append(name)
    return np.array(cs), np.array(Rs), np.array(hss), np.array(owner)


def _clip_poly(q, axis, sign, lim):
    """Convex polygon q (N, 2) cut to sign * q[:, axis] <= lim."""
    out = []
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        da, db = sign * a[axis] - lim, sign * b[axis] - lim
        if da <= 0:
            out.append(a)
        if (da < 0 < db) or (db < 0 < da):
            out.append(a + (b - a) * (da / (da - db)))
    return np.array(out).reshape(-1, 2)


def _poly_area_centroid(q):
    """Area and centroid of polygon q (N, 2)."""
    x, y = q.T
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = cr.sum() / 2.0
    if abs(A) < 1e-9:
        return 0.0, q.mean(0)
    return abs(A), np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6.0 * A)


def box_clearance(p, cs, Rs, hss) -> float:
    """Distance from point p (3,), or the nearest of points p (M, 3), to the nearest box
    surface (negative inside one)."""
    d = np.atleast_2d(np.asarray(p, float))[:, None, :] - cs[None]    # (M, K, 3)
    q = np.abs(np.einsum("kji,mkj->mki", Rs, d)) - hss                # R^T (p - c), each box's frame
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=2)
    inside = np.minimum(q.max(axis=2), 0.0)
    return float(np.min(outside + inside))


class RefTrack:
    """World w's reference trajectory (crazyflow_env.reference_paths), outbound and
    return joined into one arc length: what FinalRacer would fly on the TRUE layout.
    Critic only."""

    def __init__(self, env, w):
        out, ret = env.reference_paths(w)
        legs = env.world_race(w).legs
        self.out, self.ret = out, ret
        n_out = sum(1 for l in legs if not l.back and l.kind != "finish")
        self.pts = np.concatenate([out.pts, ret.pts])
        self.cum = np.concatenate([out.cum, ret.cum + out.length])
        self.total = float(out.length + ret.length)
        # arc length where the path meets each opening (on its own path)
        self.s_leg = []
        for i, leg in enumerate(legs):
            path, s0 = (out, 0.0) if i < n_out else (ret, out.length)
            j = int(np.argmin(np.linalg.norm(path.pts - leg.centre, axis=1)))
            self.s_leg.append(s0 + float(path.cum[j]))
        self.s_leg = np.array(self.s_leg)
        # horizontal unit tangent, each path on its own (no corner at the turnaround)
        tans = []
        for path in (out, ret):
            t = np.gradient(path.pts, axis=0) if len(path.pts) > 1 else np.zeros_like(path.pts)
            t[:, 2] = 0.0
            tans.append(t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9))
        self.tan = np.concatenate(tans)

    def stretch(self, k):
        """Arc-length range of the leg flown to next (k: the course's next gate):
        from the previous opening to this one; past the last, the path's end."""
        lo = float(self.s_leg[k - 1]) if 0 < k <= len(self.s_leg) else (0.0 if k <= 0 else self.total)
        hi = float(self.s_leg[k]) if k < len(self.s_leg) else self.total
        return lo, hi

    def locate(self, p, k, s_prev=None, v=None):
        """Sample index of the drone's place on the path while flying to leg k: the
        nearest sample in leg k's stretch, within REF_BACK_M back and REF_FWD_M on
        from s_prev (None: anywhere in the stretch). Behind the unknown window the
        path runs out to the turn point and back over the same points, so ties are
        broken by arc continuity (REF_ARC_COST per metre from s_prev) and, when the
        drone is moving (v, m/s), against samples whose direction opposes it."""
        lo, hi = self.stretch(k)
        if s_prev is None:
            a, b = lo, hi
        else:
            base = min(max(s_prev, lo), hi)
            a, b = max(lo, base - REF_BACK_M), min(hi, base + REF_FWD_M)
        i0 = int(np.searchsorted(self.cum, a - 1e-9, side="left"))
        i1 = int(np.searchsorted(self.cum, b + 1e-9, side="right"))
        idx = np.arange(i0, i1)                          # the samples with a <= cum <= b
        if len(idx) == 0:
            return int(np.clip(np.searchsorted(self.cum, a), 0, len(self.cum) - 1))
        cost = np.linalg.norm(self.pts[idx] - p, axis=1)
        if s_prev is not None:
            cost = cost + REF_ARC_COST * np.abs(self.cum[idx] - base)
        if v is not None:
            vh = np.array([v[0], v[1], 0.0])
            sp = float(np.linalg.norm(vh))
            if sp > REF_MOVING_MS:
                cost = cost + REF_WRONG_WAY_COST * (self.tan[idx] @ (vh / sp) < 0.0)
        return int(idx[np.argmin(cost)])

    def index_at(self, s):
        return int(np.clip(np.searchsorted(self.cum, s), 0, len(self.cum) - 1))


def _turn(n, a):
    """Horizontal unit vector n turned by a rad about z."""
    c, s = math.cos(a), math.sin(a)
    v = np.array([c * n[0] - s * n[1], s * n[0] + c * n[1], 0.0])
    return v / max(np.linalg.norm(v), 1e-9)


@dataclass
class RewardConfig:
    score_weight: float = 1.0       # x Wrapper.score() points gained
    gate_bonus: float = 100.0       # per window passed; x k for the course's k-th window (gate_bonus_ramp)
    gate_bonus_ramp: bool = True    # False: the same gate_bonus for every window
    progress_weight: float = 10.0    # per metre closer to the next true opening
    crash_penalty: float = -50.0    # board contact, geofence, floor: episode over (train_racer.py's
                                    # --crash_penalty_start scales it with course progress)
    miss_penalty: float = -10.0     # crossed a window's plane outside its opening
    finish_bonus: float = 100.0     # x (1 - t / max_time_s) on finishing
    finish_bonus_min: float = 0.0   # ... but never less than this, however slow the finish
    step_penalty: float = -1     # per 66.7 ms frame
    crash_clearance_m: float = 0.06     # drone centre -> board/stand surface: nearer is a crash (Wrapper.py's --clearance-m is 0.05)
    close_call_penalty: float = -2.0    # per frame at the crash boundary; 0 at close_call_padding_m
    close_call_padding_m: float = 0.06  # measured from the crash boundary, so from crash_clearance_m off the surface
    slow_penalty: float = -0.5      # per frame when stopped; 0 at slow_speed_ms
    accel_penalty: float = 0.0      # per frame x |change in measured velocity / dt|^2 ((m/s^2)^2)
    action_rate_penalty: float = 0.0   # per frame x |a_t - a_t-1|^2 (the clipped network output)
    slow_speed_ms: float = 0.3      # measured speed under which the slow penalty applies (0: off)
    align_weight: float = 0.5       # per frame x cos(body x, the next leg's estimated normal)
    look_penalty: float = 0.0       # per frame the next opening goes undetected, x how far off the camera is (_look_away)
    stall_s: float = 3.0            # end the episode after this long without getting closer (0: off)
    stall_min_m: float = 0.10       # ... closer, by at least this, than its best to the next opening
    stall_penalty: float = 0.0      # paid when a stall ends the episode
    stall_as_crash: bool = False    # a stall pays crash_penalty instead (follows its schedule)
    timeout_as_failure: bool = False   # running out of time: terminated, pays crash_penalty
    info_weight: float = 0.0        # per metre the estimate of the leg flown to gets closer to the truth
    info_yaw_m_per_rad: float = 0.5  # ... its facing error counted as this many metres per radian
    blind_penalty: float = 0.0      # passing an outbound board no detection was folded into (flown on the map)
    blind_forfeit: bool = False     # ... and such a pass earns no gate bonus
    unseen_penalty: float = 0.0     # per frame at the next outbound board's opening while no detection
                                    # has been folded into its estimate; 0 at unseen_range_m from it
    unseen_range_m: float = 1.5
    finish_at_last_board: bool = True  # the course is complete past its last board (gate_1_back),
                                       # not the finish line: the finish gate is left out of the
                                       # course and its stage's points are paid at the last board

class RaceVecEnv:
    """n_worlds P5 races in one crazyflow Sim, each on its own random layout."""

    def __init__(self, n_worlds: int = 4, seed: int = 0, perturb: PerturbConfig = PerturbConfig(),
                 reward: RewardConfig = RewardConfig(), max_time_s: float = 20.0,
                 depth_width: int = 96, device: str = "cpu", images: str = "mjx",
                 splat_backend: str = "auto", contract: Optional[str] = None,
                 random_start: bool = False, random_start_prob: float = 1.0,
                 random_start_focus: float = 0.0,
                 noise: LayoutNoise = LayoutNoise(), dynamics: Optional[DynamicsConfig] = None,
                 state_noise: Optional[StateNoise] = None, takeoff_turn: bool = False):
        """images: what perception is handed.
             "mjx"    depth from MJX ray casting against the MuJoCo boards, depth_width
                      wide; no RGB (crazyflow_env.render_depth_all).
             "splat"  RGB + depth rendered from the Gaussian splat with each world's
                      boards moved to its layout (splat_worlds.py), at the contract's
                      size, with Wrapper.py's renderer: splat_backend gpu (gsplat),
                      cpu (numpy, slow) or auto.
             "noise"  no images: the true layout plus noise (see the module
                      docstring and `noise`); depth_width is unused.
        random_start: with probability random_start_prob, an episode starts at rest at
            a random point of the world's reference path (P5CourseEnv.reference_paths,
            the trajectory crazyflow_env draws), facing the next window, instead of at
            the layout's start. The legs before that point count as passed: the course,
            the racer and the points begin there (see _random_start), so no reward is
            paid for them. info["start_gate"] / info["start_points"]: the legs and points
            credited at each episode's start (0 from the layout's start).
        dynamics: every episode flies a new drone drawn from these ranges (delay, lag,
            gains, thrust, drag; ideal_prob of them Wrapper.py's SimDrone, none by default). None: always the
            nominal one.
        random_start_focus: the fraction of random starts placed on the stretch before one
            of FOCUS_LEG_NAMES (the window, the turnaround behind it, the first gate back),
            one of them drawn uniformly; the rest are drawn over the whole path.
        state_noise: the pose the policy and perception are told is the truth plus this
            (StateNoise: Vicon's noise); None: the exact pose.
        takeoff_turn: an episode from the layout's start first flies RLRacer's take-off
            turn (FinalRacer.face_command: hold the start, yaw to face LOOK_BEYOND_M past
            the first window's estimate, perception running), then the network flies. The
            turn's frames are steps like any other (time, reward), but the action passed
            in is replaced by the turn's: info["scripted"] marks those worlds, and
            train_racer leaves them out of the policy loss. Random starts already face
            their window and do not turn.
        """
        if images not in ("mjx", "splat", "noise"):
            raise ValueError("images %r: mjx, splat or noise" % images)
        self.images = images
        self.n = int(n_worlds)
        self.rcfg = reward
        self.max_time_s = float(max_time_s)
        self.dt = 1.0 / CONTROL_HZ
        self.env = P5CourseEnv(n_worlds=self.n, seed=seed, perturb=perturb, device=device,
                               sim_freq=SIM_FREQ, depth_width=depth_width, control=Control.attitude,
                               attitude_freq=SIM_FREQ, body_rate_freq=SIM_FREQ,
                               force_torque_freq=SIM_FREQ)
        self.sim = self.env.sim
        self.plant = HoverPlant(self.env.sim, dynamics=dynamics, seed=seed + 15485863)   # the firmware's hover loop on crazyflow
        self.commanders = [WrapperCommander(self.dt) for _ in range(self.n)]
        self.last_cmd = np.zeros((self.n, 4))           # the HoverCommand sent, for logs
        self.lim = Limits()
        self.box_mid = 0.5 * (ce.BOX_MIN + ce.BOX_MAX)
        self.box_half = 0.5 * (ce.BOX_MAX - ce.BOX_MIN)
        # one FinalRacer per world, used for its perception only (see the module docstring)
        self.racers = [racer_mod.FinalRacer(record_fpv=False, verbose=False) for _ in range(self.n)]
        self.map_priors = [dict(r.priors) for r in self.racers]     # each racer's unmirrored map
        self.noise = noise if images == "noise" else None
        self.noise_rng = np.random.default_rng(seed + 104729)
        self.board_off: List[Dict[str, tuple]] = [{} for _ in range(self.n)]   # board -> (dc, dyaw)
        self.tan_x = math.tan(math.radians(racer_mod.FOV_X_DEG) / 2)
        self.tan_y = self.tan_x * NOISE_ASPECT
        if self.noise is not None:
            # no images, and crashes never use MJX (_gaps): the boards need not exist in
            # MJX at all
            self.env.mjx_boards = False
        self.true_legs: List[Optional[list]] = [None] * self.n     # this world's legs (reward, critic)
        self.history = race_obs.MotionHistory(self.n)              # actions and motion, in the obs
        self.cobs = np.zeros((self.n, PRIV_DIM), np.float32)       # critic_obs(), as of the last obs
        self.courses: List[Optional[GateCourse]] = [None] * self.n
        self.specs: List[Optional[dict]] = [None] * self.n
        self.t = np.zeros(self.n)
        self.pts = np.zeros(self.n)                 # Wrapper.score() points so far
        self.dist = np.zeros(self.n)                # to the next true opening
        self.best_d = np.zeros(self.n)              # closest to it so far (stall check)
        self.best_t = np.zeros(self.n)              # when best_d last improved by stall_min_m
        self.seen = np.zeros(self.n, bool)
        self.ref: List[Optional[RefTrack]] = [None] * self.n   # reference trajectory (critic)
        self.ref_j = np.zeros(self.n, int)          # the drone's sample on it
        # every world's solid boxes (plates + stands) in world coordinates, for the
        # crashes and the close-call penalty: centres (K, 3),
        # rotations (K, 3, 3), half sizes (K, 3)
        self.obstacles: List[Optional[tuple]] = [None] * self.n
        self.clearance = np.full(self.n, np.inf)    # the drone -> its crash boundary (<0: crashed)
        # velocity as splat_hitl's runtime measures it: the change in position over
        # the last frame, zero on a run's first frame (not crazyflow's true velocity)
        self.vel = np.zeros((self.n, 3))
        # the pose as measured (StateNoise), from which self.vel is measured
        self.state_noise = state_noise if state_noise is not None and state_noise.any() else None
        self.state_rng = np.random.default_rng(seed + 130363)
        self.p_meas = np.zeros((self.n, 3))
        self.yaw_meas = np.zeros(self.n)
        self.drift_p = np.zeros((self.n, 3))
        self.drift_yaw = np.zeros(self.n)
        self._seed = seed
        self.random_start = bool(random_start)
        self.random_start_prob = float(random_start_prob)
        self.random_start_focus = float(random_start_focus)
        self.start_rng = np.random.default_rng(seed + 7919)
        self.start_gate = np.zeros(self.n, int)     # legs credited at the episode's start
        self.start_pts = np.zeros(self.n)           # ... and their points (beyond take-off's)
        # each reward term summed over the current episode, (n, len(REWARD_TERMS))
        self.ep_terms = np.zeros((self.n, len(REWARD_TERMS)))
        self.ep_blind = np.zeros((self.n, N_LEGS), bool)   # legs passed blind this episode (_blind)
        self.splat = None
        if images == "splat":
            from splat_worlds import SplatWorlds
            self.splat = SplatWorlds(self.env, backend=splat_backend, contract=contract)
        self.render_s = 0.0                         # time spent making images, for logs
        self.takeoff_turn = bool(takeoff_turn)

    def set_dynamics(self, dynamics: Optional[DynamicsConfig]):
        """The drones drawn from the next reset on; those in flight keep theirs."""
        self.plant.dynamics = dynamics

    def set_perturb(self, perturb: PerturbConfig):
        """How different the layouts drawn from now on are (each world's at its next reset).
        dz_m and the unknown window's holes must stay within what the env was built with:
        its boards and stands are made once."""
        self.env.cfg = perturb

    # ------------------------------------------------------------------ state
    def critic_obs(self) -> np.ndarray:
        """(n_worlds, PRIV_DIM): the critic's privileged inputs for the observation the last
        reset() / step() returned (see the module docstring). Never a policy input."""
        return self.cobs.copy()

    def _critic_obs(self, p, yaw) -> np.ndarray:
        vel = np.asarray(self.sim.data.states.vel[:, 0], float)       # the TRUE velocity
        c, s = np.cos(yaw), np.sin(yaw)

        def body(x):                                                # (n, ..., 3) world -> body
            return np.stack([c * x[..., 0] + s * x[..., 1], -s * x[..., 0] + c * x[..., 1], x[..., 2]], -1)

        # the leg the racer flies to now, as in build_obs() but the TRUE opening
        nxt = np.zeros((self.n, 6))
        for w in range(self.n):
            k = self.racers[w].leg
            if k < len(self.true_legs[w]):
                tl = self.true_legs[w][k]
                d, nrm = tl.centre - p[w], racer_mod.horiz_unit(tl.normal)
                nxt[w, :3] = np.clip(np.array([c[w] * d[0] + s[w] * d[1], -s[w] * d[0] + c[w] * d[1], d[2]]) / 2.0, -2, 2)
                nxt[w, 3:5] = c[w] * nrm[0] + s[w] * nrm[1], -s[w] * nrm[0] + c[w] * nrm[1]
                nxt[w, 5] = np.clip(-d @ nrm / 2.0, -2, 2)
        out = np.concatenate([body(vel) / 1.5, nxt, self._ref_features(p, yaw),
                              self.plant.params()], 1)
        return out.astype(np.float32)

    def _ref_features(self, p, yaw) -> np.ndarray:
        """(n, REF_DIM): the reference trajectory at each drone's place on it (critic)."""
        out = np.zeros((self.n, REF_DIM))
        na = len(REF_AHEAD_M)
        ahead = np.asarray(REF_AHEAD_M)
        for w in range(self.n):
            R = self.ref[w]
            if R is None:
                continue
            j = self.ref_j[w]
            s = R.cum[j]
            ia = np.minimum(np.searchsorted(R.cum, s + ahead), len(R.cum) - 1)
            # rows: drone - its point, the points ahead - drone, the tangent; then world -> body
            d = np.empty((na + 2, 3))
            d[0] = p[w] - R.pts[j]
            d[1:na + 1] = R.pts[ia] - p[w]
            d[na + 1] = R.tan[j]
            c, sn = math.cos(yaw[w]), math.sin(yaw[w])
            bx = c * d[:, 0] + sn * d[:, 1]
            by = -sn * d[:, 0] + c * d[:, 1]
            o = out[w]
            o[0] = (R.total - s) / max(R.total, 1e-9)
            o[1:4] = (bx[0] / 0.5, by[0] / 0.5, d[0, 2] / 0.5)
            o[4:4 + 3 * na] = np.stack([bx[1:na + 1], by[1:na + 1], d[1:na + 1, 2]], 1).ravel() / 2.0
            o[4 + 3 * na:6 + 3 * na] = (bx[-1], by[-1])
        np.clip(out[:, 1:4 + 3 * na], -2.0, 2.0, out=out[:, 1:4 + 3 * na])
        return out

    def _alignment(self, yaw) -> np.ndarray:
        """(n,) cos of the angle between each drone's body x axis and the ESTIMATED normal
        of the leg its racer flies to now (horizontal); 0 once the race is done."""
        out = np.zeros(self.n)
        for w in range(self.n):
            r = self.racers[w]
            if r.leg < len(r.race.legs):
                nrm = race_obs.peek_estimate(r, r.leg).n      # never creates one
                out[w] = (math.cos(yaw[w]) * nrm[0] + math.sin(yaw[w]) * nrm[1]) / max(math.hypot(nrm[0], nrm[1]), 1e-9)
        return out

    def _look_away(self, p, yaw) -> np.ndarray:
        """(n,) how far each camera points off the opening its racer flies to, where that
        costs a detection (see "look" in the module docstring): 0 when the finder would
        detect it, or could not by turning or climbing; at most 1."""
        out = np.zeros(self.n)
        side_edge, up_edge = math.atan(self.tan_x), math.atan(self.tan_y)   # the image's edges
        Rc = self._cam_R()                                  # the cameras as they are, tilted
        for w in range(self.n):
            r = self.racers[w]
            leg = r.next_leg
            if leg is None or leg.kind == "finish" or self.seen[w]:
                continue
            e = race_obs.peek_estimate(r, r.leg)            # never creates one
            if e.frozen or -e.along(p[w]) <= racer_mod.NO_DETECT_RANGE:
                continue                                    # _find_opening() would not look
            if self._finder_sees(w, r.leg, p[w], yaw[w], Rc[w]) is not None:
                continue                                    # detected, but locate() refused it
            c = self.true_legs[w][r.leg].centre
            d = c - p[w]
            bearing = math.atan2(d[1], d[0])
            if self._finder_sees(w, r.leg, np.array([p[w, 0], p[w, 1], c[2]]), bearing) is None:
                continue                                    # no turn or climb would help
            off = abs(racer_mod.wrap_pi(bearing - yaw[w]))
            up = abs(math.atan2(d[2], math.hypot(d[0], d[1])))      # the camera is level
            side = (LOOK_EDGE_COST * off / side_edge if off < side_edge else
                    LOOK_EDGE_COST + (1.0 - LOOK_EDGE_COST) * (off - side_edge) / (math.pi - side_edge))
            high = min(up / up_edge, 1.0)
            out[w] = 1.0 - (1.0 - side) * (1.0 - high)
        return out

    def _cam_R(self) -> np.ndarray:
        """(n, 3, 3) each drone's TRUE camera -> world rotation (x right, y down, z forward),
        roll and pitch included: the camera looks along the body's x, at its centre."""
        Rb = Rotation.from_quat(np.asarray(self.sim.data.states.quat[:, 0])).as_matrix()
        return np.stack([-Rb[:, :, 1], -Rb[:, :, 2], Rb[:, :, 0]], axis=2)

    def _states(self):
        """Position, MEASURED velocity (self.vel, see __init__) and yaw of every world."""
        st = self.sim.data.states
        p = np.asarray(st.pos[:, 0], float)
        yaw = Rotation.from_quat(np.asarray(st.quat[:, 0])).as_euler("xyz")[:, 2]
        return p, self.vel.copy(), yaw

    def _measure(self, p, yaw, mask=None, fresh=False):
        """The pose Vicon reports for the worlds in mask (default all), from the TRUE p, yaw:
        StateNoise's white noise plus its drift, which moves on by one frame (fresh: drawn
        anew, at an episode's start). Returns every world's measured (p (n, 3), yaw (n,))."""
        mask = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        sn = self.state_noise
        if sn is None:
            self.p_meas[mask], self.yaw_meas[mask] = p[mask], yaw[mask]
            return self.p_meas.copy(), self.yaw_meas.copy()
        k = int(mask.sum())
        rng = self.state_rng
        ys, yw = math.radians(sn.yaw_drift_deg), math.radians(sn.yaw_white_deg)
        if fresh:                                       # the drift's stationary spread
            self.drift_p[mask] = rng.normal(0.0, sn.pos_drift_m, (k, 3))
            self.drift_yaw[mask] = rng.normal(0.0, ys, k)
        else:
            a = math.exp(-self.dt / max(sn.drift_tau_s, 1e-6))
            b = math.sqrt(1.0 - a * a)
            self.drift_p[mask] = a * self.drift_p[mask] + b * rng.normal(0.0, sn.pos_drift_m, (k, 3))
            self.drift_yaw[mask] = a * self.drift_yaw[mask] + b * rng.normal(0.0, ys, k)
        self.p_meas[mask] = p[mask] + self.drift_p[mask] + rng.normal(0.0, sn.pos_white_m, (k, 3))
        self.yaw_meas[mask] = racer_mod.wrap_pi(yaw[mask] + self.drift_yaw[mask] + rng.normal(0.0, yw, k))
        return self.p_meas.copy(), self.yaw_meas.copy()

    def measured(self):
        """What the policy was last told: measured position, velocity and yaw (n, ...)."""
        return self.p_meas.copy(), self.vel.copy(), self.yaw_meas.copy()

    def _policy_state(self, w, p, v, yaw):
        """What Wrapper.py hands a policy: no gate fields."""
        return PolicyState(t_s=float(self.t[w]), position_m=p[w].copy(), velocity_ms=v[w].copy(),
                           yaw_rad=float(yaw[w]))

    # ------------------------------------------------------------------ lifecycle
    def reset(self, mask=None) -> np.ndarray:
        """New layouts for the worlds in mask (default all); returns every world's obs."""
        first = mask is None and self.courses[0] is None
        mask = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        self.env.reset(seed=self._seed if first else None, mask=mask)
        self.vel[mask] = 0.0                             # a run's first frame: nothing measured yet
        self.history.reset(mask)                         # ... and no action sent yet
        if self.splat is not None:                       # the splat follows the new layouts
            for w in np.flatnonzero(mask):
                self.splat.set_layout(w, self.env.layouts[w])
        self.start_gate[mask] = 0
        for w in np.flatnonzero(mask):
            self.ref[w] = RefTrack(self.env, w)          # the new layout's reference trajectory
        starts = {}
        if self.random_start:
            for w in np.flatnonzero(mask):
                self.obstacles[w] = self._world_boxes(w)     # the clearance test needs them
                if self.start_rng.random() < self.random_start_prob:
                    st = self._random_start(w)
                    if st is not None:
                        starts[w] = st
            if starts:
                ws = list(starts)
                self.env.place_drones(ws, [starts[w][0] for w in ws], [starts[w][1] for w in ws])
        p, v, yaw = self._states()
        pm, ym = self._measure(p, yaw, mask, fresh=True)    # what the policy is told (StateNoise)
        for w in np.flatnonzero(mask):
            spec = self.env.course_spec(w)
            self.specs[w] = spec
            self.true_legs[w] = self.env.world_race(w).legs
            if self.noise is not None:                     # this episode's error, per board
                nz = self.noise
                self.board_off[w] = {
                    l.name.replace("_back", ""): (
                        self.noise_rng.normal(0.0, 1.0, 3) * np.array([nz.pos_m, nz.pos_m, nz.z_m]),
                        math.radians(self.noise_rng.normal(0.0, nz.yaw_deg)))
                    for l in self.true_legs[w] if l.kind != "finish"}
            if len(self.true_legs[w]) != N_LEGS:
                raise ValueError("world %d has %d legs, N_LEGS says %d" % (w, len(self.true_legs[w]), N_LEGS))
            gates = spec["gates"]
            if self.rcfg.finish_at_last_board and self.true_legs[w][-1].kind == "finish":
                gates = gates[:-1]                         # complete past the last board
            self.courses[w] = GateCourse([Gate.from_dict(g) for g in gates])
            # a mirrored window is mirrored on the racer's map too: the map says roughly where
            # it is, as on race day (from the real map locate() would reject every detection:
            # the window is up to 0.75 m and 60 deg off)
            mirrored = self.env.layouts[w].mirrored
            # ... and on the curriculum's easier courses (PerturbConfig.spread) it says where that
            # course's windows are before they were moved and turned
            self.racers[w].priors = {name: (c.copy(), n.copy()) for name, (c, n) in
                                     self.env.layouts[w].nominal.items()} or {
                name: (c * ce.MIRROR_X, n * ce.MIRROR_X) if name in mirrored else (c, n)
                for name, (c, n) in self.map_priors[w].items()}
            self.racers[w].reset()
            k = starts[w][2] if w in starts else 0
            self.racers[w].facing = self.takeoff_turn and k == 0     # the take-off turn first
            # a random start: the legs before it count as flown, for the course
            # (only its next gate is armed), the racer (the leg it looks for) and the points
            self.courses[w].next_index = k
            self.racers[w].leg = k
            self.start_gate[w] = k
            self.ep_terms[w] = 0.0
            self.ep_blind[w] = False
            self.t[w] = 0.0
            self.pts[w] = score(spec, k)[0]
            self.start_pts[w] = self.pts[w] - score(spec, 0)[0]
            self.dist[w] = self.courses[w].distance_to_next(p[w])
            # a random start knows its arc length; the layout's start is the path's beginning
            self.ref_j[w] = (self.ref[w].index_at(starts[w][3]) if w in starts
                             else self.ref[w].locate(p[w], k))
            self.best_d[w] = self.dist[w]
            self.best_t[w] = 0.0
            self.obstacles[w] = self._world_boxes(w)
            self.clearance[w] = self._clearance(w, p[w]) - self.rcfg.crash_clearance_m
            self.commanders[w].reset(ym[w], pm[w, 2])       # the runtime's hold_altitude_m, from Vicon
            self.last_cmd[w] = (0.0, 0.0, 0.0, pm[w, 2])
        self.plant.reset(mask)                           # and a new drone, with `dynamics`
        self.history.observe(pm, v, ym, self.dt, mask)
        self._perceive(mask, p, yaw, pm, v, ym)
        return self._obs(pm, v, ym, p, yaw)

    def _passed(self, w) -> int:
        """Openings of world w's full course (spec["gates"], the finish included) counted as
        passed: with finish_at_last_board a complete course counts the finish too, so
        Wrapper.score() pays the last stage."""
        c = self.courses[w]
        return len(self.specs[w]["gates"]) if c.complete else c.passed

    # ------------------------------------------------------------------ random starts
    def _random_start(self, w):
        """A start partway along world w's reference path: (position, yaw, next leg, arc length), or
        None if no sample passes the checks (the layout's start is used then).

        A point is drawn uniformly by arc length over the outbound and return paths
        (with probability random_start_focus, over the stretch before one of
        FOCUS_LEG_NAMES only, for the first half of the tries).
        The next leg is the first whose opening the path reaches after that point
        (outbound legs on the outbound path, the run back and the finish on the
        return). The point must be START_BEFORE_M[kind] before that opening's plane,
        START_AFTER_M past the previous one, and START_CLEAR_M from every board and
        stand. The yaw faces LOOK_BEYOND_M past the next window, as flyby() looks,
        +- START_YAW_JITTER_DEG. Ground truth (the true layout) is used only to
        place the drone, never as a policy input."""
        R = self.ref[w]
        out, ret = R.out, R.ret
        legs = self.env.layouts[w].race.legs
        # arc length (outbound, then return + out.length) where the path meets each opening
        s_leg = list(R.s_leg)
        total = R.total
        lo, hi = 0.0, total
        focus = [i for i, l in enumerate(legs) if l.name in FOCUS_LEG_NAMES]
        if focus and self.start_rng.random() < self.random_start_focus:
            # a focused start: on the stretch between the previous opening and this one
            k = int(self.start_rng.choice(focus))
            lo, hi = (s_leg[k - 1] if k > 0 else 0.0), s_leg[k]
        for i in range(START_TRIES):
            if i == START_TRIES // 2:
                lo, hi = 0.0, total                         # a focused stretch too tight: anywhere
            s = float(self.start_rng.uniform(lo, hi))
            p = out.at(s) if s < out.length else ret.at(s - out.length)
            k = next((i for i, sl in enumerate(s_leg) if sl > s), None)
            if k is None:
                continue                                    # past the finish
            if legs[k].kind == "finish" and self.rcfg.finish_at_last_board:
                continue                                    # past the last board: nothing left to fly
            kind = "unknown_back" if (legs[k].kind == "unknown" and legs[k].back) else legs[k].kind
            if legs[k].along(p) > -START_BEFORE_M.get(kind, 0.40):
                continue
            if k > 0 and legs[k - 1].along(p) < START_AFTER_M:
                continue
            if not np.all((p > ce.BOX_MIN + 0.05) & (p < ce.BOX_MAX - 0.05)):
                continue
            if self._clearance(w, p) < START_CLEAR_M:
                continue
            look = legs[k].centre + LOOK_BEYOND_M * legs[k].normal - p
            if np.linalg.norm(look[:2]) < 0.2:
                look = legs[k].normal
            yaw = math.atan2(look[1], look[0]) + math.radians(
                self.start_rng.uniform(-START_YAW_JITTER_DEG, START_YAW_JITTER_DEG))
            return p.copy(), yaw, k, s
        return None

    # ------------------------------------------------------------------ obstacles (reward only)
    def _world_boxes(self, w):
        """World w's boards and stands as world-frame boxes (centres, rotations, half sizes,
        owner). Ground truth: for crashes, the close-call reward and the perception model's
        occlusion test only, never an input."""
        return world_boxes(self.env, w)

    def _gaps(self, p0, p) -> np.ndarray:
        """(n,) how far each drone stayed from its crash boundary (m; negative: it crashed):
        the closest its centre came to a board or stand box of its world on the straight
        line p0 -> p, less crash_clearance_m. Swept, as Wrapper.py's CollisionMonitor is,
        so a fast drone cannot skip past an edge between two frames. Where the whole line
        is sure to be clear of the close-call padding, only p is measured."""
        rc = self.rcfg
        out = np.empty(self.n)
        for w in range(self.n):
            d = self._clearance(w, p[w])
            length = float(np.linalg.norm(p[w] - p0[w]))
            if d - length < rc.crash_clearance_m + rc.close_call_padding_m:
                m = max(1, int(math.ceil(length / SWEEP_STEP_M)))
                d = self._clearance(w, p0[w] + np.linspace(0.0, 1.0, m + 1)[:, None] * (p[w] - p0[w]))
            out[w] = d - rc.crash_clearance_m
        return out

    def _clearance(self, w, p):
        """Distance from point p (or the nearest of several, (M, 3)) to the nearest of world w's
        boxes (negative inside one)."""
        return box_clearance(p, *self.obstacles[w][:3])

    # ------------------------------------------------------------------ perception (FinalRacer)
    def image(self, w, p, yaw, depth_all=None, cam_R=None):
        """World w's camera image now: (rgb or None, depth (H, W) metres).

        Both sources are the camera at the drone's position with its full attitude
        (cam_R, camera -> world; default the drone's true one, _cam_R()), as the
        HITL renders it. The racer is told the yaw only and back-projects with its
        own estimate of the roll and pitch (policy.TiltEstimate), as in flight.
        MJX: only the boxes' depth, no RGB; depth_all is the (n_worlds, H, W) stack
        render_depth_all made for this frame. Splat: rendered at p and that attitude."""
        if cam_R is None:
            cam_R = self._cam_R()[w]
        if self.splat is None:
            if depth_all is None:
                depth_all = self.env.render_depth_all(positions=p, rotations=self._cam_R())
            return None, depth_all[w]
        t0 = time.perf_counter()
        Rb = np.stack([cam_R[:, 2], -cam_R[:, 0], -cam_R[:, 1]], axis=1)    # body FLU -> world
        rgb, dep = self.splat.render(w, p[w], yaw[w], rpy=Rotation.from_matrix(Rb).as_euler("xyz"))
        self.render_s += time.perf_counter() - t0
        return rgb, dep

    def _blind(self, w, k) -> bool:
        """Was world w's leg k flown through without a detection: an outbound board whose
        estimate no detection was folded into (still the map's prior; a lone detection
        waiting for a second to agree does not count)? Never for the run back (its estimate
        starts from the outbound measurement) or the finish (not a board)."""
        leg = self.true_legs[w][k]
        if leg.back or leg.kind == "finish":
            return False
        e = self.racers[w].est.get(k)
        return e is None or e.detections == 0

    def _unseen(self, p) -> np.ndarray:
        """(n,) how near each drone is to the next leg's TRUE opening while that leg would be
        flown blind (_blind: an outbound board no detection was folded into yet), before its
        plane: 1 at the opening, falling to 0 at unseen_range_m. 0 otherwise."""
        out = np.zeros(self.n)
        rng = max(self.rcfg.unseen_range_m, 1e-6)
        for w in range(self.n):
            k = self.racers[w].leg
            if k >= len(self.true_legs[w]) or not self._blind(w, k):
                continue
            tl = self.true_legs[w][k]
            if tl.along(p[w]) >= 0.0:
                continue                                    # through its plane already
            out[w] = max(0.0, 1.0 - float(np.linalg.norm(p[w] - tl.centre)) / rng)
        return out

    def _estimate_error(self, w, k) -> float:
        """World w's racer: how far its estimate of leg k is from the TRUE opening (m):
        the centre's error plus the facing's (info_yaw_m_per_rad per radian). 0 past
        the last leg and for the finish (its estimate is the map, never looked for)."""
        r = self.racers[w]
        if k >= len(self.true_legs[w]) or self.true_legs[w][k].kind == "finish":
            return 0.0
        e = race_obs.peek_estimate(r, k)                # never creates one
        tl = self.true_legs[w][k]
        da = math.atan2(e.n[1], e.n[0]) - math.atan2(tl.normal[1], tl.normal[0])
        da = abs(math.atan2(math.sin(da), math.cos(da)))
        return float(np.linalg.norm(e.c - tl.centre)) + self.rcfg.info_yaw_m_per_rad * da

    def _perceive(self, mask, p, yaw, pm, v, ym):
        """FinalRacer.act()'s leg bookkeeping, then its perception, for the worlds in mask:
        updates the racers' estimates and self.seen. p, yaw: the TRUE pose (the camera's
        image is taken from it); pm, v, ym: the measured pose and velocity (StateNoise),
        all the racer is told."""
        t0 = time.perf_counter()
        # the camera at each drone's position, with its full attitude (see image())
        Rc = self._cam_R()
        depth = (self.env.render_depth_all(positions=p, rotations=Rc)
                 if self.images == "mjx" else None)
        self.render_s += time.perf_counter() - t0
        for w in np.flatnonzero(mask):
            r = self.racers[w]
            state = self._policy_state(w, pm, v, ym)
            r.tilt.update(v[w], self.t[w])                  # as act() does, before perception
            # the leg bookkeeping act() keeps (crossing the ESTIMATED plane), the
            # freeze follow_leg() applies D_COMMIT before the opening, and the mode
            leg = race_obs.advance_legs(r, pm[w])
            if leg is None:
                self.seen[w] = False
                continue
            # ---- act()'s perception lines, verbatim in effect -------------------
            det = None
            if leg.kind not in ("racing", "unknown"):
                self.seen[w] = False
                continue
            if self.noise is not None:
                seen = self._noisy_estimate(w, r, p[w], yaw[w], pm[w], ym[w], Rc[w])
            else:
                rgb, dep = self.image(w, p, yaw, depth, Rc[w])
                if leg.kind == "racing":
                    det = r.detect_window(rgb, dep, state)
                else:
                    det = r.find_gap(rgb, dep, state)
                seen = None if det is None else r.locate(det, dep, state)
            # -------------------------------------------------------------------
            self.seen[w] = seen is not None

    def _finder_sees(self, w, k, p, yaw, cam_R=None):
        """_sight() for a drone before leg k's TRUE plane and within NOISE_RANGE_M of it;
        None (no detection) elsewhere."""
        tl = self.true_legs[w][k]
        d = tl.centre - p
        if d[0] * tl.normal[0] + d[1] * tl.normal[1] <= 0.0:
            return None                                     # past its plane
        Rc = perception.cam_to_world_rot(yaw) if cam_R is None else cam_R
        rng_ = float(d @ Rc[:, 2])                          # depth along the optical axis
        if rng_ <= 1e-6 or rng_ > NOISE_RANGE_M:
            return None
        return self._sight(w, k, p, yaw, Rc)

    def _sight(self, w, k, p, yaw, cam_R=None):
        """Would the finder get a detection of world w's leg k from a camera at p? cam_R:
        its camera -> world rotation (x right, y down, z forward); None: level at yaw.
        None: no. Otherwise (u_ok, v_ok, normal_ok): the image axes (horizontal,
        vertical) its position is trusted along, as perception._clip_trust() gives them,
        and whether its plane is good enough to steer by (not a partial view).

        The TRUE hole (the opening of a racing window; the bounding box of the unknown
        window's) is projected, cut to the image, and put to the finder's own tests:
          * what is left must hold a circle of MIN_RADIUS_M (this also refuses a board
            seen too obliquely);
          * cut along one axis, at least SEEN_MIN of the hole's extent along it must
            be in view (under SEEN_FRAC: a partial view, its normal unused); cut along
            both (a corner), no detection;
          * an axis the frame cuts is not trusted; the other one only if the rest is a
            rectangle whose centroid the cut does not move. The unknown window's hole
            is irregular, so any cut refuses it;
          * at most OCCLUDED_MAX of what is left may be behind another board or stand."""
        name = self.true_legs[w][k].name.replace("_back", "")
        lay = self.env.layouts[w]
        board = self.env.boards.get(name) or self.env.variants[lay.variant]
        o, R = lay.poses[board.name]
        if board.holes:                                     # [0] is the flyable one (board frame: y left, z up)
            hs = np.array([h for h in board.holes if h is board.holes[0] or
                           (not board.measured and ce._overlaps(h, board.holes[0]))])   # + random lobes
            (y0, z0), (y1, z1) = hs[:, :2].min(0), hs[:, 2:].max(0)
        else:
            (hw, hh), (_, oy, oz) = np.asarray(board.opening_wh) / 2.0, board.opening_offset
            y0, z0, y1, z1 = oy - hw, oz - hh, oy + hw, oz + hh
        q = np.array([(0.0, y0, z0), (0.0, y1, z0), (0.0, y1, z1), (0.0, y0, z1)]) @ R.T + o - p
        Rc = perception.cam_to_world_rot(yaw) if cam_R is None else np.asarray(cam_R, float)
        qc = q @ Rc                                         # camera frame: x right, y down, z forward
        fwd = qc[:, 2]                                      # depth along the optical axis
        if fwd.min() < 0.05:
            return None
        # the image plane at unit depth: x right, y down
        img = qc[:, :2] / fwd[:, None]
        tx, ty = self.tan_x, self.tan_y
        for axis, sign, lim in ((0, 1, tx), (0, -1, tx), (1, 1, ty), (1, -1, ty)):
            img = _clip_poly(img, axis, sign, lim)
            if len(img) < 3:
                return None
        lo, hi = img.min(0), img.max(0)
        size = hi - lo
        depth = float(fwd.mean())
        if 0.5 * size.min() * depth < perception.MIN_RADIUS_M:
            return None

        def on_frame(axis, sign, lim):                      # share of the hole's side the frame cuts
            on = img[np.abs(sign * img[:, axis] - lim) < 1e-9, 1 - axis]
            return (np.ptp(on) if len(on) else 0.0) / size[1 - axis] > perception.CLIP_MAX

        sides = {(0, 1): on_frame(0, 1, tx), (0, -1): on_frame(0, -1, tx),
                 (1, 1): on_frame(1, 1, ty), (1, -1): on_frame(1, -1, ty)}
        cut = (sides[0, 1] or sides[0, -1], sides[1, 1] or sides[1, -1])
        seen = 1.0
        if any(cut):
            area, cen = _poly_area_centroid(img)
            # the fill of the bounding box aligned with the board (perception._clip_trust)
            box = np.prod([np.ptp(a) for a in perception.roll_aligned(img[:, 0], img[:, 1], Rc)])
            if all(cut) or board.holes or area / box < perception.RECT_FILL:
                return None
            ax = 0 if cut[0] else 1                         # the cut axis; the other may be trusted
            # perception._seen_frac: the share of the hole's extent along the cut axis left
            # in view, measured on the board (board frame: y along it, z up)
            ray = np.column_stack([img, np.ones(len(img))]) @ Rc.T
            t = ((o - p) @ R[:, 0]) / (ray @ R[:, 0])
            yz = ((p + t[:, None] * ray - o) @ R)[:, 1:]
            full = (y1 - y0, z1 - z0)[ax]
            seen = np.ptp(yz[:, ax]) / full
            if seen < perception.SEEN_MIN:
                return None
            rest = img                                      # crop a little more on the cut sides
            for sign in (1, -1):
                if sides[ax, sign]:
                    edge = hi[ax] if sign > 0 else -lo[ax]
                    rest = _clip_poly(rest, ax, sign, edge - perception.CROP_FRAC * size[ax])
            if len(rest) < 3:
                return None
            moved = abs(_poly_area_centroid(rest)[1][1 - ax] - cen[1 - ax]) * depth
            if moved > perception.CROP_TOL_M:
                return None
        if self._occluded(w, board.name, o, R[:, 0], p, Rc, lo, hi) > OCCLUDED_MAX:
            return None
        return not cut[0], not cut[1], seen >= perception.SEEN_FRAC

    def _occluded(self, w, board_name, o, n, p, Rc, lo, hi) -> float:
        """The share of the image box lo..hi (unit depth, camera Rc; the visible hole of the
        board at o, normal n) in which another board or a stand is nearer than that board."""
        cs, Rs, hss, owner = self.obstacles[w]
        g = (np.arange(OCCLUSION_GRID) + 0.5) / OCCLUSION_GRID
        x, y = (v.ravel() for v in np.meshgrid(lo[0] + g * (hi[0] - lo[0]), lo[1] + g * (hi[1] - lo[1])))
        ray = np.stack([x, y, np.ones_like(x)], 1) @ Rc.T  # world directions, unit camera depth
        t_board = ((o - p) @ n) / (ray @ n)                 # ... meet the board's plane here
        keep = (owner != board_name) & (np.linalg.norm(cs - p, axis=1) - np.linalg.norm(hss, axis=1)
                                        < np.linalg.norm(ray * t_board[:, None], axis=1).max())
        if not keep.any():
            return 0.0
        Rk, hk = Rs[keep], hss[keep]
        a = np.einsum("kji,kj->ki", Rk, p - cs[keep])[:, None, :]      # the camera, each box's frame
        d = np.einsum("kji,rj->kri", Rk, ray)
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        t1, t2 = (-hk[:, None] - a) / d, (hk[:, None] - a) / d
        near, far = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
        hit = (near <= far) & (far > 0.0) & (near < t_board)
        return float(hit.any(0).mean())

    def _noisy_estimate(self, w, r, p, yaw, pm=None, ym=None, cam_R=None):
        """images="noise": if the racer would look and the finder would see the opening
        (_finder_sees), measure it with noise (LayoutNoise) and hand that to the racer's own
        locate(), which accepts or rejects it and folds it in. Returns the new centre, or
        None (not seen, or rejected), as locate() does. p, yaw: the TRUE pose (what the
        camera sees); pm, ym: the measured one (StateNoise; default the true one), which the
        racer decides by and which places the measurement, as a real detection is placed
        from the camera's reported pose. cam_R: the TRUE camera -> world rotation (tilted;
        None: level at yaw); the measurement is placed with the racer's own estimate of the
        tilt (policy.TiltEstimate) instead, so a wrong guess moves and tilts it, and a board
        that then looks tilted past perception.MAX_TILT is refused, as the finder refuses it."""
        pm = p if pm is None else pm
        ym = yaw if ym is None else ym
        e = r.estimate(r.leg)
        if e.frozen or -e.along(pm) <= racer_mod.NO_DETECT_RANGE:
            return None                                     # _find_opening() would not look
        Rt = perception.cam_to_world_rot(yaw) if cam_R is None else np.asarray(cam_R, float)
        trust = self._finder_sees(w, r.leg, p, yaw, Rt)
        if trust is None:
            return None
        tl = self.true_legs[w][r.leg]
        n_t = np.array([tl.normal[0], tl.normal[1], 0.0])
        n_t /= max(np.linalg.norm(n_t), 1e-9)
        d = tl.centre - p
        nz = self.noise
        dist = float(np.linalg.norm(d))
        dh = np.array([d[0], d[1], 0.0])
        cos_v = max(abs(float(dh @ n_t)) / max(np.linalg.norm(dh), 1e-9), 0.3)   # 1: square on
        sd = (nz.jitter_m + nz.jitter_per_m * dist) / cos_v
        sd_yaw = math.radians(nz.jitter_yaw_deg + nz.jitter_yaw_per_m_deg * dist) / cos_v
        dc, dyaw = self.board_off[w][tl.name.replace("_back", "")]
        off = dc + self.noise_rng.normal(0.0, sd, 3)
        along = (off @ n_t) * n_t
        in_plane = off - along                              # sideways and up: kept in the hole
        r_max = max(min(tl.width_m, tl.height_m) / 2.0 - DRONE_RADIUS_M, 0.0)
        in_plane *= min(1.0, r_max / max(float(np.linalg.norm(in_plane)), 1e-9))
        m_c = tl.centre + along + in_plane
        m_n = _turn(n_t, dyaw + self.noise_rng.normal(0.0, sd_yaw))
        # seen from the true camera, placed from the one the racer believes in: Vicon's
        # position and yaw, and its own guess of the roll and pitch. The error between the
        # two moves (and turns) the measurement with it
        M = r.tilt.camera_R(float(ym)) @ Rt.T
        m_c = pm + M @ (m_c - p)
        m_n = M @ m_n
        if abs(float(m_n[2])) > perception.MAX_TILT:
            return None                                     # the board looks tilted: no detection
        m_n = np.array([m_n[0], m_n[1], 0.0]) / max(math.hypot(m_n[0], m_n[1]), 1e-9)
        trust, normal_ok = trust[:2], trust[2]
        det = {"centre": m_c, "centroid": m_c, "normal": m_n, "trust": trust, "range_m": dist,
               "normal_ok": normal_ok,
               # the image's horizontal and vertical on the (upright) board
               "axes": (np.array([m_n[1], -m_n[0], 0.0]), np.array([0.0, 0.0, -1.0]))}
        seen = r.locate(det, None, None)
        if seen is not None and not self.noise.fuse and all(trust) and normal_ok:
            e.c, e.n = m_c.copy(), m_n.copy()               # each detection replaces the estimate
            seen = e.c.copy()
        return seen

    # ------------------------------------------------------------------ observation
    def _obs(self, p, v, yaw, p_true=None, yaw_true=None) -> np.ndarray:
        """Every world's observation (race_obs.build_obs, the one RLRacer builds) from the
        measured p, v, yaw; also updates the critic's privileged inputs (critic_obs()) to
        match it, from the TRUE pose (p_true, yaw_true; default the measured one)."""
        self.cobs = self._critic_obs(p if p_true is None else p_true, yaw if yaw_true is None else yaw_true)
        past = self.history.features()
        return np.stack([race_obs.build_obs(self.racers[w], p[w], v[w], yaw[w], self.seen[w], past[w])
                         for w in range(self.n)])

    # ------------------------------------------------------------------ the step
    def step(self, actions):
        a = np.clip(np.asarray(actions, float).reshape(self.n, ACT_DIM), -1.0, 1.0)
        rc = self.rcfg
        p0, v0, yaw0 = self._states()
        pm0, ym0 = self.p_meas.copy(), self.yaw_meas.copy()     # what the runtime was told

        # 0. the take-off turn (takeoff_turn): its command replaces the action, as RLRacer's
        # does, scaled back to an action, so the history the network sees is what was sent
        scripted = np.zeros(self.n, bool)
        for w in range(self.n):
            r = self.racers[w]
            if not r.facing:
                continue
            out = r.face_command(self._policy_state(w, pm0, self.vel, ym0), pm0[w], ym0[w], float(self.t[w]))
            if out is None:
                continue
            v_world, yaw_rate = out
            a[w, :3] = racer_mod.world_to_body(v_world, ym0[w]) / race_obs.ACTION_SCALE
            a[w, 3] = yaw_rate / race_obs.MAX_YAW_RATE
            a[w] = np.clip(a[w], -1.0, 1.0)
            scripted[w] = True

        # 1. the command Wrapper.py would send for this action, from each drone's own pose
        # (as Vicon reports it: the runtime turns the body command by the measured yaw)
        cmds = [self.commanders[w].command(a[w], ym0[w]) for w in range(self.n)]
        for w, c in enumerate(cmds):                     # TiltEstimate: what was sent
            cy, sy = math.cos(ym0[w]), math.sin(ym0[w])
            self.racers[w].tilt.command((cy * c.vx - sy * c.vy, sy * c.vx + cy * c.vy))
        a_prev = self.history.last.copy()          # the last action sent (zeros: none yet)
        first = self.t == 0.0                            # an episode's first frame: no smooth charge
        self.last_cmd = hover_array(cmds)
        self.history.push(a)                            # in the next observation
        floor = self.env.floor_z

        # 2. physics: one frame of the firmware's hover loop on crazyflow's dynamics
        self.plant.fly(self.last_cmd, self.dt)
        self.env._mark_unsynced()
        self.t += self.dt
        if self.noise is None:
            self.env._sync()                            # MJX: the depth render
        p, _, yaw = self._states()                      # the truth: physics, crashes, scoring, critic
        pm, ym = self._measure(p, yaw)                  # what the policy is told (StateNoise)
        self.vel = (pm - pm0) / self.dt                 # measured, as the runtime does
        v = self.vel.copy()

        self.history.observe(pm, v, ym, self.dt)

        # a turn holds still on purpose: not a stall
        self.best_t[scripted] = self.t[scripted]

        # 3. crashes and scoring
        gaps = self._gaps(p0, p)                        # left to the crash boundary, over the frame
        touched = gaps < 0.0                            # Wrapper.py's virtual collision
        outside = np.any(p < ce.BOX_MIN, axis=1) | np.any(p > ce.BOX_MAX, axis=1)
        low = p[:, 2] < floor + 0.10
        crashed = touched | outside | low
        # every term separately (n,), summed into the reward below and logged per episode
        T = {k: np.zeros(self.n) for k in REWARD_TERMS}
        T["step"][:] = rc.step_penalty
        complete = np.zeros(self.n, bool)
        info: Dict[str, np.ndarray] = {"gates": np.zeros(self.n, int),
                                       "scripted": scripted,    # the take-off turn flew, not the action
                                       "start_gate": self.start_gate.copy(),
                                       "start_points": self.start_pts.copy()}
        for w in range(self.n):
            course = self.courses[w]
            target = course.next_gate                   # the opening self.dist measures to
            for ev in course.update(p0[w], p[w]):
                if ev.kind == PASSED:
                    k = ev.index + 1 if rc.gate_bonus_ramp else 1   # the course's k-th window
                    blind = self._blind(w, ev.index)
                    if blind:
                        self.ep_blind[w, ev.index] = True
                        T["blind"][w] += rc.blind_penalty
                    if not (blind and rc.blind_forfeit):            # a blind pass may forfeit the bonus
                        T["gate"][w] += rc.gate_bonus * k           # 0 turns the bonus off
                elif ev.kind == MISSED:
                    T["miss"][w] += rc.miss_penalty
            pts = score(self.specs[w], self._passed(w))[0]
            T["score"][w] = rc.score_weight * (pts - self.pts[w])
            self.pts[w] = pts
            d = course.distance_to_next(p[w])
            if target is not None and course.next_gate is not target:
                # passed it: pay the progress made toward THAT opening, then re-base on the
                # next one without charging the jump in distance between the two
                d_old = float(np.linalg.norm(p[w] - target.centre))
                T["progress"][w] = rc.progress_weight * (self.dist[w] - d_old)
                self.dist[w] = d if d is not None else 0.0
                self.best_d[w], self.best_t[w] = self.dist[w], self.t[w]    # a new leg: a new best
            elif d is not None:
                T["progress"][w] = rc.progress_weight * (self.dist[w] - d)
                self.dist[w] = d
                if d < self.best_d[w] - rc.stall_min_m:
                    self.best_d[w], self.best_t[w] = d, self.t[w]
            complete[w] = course.complete
            R = self.ref[w]
            if course.complete:
                self.ref_j[w] = len(R.cum) - 1
            else:
                self.ref_j[w] = R.locate(p[w], course.next_index, float(R.cum[self.ref_j[w]]), v[w])
            info["gates"][w] = self._passed(w)
            self.clearance[w] = gaps[w]
            if rc.close_call_padding_m > 0 and self.clearance[w] < rc.close_call_padding_m:
                closeness = 1.0 - max(self.clearance[w], 0.0) / rc.close_call_padding_m
                T["close_call"][w] = rc.close_call_penalty * closeness
        if rc.accel_penalty or rc.action_rate_penalty:  # jerky flight costs
            acc2 = np.sum(((v - v0) / self.dt) ** 2, axis=1)
            da2 = np.sum((a - a_prev) ** 2, axis=1)
            T["smooth"] = np.where(first, 0.0, rc.accel_penalty * acc2 + rc.action_rate_penalty * da2)
        if rc.slow_speed_ms > 0:                        # hovering costs: penalise low speed
            speed = np.linalg.norm(v, axis=1)
            T["slow"] = rc.slow_penalty * np.clip(1.0 - speed / rc.slow_speed_ms, 0.0, 1.0)
        T["crash"] = np.where(crashed, rc.crash_penalty, 0.0)
        finished = complete & ~crashed
        T["finish"] = np.where(finished, np.maximum(rc.finish_bonus_min,
                                                    rc.finish_bonus * np.clip(1 - self.t / self.max_time_s, 0, 1)), 0.0)
        # a stall: stall_s without getting stall_min_m closer to the next opening than its
        # best so far. It ends the episode as a failure (terminated, not bootstrapped), so
        # hovering or wandering forfeits the gates still to come
        stalled = ~crashed & ~complete & (rc.stall_s > 0) & (self.t - self.best_t >= rc.stall_s)
        T["stall"] = np.where(stalled, rc.crash_penalty if rc.stall_as_crash else rc.stall_penalty, 0.0)
        terminated = crashed | complete | stalled
        out_of_time = ~terminated & (self.t >= self.max_time_s)
        if rc.timeout_as_failure:                       # a failure: terminated, not bootstrapped
            T["timeout"] = np.where(out_of_time, rc.crash_penalty, 0.0)
            terminated = terminated | out_of_time
            truncated = np.zeros(self.n, bool)
        else:
            truncated = out_of_time

        # 4. perception and the next observation; info: what it did to the estimate of
        # the leg each racer was flying to (the same leg before and after)
        live = ~terminated
        k_info = [self.racers[w].leg for w in range(self.n)]
        err0 = (np.array([self._estimate_error(w, k_info[w]) if live[w] else 0.0 for w in range(self.n)])
                if rc.info_weight else None)
        self._perceive(live, p, yaw, pm, v, ym)
        if rc.info_weight:
            err1 = np.array([self._estimate_error(w, k_info[w]) if live[w] else 0.0 for w in range(self.n)])
            T["info"] = rc.info_weight * (err0 - err1)
        if rc.unseen_penalty:                           # near the next board without having seen it
            T["unseen"] = np.where(live, rc.unseen_penalty * self._unseen(p), 0.0)
        # facing along the next window's ESTIMATED normal (after this frame's perception)
        T["align"] = np.where(terminated, 0.0, rc.align_weight * self._alignment(yaw))
        if rc.look_penalty:                             # the camera off the next opening costs
            T["look"] = np.where(terminated, 0.0, rc.look_penalty * self._look_away(p, yaw))
        terms = np.stack([T[k] for k in REWARD_TERMS], axis=1)
        reward = terms.sum(axis=1)
        self.ep_terms += terms
        obs = self._obs(pm, v, ym, p, yaw)

        info.update(hover_cmd=self.last_cmd.copy(), points=self.pts.copy(),time_s=self.t.copy(), crashed=crashed, complete=finished,
                    touched=touched, outside=outside, low=low, stalled=stalled, timed_out=out_of_time, clearance=self.clearance.copy(),
                    detected=self.seen.copy(), ideal=self.plant.ideal.copy(),
                    # the episode's detections so far (a world that ended is reset below)
                    n_detections=np.array([r.n_detections for r in self.racers]),
                    n_accepted=np.array([r.n_accepted for r in self.racers]),
                    # the legs passed blind this episode (_blind), (n, N_LEGS)
                    blind_gates=self.ep_blind.copy())
        # each term's sum over the episode so far (read it for the worlds that ended: they
        # are reset below); summed over REWARD_TERMS it is the episode's return
        info["reward_terms"] = self.ep_terms.copy()
        done = terminated | truncated
        info["critic_obs"] = self.cobs.copy()
        if done.any():
            info["final_obs"] = obs.copy()
            info["final_critic_obs"] = self.cobs.copy()
            obs = self.reset(done)                        # new layouts for the worlds that ended
            info["critic_obs"] = self.cobs.copy()         # ... and the critic's inputs on them
        return obs, reward.astype(np.float32), terminated, truncated, info

    def close(self):
        self.env.close()
