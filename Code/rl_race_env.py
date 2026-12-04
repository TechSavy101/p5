#!/usr/bin/env python3
"""A batched RL environment for the P5 race: crazyflow physics, FinalRacer's eyes, Wrapper's score.

    from rl_race_env import RaceVecEnv
    env = RaceVecEnv(n_worlds=16, seed=0)
    obs = env.reset()                                   # (n_worlds, OBS_DIM)
    obs, reward, terminated, truncated, info = env.step(actions)   # actions (n_worlds, 4) in [-1, 1]

Worlds that end are reset automatically, onto a NEW random layout: every
episode flies a course nobody has flown before. `info["final_obs"]` holds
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
3. SCORING. splat_hitl's GateCourse, built from this world's course_spec, is
   the same object Wrapper.py scores with. It sees the drone's segment over the
   frame, and Wrapper.score() turns the windows passed into race points.
4. PERCEPTION. Exactly FinalRacer.act()'s perception lines, with nothing from
   its motion half:
        det  = racer.detect_window(...) or racer.find_gap(...)   # by leg kind
        seen = racer.locate(det, depth, state)
   They run on this world's camera image, by `images`:
     "mjx"    depth only, MJX rays against the MuJoCo boards
              (crazyflow_env.render_depth_all, depth_width wide, default 96 x 64),
              from a level camera at the drone's position and yaw (no roll or
              pitch: what the policy assumes in flight);
     "splat"  RGB + depth from the Gaussian splat with this world's boards moved
              to its layout (splat_worlds.py), rendered as Wrapper.py renders,
              at the contract's size (p5_contract.json: 320 x 213).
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
The world's TRUE layout (course_spec) is used only for the reward, never as
an input. Neither are the gate fields of state, which Wrapper.py hides.

THE REWARD (RewardConfig; change it in one place and say so)
------------------------------------------------------------
Each term is computed separately (REWARD_TERMS) and their sum is the reward;
info["reward_terms"] holds every term's sum over the episode so far, which
train_racer.py logs per finished episode.
    score       Wrapper.score() points gained this step x score_weight. The
                stage points are 30 / 25 / 35; take-off's 10 is free and is
                not counted.
    gates       gate_bonus for every window passed (the stages are sparse:
                stage 1 pays only after three windows).
    progress    progress_weight x metres closer to the next TRUE opening
                (potential-based, so it only guides). On the frame a window
                is passed it pays the approach to that window and re-bases
                on the next one: the jump between the two is not charged.
    crash       crash_penalty (-50, half a gate's bonus), and the
                episode ends. A crash is:
                  * touching a board or its stand (MuJoCo contact);
                  * leaving the flight box, which the real geofence answers by
                    landing the drone;
                  * dropping under 0.10 m.
    miss        miss_penalty for crossing a window's plane outside its
                opening. GateCourse calls this MISSED; scoring goes on.
    close call  every frame the drone's centre is within close_call_padding_m
                of a board or stand surface (the TRUE geometry, exact
                point-to-box distance): close_call_penalty x (1 - d / padding),
                0 at the padding boundary, the full penalty at d = 0.
    slow        every frame the MEASURED speed |v| is under slow_speed_ms:
                slow_penalty x (1 - |v| / slow_speed_ms), the full penalty
                when stopped, 0 at the threshold, so hovering costs.
    detect      detect_bonus for every detection of the window being flown to
                that perception accepts (FinalRacer.locate()), at most
                detect_cap per leg: it pays for pointing the camera at the
                next window, not for hovering in front of one.
    stall       the episode ends (as a failure, not a time-out) when the drone
                has gone stall_s without getting stall_min_m closer to the next
                opening than its best so far; passing a window starts afresh.
                stall_penalty is paid then (0 by default: losing the gates
                still to come is the cost).
    time        finishing pays finish_bonus x (1 - t / max_time_s), on top of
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
from hover_dynamics import HoverPlant, WrapperCommander, hover_array   # noqa: E402
from crazyflow_env import P5CourseEnv, PerturbConfig                # noqa: E402
from scipy.spatial.transform import Rotation                        # noqa: E402
from splat_hitl.commands import Limits                              # noqa: E402
from splat_hitl.gates import PASSED, MISSED, Gate, GateCourse      # noqa: E402
from splat_hitl.policy import PolicyState                          # noqa: E402

import policy as racer_mod                                          # noqa: E402  FinalRacer
import race_obs                                                     # noqa: E402  obs / action, shared with RLRacer
from race_obs import ACT_DIM, KINDS, OBS_DIM                        # noqa: E402,F401  (train_racer imports these)
from Wrapper import score                                           # noqa: E402  the race's points

CONTROL_HZ = 15
# the reward's terms, in the order RaceVecEnv sums and logs them (info["reward_terms"])
REWARD_TERMS = ("score", "gate", "miss", "progress", "detect", "close_call", "slow", "step",
                "crash", "finish", "stall")
# random starts (RaceVecEnv(random_start=True)): a point on the world's reference path
# at least this far before the next opening's plane, by its kind: room to see a window
# on the way out; behind the unknown window (its run back) and before the finish the
# reference path leaves only ~0.25-0.4 m and ~0.4-0.6 m, so less is asked there
START_BEFORE_M = {"racing": 0.40, "unknown": 0.40, "unknown_back": 0.20, "finish": 0.25}
START_AFTER_M = 0.15            # at least this far past the previous opening's plane
START_CLEAR_M = 0.15            # drone centre at least this far from every board / stand
START_YAW_JITTER_DEG = 10.0     # +- on the yaw that faces the next window
START_TRIES = 50                # samples before falling back on the layout's start
LOOK_BEYOND_M = 1.0             # face a point this far past the next window (flyby's rule)
SIM_FREQ = 600                  # 40 physics steps per P5 frame; the hover loop ticks every 6


@dataclass
class RewardConfig:
    score_weight: float = 1.0       # x Wrapper.score() points gained
    gate_bonus: float = 100.0       # per window passed
    progress_weight: float = 10.0    # per metre closer to the next true opening
    crash_penalty: float = -50.0    # board contact, geofence, floor: episode over
    miss_penalty: float = -10.0     # crossed a window's plane outside its opening
    finish_bonus: float = 100.0     # x (1 - t / max_time_s) on finishing
    step_penalty: float = -1     # per 66.7 ms frame
    close_call_penalty: float = -2.0   # per frame at contact; 0 at close_call_padding_m
    close_call_padding_m: float = 0.15  # drone centre -> nearest board/stand surface
    slow_penalty: float = -0.5      # per frame when stopped; 0 at slow_speed_ms
    slow_speed_ms: float = 0.3      # measured speed under which the slow penalty applies (0: off)
    detect_bonus: float = 10.0       # per accepted detection of the next window
    detect_cap: int = 10             # detections paid per leg
    stall_s: float = 3.0            # end the episode after this long without getting closer (0: off)
    stall_min_m: float = 0.10       # ... closer, by at least this, than its best to the next opening
    stall_penalty: float = 0.0      # paid when a stall ends the episode

class RaceVecEnv:
    """n_worlds P5 races in one crazyflow Sim, each on its own random layout."""

    def __init__(self, n_worlds: int = 4, seed: int = 0, perturb: PerturbConfig = PerturbConfig(),
                 reward: RewardConfig = RewardConfig(), max_time_s: float = 20.0,
                 depth_width: int = 96, device: str = "cpu", images: str = "mjx",
                 splat_backend: str = "auto", contract: Optional[str] = None,
                 random_start: bool = False, random_start_prob: float = 1.0):
        """images: what perception is handed.
             "mjx"    depth from MJX ray casting against the MuJoCo boards, depth_width
                      wide; no RGB (crazyflow_env.render_depth_all).
             "splat"  RGB + depth rendered from the Gaussian splat with each world's
                      boards moved to its layout (splat_worlds.py), at the contract's
                      size, with Wrapper.py's renderer: splat_backend gpu (gsplat),
                      cpu (numpy, slow) or auto.
        random_start: with probability random_start_prob, an episode starts at rest at
            a random point of the world's reference path (P5CourseEnv.reference_paths,
            the trajectory crazyflow_env draws), facing the next window, instead of at
            the layout's start. The legs before that point count as passed: the course,
            the racer and the points begin there (see _random_start), so no reward is
            paid for them. info["start_gate"] / info["start_points"]: the legs and points
            credited at each episode's start (0 from the layout's start).
        """
        if images not in ("mjx", "splat"):
            raise ValueError("images %r: mjx or splat" % images)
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
        self.plant = HoverPlant(self.env.sim)            # the firmware's hover loop on crazyflow
        self.commanders = [WrapperCommander(self.dt) for _ in range(self.n)]
        self.last_cmd = np.zeros((self.n, 4))           # the HoverCommand sent, for logs
        self.lim = Limits()
        self.box_mid = 0.5 * (ce.BOX_MIN + ce.BOX_MAX)
        self.box_half = 0.5 * (ce.BOX_MAX - ce.BOX_MIN)
        # one FinalRacer per world, used for its perception only (see the module docstring)
        self.racers = [racer_mod.FinalRacer(record_fpv=False, verbose=False) for _ in range(self.n)]
        self.courses: List[Optional[GateCourse]] = [None] * self.n
        self.specs: List[Optional[dict]] = [None] * self.n
        self.t = np.zeros(self.n)
        self.pts = np.zeros(self.n)                 # Wrapper.score() points so far
        self.dist = np.zeros(self.n)                # to the next true opening
        self.best_d = np.zeros(self.n)              # closest to it so far (stall check)
        self.best_t = np.zeros(self.n)              # when best_d last improved by stall_min_m
        self.seen = np.zeros(self.n, bool)
        self.detects: List[Dict[int, int]] = [{} for _ in range(self.n)]   # leg -> detections paid
        # every world's solid boxes (plates + stands) in world coordinates, for the
        # close-call penalty: centres (K, 3), rotations (K, 3, 3), half sizes (K, 3)
        self.obstacles: List[Optional[tuple]] = [None] * self.n
        self.clearance = np.full(self.n, np.inf)    # drone centre -> nearest box surface
        # velocity as splat_hitl's runtime measures it: the change in position over
        # the last frame, zero on a run's first frame (not crazyflow's true velocity)
        self.vel = np.zeros((self.n, 3))
        self._seed = seed
        self.random_start = bool(random_start)
        self.random_start_prob = float(random_start_prob)
        self.start_rng = np.random.default_rng(seed + 7919)
        self.start_gate = np.zeros(self.n, int)     # legs credited at the episode's start
        self.start_pts = np.zeros(self.n)           # ... and their points (beyond take-off's)
        # each reward term summed over the current episode, (n, len(REWARD_TERMS))
        self.ep_terms = np.zeros((self.n, len(REWARD_TERMS)))
        self.splat = None
        if images == "splat":
            from splat_worlds import SplatWorlds
            self.splat = SplatWorlds(self.env, backend=splat_backend, contract=contract)
        self.render_s = 0.0                         # time spent making images, for logs

    # ------------------------------------------------------------------ state
    def _states(self):
        """Position, MEASURED velocity (self.vel, see __init__) and yaw of every world."""
        st = self.sim.data.states
        p = np.asarray(st.pos[:, 0], float)
        yaw = Rotation.from_quat(np.asarray(st.quat[:, 0])).as_euler("xyz")[:, 2]
        return p, self.vel.copy(), yaw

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
        if self.splat is not None:                       # the splat follows the new layouts
            for w in np.flatnonzero(mask):
                self.splat.set_layout(w, self.env.layouts[w])
        self.start_gate[mask] = 0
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
        for w in np.flatnonzero(mask):
            spec = self.env.course_spec(w)
            self.specs[w] = spec
            self.courses[w] = GateCourse([Gate.from_dict(g) for g in spec["gates"]])
            self.racers[w].reset()
            k = starts[w][2] if w in starts else 0
            # a random start: the legs before it count as flown, for the course
            # (only its next gate is armed), the racer (the leg it looks for) and the points
            self.courses[w].next_index = k
            self.racers[w].leg = k
            self.start_gate[w] = k
            self.detects[w] = {}
            self.ep_terms[w] = 0.0
            self.t[w] = 0.0
            self.pts[w] = score(spec, k)[0]
            self.start_pts[w] = self.pts[w] - score(spec, 0)[0]
            self.dist[w] = self.courses[w].distance_to_next(p[w])
            self.best_d[w] = self.dist[w]
            self.best_t[w] = 0.0
            self.obstacles[w] = self._world_boxes(w)
            self.clearance[w] = self._clearance(w, p[w])
            self.commanders[w].reset(yaw[w], p[w, 2])       # the runtime's hold_altitude_m
            self.last_cmd[w] = (0.0, 0.0, 0.0, p[w, 2])
        self.plant.reset(mask)
        self._perceive(mask, p, v, yaw, pay=False)
        return self._obs(p, v, yaw)

    # ------------------------------------------------------------------ random starts
    def _random_start(self, w):
        """A start partway along world w's reference path: (position, yaw, next leg), or
        None if no sample passes the checks (the layout's start is used then).

        A point is drawn uniformly by arc length over the outbound and return paths.
        The next leg is the first whose opening the path reaches after that point
        (outbound legs on the outbound path, the run back and the finish on the
        return). The point must be START_BEFORE_M[kind] before that opening's plane,
        START_AFTER_M past the previous one, and START_CLEAR_M from every board and
        stand. The yaw faces LOOK_BEYOND_M past the next window, as flyby() looks,
        +- START_YAW_JITTER_DEG. Ground truth (the true layout) is used only to
        place the drone, never as a policy input."""
        out, ret = self.env.reference_paths(w)
        legs = self.env.layouts[w].race.legs
        n_out = sum(1 for l in legs if not l.back and l.kind != "finish")
        # arc length (outbound, then return + out.length) where the path meets each opening
        s_leg = []
        for i, leg in enumerate(legs):
            path, s0 = (out, 0.0) if i < n_out else (ret, out.length)
            j = int(np.argmin(np.linalg.norm(path.pts - leg.centre, axis=1)))
            s_leg.append(s0 + float(path.cum[j]))
        total = out.length + ret.length
        for _ in range(START_TRIES):
            s = float(self.start_rng.uniform(0.0, total))
            p = out.at(s) if s < out.length else ret.at(s - out.length)
            k = next((i for i, sl in enumerate(s_leg) if sl > s), None)
            if k is None:
                continue                                    # past the finish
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
            return p.copy(), yaw, k
        return None

    # ------------------------------------------------------------------ obstacles (reward only)
    def _world_boxes(self, w):
        """World w's boards and stands as world-frame boxes (centres, rotations, half sizes).
        Ground truth: for the close-call reward only, never an input."""
        cs, Rs, hss = [], [], []
        for name, (o, R) in self.env.layouts[w].poses.items():
            board = self.env.boards[name]
            for c, hs in board.boxes + board.stands:
                cs.append(o + R @ c)
                Rs.append(R)
                hss.append(hs)
        return np.array(cs), np.array(Rs), np.array(hss)

    def _clearance(self, w, p):
        """Distance from point p to the nearest of world w's boxes (negative inside one)."""
        cs, Rs, hss = self.obstacles[w]
        local = np.einsum("kji,kj->ki", Rs, p - cs)         # R^T (p - c), each box's frame
        q = np.abs(local) - hss
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(q.max(axis=1), 0.0)
        return float(np.min(outside + inside))

    # ------------------------------------------------------------------ perception (FinalRacer)
    def image(self, w, p, yaw, depth_all=None):
        """World w's camera image now: (rgb or None, depth (H, W) metres).

        Both sources are a LEVEL camera at the drone's position and yaw, the pose
        the finder assumes by default and the one FinalRacer / RLRacer assume in
        flight: the drone's roll and pitch are not modelled.
        MJX: only the boxes' depth, no RGB; depth_all is the (n_worlds, H, W) stack
        render_depth_all(p, yaw) made for this frame. Splat: rendered at (p, yaw)."""
        if self.splat is None:
            if depth_all is None:
                depth_all = self.env.render_depth_all(positions=p, yaws=yaw)
            return None, depth_all[w]
        t0 = time.perf_counter()
        rgb, dep = self.splat.render(w, p[w], yaw[w])
        self.render_s += time.perf_counter() - t0
        return rgb, dep

    def _perceive(self, mask, p, v, yaw, pay=True):
        """FinalRacer.act()'s perception for the worlds in mask, then its leg bookkeeping.
        Returns each world's detection bonus (RewardConfig.detect_*); pay=False: none
        paid or counted (the reset frame, before the policy has acted)."""
        bonus = np.zeros(self.n)
        t0 = time.perf_counter()
        # level camera at each drone's position and yaw (see image())
        depth = self.env.render_depth_all(positions=p, yaws=yaw) if self.splat is None else None
        self.render_s += time.perf_counter() - t0
        for w in np.flatnonzero(mask):
            r = self.racers[w]
            state = self._policy_state(w, p, v, yaw)
            # the leg bookkeeping act() keeps (crossing the ESTIMATED plane), the
            # freeze follow_leg() applies D_COMMIT before the opening, and the mode
            leg = race_obs.advance_legs(r, p[w])
            if leg is None:
                self.seen[w] = False
                continue
            # ---- act()'s perception lines, verbatim in effect -------------------
            det = None
            if leg.kind not in ("racing", "unknown"):
                self.seen[w] = False
                continue
            rgb, dep = self.image(w, p, yaw, depth)
            if leg.kind == "racing":
                det = r.detect_window(rgb, dep, state)
            else:
                det = r.find_gap(rgb, dep, state)
            seen = None if det is None else r.locate(det, dep, state)
            # -------------------------------------------------------------------
            self.seen[w] = seen is not None
            if pay and self.seen[w]:
                paid = self.detects[w].get(r.leg, 0)
                if paid < self.rcfg.detect_cap:
                    bonus[w] = self.rcfg.detect_bonus
                    self.detects[w][r.leg] = paid + 1
        return bonus

    # ------------------------------------------------------------------ observation
    def _obs(self, p, v, yaw) -> np.ndarray:
        """Every world's observation (race_obs.build_obs, the one RLRacer builds)."""
        return np.stack([race_obs.build_obs(self.racers[w], p[w], v[w], yaw[w], self.seen[w])
                         for w in range(self.n)])

    # ------------------------------------------------------------------ the step
    def step(self, actions):
        a = np.clip(np.asarray(actions, float).reshape(self.n, ACT_DIM), -1.0, 1.0)
        rc = self.rcfg
        p0, v0, yaw0 = self._states()

        # 1. the command Wrapper.py would send for this action, from each drone's own pose
        cmds = [self.commanders[w].command(a[w], yaw0[w]) for w in range(self.n)]
        self.last_cmd = hover_array(cmds)
        floor = self.env.floor_z

        # 2. physics: one frame of the firmware's hover loop on crazyflow's dynamics
        self.plant.fly(self.last_cmd, self.dt)
        self.env._mark_unsynced()
        self.t += self.dt
        self.env._sync()
        p, _, yaw = self._states()
        self.vel = (p - p0) / self.dt                   # measured, as the runtime does
        v = self.vel.copy()

        # 3. crashes and scoring
        touched = np.asarray(self.sim.contacts("drone:0")).any(axis=-1)
        outside = np.any(p < ce.BOX_MIN, axis=1) | np.any(p > ce.BOX_MAX, axis=1)
        low = p[:, 2] < floor + 0.10
        crashed = touched | outside | low
        # every term separately (n,), summed into the reward below and logged per episode
        T = {k: np.zeros(self.n) for k in REWARD_TERMS}
        T["step"][:] = rc.step_penalty
        complete = np.zeros(self.n, bool)
        info: Dict[str, np.ndarray] = {"gates": np.zeros(self.n, int),
                                       "start_gate": self.start_gate.copy(),
                                       "start_points": self.start_pts.copy()}
        for w in range(self.n):
            course = self.courses[w]
            target = course.next_gate                   # the opening self.dist measures to
            for ev in course.update(p0[w], p[w]):
                if ev.kind == PASSED:
                    T["gate"][w] += rc.gate_bonus
                elif ev.kind == MISSED:
                    T["miss"][w] += rc.miss_penalty
            pts = score(self.specs[w], course.passed)[0]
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
            info["gates"][w] = course.passed
            self.clearance[w] = self._clearance(w, p[w])
            if rc.close_call_padding_m > 0 and self.clearance[w] < rc.close_call_padding_m:
                closeness = 1.0 - max(self.clearance[w], 0.0) / rc.close_call_padding_m
                T["close_call"][w] = rc.close_call_penalty * closeness
        if rc.slow_speed_ms > 0:                        # hovering costs: penalise low speed
            speed = np.linalg.norm(v, axis=1)
            T["slow"] = rc.slow_penalty * np.clip(1.0 - speed / rc.slow_speed_ms, 0.0, 1.0)
        T["crash"] = np.where(crashed, rc.crash_penalty, 0.0)
        finished = complete & ~crashed
        T["finish"] = np.where(finished, rc.finish_bonus * np.clip(1 - self.t / self.max_time_s, 0, 1), 0.0)
        # a stall: stall_s without getting stall_min_m closer to the next opening than its
        # best so far. It ends the episode as a failure (terminated, not bootstrapped), so
        # hovering or wandering forfeits the gates still to come
        stalled = ~crashed & ~complete & (rc.stall_s > 0) & (self.t - self.best_t >= rc.stall_s)
        T["stall"] = np.where(stalled, rc.stall_penalty, 0.0)
        terminated = crashed | complete | stalled
        truncated = ~terminated & (self.t >= self.max_time_s)

        # 4. perception and the next observation
        T["detect"] = self._perceive(~terminated, p, v, yaw)    # pays for detections
        terms = np.stack([T[k] for k in REWARD_TERMS], axis=1)
        reward = terms.sum(axis=1)
        self.ep_terms += terms
        obs = self._obs(p, v, yaw)

        info.update(hover_cmd=self.last_cmd.copy(), points=self.pts.copy(),time_s=self.t.copy(), crashed=crashed, complete=finished,
                    touched=touched, outside=outside, low=low, stalled=stalled, clearance=self.clearance.copy(),
                    detected=self.seen.copy())
        # each term's sum over the episode so far (read it for the worlds that ended: they
        # are reset below); summed over REWARD_TERMS it is the episode's return
        info["reward_terms"] = self.ep_terms.copy()
        done = terminated | truncated
        if done.any():
            info["final_obs"] = obs.copy()
            obs = self.reset(done)                        # new layouts for the worlds that ended
        return obs, reward.astype(np.float32), terminated, truncated, info

    def close(self):
        self.env.close()
