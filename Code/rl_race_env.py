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
              (crazyflow_env.render_depth_all, depth_width wide, default 96 x 64);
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

class RaceVecEnv:
    """n_worlds P5 races in one crazyflow Sim, each on its own random layout."""

    def __init__(self, n_worlds: int = 4, seed: int = 0, perturb: PerturbConfig = PerturbConfig(),
                 reward: RewardConfig = RewardConfig(), max_time_s: float = 20.0,
                 depth_width: int = 96, device: str = "cpu", images: str = "mjx",
                 splat_backend: str = "auto", contract: Optional[str] = None):
        """images: what perception is handed.
             "mjx"    depth from MJX ray casting against the MuJoCo boards, depth_width
                      wide; no RGB (crazyflow_env.render_depth_all).
             "splat"  RGB + depth rendered from the Gaussian splat with each world's
                      boards moved to its layout (splat_worlds.py), at the contract's
                      size, with Wrapper.py's renderer: splat_backend gpu (gsplat),
                      cpu (numpy, slow) or auto.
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
        p, v, yaw = self._states()
        for w in np.flatnonzero(mask):
            spec = self.env.course_spec(w)
            self.specs[w] = spec
            self.courses[w] = GateCourse([Gate.from_dict(g) for g in spec["gates"]])
            self.racers[w].reset()
            self.detects[w] = {}
            self.t[w] = 0.0
            self.pts[w] = score(spec, 0)[0]
            self.dist[w] = self.courses[w].distance_to_next(p[w])
            self.obstacles[w] = self._world_boxes(w)
            self.clearance[w] = self._clearance(w, p[w])
            self.commanders[w].reset(yaw[w], p[w, 2])       # the runtime's hold_altitude_m
            self.last_cmd[w] = (0.0, 0.0, 0.0, p[w, 2])
        self.plant.reset(mask)
        self._perceive(mask, p, v, yaw, pay=False)
        return self._obs(p, v, yaw)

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

        MJX: from the drone's onboard camera (roll, pitch and yaw), only the boxes'
        depth, no RGB. depth_all is render_depth_all(return_pose=True)'s tuple; the
        camera pose goes to world w's finder for its next find(). The splat is a
        level camera at (p, yaw), the finder's default."""
        if self.splat is None:
            if depth_all is None:
                depth_all = self.env.render_depth_all(return_pose=True)
            depth, cam_p, cam_R = depth_all
            self.racers[w].finder.camera_pose = (cam_p[w], cam_R[w])
            return None, depth[w]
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
        depth = self.env.render_depth_all(return_pose=True) if self.splat is None else None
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
            r.finder.camera_pose = None         # unused this frame (no find() ran): drop it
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
        reward = np.full(self.n, rc.step_penalty, dtype=float)
        complete = np.zeros(self.n, bool)
        info: Dict[str, np.ndarray] = {"gates": np.zeros(self.n, int)}
        for w in range(self.n):
            course = self.courses[w]
            target = course.next_gate                   # the opening self.dist measures to
            for ev in course.update(p0[w], p[w]):
                if ev.kind == PASSED:
                    reward[w] += rc.gate_bonus
                elif ev.kind == MISSED:
                    reward[w] += rc.miss_penalty
            pts = score(self.specs[w], course.passed)[0]
            reward[w] += rc.score_weight * (pts - self.pts[w])
            self.pts[w] = pts
            d = course.distance_to_next(p[w])
            if target is not None and course.next_gate is not target:
                # passed it: pay the progress made toward THAT opening, then re-base on the
                # next one without charging the jump in distance between the two
                d_old = float(np.linalg.norm(p[w] - target.centre))
                reward[w] += rc.progress_weight * (self.dist[w] - d_old)
                self.dist[w] = d if d is not None else 0.0
            elif d is not None:
                reward[w] += rc.progress_weight * (self.dist[w] - d)
                self.dist[w] = d
            complete[w] = course.complete
            info["gates"][w] = course.passed
            self.clearance[w] = self._clearance(w, p[w])
            if rc.close_call_padding_m > 0 and self.clearance[w] < rc.close_call_padding_m:
                closeness = 1.0 - max(self.clearance[w], 0.0) / rc.close_call_padding_m
                reward[w] += rc.close_call_penalty * closeness
        if rc.slow_speed_ms > 0:                        # hovering costs: penalise low speed
            speed = np.linalg.norm(v, axis=1)
            reward += rc.slow_penalty * np.clip(1.0 - speed / rc.slow_speed_ms, 0.0, 1.0)
        reward = np.where(crashed, reward + rc.crash_penalty, reward)
        finished = complete & ~crashed
        reward = np.where(finished, reward + rc.finish_bonus * np.clip(1 - self.t / self.max_time_s, 0, 1),
                          reward)
        terminated = crashed | complete
        truncated = ~terminated & (self.t >= self.max_time_s)

        # 4. perception and the next observation
        reward += self._perceive(~terminated, p, v, yaw)        # pays for detections
        obs = self._obs(p, v, yaw)

        info.update(hover_cmd=self.last_cmd.copy(), points=self.pts.copy(),time_s=self.t.copy(), crashed=crashed, complete=finished,
                    touched=touched, outside=outside, low=low, clearance=self.clearance.copy(),
                    detected=self.seen.copy())
        done = terminated | truncated
        if done.any():
            info["final_obs"] = obs.copy()
            obs = self.reset(done)                        # new layouts for the worlds that ended
        return obs, reward.astype(np.float32), terminated, truncated, info

    def close(self):
        self.env.close()
