#!/usr/bin/env python3
"""Wrapper.py's velocity + yaw-rate commands, flown on crazyflow's physics.

    python Code/hover_dynamics.py              # the same commands: Wrapper's SimDrone vs crazyflow
    python Code/hover_dynamics.py --csv cmp.csv

WHAT WRAPPER.PY SENDS
---------------------
A P5 policy returns Action("velocity", "body_flu", [vx, vy, vz], yaw_rate_rad_s=w).
splat_hitl's runtime (which Wrapper.py and ros_node share) turns that into
the command the drone gets:
    action_from_raw(spec, raw)       clip to [-1, 1], x scale (1.5), limit the 3-vector norm
    VelocityPassthrough.step()       body -> world, speed/climb clamps (Limits), free yaw
    to_hover(..., climb_dt_s=dt)     world -> body, yaw-rate clamp; vz integrated onto
                                     an ABSOLUTE altitude setpoint
    -> HoverCommand(vx, vy BODY m/s, yaw_rate rad/s CCW, z_distance m)
`wrapper_command()` below calls exactly those functions, so a network trained
here emits the command Wrapper.py flies.

WHAT FOLLOWS IT
---------------
* Wrapper.py's SimDrone: the command, exactly and at once. Position steps by
  the body velocity; z is SET to z_distance; yaw steps by the rate.
* The real Crazyflie: crazyflie_server sends the Hover setpoint (its yaw-rate
  sign flip only undoes the firmware's convention). The onboard PID position
  controller then runs in hover mode at 100 Hz:
    - x, y in VELOCITY mode in the body-yaw frame: a velocity PID whose output
      IS the pitch / roll angle, kp 25 deg per m/s, ki 1, capped at 20 deg;
    - z in POSITION mode: a position PID gives a climb rate (kp 2, ki 0.5,
      capped at 1 m/s), and a velocity PID turns that into thrust
      (kp 25, ki 15, in units of 1000 PWM about a 36000 PWM hover base);
    - yaw: the rate is integrated into a yaw setpoint;
    - then the attitude controller and the motors.
`HoverModeController` is that outer loop, in SI units: thrust is m g times
PWM / base, so the base is this drone's hover. It hands roll, pitch, yaw and
collective thrust to crazyflow's own attitude controller (Mellinger) and its
first-principles rotor dynamics. Those are the built-in dynamics, so the drone
lags, tilts, overshoots and sags in a turn where SimDrone does not.

The gains are the firmware's defaults as structured in position_controller_pid.c,
converted to SI. They are not identified on our drone or this model. That
model is crazyflow's cf21B_500 (43.4 g); our net's drone is a Crazyflie 2.1+.
Treat the comparison as "how different", not as a prediction of the real drone.
"""
from __future__ import annotations

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import argparse
import math
import sys
from dataclasses import dataclass, replace
from typing import Optional

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from splat_hitl.commands import (HoverCommand, Limits, VelocityPassthrough,   # noqa: E402
                                 action_from_raw, to_hover)
from splat_hitl.contract import ActionSpec                                    # noqa: E402

G = 9.81

#: the P5 action: tools/make_contract.py writes exactly this
P5_ACTION = ActionSpec(kind="velocity", frame="body_flu", scale=1.5, clip_unit=True,
                       limit_norm=True, yaw_mode="free")


# --------------------------------------------------------------------------- #
# The command, as Wrapper.py builds it
# --------------------------------------------------------------------------- #
class WrapperCommander:
    """One world's raw-action -> HoverCommand path, as splat_hitl.runtime runs it.

    It holds the runtime's own state, the action stage and the altitude setpoint,
    so it has to be reset at the start of every run with the starting height
    (the runtime's hold_altitude_m)."""

    def __init__(self, dt_s: float, spec: ActionSpec = P5_ACTION, limits: Limits = Limits()):
        self.dt = float(dt_s)
        self.spec = spec
        self.limits = limits
        self.stage = VelocityPassthrough(spec, self.dt, limits)
        self.altitude_sp = 0.0

    def reset(self, yaw_rad: float, altitude_m: float):
        self.stage.reset(episode_yaw_rad=float(yaw_rad))
        self.altitude_sp = float(altitude_m)

    def command(self, raw, yaw_rad: float) -> HoverCommand:
        """raw: 4 numbers in [-1, 1]: vx, vy, vz (x spec.scale, norm-limited) and the yaw rate
        (x limits.max_yaw_rate_rad_s)."""
        raw = np.asarray(raw, float).reshape(4)
        w = float(np.clip(raw[3], -1.0, 1.0)) * self.limits.max_yaw_rate_rad_s
        action = action_from_raw(self.spec, raw[:3], yaw_rate_rad_s=w)
        action, _ = self.stage.step(action, current_yaw_rad=float(yaw_rad))
        cmd, _ = to_hover(action, float(yaw_rad), self.altitude_sp, self.limits,
                          yaw_sign=1, climb_dt_s=self.dt)
        self.altitude_sp = cmd.z_distance
        return cmd


def hover_array(cmds) -> np.ndarray:
    """[HoverCommand] -> (n, 4): vx, vy (body), yaw_rate, z_distance."""
    return np.array([[c.vx, c.vy, c.yaw_rate, c.z_distance] for c in cmds], float)


# --------------------------------------------------------------------------- #
# The Crazyflie's hover mode, on crazyflow's dynamics
# --------------------------------------------------------------------------- #
@dataclass
class HoverGains:
    """position_controller_pid.c defaults, in SI where the firmware is in PWM or degrees."""
    rate_hz: float = 100.0          # the firmware's position/velocity loop
    kp_vxy_deg: float = 25.0        # deg of tilt per m/s of velocity error
    ki_vxy_deg: float = 1.0
    tilt_max_deg: float = 20.0      # rLimit, pLimit
    kp_z: float = 2.0               # 1/s: climb rate per m of height error
    ki_z: float = 0.5
    vz_max: float = 1.0             # zVelMax
    kp_vz: float = 25.0             # x 1000 PWM per m/s
    ki_vz: float = 15.0
    thrust_base_pwm: float = 36000.0
    thrust_scale_pwm: float = 1000.0
    thrust_min_pwm: float = 20000.0
    i_limit_vxy: float = 2.0        # m: clamp on each velocity integral
    i_limit_z: float = 2.0          # m.s
    i_limit_vz: float = 1.0         # m


@dataclass
class DynamicsConfig:
    """How different the drones are. Every reset draws a new one for the world.

    A policy trained on ONE drone learns that drone's lag by heart: on Wrapper.py's
    SimDrone (none at all) it over-corrects every frame, and 133 ms more delay
    crashes it. Ranges are uniform (the gains log-uniform, about 1).

    The command latency is the act() loop's: a drone's usual latency (delay_s) is
    within one 15 Hz frame, and some frames are late (a slow render or act(): spike_prob
    of them, each up to spike_max_s). Commands arrive in the order sent, and until the
    next one arrives the drone keeps flying the last, as the hover driver does."""
    ideal_prob: float = 0.0         # share of episodes flown on exactly Wrapper.py's SimDrone (none:
                                    # every drone is the crazyflow one, varied by the ranges below)
    delay_s: tuple = (0.0, 1.0 / 15.0)  # command -> drone, usually: within one frame
    spike_prob: tuple = (0.0, 0.10) # share of frames whose command is late, per drone
    spike_max_s: float = 0.12       # a late command's latency: uniform from the usual one to this
    lag_xy_s: tuple = (0.0, 0.05)   # first-order lag on the commands, on top of the
    lag_z_s: tuple = (0.0, 0.05)    # hover loop's own: time constants
    lag_yaw_s: tuple = (0.05, 0.25) # the real yaw (SYSID_RESULTS.md: tau 0.17-0.24 s) is slower than
                                    # crazyflow's (0.11 s); this range puts it near the middle
    gain_xy: tuple = (0.7, 1.4)     # x kp_vxy_deg
    gain_z: tuple = (0.9, 1.8)      # x kp_z and kp_vz; the real z (tau 0.33 s, K 1.11) is faster than
                                    # crazyflow's (0.38 s): this range puts it near the middle
    thrust: tuple = (0.85, 1.15)    # thrust the drone gives / thrust asked for (battery, mass)
    drag: tuple = (0.0, 0.03)       # N per m/s, on top of the model's

    @classmethod
    def make(cls, kind, **changes):
        """"nominal": one fixed drone (None). "random": these ranges. "wrapper": SimDrone only."""
        if kind == "nominal":
            return None
        if kind not in ("random", "wrapper"):
            raise ValueError("dynamics %r: nominal, random or wrapper" % kind)
        return cls(**{**changes, **({"ideal_prob": 1.0} if kind == "wrapper" else {})})

    def at(self, difficulty: float) -> "DynamicsConfig":
        """These ranges at a difficulty from 0 (every drone is the nominal crazyflow one) to 1
        (the full ranges). Late frames grow the same way: more of them, and later. A share
        of SimDrone episodes (ideal_prob, 0 by default) stays as it is: it is another drone
        altogether, so there is no easier version of it."""
        d = float(np.clip(difficulty, 0.0, 1.0))
        return replace(self, spike_max_s=d * self.spike_max_s,
                       **{k: tuple(d * x for x in getattr(self, k))
                          for k in ("delay_s", "spike_prob", "lag_xy_s", "lag_z_s", "lag_yaw_s", "drag")},
                       **{k: tuple(x ** d for x in getattr(self, k)) for k in ("gain_xy", "gain_z")},
                       thrust=tuple(1.0 + d * (x - 1.0) for x in self.thrust))


DYN_DIM = 9         # HoverPlant.params(): the drone's parameters, for the critic


class HoverModeController:
    """Batched (n_worlds) firmware hover-mode outer loop -> crazyflow attitude commands.

    `attitude(hover, pos, vel, yaw)` is called at gains.rate_hz. hover is (n, 4):
    vx, vy BODY, yaw_rate CCW, z_distance. Returns (n, 1, 4): roll, pitch, yaw
    (rad, crazyflow's xyz Euler) and collective thrust (N).
    """

    def __init__(self, n: int, mass_kg: float, thrust_max_n: float, gains: HoverGains = HoverGains()):
        self.n = n
        self.g = gains
        self.m = float(mass_kg)
        self.thrust_max = float(thrust_max_n)
        self.dt = 1.0 / gains.rate_hz
        self.i_vx = np.zeros(n)
        self.i_vy = np.zeros(n)
        self.i_z = np.zeros(n)
        self.i_vz = np.zeros(n)
        self.yaw_sp = np.zeros(n)
        # each world's drone (DynamicsConfig); ones: the nominal drone
        self.gain_xy = np.ones(n)
        self.gain_z = np.ones(n)
        self.thrust_k = np.ones(n)

    def reset(self, mask, yaw):
        mask = np.asarray(mask, bool)
        for a in (self.i_vx, self.i_vy, self.i_z, self.i_vz):
            a[mask] = 0.0
        self.yaw_sp[mask] = np.asarray(yaw, float)[mask]

    def attitude(self, hover, pos, vel, yaw) -> np.ndarray:
        g, dt = self.g, self.dt
        vx_sp, vy_sp, w, z_sp = (hover[:, k] for k in range(4))
        # velocity in the body-yaw frame (the firmware rotates the estimate by yaw)
        c, s = np.cos(yaw), np.sin(yaw)
        vx_b = c * vel[:, 0] + s * vel[:, 1]
        vy_b = -s * vel[:, 0] + c * vel[:, 1]
        # x, y: velocity PIDs straight to pitch / roll
        ex, ey = vx_sp - vx_b, vy_sp - vy_b
        self.i_vx = np.clip(self.i_vx + ex * dt, -g.i_limit_vxy, g.i_limit_vxy)
        self.i_vy = np.clip(self.i_vy + ey * dt, -g.i_limit_vxy, g.i_limit_vxy)
        pitch = np.clip(g.kp_vxy_deg * self.gain_xy * ex + g.ki_vxy_deg * self.i_vx, -g.tilt_max_deg, g.tilt_max_deg)
        roll_y = np.clip(g.kp_vxy_deg * self.gain_xy * ey + g.ki_vxy_deg * self.i_vy, -g.tilt_max_deg, g.tilt_max_deg)
        # crazyflow: +pitch accelerates along the heading, +roll towards -y (body)
        roll = -roll_y
        # z: position PID -> climb rate -> velocity PID -> thrust about the hover base
        ez = z_sp - pos[:, 2]
        self.i_z = np.clip(self.i_z + ez * dt, -g.i_limit_z, g.i_limit_z)
        vz_sp = np.clip(g.kp_z * self.gain_z * ez + g.ki_z * self.i_z, -g.vz_max, g.vz_max)
        evz = vz_sp - vel[:, 2]
        self.i_vz = np.clip(self.i_vz + evz * dt, -g.i_limit_vz, g.i_limit_vz)
        pwm = g.thrust_base_pwm + g.thrust_scale_pwm * (g.kp_vz * self.gain_z * evz + g.ki_vz * self.i_vz)
        pwm = np.maximum(pwm, g.thrust_min_pwm)
        thrust = np.minimum(self.thrust_k * self.m * G * pwm / g.thrust_base_pwm, self.thrust_max)
        # yaw: the rate moves the setpoint
        self.yaw_sp = (self.yaw_sp + w * dt + math.pi) % (2 * math.pi) - math.pi
        out = np.zeros((self.n, 1, 4))
        out[:, 0, 0] = np.radians(roll)
        out[:, 0, 1] = np.radians(pitch)
        out[:, 0, 2] = self.yaw_sp
        out[:, 0, 3] = thrust
        return out


def drone_params(sim):
    """(mass kg, max collective thrust N) of the sim's drone model."""
    from crazyflow.dynamics import load_params
    p = load_params(sim.dynamics, sim.drone)
    return float(p["mass"]), 4.0 * float(p["thrust_max"])


class HoverPlant:
    """Flies HoverCommands on a crazyflow Sim built with control=Control.attitude.

    The frame is split at the controller's 100 Hz ticks, so the firmware loop
    runs at its own rate whatever the frame rate is (the sim rate must be a
    multiple of 100 Hz)."""

    def __init__(self, sim, gains: HoverGains = HoverGains(),
                 dynamics: Optional[DynamicsConfig] = None, seed: int = 0):
        """dynamics: draw every world a new drone at each reset; None: the nominal drone."""
        self.sim = sim
        self.dynamics = dynamics
        self.rng = np.random.default_rng(seed)
        n = sim.n_worlds
        self.ideal = np.zeros(n, bool)                  # flown as Wrapper.py's SimDrone
        self.delay = np.zeros(n)                        # s: the usual command latency
        self.spike_p = np.zeros(n)                      # share of frames whose command is late
        self.late = np.zeros((n, 1))                    # s: when each sent command arrives, after its frame began
        self.lag = np.zeros((n, 4))                     # s, per hover command column
        self.drag = np.zeros(n)                         # N per m/s
        self.sent = np.zeros((n, 1, 4))                 # the last frames' commands, newest first
        self.filt = np.zeros((n, 4))                    # the command after delay and lag
        m, tmax = drone_params(sim)
        self.ctrl = HoverModeController(sim.n_worlds, m, tmax, gains)
        self.every = int(round(sim.freq / gains.rate_hz))
        if abs(sim.freq / gains.rate_hz - self.every) > 1e-9:
            raise ValueError("sim freq %d Hz is not a multiple of the hover loop's %g Hz"
                             % (sim.freq, gains.rate_hz))
        self.phase = 0

    def state(self):
        st = self.sim.data.states
        p = np.asarray(st.pos[:, 0], float)
        v = np.asarray(st.vel[:, 0], float)
        yaw = Rotation.from_quat(np.asarray(st.quat[:, 0])).as_euler("xyz")[:, 2]
        return p, v, yaw

    def reset(self, mask=None):
        mask = np.ones(self.sim.n_worlds, bool) if mask is None else np.asarray(mask, bool)
        p, _, yaw = self.state()
        self.ctrl.reset(mask, yaw)
        if self.dynamics is not None:
            self._draw(mask)
            hold = np.column_stack([np.zeros((len(p), 3)), p[:, 2]])    # before the first command: hover
            self.sent[mask] = hold[mask][:, None]
            self.late[mask] = 0.0                       # ... already there
            self.filt[mask] = hold[mask]

    def _draw(self, mask):
        """A new drone for every world in mask."""
        d, n, m = self.dynamics, int(mask.sum()), mask

        def uni(r):
            return self.rng.uniform(r[0], r[1], n)

        def log_uni(r):
            return np.exp(self.rng.uniform(math.log(r[0]), math.log(r[1]), n))

        self.ideal[m] = self.rng.random(n) < d.ideal_prob
        self.delay[m] = uni(d.delay_s)
        self.spike_p[m] = uni(d.spike_prob)
        xy = uni(d.lag_xy_s)
        self.lag[m] = np.column_stack([xy, xy, uni(d.lag_yaw_s), uni(d.lag_z_s)])
        self.ctrl.gain_xy[m], self.ctrl.gain_z[m] = log_uni(d.gain_xy), log_uni(d.gain_z)
        self.ctrl.thrust_k[m] = uni(d.thrust)
        self.drag[m] = uni(d.drag)
        i = m & self.ideal                              # SimDrone has none of these
        self.delay[i] = self.spike_p[i] = self.drag[i] = 0.0
        self.lag[i] = 0.0
        self.ctrl.gain_xy[i] = self.ctrl.gain_z[i] = self.ctrl.thrust_k[i] = 1.0

    def params(self) -> np.ndarray:
        """(n, DYN_DIM): every world's true drone, about +-1. Nominal: zeros. Critic only."""
        c = self.ctrl
        return np.column_stack([self.ideal, self.delay / 0.067,
                                self.lag[:, 0] / 0.05, self.lag[:, 2] / 0.25,
                                self.lag[:, 3] / 0.05, np.log(c.gain_xy) / 0.35, np.log(c.gain_z) / 0.6,
                                (c.thrust_k - 1.0) / 0.15, self.drag / 0.03])

    def describe(self, w) -> str:
        """World w's drone, in a few words."""
        if self.ideal[w]:
            return "Wrapper's drone"
        if self.dynamics is None:
            return "nominal drone"
        c = self.ctrl
        return ("delay %2.0f ms, %2.0f%% late, lag xy %2.0f z %2.0f yaw %2.0f ms, gain xy x%.2f z x%.2f, thrust x%.2f, drag %.3f"
                % (1000 * self.delay[w], 100 * self.spike_p[w], 1000 * self.lag[w, 0], 1000 * self.lag[w, 3], 1000 * self.lag[w, 2],
                   c.gain_xy[w], c.gain_z[w], c.thrust_k[w], self.drag[w]))

    def _arrived(self, t_frame, frame_s, dt):
        """(n, 4): the command acting t_frame s into this frame, after each world's latency
        and lag: the newest command that has arrived (the oldest kept, if none has)."""
        frames_ago = np.arange(self.sent.shape[1]) * frame_s
        arrived = self.late - frames_ago <= t_frame + 1e-9          # (n, F): arrival times are in order
        age = np.where(arrived.any(1), arrived.argmax(1), self.sent.shape[1] - 1)
        cmd = self.sent[np.arange(len(age)), age]
        k = np.where(self.lag > 1e-6, 1.0 - np.exp(-dt / np.maximum(self.lag, 1e-6)), 1.0)
        self.filt += k * (cmd - self.filt)
        return self.filt

    def _write(self, **states):
        st = self.sim.data.states
        self.sim.data = self.sim.data.replace(states=st.replace(**{
            k: jnp.asarray(x, getattr(st, k).dtype) for k, x in states.items()}))

    def _fly_ideal(self, hover, p0, yaw0, duration_s):
        """Put the ideal worlds where Wrapper.py's SimDrone would be after this frame."""
        i = self.ideal
        st = self.sim.data.states
        pos, quat, vel, ang = (np.array(x) for x in (st.pos, st.quat, st.vel, st.ang_vel))
        c, s = np.cos(yaw0[i]), np.sin(yaw0[i])
        v = np.column_stack([c * hover[i, 0] - s * hover[i, 1], s * hover[i, 0] + c * hover[i, 1],
                             (hover[i, 3] - p0[i, 2]) / duration_s])
        pos[i, 0] = p0[i] + v * duration_s
        quat[i, 0] = Rotation.from_euler("xyz", np.column_stack(
            [np.zeros((len(c), 2)), yaw0[i] + hover[i, 2] * duration_s])).as_quat()
        vel[i, 0] = v
        ang[i, 0] = 0.0
        self._write(pos=pos, quat=quat, vel=vel, ang_vel=ang)

    def fly(self, hover: np.ndarray, duration_s: float, on_step=None):
        """Hold the (n, 4) hover command for duration_s of simulated time."""
        steps = total = int(round(duration_s * self.sim.freq))
        vary = self.dynamics is not None
        if vary:
            d = self.dynamics
            longest = max(d.delay_s[1], d.spike_max_s)
            frames = 2 + int(math.ceil(longest / duration_s - 1e-9))
            while self.sent.shape[1] < frames:          # room for the longest latency
                self.sent = np.concatenate([self.sent, self.sent[:, -1:]], axis=1)
                self.late = np.concatenate([self.late, self.late[:, -1:]], axis=1)
            # this frame's command: the usual latency, or late (up to spike_max_s); never
            # before the one sent last frame (the act() loop is one thread)
            n = len(self.delay)
            spike = self.rng.random(n) < self.spike_p
            late = np.where(spike, self.rng.uniform(self.delay, np.maximum(self.delay, d.spike_max_s)), self.delay)
            late = np.maximum(late, self.late[:, 0] - duration_s)
            self.sent = np.concatenate([np.asarray(hover, float)[:, None], self.sent[:, :-1]], axis=1)
            self.late = np.concatenate([late[:, None], self.late[:, :-1]], axis=1)
            p0, _, yaw0 = self.state()
        frame_hover = hover
        while steps > 0:
            if self.phase % self.every == 0:
                p, v, yaw = self.state()
                if vary:
                    hover = self._arrived((total - steps) / self.sim.freq, duration_s, self.ctrl.dt)
                    self._write(force=(-self.drag[:, None] * v)[:, None])
                self.sim.attitude_control(self.ctrl.attitude(hover, p, v, yaw))
            k = min(steps, self.every - self.phase % self.every)
            self.sim.step(k)
            self.phase += k
            steps -= k
            if on_step is not None:
                on_step()
        if vary and self.ideal.any():
            self._fly_ideal(frame_hover, p0, yaw0, duration_s)


# --------------------------------------------------------------------------- #
# The comparison: one command sequence, two drones
# --------------------------------------------------------------------------- #
def scripted_raw(t: float) -> np.ndarray:
    """A policy-like test: forward, a sidestep, a climb, a turn while flying, a stop."""
    if t < 0.5:
        return np.zeros(4)
    if t < 3.0:
        return np.array([0.67, 0.0, 0.0, 0.0])               # 1.0 m/s ahead
    if t < 4.5:
        return np.array([0.0, 0.67, 0.0, 0.0])               # 1.0 m/s left
    if t < 6.0:
        return np.array([0.33, 0.0, 0.4, 0.0])               # climb at 0.6 m/s, 0.5 m/s ahead
    if t < 8.0:
        return np.array([0.6, 0.0, 0.0, 1.0])                # 0.9 m/s ahead, turning 90 deg/s
    return np.zeros(4)                                       # stop and hold


def compare(duration_s=10.0, rate_hz=15.0, csv_path: Optional[str] = None, quiet=False):
    """Fly scripted_raw through Wrapper's command path on both drones; report the gap."""
    from crazyflow.control import Control
    from crazyflow.sim import Sim
    from Wrapper import SimDrone                       # Wrapper.py's own simulated drone

    dt = 1.0 / rate_hz
    start = np.array([0.0, 0.0, 0.7])
    ideal = SimDrone(start, 0.0)
    cmd_ideal = WrapperCommander(dt)
    cmd_ideal.reset(0.0, start[2])

    sim = Sim(n_worlds=1, n_drones=1, control=Control.attitude, freq=600, attitude_freq=600,
              body_rate_freq=600, force_torque_freq=600)
    sim.reset()
    sim.data = sim.data.replace(states=sim.data.states.replace(
        pos=sim.data.states.pos.at[0, 0].set(start)))
    plant = HoverPlant(sim)
    plant.reset()
    cmd_cf = WrapperCommander(dt)
    cmd_cf.reset(0.0, start[2])

    rows = []
    max_tilt = [0.0]

    def tilt():
        rpy = Rotation.from_quat(np.asarray(sim.data.states.quat[0, 0])).as_euler("xyz", degrees=True)
        max_tilt[0] = max(max_tilt[0], abs(rpy[0]), abs(rpy[1]))

    for k in range(int(duration_s * rate_hz)):
        t = k * dt
        raw = scripted_raw(t)
        # Wrapper's drone: the command it builds, followed exactly
        hc_i = cmd_ideal.command(raw, ideal.yaw)
        # crazyflow: the same raw action through the same path, from ITS pose
        p, v, yaw = plant.state()
        hc_c = cmd_cf.command(raw, yaw[0])
        plant.fly(hover_array([hc_c]), dt, on_step=tilt)
        ideal.step(hc_i, dt)
        p, v, yaw = plant.state()
        rows.append([t + dt, *ideal.p, ideal.yaw, *p[0], yaw[0], *v[0], hc_c.vx, hc_c.vy, hc_c.yaw_rate,
                     hc_c.z_distance])
    R = np.array(rows)
    gap = np.linalg.norm(R[:, 1:4] - R[:, 5:8], axis=1)
    ygap = np.degrees(np.abs((R[:, 4] - R[:, 8] + np.pi) % (2 * np.pi) - np.pi))
    if csv_path:
        hdr = ("t,ideal_x,ideal_y,ideal_z,ideal_yaw,cf_x,cf_y,cf_z,cf_yaw,cf_vx,cf_vy,cf_vz,"
               "cmd_vx_body,cmd_vy_body,cmd_yaw_rate,cmd_z")
        np.savetxt(csv_path, R, delimiter=",", header=hdr, comments="", fmt="%.5f")
    if not quiet:
        print("same Wrapper commands, %.0f s at %.0f Hz: Wrapper's SimDrone vs crazyflow hover mode"
              % (duration_s, rate_hz))
        print("   t     SimDrone (x, y, z)        crazyflow (x, y, z)     gap    yaw gap")
        for i in range(0, len(R), int(rate_hz / 2)):
            print("%5.1f  (%5.2f %5.2f %4.2f)  (%5.2f %5.2f %4.2f)  %4.2f m  %5.1f deg"
                  % (R[i, 0], *R[i, 1:4], *R[i, 5:8], gap[i], ygap[i]))
        print("position gap: mean %.2f m, max %.2f m; yaw gap max %.1f deg; max tilt %.1f deg"
              % (gap.mean(), gap.max(), ygap.max(), max_tilt[0]))
        print("held still after 8 s: SimDrone %s, crazyflow %s"
              % (np.round(R[-1, 1:4], 2), np.round(R[-1, 5:8], 2)))
        if csv_path:
            print("wrote", csv_path)
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None, help="write every frame to this CSV")
    ap.add_argument("--duration", type=float, default=10.0)
    a = ap.parse_args(argv)
    compare(a.duration, csv_path=a.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
