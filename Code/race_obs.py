"""What the RL racer's network sees and does: one definition for training and flight.

    rl_race_env.RaceVecEnv     builds every world's observation with build_obs()
    policy.RLRacer             builds the same observation in act(), runs the network
                               exported by tools/export_racer.py (RacerNet), and turns
                               its output into Wrapper.py's Action with raw_to_command()

numpy only (the lab container has nothing else), so this module must not
import crazyflow_env, jax or mujoco.

THE OBSERVATION (OBS_DIM numbers)
    velocity in the body frame / 1.5                                    3
    position in the flight box, -1..1                                   3
    cos, sin of yaw                                                     2
    next leg: estimated opening centre, body frame / 2 (clip +-2)       3
              estimated normal, body frame (x, y)                       2
              signed distance through its plane / 2 (clip +-2)          1
              locked (>= HITS_LOCK detections), frozen, seen now        3
              kind one-hot (racing, unknown, finish), run back          4
    the leg after: estimated centre (body / 2) and normal (body x, y)   5
    progress: legs done / legs                                          1
    the last ACTION_HISTORY actions sent, newest first                  4 x ACTION_HISTORY
              (the network's raw output clipped to [-1, 1]; zeros
              before a run's first actions)
Velocity is MEASURED, as splat_hitl's runtime measures it: the change in
position over the last frame (zero on a run's first frame), not the true
velocity of the simulator.

THE ACTION (ACT_DIM numbers in [-1, 1]): vx, vy, vz (body FLU) and the yaw
rate. raw_to_command() scales them as the training environment does
(hover_dynamics.WrapperCommander: action_from_raw x ACTION_SCALE with the norm
limited, yaw rate x MAX_YAW_RATE). Wrapper.py and the drone take a policy's
Action as m/s as it is, so a policy must apply it itself.
"""
from __future__ import annotations

import math

import numpy as np

ACT_DIM = 4                                     # vx, vy, vz (body FLU), yaw rate
ACTION_HISTORY = 2                              # past actions in the observation: the hover
                                                # loop lags ~0.25 s, about 4 frames at 15 Hz
OBS_DIM = 27 + ACT_DIM * ACTION_HISTORY
KINDS = ("racing", "unknown", "finish")
BOX_MIN = np.array([-0.50, -1.20, 0.10])        # the drone's flight box (geofence), m
BOX_MAX = np.array([5.25, 1.20, 1.80])
BOX_MID = 0.5 * (BOX_MIN + BOX_MAX)
BOX_HALF = 0.5 * (BOX_MAX - BOX_MIN)
ACTION_SCALE = 1.5                              # p5_contract.json action.scale, m/s
MAX_YAW_RATE = math.radians(90.0)               # splat_hitl Limits.max_yaw_rate_rad_s


def _racer_mod():
    """policy.py, for HITS_LOCK and D_COMMIT. Imported here, not at the top:
    policy.py imports this module from RLRacer."""
    import policy
    return policy


def peek_estimate(racer, i):
    """racer.estimate(i) without caching it. estimate() fixes a run-back leg's
    anchor the first time it is called, so asking early (for the lookahead)
    would change what the racer later believes."""
    if i in racer.est:
        return racer.est[i]
    saved = dict(racer.est)
    e = racer.estimate(i)
    racer.est = saved
    return e


def advance_legs(racer, p):
    """FinalRacer's leg bookkeeping for this frame, before perception.

    The current leg moves on when the drone crosses its ESTIMATED plane
    (act(): a > 0.02), and its estimate freezes D_COMMIT before the opening
    (follow_leg()). Sets racer.mode (search / approach / through / done), which
    _find_opening() checks. Returns the leg now flown to, or None when done.

    With racer.check_last_window (flight and --eval, never training) the last window
    before the finish only counts when crossed inside its opening: otherwise the racer
    stays on it, with racer.missed_at set (FinalRacer.last_leg_command flies it again)."""
    rm = _racer_mod()
    check = racer.check_last_window
    while racer.next_leg is not None:
        e = racer.estimate(racer.leg)
        a = e.along(p)
        if racer.next_leg.kind != "finish" and a > -rm.D_COMMIT:
            e.frozen = True
        if a > 0.02:
            if check and racer.missed_last_window(e, p):
                break
            racer.leg += 1
            continue
        break
    if check:
        racer.p_last = np.array(p, float)
    leg = racer.next_leg
    if leg is None:
        racer.mode = "done"
        return None
    e = racer.estimate(racer.leg)
    racer.mode = "through" if e.frozen else ("approach" if e.hits >= rm.HITS_LOCK else "search")
    return leg


def build_obs(racer, p, v, yaw, seen, past_actions=None) -> np.ndarray:
    """One world's observation (OBS_DIM,) from the racer's estimates.

    p, v: position (m) and measured velocity (m/s), world; yaw: rad;
    seen: whether perception gave an accepted detection this frame;
    past_actions: (ACTION_HISTORY, ACT_DIM), the last actions sent, newest first
    (an ActionHistory's .past); None: zeros, as before a run's first action."""
    rm = _racer_mod()
    c, s = math.cos(yaw), math.sin(yaw)

    def body(x):
        return np.array([c * x[0] + s * x[1], -s * x[0] + c * x[1], x[2]])

    legs = racer.race.legs
    o = [*(body(v) / 1.5), *((p - BOX_MID) / BOX_HALF), c, s]
    i = racer.leg
    if i < len(legs):
        e = racer.estimate(i)
        leg = legs[i]
        o += [*np.clip(body(e.c - p) / 2.0, -2, 2), *body(e.n)[:2],
              float(np.clip(e.along(p) / 2.0, -2, 2)),
              float(e.hits >= rm.HITS_LOCK), float(e.frozen), float(seen),
              *[float(leg.kind == k) for k in KINDS], float(leg.back)]
    else:
        o += [0.0] * 13
    if i + 1 < len(legs):
        e2 = peek_estimate(racer, i + 1)
        o += [*np.clip(body(e2.c - p) / 2.0, -2, 2), *body(e2.n)[:2]]
    else:
        o += [0.0] * 5
    o.append(i / len(legs))
    if past_actions is None:
        o += [0.0] * (ACT_DIM * ACTION_HISTORY)
    else:
        o += [float(x) for x in np.asarray(past_actions, float).reshape(ACT_DIM * ACTION_HISTORY)]
    return np.asarray(o, np.float32)


class ActionHistory:
    """The last ACTION_HISTORY actions of n runs, newest first, as build_obs takes them.

    push() stores what was SENT: the network's output clipped to [-1, 1], the
    numbers raw_to_command() and WrapperCommander scale."""

    def __init__(self, n=1):
        self.buf = np.zeros((n, ACTION_HISTORY, ACT_DIM))

    def reset(self, mask=None):
        if mask is None:
            self.buf[:] = 0.0
        else:
            self.buf[np.asarray(mask, bool)] = 0.0

    def push(self, actions):
        a = np.clip(np.asarray(actions, float).reshape(-1, ACT_DIM), -1.0, 1.0)
        self.buf[:, 1:] = self.buf[:, :-1]
        self.buf[:, 0] = a

    @property
    def past(self):
        """(n, ACTION_HISTORY, ACT_DIM); [0] for a single run."""
        return self.buf


def raw_to_command(raw):
    """The network's 4 numbers -> (body velocity m/s (3,), yaw rate rad/s), as
    WrapperCommander does: clip to [-1, 1], x ACTION_SCALE with the 3-vector's
    norm limited to ACTION_SCALE (not per axis), yaw rate x MAX_YAW_RATE."""
    a = np.clip(np.asarray(raw, float).reshape(ACT_DIM), -1.0, 1.0)
    v = a[:3] * ACTION_SCALE
    n = float(np.linalg.norm(v))
    if n > ACTION_SCALE:
        v *= ACTION_SCALE / n
    return v, float(a[3]) * MAX_YAW_RATE


class RacerNet:
    """The PPO actor, exported by tools/export_racer.py, in numpy.

    Observation normalisation (the checkpoint's running mean and variance,
    clipped to +-10), then Dense + tanh per hidden layer and a linear output:
    the policy's mean action, as train_racer.py --eval flies it."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        if int(d["obs_dim"]) != OBS_DIM or int(d["act_dim"]) != ACT_DIM:
            raise ValueError("%s: obs %d / act %d, this code has %d / %d"
                             % (path, int(d["obs_dim"]), int(d["act_dim"]), OBS_DIM, ACT_DIM))
        n = int(d["n_layers"])
        self.W = [d["W%d" % k].astype(np.float32) for k in range(n)]
        self.b = [d["b%d" % k].astype(np.float32) for k in range(n)]
        self.mean = d["obs_mean"].astype(np.float64)
        self.std = np.sqrt(d["obs_var"].astype(np.float64) + 1e-8)
        self.meta = {k: d[k].item() for k in ("images", "depth_width", "steps", "source") if k in d}

    def __call__(self, obs):
        x = np.clip((np.asarray(obs, np.float64) - self.mean) / self.std, -10, 10).astype(np.float32)
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if k < len(self.W) - 1:
                x = np.tanh(x)
        return x
