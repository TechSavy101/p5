#!/usr/bin/env python3
"""PPO for the P5 race on RaceVecEnv: train, resume, evaluate, watch.

    python Code/train_racer.py                                  # train, 32 worlds, runs/racer/
    python Code/train_racer.py --worlds 32 --steps 2000000 --run big
    python Code/train_racer.py --resume runs/racer/latest.pkl   # carry on
    python Code/train_racer.py --eval runs/racer/best.pkl       # 16 fresh layouts, deterministic
    python Code/train_racer.py --eval runs/racer/best.pkl --watch   # ... and draw world 0
    python Code/train_racer.py --splat                          # perception sees the splat (GPU)
    python Code/train_racer.py --noise                          # no images: true layout + noise (fast)
    python Code/train_racer.py --random_start                   # start partway along the course

IMAGES: what FinalRacer's perception is handed (RaceVecEnv's `images`).
  default   depth from MJX ray casting against the MuJoCo boards, --depth-width
            wide, no RGB: fast, any machine.
  --noise   no images and no finder: the racer's estimates are the world's TRUE layout
            plus noise: a small offset per board per episode (--noise-pos, --noise-z,
            --noise-yaw) and per-detection noise growing with range and view angle
            (--noise-jitter[-per-m], --noise-jitter-yaw[-per-m]), whenever the real finder
            would detect the opening, accepted and blended by FinalRacer.locate()
            (RaceVecEnv images="noise").
            ~40x an mjx step's speed, so train on it; --eval then flies on mjx unless
            told otherwise.
  --splat   RGB + depth rendered from the Gaussian splat, each world's boards cut
            out of it and moved to that world's random layout (splat_worlds.py),
            with Wrapper.py's renderer at the contract's size (p5_contract.json).
            --splat-backend gpu (gsplat in this process: torch + gsplat + CUDA),
            cpu (numpy: seconds per frame, smoke tests only) or auto.
  The choice is saved in the checkpoint; --eval flies with it unless --splat /
  --mjx says otherwise.

Every rollout is collected on freshly drawn layouts: a world that ends is reset
onto a new random course (crazyflow_env's perturbation). The policy has to fly
what FinalRacer's perception reports, not a memorised course.

PPO, plainly (Schulman et al. 2017):
  * Gaussian policy with a state-independent log-std; separate actor and critic
    MLPs (tanh);
  * an asymmetric critic: it sees the actor's observation plus RaceVecEnv.critic_obs(),
    the TRUE velocity, next opening and reference path (training only; the exported
    policy is the actor, which never sees them). Each input has its own running
    normalisation;
  * GAE(lambda), clipped surrogate, value loss, a little entropy;
  * running observation normalisation, saved with the weights;
  * time-limit truncation bootstrapped with V(final obs), so running out of
    time is not taught as a crash.
Everything is jitted except the environment: perception is numpy, per world.

Logs: runs/<run>/progress.csv, one row per update:
  * the mean return of the episodes that ended;
  * completion and crash rates;
  * mean Wrapper.score() points;
  * the mean time of the completed runs;
  * r_<term>: each reward term's mean per episode (rl_race_env.REWARD_TERMS), which
    add up to the return: where the return comes from (also printed each update).
With --random_start, points and gates count only what each episode flew (the
legs credited at its start are taken off); complete and finish time still
include runs that began partway along.
Checkpoints: latest.pkl every update, best.pkl at the highest mean return of the
last 200 episodes, or with a reward schedule (--*_start) or --best_by points the highest
smoothed (points, -time).
"""
from __future__ import annotations

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import argparse
import csv
import math
import pickle
import sys
import time
from dataclasses import asdict, dataclass, replace as dc_replace
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
import flax.linen as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from crazyflow_env import PerturbConfig                     # noqa: E402
from hover_dynamics import DynamicsConfig                   # noqa: E402
from rl_race_env import (ACT_DIM, N_LEGS, OBS_DIM, PRIV_DIM, REWARD_TERMS, LayoutNoise,   # noqa: E402
                         RaceVecEnv, RewardConfig, StateNoise)


# --------------------------------------------------------------------------- #
@dataclass
class PPOConfig:
    worlds: int = 16
    rollout: int = 128              # steps per world per update (17 s of flight)
    total_steps: int = 1_000_000
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    hidden: Sequence[int] = (128, 128)
    init_log_std: float = -0.5
    final_log_std: Optional[float] = None   # set: log std scheduled (not learned), linear from init_log_std to this
    best_by: str = "auto"                   # best.pkl: "return", "points" (then time), or "auto": points when a reward schedule runs, else return
    # reward schedule: each term set here starts at this value and moves linearly to its
    # RewardConfig value (the usual flag) by reward_ramp_steps env steps (None: fixed)
    accel_penalty_start: Optional[float] = None
    action_rate_penalty_start: Optional[float] = None
    crash_penalty_start: Optional[float] = None
    align_weight_start: Optional[float] = None
    close_call_penalty_start: Optional[float] = None
    slow_penalty_start: Optional[float] = None
    step_penalty_start: Optional[float] = None
    finish_bonus_start: Optional[float] = None
    miss_penalty_start: Optional[float] = None
    stall_penalty_start: Optional[float] = None
    reward_ramp_steps: int = 0              # 0: total_steps
    # these scheduled terms hold their start value until the curriculum reaches full difficulty,
    # then ramp to their value over reward_ramp_steps (0: the steps left); empty: all ramp from step 0
    ramp_after_curriculum: Sequence[str] = ()
    # curriculum: the course's difficulty, 0 (the windows on one straight line, close together,
    # never moved) to 1 (the training map, PerturbConfig's full randomness). It starts at
    # curriculum_start and goes up one of curriculum_stages equal stages after an update by which
    # every drone has flown the whole course at the current one (class Curriculum). None: always 1
    curriculum_start: Optional[float] = None
    curriculum_stages: int = 20
    curriculum_pass: float = 1.0            # the share of the drones that must have (1: every one)
    # crash_penalty follows the curriculum, not env steps: from crash_penalty_start as a stage
    # begins to crash_penalty as its drones get through, then back for the next stage
    crash_within_curriculum: bool = False
    log_std_decay_steps: int = 0            # ... over this many env steps, then held (0: total_steps)
    seed: int = 0
    max_time_s: float = 20.0
    depth_width: int = 96
    images: str = "mjx"             # "mjx", "splat" or "noise": see IMAGES above
    noise_pos_m: float = LayoutNoise.pos_m          # images="noise" (rl_race_env.LayoutNoise)
    noise_z_m: float = LayoutNoise.z_m
    noise_yaw_deg: float = LayoutNoise.yaw_deg
    noise_jitter_m: float = LayoutNoise.jitter_m
    noise_jitter_yaw_deg: float = LayoutNoise.jitter_yaw_deg
    noise_jitter_per_m: float = LayoutNoise.jitter_per_m
    noise_jitter_yaw_per_m_deg: float = LayoutNoise.jitter_yaw_per_m_deg
    noise_fuse: bool = LayoutNoise.fuse
    # the pose the policy is told: the truth + Vicon-like noise (rl_race_env.StateNoise; all 0: exact)
    state_noise_pos_m: float = StateNoise.pos_white_m
    state_noise_drift_m: float = StateNoise.pos_drift_m
    state_noise_yaw_deg: float = StateNoise.yaw_white_deg
    state_noise_yaw_drift_deg: float = StateNoise.yaw_drift_deg
    splat_backend: str = "auto"
    dynamics: str = "random"        # the drone: "nominal", "random" or "wrapper" (hover_dynamics.DynamicsConfig)
    dyn_ideal_prob: float = DynamicsConfig.ideal_prob   # "random": share of episodes on Wrapper.py's SimDrone
    dyn_delay_frames: float = 1.0   # ... the longest usual command latency, in 15 Hz frames
    dyn_spike_prob: float = 0.10    # ... the most frames of a drone whose command is late
    dyn_spike_ms: float = 120.0     # ... and how late, at most (ms)
    dyn_curriculum: bool = False    # ... the ranges grow with the curriculum's difficulty, from the nominal drone
    reward_scale: float = 0.05      # the learner sees reward x this (a crash: -10); logs stay in points
    random_start: bool = False      # start episodes partway along the reference path (RaceVecEnv)
    random_start_prob: float = 0.0   # ... this often; the rest start at the layout's start (0: always the start)
    random_start_decay_steps: int = 0  # ... falling linearly from random_start_prob to random_start_min_prob over this many env steps (0: constant)
    random_start_min_prob: float = 0.0  # ... the floor the decay stops at
    random_start_focus: float = 0.0     # ... the fraction of random starts before the window, the turnaround and the first gate back
    takeoff_turn: bool = False      # episodes from the layout's start begin with RLRacer's take-off turn (RaceVecEnv)

    @classmethod
    def from_saved(cls, saved: dict, **changes):
        """A checkpoint's cfg, without the options this code no longer has."""
        return cls(**{**{k: v for k, v in saved.items() if k in cls.__dataclass_fields__}, **changes})


class RunningMeanStd:
    """Observation normalisation (Welford, batched)."""

    def __init__(self, shape):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, np.float64)
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def norm(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)

    def state(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load(self, d):
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


class MLP(nn.Module):
    hidden: Sequence[int]
    out: int
    out_scale: float = 1.0

    @nn.compact
    def __call__(self, x):
        for h in self.hidden:
            x = nn.tanh(nn.Dense(h, kernel_init=nn.initializers.orthogonal(math.sqrt(2)))(x))
        return nn.Dense(self.out, kernel_init=nn.initializers.orthogonal(self.out_scale))(x)


class ActorCritic(nn.Module):
    hidden: Sequence[int]
    init_log_std: float

    def setup(self):
        self.actor = MLP(self.hidden, ACT_DIM, 0.01)
        self.critic = MLP(self.hidden, 1, 1.0)
        self.log_std = self.param("log_std", lambda k: jnp.full((ACT_DIM,), self.init_log_std))

    def __call__(self, x, priv):
        """x: the actor's observation; priv: the critic's privileged inputs (critic_obs())."""
        return self.actor(x), self.log_std, self.critic(jnp.concatenate([x, priv], -1))[..., 0]

    def policy(self, x):
        """The actor alone: the mean action from the observation."""
        return self.actor(x)


def gauss_logp(a, mu, log_std):
    return jnp.sum(-0.5 * ((a - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * math.log(2 * math.pi), -1)


# --------------------------------------------------------------------------- #
class PPO:
    def __init__(self, cfg: PPOConfig):
        self.cfg = cfg
        self.net = ActorCritic(tuple(cfg.hidden), cfg.init_log_std)
        self.key = jax.random.PRNGKey(cfg.seed)
        self.key, k = jax.random.split(self.key)
        self.params = self.net.init(k, jnp.zeros((1, OBS_DIM)), jnp.zeros((1, PRIV_DIM)))
        self.tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))
        self.opt = self.tx.init(self.params)
        self.obs_rms = RunningMeanStd(OBS_DIM)
        self.priv_rms = RunningMeanStd(PRIV_DIM)        # the critic's privileged inputs

        net, c = self.net, cfg

        @jax.jit
        def act(params, obs, priv, key):
            mu, log_std, v = net.apply(params, obs, priv)
            a = mu + jnp.exp(log_std) * jax.random.normal(key, mu.shape)
            return a, gauss_logp(a, mu, log_std), v

        @jax.jit
        def act_mean(params, obs):
            return net.apply(params, obs, method=ActorCritic.policy)

        @jax.jit
        def value(params, obs, priv):
            return net.apply(params, obs, priv)[2]

        def loss_fn(params, b):
            mu, log_std, v = net.apply(params, b["obs"], b["priv"])
            if c.final_log_std is not None:             # scheduled: set each update, never learned
                log_std = jax.lax.stop_gradient(log_std)
            logp = gauss_logp(b["act"], mu, log_std)
            ratio = jnp.exp(logp - b["logp"])
            # the policy loss counts only the frames the network flew (live: not the
            # take-off turn's, whose action was replaced); the value loss counts every frame
            m = b["live"]
            n = jnp.maximum(m.sum(), 1.0)
            mean = (b["adv"] * m).sum() / n
            std = jnp.sqrt((((b["adv"] - mean) ** 2) * m).sum() / n)
            adv = (b["adv"] - mean) / (std + 1e-8)
            pg = -(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - c.clip, 1 + c.clip) * adv) * m).sum() / n
            vl = 0.5 * ((v - b["ret"]) ** 2).mean()
            ent = jnp.sum(log_std + 0.5 * math.log(2 * math.pi * math.e))
            loss = pg + c.vf_coef * vl - c.ent_coef * ent
            return loss, {"pg": pg, "vf": vl, "ent": ent,
                          "kl": (((ratio - 1) - jnp.log(ratio)) * m).sum() / n,
                          "clipfrac": ((jnp.abs(ratio - 1) > c.clip) * m).sum() / n}

        @jax.jit
        def update(params, opt, b):
            (_, stats), g = jax.value_and_grad(loss_fn, has_aux=True)(params, b)
            upd, opt = self.tx.update(g, opt, params)
            return optax.apply_updates(params, upd), opt, stats

        self._act, self._act_mean, self._value, self._update = act, act_mean, value, update

    # -- persistence ---------------------------------------------------------
    def save(self, path, extra=None):
        # written aside, then renamed over the old one in one step: a copy taken mid-run (scp)
        # or a job killed mid-save never gets a half-written checkpoint
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump({"params": jax.device_get(self.params), "opt": jax.device_get(self.opt),
                         "obs_rms": self.obs_rms.state(), "priv_rms": self.priv_rms.state(),
                         "cfg": asdict(self.cfg), "obs_dim": OBS_DIM, "act_dim": ACT_DIM,
                         "priv_dim": PRIV_DIM, **(extra or {})}, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def load(self, path):
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        if d.get("obs_dim") != OBS_DIM or d.get("act_dim") != ACT_DIM or d.get("priv_dim") != PRIV_DIM:
            raise ValueError("%s was trained with obs %s / act %s / critic extra %s, this code has "
                             "%d / %d / %d" % (path, d.get("obs_dim"), d.get("act_dim"), d.get("priv_dim"),
                                               OBS_DIM, ACT_DIM, PRIV_DIM))
        self.params, self.opt = d["params"], d["opt"]
        self.obs_rms.load(d["obs_rms"])
        self.priv_rms.load(d["priv_rms"])
        return d

    # -- acting ---------------------------------------------------------------
    def act(self, obs, priv=None, deterministic=False):
        """Sampled actions, their log-probs and values (priv: critic_obs(), needed unless
        deterministic); deterministic: the mean action only, from obs alone."""
        x = jnp.asarray(self.obs_rms.norm(obs))
        if deterministic:
            return np.asarray(self._act_mean(self.params, x)), None, None
        self.key, k = jax.random.split(self.key)
        a, logp, v = self._act(self.params, x, jnp.asarray(self.priv_rms.norm(priv)), k)
        return np.asarray(a), np.asarray(logp), np.asarray(v)

    def value(self, obs, priv):
        return np.asarray(self._value(self.params, jnp.asarray(self.obs_rms.norm(obs)),
                                      jnp.asarray(self.priv_rms.norm(priv))))

    # -- learning --------------------------------------------------------------
    def learn(self, buf):
        """buf: obs (T, N, D) and priv (T, N, PRIV_DIM) normalised, act, logp, val, rew,
        done (T, N), last_val (N); live (T, N), optional: 0 where the action was not
        flown (the take-off turn), left out of the policy loss."""
        c = self.cfg
        T, N = buf["rew"].shape
        adv = np.zeros((T, N), np.float32)
        last = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nv = buf["last_val"] if t == T - 1 else buf["val"][t + 1]
            nonterm = 1.0 - buf["done"][t]
            delta = buf["rew"][t] + c.gamma * nv * nonterm - buf["val"][t]
            last = delta + c.gamma * c.lam * nonterm * last
            adv[t] = last
        ret = adv + buf["val"]
        flat = {"obs": buf["obs"].reshape(T * N, -1), "priv": buf["priv"].reshape(T * N, -1),
                "act": buf["act"].reshape(T * N, -1),
                "logp": buf["logp"].reshape(-1), "adv": adv.reshape(-1), "ret": ret.reshape(-1),
                "live": (buf["live"] if "live" in buf else np.ones((T, N), np.float32)).reshape(-1)}
        idx = np.arange(T * N)
        mb = (T * N) // c.minibatches
        stats = []
        for _ in range(c.epochs):
            np.random.shuffle(idx)
            for k in range(c.minibatches):
                j = idx[k * mb:(k + 1) * mb]
                b = {kk: jnp.asarray(vv[j]) for kk, vv in flat.items()}
                self.params, self.opt, s = self._update(self.params, self.opt, b)
                stats.append(jax.device_get(s))
        return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}


# --------------------------------------------------------------------------- #
def make_env(cfg: PPOConfig, perturb: PerturbConfig, reward: RewardConfig, seed=None):
    return RaceVecEnv(n_worlds=cfg.worlds, seed=cfg.seed if seed is None else seed, perturb=perturb,
                      reward=reward, max_time_s=cfg.max_time_s, depth_width=cfg.depth_width,
                      images=cfg.images, splat_backend=cfg.splat_backend,
                      random_start=cfg.random_start, random_start_prob=cfg.random_start_prob,
                      random_start_focus=cfg.random_start_focus, takeoff_turn=cfg.takeoff_turn,
                      dynamics=DynamicsConfig.make(cfg.dynamics, ideal_prob=cfg.dyn_ideal_prob,
                                                   delay_s=(0.0, cfg.dyn_delay_frames / 15.0),
                                                   spike_prob=(0.0, cfg.dyn_spike_prob),
                                                   spike_max_s=cfg.dyn_spike_ms / 1000.0),
                      noise=LayoutNoise(pos_m=cfg.noise_pos_m, z_m=cfg.noise_z_m, yaw_deg=cfg.noise_yaw_deg,
                                        jitter_m=cfg.noise_jitter_m,
                                        jitter_yaw_deg=cfg.noise_jitter_yaw_deg,
                                        jitter_per_m=cfg.noise_jitter_per_m,
                                        jitter_yaw_per_m_deg=cfg.noise_jitter_yaw_per_m_deg,
                                        fuse=cfg.noise_fuse),
                      state_noise=StateNoise(pos_white_m=cfg.state_noise_pos_m, pos_drift_m=cfg.state_noise_drift_m,
                                             yaw_white_deg=cfg.state_noise_yaw_deg,
                                             yaw_drift_deg=cfg.state_noise_yaw_drift_deg))


def scheduled_log_std(cfg: PPOConfig, steps: int) -> float:
    """The exploration log std after `steps` env steps when it is scheduled (cfg.final_log_std
    set): linear from cfg.init_log_std to cfg.final_log_std over cfg.log_std_decay_steps
    (cfg.total_steps when 0), then held."""
    span = cfg.log_std_decay_steps if cfg.log_std_decay_steps > 0 else cfg.total_steps
    f = min(1.0, steps / max(span, 1))
    return cfg.init_log_std + f * (cfg.final_log_std - cfg.init_log_std)


def set_log_std(agent: "PPO", value: float):
    """Overwrite the policy's log std parameter (every action dimension) with value."""
    p = agent.params
    inner = dict(p["params"])
    inner["log_std"] = jnp.full((ACT_DIM,), value, jnp.float32)
    agent.params = type(p)({**p, "params": inner})


SCHEDULED_TERMS = ("accel_penalty", "action_rate_penalty", "crash_penalty", "align_weight", "close_call_penalty",
                   "slow_penalty", "step_penalty", "finish_bonus", "miss_penalty", "stall_penalty")
# --ramp_after_curriculum with no terms named: the penalties on how the drone flies (speed, jerk)
SPEED_TERMS = ("slow_penalty", "accel_penalty", "action_rate_penalty")


def reward_schedule(cfg: PPOConfig) -> dict:
    """{RewardConfig field: start value} for the terms cfg schedules."""
    return {k: getattr(cfg, k + "_start") for k in SCHEDULED_TERMS
            if getattr(cfg, k + "_start") is not None}


def scheduled_reward(cfg: PPOConfig, final: RewardConfig, steps: int,
                     stage_progress: float = 0.0, full_at: Optional[int] = 0) -> RewardConfig:
    """The reward after `steps` env steps: each scheduled term linear from its start value
    to its value in `final` over cfg.reward_ramp_steps (cfg.total_steps when 0), then held;
    every other term as in `final`. With cfg.crash_within_curriculum, crash_penalty ignores
    steps: it is linear in `stage_progress` (Curriculum.progress). The terms in
    cfg.ramp_after_curriculum hold their start value until full_at, the env step the
    curriculum reached full difficulty (None: not yet), then ramp over cfg.reward_ramp_steps
    (when 0: the steps left after full_at)."""
    sched = reward_schedule(cfg)
    if not sched:
        print(f"Returning final state for config-> {final}")
        return final
    span = cfg.reward_ramp_steps if cfg.reward_ramp_steps > 0 else cfg.total_steps
    f_steps = min(1.0, steps / max(span, 1))
    if full_at is None:
        f_late = 0.0
    else:
        late_span = cfg.reward_ramp_steps if cfg.reward_ramp_steps > 0 else cfg.total_steps - full_at
        f_late = min(1.0, max(0.0, (steps - full_at) / max(late_span, 1)))
    f = {k: (stage_progress if k == "crash_penalty" and cfg.crash_within_curriculum
             else f_late if k in cfg.ramp_after_curriculum else f_steps) for k in sched}
    return dc_replace(final, **{k: v0 + f[k] * (getattr(final, k) - v0) for k, v0 in sched.items()})


class Curriculum:
    """The course's difficulty. A drone has passed the current stage while its latest
    whole-course flight on it (begun before the first window, no legs credited) finished;
    failing the next one takes that back. Once the share cfg.curriculum_pass of the drones
    has, update() goes up a stage and every drone starts over. It never goes down."""

    def __init__(self, cfg: PPOConfig, difficulty: Optional[float] = None):
        self.cfg = cfg
        self.difficulty = cfg.curriculum_start if difficulty is None else float(difficulty)
        self.stage = 0                                  # counts the raises
        self.flying = np.zeros(cfg.worlds, int)         # the stage each drone's course was drawn at
        self.passed = np.zeros(cfg.worlds, bool)
        self.progress = 0.0                             # through this stage, 0-1: the most drones that have
                                                        # passed it at once, of those needed to go up

    def ended(self, w: int, whole: bool, complete: bool):
        """Drone w's episode ended; its next course is drawn at the current stage."""
        if whole and self.flying[w] == self.stage:
            self.passed[w] = complete
        self.flying[w] = self.stage

    def update(self) -> bool:
        """After a rollout: go up a stage if enough drones have passed this one."""
        share = self.passed.mean()
        self.progress = max(self.progress, min(1.0, share / self.cfg.curriculum_pass))
        if self.difficulty >= 1.0 or share < self.cfg.curriculum_pass:
            return False
        self.difficulty = min(1.0, self.difficulty + 1.0 / self.cfg.curriculum_stages)
        if self.difficulty > 1.0 - 1e-9:
            self.difficulty = 1.0
        self.stage += 1
        self.passed[:] = False
        self.progress = 0.0
        return True


def course_at(full: PerturbConfig, difficulty: float) -> PerturbConfig:
    """`full` at a difficulty from 0 to 1: how far the windows have spread from the straight
    line to the training map, and every bound on their random moves and turns, x difficulty.
    The share of mirrored courses stays as it is."""
    return dc_replace(full, spread=difficulty, **{k: difficulty * getattr(full, k) for k in (
        "shift_m", "dz_m", "yaw_deg", "tilt_deg", "start_jitter_m", "start_yaw_deg")})


def random_start_prob(cfg: PPOConfig, steps: int) -> float:
    """The fraction of episodes that start randomly after `steps` env steps:
    cfg.random_start_prob, falling linearly to cfg.random_start_min_prob at
    cfg.random_start_decay_steps and staying there (constant when that is 0)."""
    if cfg.random_start_decay_steps <= 0:
        return cfg.random_start_prob
    lo = min(cfg.random_start_min_prob, cfg.random_start_prob)
    return lo + (cfg.random_start_prob - lo) * max(0.0, 1.0 - steps / cfg.random_start_decay_steps)


def train(cfg: PPOConfig, perturb: PerturbConfig, reward: RewardConfig, run_dir: str, resume=None,
          init_from=None, meta=None):
    """resume: carry a run on (its steps, optimiser and curriculum). init_from: a new run
    (steps from 0, a fresh optimiser) whose network and observation normalisers start as
    that checkpoint's: a finetune. meta: saved in every checkpoint (main(): the run's flags)."""
    os.makedirs(run_dir, exist_ok=True)
    agent = PPO(cfg)
    done_steps = 0
    if resume:
        d = agent.load(resume)
        done_steps = int(d.get("steps", 0))
        print("resumed %s at %d steps" % (resume, done_steps))
    elif init_from:
        d0 = agent.load(init_from)
        agent.opt = agent.tx.init(agent.params)     # a new objective: Adam's moments start over
        print("finetuning %s (%s steps, difficulty %s): fresh optimiser, lr %g"
              % (init_from, d0.get("steps", "?"), d0.get("difficulty", "?"), cfg.lr))
    cur = None
    if cfg.curriculum_start is not None:            # resumed: carry on where a curriculum run was
        cur = Curriculum(cfg, d.get("difficulty") if resume else None)
    env = make_env(cfg, perturb, reward)            # built for the full difficulty ...
    if cur:
        env.set_perturb(course_at(perturb, cur.difficulty))     # ... its first courses are this hard
    # the env step the courses reached full difficulty (ramp_after_curriculum's terms ramp from
    # it): 0 without a curriculum, None while it is still below 1
    full_at = 0 if cur is None or cur.difficulty >= 1.0 else None
    if resume and cur is not None and d.get("full_at") is not None:
        full_at = int(d["full_at"])
    elif resume and cur is not None and full_at == 0:
        full_at = done_steps                        # an older checkpoint already at 1: ramp from here
    dyn_full = env.plant.dynamics                   # the drones' full ranges (None: nominal)
    grow_dyn = bool(cur and cfg.dyn_curriculum and dyn_full is not None)
    if grow_dyn:
        env.set_dynamics(dyn_full.at(cur.difficulty))           # ... and its first drones
    print(env.splat.describe() if env.splat is not None
          else "no images: true layout + noise %s" % (env.noise,) if env.noise is not None
          else "mjx images: depth only, %d px wide" % cfg.depth_width)
    obs = env.reset()
    priv = env.critic_obs()
    agent.obs_rms.update(obs)
    agent.priv_rms.update(priv)
    T, N = cfg.rollout, cfg.worlds
    ep_ret = np.zeros(N)
    best = -np.inf
    sched = reward_schedule(cfg)                    # {term: start value}, empty: fixed weights
    # a scheduled reward makes returns from different updates incomparable: judge by points
    best_by = cfg.best_by if cfg.best_by != "auto" else ("points" if sched else "return")
    recent = []                                     # finished episodes: (return, points, time, complete,
                                                    # crash, gates, reward terms (len(REWARD_TERMS),), stall,
                                                    # gate it ended at (on the whole course), on SimDrone)
    # where episodes end: of the last 200, the share whose last gate passed (on the whole
    # course, random starts included) is g; a complete run counts every gate (N_LEGS)
    end_gates = list(range(N_LEGS + 1))
    # the outbound boards (legs a blind pass is counted on, rl_race_env._blind); the same on every layout
    boards = [g for g, l in enumerate(env.true_legs[0]) if not l.back and l.kind != "finish"]
    log_path = os.path.join(run_dir, "progress.csv")
    header = (["update", "steps", "fps", "episodes", "return", "points", "complete_pct",
               "crash_pct", "stall_pct", "finish_time_s", "gates_mean", "gates_max", "pg", "vf", "kl", "clipfrac", "std"]
              + ["r_%s" % k for k in REWARD_TERMS]
              + ["end_g%d" % g for g in end_gates]                  # % of episodes ending at gate g
              + ["crash_g%d" % g for g in end_gates[:-1]]           # ... by a crash there
              + ["stall_g%d" % g for g in end_gates[:-1]]           # ... by a stall there
              + ["blind_%s" % env.true_legs[0][g].name for g in boards])   # % of its passes flown blind
    new_log = not os.path.exists(log_path) or not resume
    if not new_log:
        with open(log_path, newline="") as fh0:
            old_header = next(csv.reader(fh0), None)
        if old_header != header:                    # an older log's columns: keep it aside
            os.replace(log_path, log_path.replace(".csv", "_old.csv"))
            print("progress.csv had other columns: moved to progress_old.csv, starting a new one")
            new_log = True
    fh = open(log_path, "w" if new_log else "a", newline="")
    writer = csv.writer(fh)
    if new_log:
        writer.writerow(header)
    update = 0
    try:
        while done_steps < cfg.total_steps:
            t0 = time.time()
            if cfg.random_start and cfg.random_start_decay_steps > 0:
                env.random_start_prob = random_start_prob(cfg, done_steps)
            flown = cur.difficulty if cur else 1.0      # how hard this rollout's new courses are
            if cur:
                env.set_perturb(course_at(perturb, flown))
            if grow_dyn:
                env.set_dynamics(dyn_full.at(flown))
            if cfg.final_log_std is not None:           # the exploration noise for this rollout
                set_log_std(agent, scheduled_log_std(cfg, done_steps))
            if sched:                                   # this rollout's reward weights
                env.rcfg = scheduled_reward(cfg, reward, done_steps, cur.progress if cur else 0.0, full_at)
            buf = {k: np.zeros((T, N) + s, np.float32) for k, s in
                   (("obs", (OBS_DIM,)), ("priv", (PRIV_DIM,)), ("act", (ACT_DIM,)), ("logp", ()), ("val", ()),
                    ("rew", ()), ("done", ()), ("live", ()))}
            n_ep = 0
            for t in range(T):
                a, logp, v = agent.act(obs, priv)
                buf["obs"][t] = agent.obs_rms.norm(obs)
                buf["priv"][t] = agent.priv_rms.norm(priv)
                buf["act"][t], buf["logp"][t], buf["val"][t] = a, logp, v
                obs2, r, term, trunc, info = env.step(a)
                ep_ret += r                             # the episode's own reward, in points
                r = r.astype(np.float32) * cfg.reward_scale
                if trunc.any():                         # bootstrap time-outs: not a failure
                    r[trunc] += cfg.gamma * agent.value(info["final_obs"][trunc],
                                                        info["final_critic_obs"][trunc])
                buf["rew"][t] = r
                buf["done"][t] = (term | trunc).astype(np.float32)
                buf["live"][t] = 1.0 - info["scripted"].astype(np.float32)
                for w in np.flatnonzero(term | trunc):
                    # points and legs FLOWN this episode: a random start's credited legs
                    # (and their points) are taken off, so logs and best.pkl compare
                    # like with like (no change without --random_start)
                    recent.append((ep_ret[w], info["points"][w] - info["start_points"][w], info["time_s"][w],
                                   bool(info["complete"][w]), bool(info["crashed"][w]),
                                   int(info["gates"][w] - info["start_gate"][w]),
                                   info["reward_terms"][w].copy(), bool(info["stalled"][w]),
                                   int(info["gates"][w]), bool(info["ideal"][w]),
                                   info["blind_gates"][w].copy()))
                    if cur:
                        cur.ended(w, info["start_gate"][w] == 0, bool(info["complete"][w]))
                    ep_ret[w] = 0.0
                    n_ep += 1
                obs, priv = obs2, info["critic_obs"]
                agent.obs_rms.update(obs)
                agent.priv_rms.update(priv)
            buf["last_val"] = agent.value(obs, priv)
            stats = agent.learn(buf)
            done_steps += T * N
            update += 1
            fps = T * N / (time.time() - t0)
            recent = recent[-200:]
            n_passed = int(cur.passed.sum()) if cur else 0
            raised = cur.update() if cur else False     # harder courses from the next rollout on
            if cur and full_at is None and cur.difficulty >= 1.0:
                full_at = done_steps                    # full difficulty from the next rollout on
                if cfg.ramp_after_curriculum:
                    print("          full difficulty reached: %s now ramp to their values"
                          % ", ".join(cfg.ramp_after_curriculum))
            extra = {"steps": done_steps, "difficulty": cur.difficulty if cur else 1.0, "full_at": full_at,
                     **(meta or {})}
            R = np.array([e[0] for e in recent]) if recent else np.zeros(1)
            P = np.array([e[1] for e in recent]) if recent else np.zeros(1)
            comp = np.array([e[3] for e in recent]) if recent else np.zeros(1)
            crash = np.array([e[4] for e in recent]) if recent else np.zeros(1)
            stall = np.array([e[7] for e in recent]) if recent else np.zeros(1)
            ft = np.array([e[2] for e in recent if e[3]])
            gates = np.array([e[5] for e in recent]) if recent else np.zeros(1)   # legs passed, every episode
            # each reward term's mean per finished episode: they add up to `return`
            terms = (np.mean([e[6] for e in recent], axis=0) if recent
                     else np.zeros(len(REWARD_TERMS)))
            end_g = np.array([e[8] for e in recent]) if recent else np.zeros(0, int)
            n_rec = max(len(recent), 1)
            ends = [round(100.0 * float(np.sum(end_g == g)) / n_rec, 1) for g in end_gates]
            ends += [round(100.0 * float(np.sum((end_g == g) & crash.astype(bool))) / n_rec, 1) for g in end_gates[:-1]]
            ends += [round(100.0 * float(np.sum((end_g == g) & stall.astype(bool))) / n_rec, 1) for g in end_gates[:-1]]
            # each outbound board: the share of its passes (by the episodes that flew past it) flown blind
            blind_pct, blind_n = [], []
            for g in boards:
                flew = [e[10][g] for e in recent if e[8] - e[5] <= g < e[8]]
                blind_n.append(len(flew))
                blind_pct.append(round(100.0 * float(np.mean(flew)), 1) if flew else "")
            ends += blind_pct
            std = float(np.exp(np.asarray(agent.params["params"]["log_std"])).mean())
            row = [update, done_steps, round(fps, 1), n_ep, round(R.mean(), 2), round(P.mean(), 2),
                   round(100 * comp.mean(), 1), round(100 * crash.mean(), 1),
                   round(100 * stall.mean(), 1), round(ft.mean(), 2) if len(ft) else "", round(gates.mean(), 2), int(gates.max()), round(stats["pg"], 4), round(stats["vf"], 3),
                   round(stats["kl"], 4), round(stats["clipfrac"], 3), round(std, 3)] +                 [round(float(x), 2) for x in terms] + ends
            writer.writerow(row)
            fh.flush()
            print("upd %4d  steps %8d  %5.0f fps | return %7.1f  points %5.1f  complete %5.1f%%  "
                  "crash %5.1f%%  stall %5.1f%%  finish %s | kl %.4f std %.2f | gates %.2f (max %d)"
                  % (update, done_steps, fps, R.mean(), P.mean(), 100 * comp.mean(), 100 * crash.mean(), 100 * stall.mean(),
                     "%.1f s" % ft.mean() if len(ft) else "  -  ", stats["kl"], std, gates.mean(), gates.max()))
            if cfg.dynamics == "random" and recent:     # both kinds of drone must learn
                on = np.array([e[9] for e in recent])
                print("          complete on " + ", ".join(
                    "%s %.0f%% of %d" % (name, 100 * comp[k].mean(), k.sum())
                    for name, k in (("Wrapper's drone", on), ("random drones", ~on)) if k.any()))
            if any(blind_n):
                print("          flown blind: " + ", ".join(
                    "%s %s of %d" % (env.true_legs[0][g].name, "%.0f%%" % p if p != "" else "-", n)
                    for g, p, n in zip(boards, blind_pct, blind_n)))
            if cfg.random_start and cfg.random_start_decay_steps > 0:
                print("          random starts now %.1f%%" % (100 * env.random_start_prob))
            if cur:
                c = env.env.cfg
                print("          course difficulty %.1f%% (%d of %d drones through%s): shift %.3f m, dz %.3f m, yaw %.1f deg, mirrored %.0f%%"
                      % (100 * flown, n_passed, N, ", now %.1f%%" % (100 * cur.difficulty) if raised else "",
                         c.shift_m, c.dz_m, c.yaw_deg, 100 * c.mirror_prob))
            if grow_dyn:
                d = env.plant.dynamics
                print("          random drones: delay to %.0f ms, late frames to %.0f%% (to %.0f ms), lag to %.0f ms, "
                      "xy gain x %.2f-%.2f, thrust x %.2f-%.2f, drag to %.3f"
                      % (1000 * d.delay_s[1], 100 * d.spike_prob[1], 1000 * d.spike_max_s,
                         1000 * max(d.lag_xy_s[1], d.lag_z_s[1], d.lag_yaw_s[1]),
                         *d.gain_xy, *d.thrust, d.drag[1]))
            if sched:
                print("          reward weights now: " + "  ".join("%s %.3g" % (k, getattr(env.rcfg, k)) for k in sched)
                      + ("  (%s held until full difficulty)" % ", ".join(cfg.ramp_after_curriculum)
                         if cfg.ramp_after_curriculum and full_at is None else ""))
            print("          return by term: " + "  ".join("%s %.1f" % (k, x) for k, x in zip(REWARD_TERMS, terms)))
            agent.save(os.path.join(run_dir, "latest.pkl"), extra)
            # best: the highest mean return of the last 200 episodes (every reward term), or
            # with best_by="points" the most points, then the fastest finishes
            if recent:
                key = (R.mean() if best_by == "return"
                       else P.mean() - (0.01 * ft.mean() if len(ft) else 1.0))
                if key > best or flown < 1.0:           # courses still getting harder: scores do not
                    best = key if flown >= 1.0 else -np.inf   # compare yet, so best.pkl is just the latest
                    agent.save(os.path.join(run_dir, "best.pkl"), extra)
    finally:
        fh.close()
        env.close()


def _frame_z(z):
    """A rotation (flattened, row-major) whose third column is the unit vector z: MuJoCo
    draws an arrow marker along its local z."""
    z = np.asarray(z, float) / (np.linalg.norm(z) + 1e-12)
    x = np.cross([0.0, 0.0, 1.0], z) if abs(z[2]) < 0.9 else np.cross([1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z]).reshape(-1)


def perception_markers(env: RaceVecEnv, w: int) -> list:
    """World w's perception state as viewer overlays (crazyflow_env.draw(markers=...)).

    Every leg FinalRacer has an estimate for: a sphere at the estimated opening centre
    and an arrow along the estimated normal (the way to fly through).
        yellow    the leg the racer is on now (the policy's "next leg"); larger on a
                  frame with an accepted detection
        magenta   locked (>= HITS_LOCK detections)
        grey      still the prior (the training map, or the outbound leg flipped)
    A white sphere marks the drone, a red arrow from it shows where its camera
    looks (the body's +x, with roll and pitch), and a yellow dotted line runs from it to the
    estimate it is flying at. The true openings stay green (crazyflow_env)."""
    import mujoco
    from policy import HITS_LOCK
    racer = env.racers[w]
    p = np.asarray(env.sim.data.states.pos[w, 0], float)
    quat = np.asarray(env.sim.data.states.quat[w, 0], float)
    S, A = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ARROW
    out = [dict(type=S, pos=p, size=np.full(3, 0.035), rgba=np.array([1.0, 1.0, 1.0, 1.0]))]
    # the camera's optical axis: fpv_cam (euler 0 -90 -90) looks along the body's +x,
    # so it rolls and pitches with the drone. crazyflow quaternions are xyzw (scipy's order)
    from scipy.spatial.transform import Rotation
    cam_fwd = Rotation.from_quat(quat).as_matrix()[:, 0]
    out.append(dict(type=A, pos=p, mat=_frame_z(cam_fwd), size=np.array([0.012, 0.012, 0.3]),
                    rgba=np.array([1.0, 0.0, 0.0, 1.0])))
    for i, e in sorted(racer.est.items()):
        current = i == racer.leg
        if current:
            rgba = np.array([1.0, 0.9, 0.0, 1.0])
        elif e.hits >= HITS_LOCK:
            rgba = np.array([1.0, 0.1, 0.9, 0.9])
        else:
            rgba = np.array([0.6, 0.6, 0.6, 0.6])
        r = 0.045 if current and env.seen[w] else 0.03
        out.append(dict(type=S, pos=e.c, size=np.full(3, r), rgba=rgba))
        out.append(dict(type=A, pos=e.c, mat=_frame_z(e.n), size=np.array([0.012, 0.012, 0.3]),
                        rgba=rgba))
        if current:
            for s in np.linspace(0.0, 1.0, 12)[1:-1]:
                out.append(dict(type=S, pos=p + s * (e.c - p), size=np.full(3, 0.008), rgba=rgba))
    return out


def finish_actions(env: RaceVecEnv, actions):
    """The network's actions (n, 4), with the worlds past the last window flown by
    FinalRacer.last_leg_command instead, as policy.RLRacer flies them."""
    import race_obs
    from policy import body_to_world, world_to_body
    a = np.array(actions, float)
    p, v, yaw = env.measured()                      # what the racer is told (StateNoise)
    for w, racer in enumerate(env.racers):
        if racer.scripted is None:
            racer.z_target = float(env.commanders[w].altitude_sp)   # fence(): the height commanded so far
        state = env._policy_state(w, p, v, yaw)
        out = racer.last_leg_command(state)
        if out is None:
            v_body, yaw_rate = race_obs.raw_to_command(a[w])
            racer.note_command(body_to_world(v_body, yaw[w]), yaw_rate, state.t_s)
        else:                                           # m/s and rad/s -> the env's [-1, 1]
            a[w, :3] = world_to_body(out[0], yaw[w]) / race_obs.ACTION_SCALE
            a[w, 3] = out[1] / race_obs.MAX_YAW_RATE
            racer.t_prev = state.t_s
    return a


def evaluate(path, worlds=16, seed=1234, watch=False, view_world=0, max_time_s=None,
             images=None, splat_backend=None, video=None, video_wh=(960, 540), follow=True,
             perception_dir=None, camera_only=False, dynamics="random"):
    """Fly one episode on each of `worlds` fresh layouts with the mean action; print the
    race result per world as Wrapper.py would. The race ends at the finish line: past the
    last window the drone is flown as policy.RLRacer flies it (finish_actions). video: save world view_world's flight
    (offscreen, 15 fps) to this path, .gif, or .mp4 if imageio-ffmpeg is installed; with
    splat images, beside the drone's own splat camera and what it detected (splat_view).
    camera_only: that camera alone, so nothing needs OpenGL (a node without EGL).
    watch / video draw perception's estimates (perception_markers); follow: a chase
    camera on the drone instead of the whole course. The overlay counts the gates passed;
    when the world ends, its last frame stays up with the outcome. perception_dir: record every depth
    image world view_world's perception is handed, draw what it found and the true
    opening on it, and save the frames, a video and errors.csv there (perception_debug).
    dynamics: the drones flown, "random" (a new one per world, the same ones every time for a
    seed), "nominal" or "wrapper" (hover_dynamics.DynamicsConfig); results are also given per kind."""
    with open(path, "rb") as fh:
        saved = pickle.load(fh)["cfg"]
    # always from the layout's start, whatever the run trained with
    cfg = PPOConfig.from_saved(saved, worlds=worlds, seed=seed, random_start=False)
    agent = PPO(cfg)
    agent.load(path)
    if max_time_s:
        cfg.max_time_s = max_time_s
    if images:
        cfg.images = images
    elif cfg.images == "noise":
        cfg.images = "mjx"          # trained without images: evaluate on real perception
        print("trained on the noisy true layout: evaluating with mjx images (--noise to keep it)")
    cfg.dynamics = dynamics         # the full ranges, whatever the curriculum had reached
    print("dynamics: %s" % cfg.dynamics)
    if splat_backend:
        cfg.splat_backend = splat_backend
    env = make_env(cfg, PerturbConfig(),
                   RewardConfig(stall_s=0.0, finish_at_last_board=False))   # the real race: no stall stop
    for racer in env.racers:
        racer.check_last_window = True          # as RLRacer: through its opening, or again
    print("images: %s" % (env.splat.describe() if env.splat is not None
                          else "noise" if env.noise is not None else "mjx"))
    view = view_img = None
    if video and env.splat is not None:         # the drone's camera beside the chase view
        from splat_view import SplatView
        view = SplatView(env, view_world)
        video_wh = (640, 400)                   # smaller: the two make a wide video

    def beside(img):
        """A drawn frame, with the drone's camera (if any) on its left."""
        return np.asarray(img) if view_img is None else np.hstack([view_img, np.asarray(img)])
    chase = bool(video) and not camera_only     # film MuJoCo's view of the flight
    if camera_only and (view is None or watch):
        raise SystemExit("--camera-only needs --splat and --video, without --watch")

    obs = env.reset()
    # each world's drone, read now: a world that ends draws another
    drones = [env.plant.describe(w) for w in range(worlds)]
    ideal, delay, spikes = env.plant.ideal.copy(), env.plant.delay.copy(), env.plant.spike_p.copy()
    over = np.zeros(worlds, bool)
    result = [None] * worlds
    blind_legs = [[] for _ in range(worlds)]           # the boards each world flew through blind
    frames = []
    rec = None
    if perception_dir:
        from perception_debug import PerceptionRecorder
        rec = PerceptionRecorder(env, view_world)
    step_i = 0
    if watch or video:
        import crazyflow_env as ce
        def overlay(t, gates, status, n_det, n_acc):
            return {"Gates": "%d / %d" % (gates, N_LEGS), "Status": status,
                    "Time": "%.1f s" % t, "Detections": "%d" % n_det, "Accepted": "%d" % n_acc}
        end_text = None                                # the viewed world's final overlay
    while not over.all():
        a, _, _ = agent.act(obs, deterministic=True)
        a = finish_actions(env, a)
        step_i += 1
        if rec is not None:
            rec.step_i = step_i
        if view is not None:
            view.begin_step()
        obs, r, term, trunc, info = env.step(a)
        for w in np.flatnonzero((term | trunc) & ~over):
            if rec is not None and w == view_world:
                # the world is reset onto a new layout in this same step: drop what
                # perception saw of the new layout, and stop recording
                rec.frames = [f for f in rec.frames if f["step"] < step_i or f["leg_i"] != 0 or f["t"] > 0]
                rec.stop()
            over[w] = True
            result[w] = (info["points"][w], info["time_s"][w], bool(info["complete"][w]),
                         bool(info["crashed"][w]), int(info["gates"][w]),
                         int(info["n_detections"][w]), int(info["n_accepted"][w]))
            blind_legs[w] = [l.name for g, l in enumerate(env.true_legs[w]) if info["blind_gates"][w][g]]
            if (watch or video) and w == view_world:
                _, t_end, comp, crash, g, n_det, n_acc = result[w]
                end_text = overlay(t_end, g, "FINISHED" if comp else "CRASHED" if crash else "TIMED OUT",
                                   n_det, n_acc)
                if video and frames:                    # hold the outcome for 2 s
                    frames += [beside(ce.redraw(env.env, "rgb_array", end_text)) if chase else view_img] * 30
        # a world that ends is reset onto a new layout in the same step: stop drawing it
        if (watch or video) and not over[view_world]:
            marks = perception_markers(env, view_world)
            racer, t_run = env.racers[view_world], float(env.t[view_world])
            cam = {"paths": False,                      # no reference path: the policy has none
                   "time_s": t_run,
                   "text": overlay(t_run, int(info["gates"][view_world]),
                                   "flying" if racer.scripted is None else "scripted: " + racer.scripted,
                                   racer.n_detections, racer.n_accepted)}
            if follow:                                 # chase camera: CAM's angles, closer in
                cam.update(lookat=np.asarray(env.sim.data.states.pos[view_world, 0], float),
                           distance=2.0)
            if watch:
                ce.draw(env.env, view_world, markers=marks, **cam)
            if video:
                if view is not None:
                    view_img = view.frame(video_wh[1])
                frames.append(view_img if not chase else
                              beside(ce.draw(env.env, view_world, mode="rgb_array",
                                             width=video_wh[0], height=video_wh[1],
                                             markers=marks, **cam)))
        elif watch:                                     # its last frame, until every world ends
            ce.redraw(env.env, text=end_text)
    if watch:                                           # leave time to read the outcome
        t_close = time.time() + 3.0
        while time.time() < t_close:
            ce.redraw(env.env, text=end_text)
            time.sleep(1 / 30)
    if video and frames:
        import imageio.v2 as imageio
        if video.lower().endswith(".gif"):
            imageio.mimsave(video, frames, duration=1000.0 / 15, loop=0)
        else:
            imageio.mimsave(video, frames, fps=15, macro_block_size=1)   # needs imageio-ffmpeg
        print("saved world %d's flight (%d frames) to %s" % (view_world, len(frames), video))
    if rec is not None:
        rec.stop()
        rec.save(perception_dir)
    print("\n%s on %d fresh layouts:" % (path, worlds))
    for w, (pts, t, comp, crash, g, n_det, n_acc) in enumerate(result):
        print("  world %2d: %3d / 100 points, %2d / 9 legs, %5.1f s, %3d detections (%d accepted)  %s"
              % (w, pts, g, t, n_det, n_acc, "%-8s  %s" % ("COMPLETE" if comp else ("CRASH" if crash else "timeout"), drones[w])))
        if blind_legs[w]:
            print("            flown blind: %s" % ", ".join(blind_legs[w]))
    P = np.array([x[0] for x in result])
    C = np.array([x[2] for x in result])
    T = np.array([x[1] for x in result if x[2]])
    print("  mean %.1f points, %d / %d complete%s"
          % (P.mean(), C.sum(), worlds, ", mean finish %.1f s" % T.mean() if len(T) else ""))
    if cfg.dynamics == "random":                        # which drones it cannot fly
        mid = cfg.dyn_delay_frames / 15.0 / 2.0
        half = cfg.dyn_spike_prob / 2.0
        for name, k in (("Wrapper's drone", ideal), ("delay under %.0f ms" % (1000 * mid), ~ideal & (delay < mid)),
                        ("delay %.0f ms and up" % (1000 * mid), ~ideal & (delay >= mid)),
                        ("late under %.0f%%" % (100 * half), ~ideal & (spikes < half)),
                        ("late %.0f%% and up" % (100 * half), ~ideal & (spikes >= half))):
            if k.any():
                print("    %-20s mean %5.1f points, %d / %d complete" % (name, P[k].mean(), C[k].sum(), k.sum()))
    env.close()


def reward_from_args(a: argparse.Namespace) -> RewardConfig:
    """The RewardConfig the flags a ask for (each term's full value: the schedule starts elsewhere)."""
    return RewardConfig(score_weight= a.score_weight, gate_bonus = a.gate_bonus, gate_bonus_ramp=not a.flat_gate_bonus, progress_weight = a.progress_weight, crash_penalty= a.crash_penalty,
        miss_penalty=a.miss_penalty, finish_bonus=a.finish_bonus, finish_bonus_min=a.finish_bonus_min, step_penalty = a.step_penalty,
        close_call_penalty=a.close_call_penalty,
        close_call_padding_m=a.close_call_padding,
        crash_clearance_m=a.crash_clearance,
        slow_penalty=a.slow_penalty, slow_speed_ms=a.slow_speed,
        align_weight=a.align_weight, look_penalty=a.look_penalty,
        accel_penalty=a.accel_penalty,
        action_rate_penalty=a.action_rate_penalty,
        stall_s=a.stall_s, stall_min_m=a.stall_min_m,
        stall_penalty=a.stall_penalty, stall_as_crash=a.stall_as_crash,
        timeout_as_failure=a.timeout_as_failure,
        finish_at_last_board=not a.require_finish_line,
        info_weight=a.info_weight, info_yaw_m_per_rad=a.info_yaw_m_per_rad,
        blind_penalty=a.blind_penalty, blind_forfeit=a.blind_forfeit,
        unseen_penalty=a.unseen_penalty, unseen_range_m=a.unseen_range)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", type=int, default=PPOConfig.worlds)
    ap.add_argument("--steps", type=int, default=PPOConfig.total_steps, help="total env steps")
    ap.add_argument("--rollout", type=int, default=PPOConfig.rollout)
    ap.add_argument("--lr", type=float, default=PPOConfig.lr)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-time", type=float, default=PPOConfig.max_time_s, help="episode limit, s")
    ap.add_argument("--depth-width", type=int, default=PPOConfig.depth_width)
    ap.add_argument("--shift", type=float, default=PerturbConfig.shift_m)
    ap.add_argument("--yaw", type=float, default=PerturbConfig.yaw_deg)
    ap.add_argument("--dz", type=float, default=PerturbConfig.dz_m)
    ap.add_argument("--mirror_prob", type=float, default=0.5,
                    help="share of training episodes whose course is mirrored: each window, on its own "
                         "coin flip, is reflected across the x axis (y -> -y), in the same race order "
                         "(0: never; --eval never does)")
    ap.add_argument("--hole", choices=("measured", "random"), default=PerturbConfig.unknown_hole,
                    help="the unknown window in MuJoCo: the real panel (unknown_panel.json) or "
                         "random hole variants")
    ap.add_argument("--random_start", action="store_true",
                    help="start episodes at rest at a random point of the reference path, facing the "
                         "next window, with the legs before it counted as passed (--eval never does)")
    ap.add_argument("--random_start_prob", type=float, default=PPOConfig.random_start_prob,
                    help="with --random_start: the fraction of episodes that start randomly; "
                         "the rest start at the layout's start")
    ap.add_argument("--random_start_decay_steps", type=float, default=None,
                    help="with --random_start: lower the random-start fraction linearly from "
                         "--random_start_prob to 0 over this many env steps (default: --steps, "
                         "so it reaches 0 at the end of the run; 0: keep it constant)")
    ap.add_argument("--random_start_min_prob", type=float, default=PPOConfig.random_start_min_prob,
                    help="with --random_start: the floor the decay stops at, so random starts "
                         "never stop entirely")
    ap.add_argument("--random_start_focus", type=float, default=PPOConfig.random_start_focus,
                    help="with --random_start: the fraction of random starts placed before the "
                         "unknown window, the turnaround behind it, or the first gate back")
    ap.add_argument("--takeoff_turn", action="store_true",
                    help="episodes from the layout's start begin with RLRacer's take-off turn: hold "
                         "the start and yaw to face the first window, then the network flies (as on "
                         "race day). The turn's frames are left out of the policy loss; --eval "
                         "keeps the checkpoint's setting")
    ap.add_argument("--init_log_std", type=float, default=PPOConfig.init_log_std,
                    help="the policy's starting log std (exploration noise std = exp of it: "
                         "-0.5 -> 0.61, -1.0 -> 0.37); new runs only, --resume keeps the checkpoint's "
                         "(unless --final_log_std schedules it, from this value)")
    ap.add_argument("--final_log_std", type=float, default=None,
                    help="schedule the exploration noise instead of learning it: log std falls "
                         "linearly from --init_log_std to this (-1.6 -> std 0.20) over "
                         "--log_std_decay_steps, then holds")
    ap.add_argument("--log_std_decay_steps", type=float, default=0,
                    help="with --final_log_std: env steps to reach it (default 0: --steps)")
    ap.add_argument("--best_by", choices=("auto", "return", "points"), default=PPOConfig.best_by,
                    help="what best.pkl keeps: the highest mean episode return over the last 200 "
                         "episodes (every reward term), or the most race points, then fastest finishes; "
                         "auto (default): points when a reward schedule runs, else return")
    for k in SCHEDULED_TERMS:
        ap.add_argument("--%s_start" % k, type=float, default=None,
                        help="schedule --%s: start at this value and move linearly to --%s "
                             "by --reward_ramp_steps (default: fixed)" % (k, k))
    ap.add_argument("--reward_ramp_steps", type=float, default=0,
                    help="env steps over which the --*_start terms reach their values "
                         "(default 0: --steps), then hold")
    ap.add_argument("--ramp_after_curriculum", nargs="*", default=None, choices=SCHEDULED_TERMS,
                    metavar="TERM",
                    help="hold these scheduled terms (each needs its --*_start) at their start value "
                         "until the curriculum reaches full difficulty, then ramp them over "
                         "--reward_ramp_steps (0: the steps left). No terms named: %s"
                         % " ".join(SPEED_TERMS))
    ap.add_argument("--curriculum_start", type=float, default=None,
                    help="start on easy courses: difficulty 0 is the windows on one straight line, close "
                         "together; 1 the real layout with the full --shift, --yaw and --dz. It goes up a stage "
                         "each time every drone has flown the whole course (default: always 1)")
    ap.add_argument("--curriculum_stages", type=int, default=PPOConfig.curriculum_stages,
                    help="with --curriculum_start: equal stages from difficulty 0 to 1")
    ap.add_argument("--curriculum_pass", type=float, default=PPOConfig.curriculum_pass,
                    help="with --curriculum_start: the share (0-1) of the drones whose latest whole-course "
                         "flight at this stage must have finished to go up one (1: every drone)")
    ap.add_argument("--crash_within_curriculum", action="store_true",
                    help="with --curriculum_start and --crash_penalty_start: at each stage the crash penalty "
                         "goes from --crash_penalty_start to --crash_penalty as more drones get through "
                         "it (the most so far), then starts over at the next (default: by steps)")
    ap.add_argument("--run", default="racer", help="runs/<run>/")
    ap.add_argument("--resume", default=None, help="a checkpoint to continue from")
    ap.add_argument("--finetune", default=None,
                    help="a checkpoint whose network (and observation normalisers) a NEW run starts "
                         "from: steps from 0, a fresh optimiser, these flags' reward and courses "
                         "(finetune_speed.py builds such a run)")
    ap.add_argument("--eval", default=None, metavar="CKPT", help="evaluate a checkpoint instead")
    ap.add_argument("--watch", action="store_true", help="with --eval: draw world 0")
    ap.add_argument("--video", default=None, metavar="PATH",
                    help="with --eval: save the viewed world's flight, .gif (or .mp4 with imageio-ffmpeg); "
                         "with --splat, beside the drone's own camera")
    ap.add_argument("--camera-only", action="store_true",
                    help="with --eval --splat --video: the drone's camera alone, no chase view (needs no OpenGL)")
    ap.add_argument("--perception-video", default=None, metavar="DIR",
                    help="with --eval: save the depth images perception gets in the viewed world, "
                         "with the detected holes, centres and the true opening drawn, as PNGs + video")
    ap.add_argument("--view", type=int, default=0, help="with --eval: the world --watch / --video show")
    ap.add_argument("--wide", action="store_true",
                    help="with --watch / --video: the fixed whole-course camera, not the chase camera")
    ap.add_argument("--dynamics", choices=("nominal", "random", "wrapper"), default=None,
                    help="the drone flown: one fixed crazyflow drone, a new random one every episode "
                         "(from the nominal one, see --dyn_*), or Wrapper.py's SimDrone only. Default: random, "
                         "also to --eval (there always the full ranges)")
    ap.add_argument("--dyn_ideal_prob", type=float, default=PPOConfig.dyn_ideal_prob,
                    help="--dynamics random: share of episodes on Wrapper.py's SimDrone (default 0: none)")
    ap.add_argument("--dyn_delay_frames", type=float, default=PPOConfig.dyn_delay_frames,
                    help="--dynamics random: the longest usual command latency, in 15 Hz frames "
                         "(1: within the act() loop's frame)")
    ap.add_argument("--dyn_spike_prob", type=float, default=PPOConfig.dyn_spike_prob,
                    help="--dynamics random: each drone has from 0 to this share of frames whose "
                         "command is late (a slow render or act())")
    ap.add_argument("--dyn_spike_ms", type=float, default=PPOConfig.dyn_spike_ms,
                    help="--dynamics random: a late command's latency, at most (ms)")
    ap.add_argument("--dyn_curriculum", action="store_true",
                    help="--dynamics random with --curriculum_start: the drones start as the nominal one and "
                         "their delay, late frames, lag, gains, thrust and drag spread to the full ranges with the course's "
                         "difficulty (a --dyn_ideal_prob share on SimDrone stays the same)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--splat", action="store_true",
                   help="perception sees the splat, boards moved per world (see IMAGES)")
    g.add_argument("--mjx", action="store_true",
                   help="perception sees MJX depth (the default; for --eval of a --splat run)")
    g.add_argument("--noise", action="store_true",
                   help="no images: the racer's estimates are the true layout plus noise (see IMAGES)")
    ap.add_argument("--noise-pos", type=float, default=LayoutNoise.pos_m,
                    help="--noise: per-episode offset of each board's centre, sd per horizontal axis (m)")
    ap.add_argument("--noise-z", type=float, default=LayoutNoise.z_m,
                    help="--noise: ... vertical sd (m)")
    ap.add_argument("--noise-yaw", type=float, default=LayoutNoise.yaw_deg,
                    help="--noise: ... of each board's facing, sd (deg)")
    ap.add_argument("--noise-jitter", type=float, default=LayoutNoise.jitter_m,
                    help="--noise: per-detection noise on the centre, sd per axis at 0 m (m)")
    ap.add_argument("--noise-jitter-per-m", type=float, default=LayoutNoise.jitter_per_m,
                    help="--noise: ... plus this per metre of range (m/m); all noise / cos(view angle)")
    ap.add_argument("--noise-jitter-yaw", type=float, default=LayoutNoise.jitter_yaw_deg,
                    help="--noise: per-detection noise on the facing, sd at 0 m (deg)")
    ap.add_argument("--noise-jitter-yaw-per-m", type=float, default=LayoutNoise.jitter_yaw_per_m_deg,
                    help="--noise: ... plus this per metre of range (deg/m)")
    ap.add_argument("--noise-no-fuse", action="store_true",
                    help="--noise: each detection replaces the estimate (default: blended as FinalRacer.locate() does)")
    ap.add_argument("--state-noise-pos", type=float, default=StateNoise.pos_white_m,
                    help="white noise on the position the policy is told, sd per axis each frame (m); "
                         "0.7 mm gives the real 0.015 m/s on the measured velocity")
    ap.add_argument("--state-noise-drift", type=float, default=StateNoise.pos_drift_m,
                    help="... plus a slow drift (1 s time constant), sd per axis (m)")
    ap.add_argument("--state-noise-yaw", type=float, default=StateNoise.yaw_white_deg,
                    help="white noise on the yaw the policy is told, sd each frame (deg)")
    ap.add_argument("--state-noise-yaw-drift", type=float, default=StateNoise.yaw_drift_deg,
                    help="... plus a slow drift, sd (deg). All four 0: the exact pose")
    ap.add_argument("--splat-backend", choices=("auto", "gpu", "cpu"), default=None,
                    help="with --splat: gsplat on the GPU, numpy on the CPU, or auto (default)")
    ap.add_argument("--score_weight", type=float, default=1.0, help = "Course score weight.")
    ap.add_argument("--gate_bonus", type=float, default=100.0,
                    help="Window bonus: x k for the course's k-th window (1st 100, 2nd 200, ...; 0: off), "
                         "or the same for every window with --flat_gate_bonus.")
    ap.add_argument("--flat_gate_bonus", action="store_true",
                    help="pay --gate_bonus for every window instead of growing it with each one")
    ap.add_argument("--progress_weight", type=float, default=10.0, help = "Per metre closer to the next true opening.")
    ap.add_argument("--crash_penalty", type=float, default=-50.0, help = "Board contact, geofence, floor: episode over.")
    ap.add_argument("--miss_penalty", type=float, default=-30.0, help = "Crossed a window's plane outside its opening weight.")
    ap.add_argument("--finish_bonus", type=float, default=100.0, help = "x (1 - t / max_time_s) on finishing.")
    ap.add_argument("--finish_bonus_min", type=float, default=RewardConfig.finish_bonus_min,
                    help="The least a finish pays, however slow: the bonus is "
                         "max(this, --finish_bonus x (1 - t / max_time)).")
    ap.add_argument("--step_penalty", type=float, default=-.1, help = "Penalty weight for each step.")
    ap.add_argument("--close_call_penalty", type=float, default=0,
                    help="Per-step penalty at the crash boundary (--crash_clearance), ramping linearly to 0 at the padding.")
    ap.add_argument("--close_call_padding", type=float, default=RewardConfig.close_call_padding_m,
                    help="Distance (m) outside the crash boundary (--crash_clearance) "
                         "where the close-call penalty starts (0: off).")
    ap.add_argument("--crash_clearance", type=float, default=RewardConfig.crash_clearance_m,
                    help="Drone centre within this (m) of a board/stand surface is a crash "
                         "(Wrapper.py's --clearance-m).")
    ap.add_argument("--slow_penalty", type=float, default=-0.5,
                    help="Per-step penalty when stopped, ramping linearly to 0 at --slow_speed.")
    ap.add_argument("--align_weight", type=float, default=RewardConfig.align_weight,
                    help="Per frame x cos(angle between the drone's forward axis and the next "
                         "window's ESTIMATED normal): + facing along it, - facing back (0: off).")
    ap.add_argument("--look_penalty", type=float, default=RewardConfig.look_penalty,
                    help="Per frame the finder would not detect the next opening, but would if the drone "
                         "turned to it at its height: this with it straight behind, or above or below "
                         "the image, 60%% of it at the image's side edge; 0 while detected "
                         "(<= 0; 0: off).")
    ap.add_argument("--accel_penalty", type=float, default=RewardConfig.accel_penalty,
                    help="Per frame x |change in measured velocity / dt|^2 ((m/s^2)^2; ~13 at the "
                         "20 deg tilt limit): against jerky flight (<= 0; 0: off).")
    ap.add_argument("--action_rate_penalty", type=float, default=RewardConfig.action_rate_penalty,
                    help="Per frame x |a_t - a_t-1|^2, the change in the network's clipped output "
                         "(0..16): against jittery commands, as Swift does (<= 0; 0: off).")
    ap.add_argument("--slow_speed", type=float, default=0.3,
                    help="Measured speed (m/s) under which the slow penalty applies (0: off).")
    ap.add_argument("--stall_s", type=float, default=RewardConfig.stall_s,
                    help="End an episode after this many seconds without getting --stall_min_m "
                         "closer to the next opening than its best so far (0: off; eval never stalls).")
    ap.add_argument("--stall_min_m", type=float, default=RewardConfig.stall_min_m,
                    help="Metres closer than its best that count as progress for --stall_s.")
    ap.add_argument("--stall_as_crash", action="store_true",
                    help="a stall pays --crash_penalty (following its schedule) instead of --stall_penalty")
    ap.add_argument("--timeout_as_failure", action="store_true",
                    help="running out of time ends the episode as a failure paying --crash_penalty, "
                         "not a bootstrapped time-out")
    ap.add_argument("--info_weight", type=float, default=RewardConfig.info_weight,
                    help="Per metre a frame's perception brings the estimate of the leg flown to "
                         "closer to the truth (centre error + --info_yaw_m_per_rad x facing error); 0: off.")
    ap.add_argument("--info_yaw_m_per_rad", type=float, default=RewardConfig.info_yaw_m_per_rad,
                    help="Facing error counted as this many metres per radian in --info_weight's error.")
    ap.add_argument("--blind_penalty", type=float, default=RewardConfig.blind_penalty,
                    help="Paid on passing an outbound board no detection was folded into (flown on the "
                         "map alone); never on the run back (<= 0; 0: off).")
    ap.add_argument("--blind_forfeit", action="store_true",
                    help="A blind pass (see --blind_penalty) also earns no gate bonus.")
    ap.add_argument("--unseen_penalty", type=float, default=RewardConfig.unseen_penalty,
                    help="Per frame at the next outbound board's opening while no detection has been "
                         "folded into its estimate, falling to 0 at --unseen_range (<= 0; 0: off).")
    ap.add_argument("--unseen_range", type=float, default=RewardConfig.unseen_range_m,
                    help="Distance from the opening (m) within which --unseen_penalty applies.")
    ap.add_argument("--require_finish_line", action="store_true",
                    help="the course is complete only across the finish line (the 9th gate), "
                         "not past the last board (gate_1_back), the default")
    ap.add_argument("--stall_penalty", type=float, default=RewardConfig.stall_penalty,
                    help="Paid when a stall ends the episode.")
    return ap


def main(argv=None):
    ap = build_parser()
    return run(ap.parse_args(argv), ap)


def run(a: argparse.Namespace, ap: argparse.ArgumentParser):
    """Train (or --eval) with the parsed flags a; ap reports bad combinations. Every
    checkpoint keeps vars(a) as "args" (finetune_speed.py starts from them)."""
    images = "splat" if a.splat else ("mjx" if a.mjx else ("noise" if a.noise else None))
    if a.eval:
        evaluate(a.eval, worlds=a.worlds, watch=a.watch, images=images,
                 splat_backend=a.splat_backend, video=a.video, view_world=a.view,
                 follow=not a.wide, perception_dir=a.perception_video,
                 camera_only=a.camera_only, dynamics=a.dynamics or "random")
        return 0
    cfg = PPOConfig(worlds=a.worlds, total_steps=a.steps, rollout=a.rollout, lr=a.lr, seed=a.seed,
                    max_time_s=a.max_time, depth_width=a.depth_width, images=images or "mjx",
                    splat_backend=a.splat_backend or "auto", dynamics=a.dynamics or PPOConfig.dynamics,
                    dyn_ideal_prob=a.dyn_ideal_prob, dyn_delay_frames=a.dyn_delay_frames,
                    dyn_spike_prob=a.dyn_spike_prob, dyn_spike_ms=a.dyn_spike_ms,
                    dyn_curriculum=a.dyn_curriculum,
                    random_start=a.random_start, random_start_prob=a.random_start_prob,
                    random_start_decay_steps=int(a.steps if a.random_start_decay_steps is None
                                                 else a.random_start_decay_steps),
                    random_start_min_prob=a.random_start_min_prob,
                    random_start_focus=a.random_start_focus, takeoff_turn=a.takeoff_turn,
                    init_log_std=a.init_log_std, final_log_std=a.final_log_std,
                    log_std_decay_steps=int(a.log_std_decay_steps), best_by=a.best_by,
                    accel_penalty_start=a.accel_penalty_start,
                    action_rate_penalty_start=a.action_rate_penalty_start,
                    crash_penalty_start=a.crash_penalty_start,
                    align_weight_start=a.align_weight_start,
                    close_call_penalty_start=a.close_call_penalty_start,
                    slow_penalty_start=a.slow_penalty_start,
                    step_penalty_start=a.step_penalty_start, finish_bonus_start=a.finish_bonus_start,
                    miss_penalty_start=a.miss_penalty_start, stall_penalty_start=a.stall_penalty_start,
                    reward_ramp_steps=int(a.reward_ramp_steps),
                    ramp_after_curriculum=tuple(() if a.ramp_after_curriculum is None
                                                else a.ramp_after_curriculum or SPEED_TERMS),
                    curriculum_start=a.curriculum_start, curriculum_stages=a.curriculum_stages,
                    curriculum_pass=a.curriculum_pass, crash_within_curriculum=a.crash_within_curriculum,
                    noise_pos_m=a.noise_pos, noise_z_m=a.noise_z, noise_yaw_deg=a.noise_yaw,
                    noise_jitter_m=a.noise_jitter, noise_jitter_yaw_deg=a.noise_jitter_yaw,
                    noise_jitter_per_m=a.noise_jitter_per_m, noise_jitter_yaw_per_m_deg=a.noise_jitter_yaw_per_m,
                    noise_fuse=not a.noise_no_fuse,
                    state_noise_pos_m=a.state_noise_pos, state_noise_drift_m=a.state_noise_drift,
                    state_noise_yaw_deg=a.state_noise_yaw, state_noise_yaw_drift_deg=a.state_noise_yaw_drift)
    perturb = PerturbConfig(shift_m=a.shift, yaw_deg=a.yaw, dz_m=a.dz, unknown_hole=a.hole,
                            mirror_prob=a.mirror_prob)
    run_dir = os.path.join(os.path.dirname(HERE), "runs", a.run)
    if a.curriculum_start is not None and not 0.0 <= a.curriculum_start <= 1.0:
        ap.error("--curriculum_start goes from 0 to 1")
    if a.crash_within_curriculum and (a.curriculum_start is None or a.crash_penalty_start is None):
        ap.error("--crash_within_curriculum needs --curriculum_start and --crash_penalty_start")
    if a.dyn_curriculum and (a.curriculum_start is None or cfg.dynamics != "random"):
        ap.error("--dyn_curriculum needs --curriculum_start and --dynamics random")
    if a.curriculum_stages < 1 or not 0.0 < a.curriculum_pass <= 1.0:
        ap.error("--curriculum_stages is at least 1, --curriculum_pass over 0 and at most 1")
    if a.finetune:
        if a.resume:
            ap.error("--finetune or --resume, not both")
        with open(a.finetune, "rb") as fh:
            cfg.hidden = tuple(pickle.load(fh)["cfg"].get("hidden", cfg.hidden))   # its network's shape
    if cfg.ramp_after_curriculum:
        if a.curriculum_start is None:
            ap.error("--ramp_after_curriculum needs --curriculum_start")
        unsched = [k for k in cfg.ramp_after_curriculum if getattr(cfg, k + "_start") is None]
        if unsched:
            ap.error("--ramp_after_curriculum: %s not scheduled (set %s)"
                     % (", ".join(unsched), ", ".join("--%s_start" % k for k in unsched)))
        if "crash_penalty" in cfg.ramp_after_curriculum and cfg.crash_within_curriculum:
            ap.error("crash_penalty: --ramp_after_curriculum or --crash_within_curriculum, not both")
    print("PPO on RaceVecEnv: %d worlds x %d steps per update, %d steps total -> %s"
          % (cfg.worlds, cfg.rollout, cfg.total_steps, run_dir))
    if cfg.random_start:
        print("random starts: %.0f%% of episodes begin partway along the reference path"
              % (100 * cfg.random_start_prob)
              + (", falling linearly to %.0f%% by step %d"
                 % (100 * cfg.random_start_min_prob, cfg.random_start_decay_steps)
                 if cfg.random_start_decay_steps > 0 else "")
              + ("; %.0f%% of them before the window, the turnaround or the first gate back"
                 % (100 * cfg.random_start_focus) if cfg.random_start_focus > 0 else ""))
    if cfg.takeoff_turn:
        print("take-off turn: episodes from the start first turn to face the first window (scripted)")
    if cfg.final_log_std is not None:
        print("exploration noise: std %.2f falling linearly to %.2f by step %d (scheduled, not learned)"
              % (math.exp(cfg.init_log_std), math.exp(cfg.final_log_std),
                 cfg.log_std_decay_steps or cfg.total_steps))
    train(cfg, perturb, reward_from_args(a),
          run_dir, resume=a.resume, init_from=a.finetune, meta={"args": dict(vars(a))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
