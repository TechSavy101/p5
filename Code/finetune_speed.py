#!/usr/bin/env python3
"""Finetune a trained racer for speed: a new train_racer run that starts from a checkpoint.

    python Code/finetune_speed.py runs/racer_X/best.pkl                    # 10M steps, time worth 2x
    python Code/finetune_speed.py runs/racer_X/best.pkl --time_scale 3 --steps 20000000
    python Code/finetune_speed.py runs/racer_X/best.pkl --takeoff_turn -- --stall_s 2

What it keeps: the base run's flags (saved in its checkpoints as "args"): the reward, the
images, the noise, the drones, the course's full randomness. Checkpoints older than that
carry no flags: --base_args gives them, else the REWARD and DYNAMICS lines of
sim_run.sbatch are used (printed: check they are what the run trained with).

What it changes:
  * the courses: full difficulty from the start (no curriculum), drones over their full
    ranges, no random starts (the whole course is what gets timed);
  * time costs more: the step penalty and the finish bonus (whose time slope,
    finish_bonus / max_time_s per second, pays for finishing early) are scaled by
    --time_scale; --finish_bonus_min is kept, so finishing at all is still worth as much;
    hovering is charged up to --slow_speed;
  * failing costs more by as much as time does (--safety_scale, default: the ratio of the
    new cost of a second to the base's): the crash penalty (and with it a time-out
    under --timeout_as_failure, and a stall under --stall_as_crash), the stall penalty,
    the miss penalty and the close-call penalty. A crash saved the base run k seconds'
    worth of reward for the same risk the finetune pays; scaled together, trading a
    crash for time is priced as it was, only the pace changes;
  * every scheduled reward term ramps, over the first --ramp_frac of the steps, from where
    the base run had it at the checkpoint to its new value, so the policy is not hit with
    a new objective at once (smooth-flight penalties the base still had ramping in reach
    their full values);
  * the optimiser starts afresh at --lr (lower than training's); exploration is held at
    the checkpoint's std (or falls to --log_std_end);
  * best.pkl is kept by race points first, then finish time: a faster policy that
    crashes more is not "better".
Flags after `--` go to train_racer.py as they are (they override everything above).
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import shlex
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import train_racer as tr                                    # noqa: E402
from rl_race_env import CONTROL_HZ                          # noqa: E402

# the flags a finetune resets (to train_racer's defaults) before setting its own
# the failure terms --safety_scale multiplies: RewardConfig field, train_racer flag
SAFETY = (("crash_penalty", "crash_penalty"), ("stall_penalty", "stall_penalty"),
          ("miss_penalty", "miss_penalty"), ("close_call_penalty", "close_call_penalty"))

RESET = ("resume", "eval", "curriculum_start", "crash_within_curriculum", "dyn_curriculum",
         "ramp_after_curriculum", "random_start", "final_log_std", "log_std_decay_steps")


def sbatch_base_args():
    """The REWARD and DYNAMICS flags of sim_run.sbatch (for a checkpoint that saved none)."""
    out = []
    with open(os.path.join(HERE, "sim_run.sbatch"), encoding="utf-8") as fh:
        for line in fh:
            for name in ("REWARD=", "DYNAMICS="):
                if line.startswith(name):
                    out += shlex.split(line[len(name):].strip().strip('"'))
    return out


def base_namespace(parser, ckpt, base_args):
    """The base run's flags as a Namespace (train_racer's defaults for what it lacks)."""
    ns = parser.parse_args([])
    saved = ckpt.get("args")
    if saved and base_args is None:
        for k, v in saved.items():
            if hasattr(ns, k):
                setattr(ns, k, v)
        return ns, "the checkpoint's own flags"
    flags = shlex.split(base_args) if base_args is not None else sbatch_base_args()
    src = "--base_args" if base_args is not None else "sim_run.sbatch's REWARD and DYNAMICS lines"
    print("WARNING: %s saved no flags; using %s:\n  %s" % ("the checkpoint", src, " ".join(flags)))
    return parser.parse_args(flags), src


def reward_at_checkpoint(ckpt, final):
    """The reward the base run was training on when the checkpoint was saved."""
    cfg = tr.PPOConfig.from_saved(ckpt["cfg"])
    steps = int(ckpt.get("steps", 0))
    full_at = ckpt.get("full_at", 0 if float(ckpt.get("difficulty", 1.0)) >= 1.0 else None)
    return tr.scheduled_reward(cfg, final, steps, 1.0, full_at)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="the trained racer (a train_racer .pkl)")
    ap.add_argument("--steps", type=int, default=10_000_000, help="finetuning env steps")
    ap.add_argument("--run", default=None, help="runs/<run>/ (default: <base run>_speed)")
    ap.add_argument("--worlds", type=int, default=None, help="default: the base run's")
    ap.add_argument("--lr", type=float, default=1e-4, help="Adam's step size (training's default 3e-4)")
    ap.add_argument("--time_scale", type=float, default=2.0,
                    help="x the base run's --step_penalty and --finish_bonus: what a second costs")
    ap.add_argument("--step_penalty", type=float, default=None, help="set it outright instead")
    ap.add_argument("--finish_bonus", type=float, default=None, help="set it outright instead")
    ap.add_argument("--slow_speed", type=float, default=0.6,
                    help="m/s under which --slow_penalty charges (training's sbatch: 0.3)")
    ap.add_argument("--slow_penalty", type=float, default=None,
                    help="per frame when stopped (default: the base run's)")
    ap.add_argument("--safety_scale", type=float, default=None,
                    help="x the base's crash, stall, miss and close-call penalties (default: as much "
                         "as a second's cost went up; 1 keeps them)")
    ap.add_argument("--ramp_frac", type=float, default=0.25,
                    help="share of --steps over which the reward moves from the base's to the new one")
    ap.add_argument("--log_std_end", type=float, default=None,
                    help="exploration log std to fall to over the finetune (default: hold the checkpoint's)")
    ap.add_argument("--takeoff_turn", action="store_true", help="turn on the take-off turn (else the base's)")
    ap.add_argument("--base_args", default=None,
                    help="the base run's train_racer flags, quoted (for checkpoints that saved none)")
    a = ap.parse_args(argv)

    with open(a.checkpoint, "rb") as fh:
        ckpt = pickle.load(fh)
    parser = tr.build_parser()
    ns, src = base_namespace(parser, ckpt, a.base_args)
    base_final = tr.reward_from_args(ns)
    base_now = reward_at_checkpoint(ckpt, base_final)
    diff = float(ckpt.get("difficulty", 1.0))
    if diff < 1.0:
        print("WARNING: the base run had reached difficulty %.0f%% only: the finetune flies full "
              "difficulty from the start" % (100 * diff))

    for k in RESET:
        setattr(ns, k, parser.get_default(k))
    for k in tr.SCHEDULED_TERMS:
        setattr(ns, k + "_start", None)
    ns.finetune = a.checkpoint
    base_dir = os.path.basename(os.path.dirname(os.path.abspath(a.checkpoint)))
    ns.run = a.run or base_dir + "_speed"
    ns.steps = a.steps
    ns.lr = a.lr
    if a.worlds:
        ns.worlds = a.worlds
    if a.takeoff_turn:
        ns.takeoff_turn = True
    ns.best_by = "points"
    # the speed terms
    ns.step_penalty = a.step_penalty if a.step_penalty is not None else a.time_scale * base_final.step_penalty
    ns.finish_bonus = a.finish_bonus if a.finish_bonus is not None else a.time_scale * base_final.finish_bonus
    ns.slow_speed = a.slow_speed
    if a.slow_penalty is not None:
        ns.slow_penalty = a.slow_penalty
    # the failures: as much dearer as a second is (the risk-for-time trade priced as before)
    def per_second(step, finish):
        return -step * CONTROL_HZ + finish / ns.max_time
    sec0 = per_second(base_final.step_penalty, base_final.finish_bonus)
    sec1 = per_second(ns.step_penalty, ns.finish_bonus)
    safety = a.safety_scale if a.safety_scale is not None else (sec1 / sec0 if sec0 > 0 else 1.0)
    for k, flag in SAFETY:
        setattr(ns, flag, safety * getattr(base_final, k))
    # exploration: the checkpoint's std, held (or falling to --log_std_end)
    log_std = float(np.mean(np.asarray(ckpt["params"]["params"]["log_std"])))
    ns.init_log_std = log_std
    ns.final_log_std = a.log_std_end if a.log_std_end is not None else log_std
    ns.log_std_decay_steps = a.steps
    # extra flags last: they override the above
    if extra:
        ns = parser.parse_args(extra, namespace=ns)
    # every scheduled term from where the base had it to its new value, over the ramp
    new = tr.reward_from_args(ns)
    ns.reward_ramp_steps = max(1, int(a.ramp_frac * ns.steps))
    changes = []
    for k in tr.SCHEDULED_TERMS:
        v0, v1 = getattr(base_now, k), getattr(new, k)
        if not math.isclose(v0, v1, rel_tol=1e-9, abs_tol=1e-12):
            setattr(ns, k + "_start", float(v0))
            changes.append("%s %.4g -> %.4g" % (k, v0, v1))
    if not math.isclose(base_final.slow_speed_ms, new.slow_speed_ms):
        changes.append("slow_speed %.2g -> %.2g m/s (at once)" % (base_final.slow_speed_ms, new.slow_speed_ms))

    print("finetuning %s for speed: base flags from %s" % (a.checkpoint, src))
    print("  %d steps, lr %g, exploration std %.3f%s, full difficulty, runs/%s"
          % (ns.steps, ns.lr, math.exp(log_std),
             " -> %.3f" % math.exp(ns.final_log_std) if ns.final_log_std != log_std else " (held)", ns.run))
    print("  a second now costs %.1f (step %.1f + finish bonus slope %.1f), was %.1f: failures x %.2f"
          % (sec1, -new.step_penalty * CONTROL_HZ, new.finish_bonus / ns.max_time, sec0, safety))
    print("  reward over the first %d steps: %s" % (ns.reward_ramp_steps, "; ".join(changes) or "unchanged"))
    return tr.run(ns, parser)


if __name__ == "__main__":
    raise SystemExit(main())
