#!/usr/bin/env python3
"""Export a train_racer.py checkpoint's actor to numpy, for policy.RLRacer.

    python tools/export_racer.py runs/racer/best.pkl                  # -> Code/weights/racer.npz
    python tools/export_racer.py runs/racer_2649022/best.pkl -o Code/weights/racer.npz

Writes the actor's Dense kernels and biases (W0, b0, W1, b1, ...), the
observation normalisation (obs_mean, obs_var) and a few facts about the run.
RLRacer runs it with race_obs.RacerNet: numpy only, so it flies in the lab
container (no jax, flax or onnxruntime needed). Run this where the checkpoint
was made, or anywhere with numpy and optax installed (the pickle holds the
optimiser state too).

It then checks the export: RacerNet's output must match the checkpoint's own
mean action (train_racer.PPO, deterministic) on random observations.
"""
import argparse
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "Code")
sys.path.insert(0, CODE)


def export(ckpt, out):
    with open(ckpt, "rb") as fh:
        d = pickle.load(fh)
    actor = d["params"]["params"]["actor"]
    layers = sorted(actor, key=lambda k: int(k.split("_")[1]))      # Dense_0, Dense_1, ...
    arrays = {}
    for k, name in enumerate(layers):
        arrays["W%d" % k] = np.asarray(actor[name]["kernel"], np.float32)
        arrays["b%d" % k] = np.asarray(actor[name]["bias"], np.float32)
    rms = d["obs_rms"]
    cfg = d.get("cfg", {})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, **arrays, n_layers=len(layers),
             obs_mean=np.asarray(rms["mean"], np.float64), obs_var=np.asarray(rms["var"], np.float64),
             obs_dim=int(d["obs_dim"]), act_dim=int(d["act_dim"]),
             images=str(cfg.get("images", "mjx")), depth_width=int(cfg.get("depth_width", 0)),
             steps=int(d.get("steps", 0)), source=os.path.abspath(ckpt))
    return d


def check(ckpt, out, n=256):
    """RacerNet vs train_racer.PPO's own deterministic action. Needs jax/flax."""
    try:
        import train_racer
    except Exception as exc:                                    # pragma: no cover - no jax here
        print("check skipped (%s: %s)" % (type(exc).__name__, exc))
        return
    from race_obs import OBS_DIM, RacerNet
    with open(ckpt, "rb") as fh:
        cfg = train_racer.PPOConfig.from_saved(pickle.load(fh)["cfg"])
    agent = train_racer.PPO(cfg)
    agent.load(ckpt)
    net = RacerNet(out)
    rng = np.random.default_rng(0)
    obs = (agent.obs_rms.mean + rng.normal(size=(n, OBS_DIM)) * np.sqrt(agent.obs_rms.var) * 2.0)
    ref, _, _ = agent.act(obs.astype(np.float32), deterministic=True)
    got = np.stack([net(o) for o in obs])
    err = float(np.abs(got - ref).max())
    print("check: max |RacerNet - PPO mean action| = %.2e over %d observations" % (err, n))
    if err > 1e-4:
        raise SystemExit("export does not match the checkpoint")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="a train_racer.py checkpoint (best.pkl / latest.pkl)")
    ap.add_argument("-o", "--out", default=os.path.join(CODE, "weights", "racer.npz"))
    ap.add_argument("--no-check", action="store_true", help="skip the comparison with the checkpoint")
    a = ap.parse_args(argv)
    d = export(a.ckpt, a.out)
    cfg = d.get("cfg", {})
    print("wrote %s: obs %d -> %s -> act %d, %d training steps, images %s (%s px wide)"
          % (a.out, d["obs_dim"], "-".join(str(h) for h in cfg.get("hidden", ())), d["act_dim"],
             d.get("steps", 0), cfg.get("images"), cfg.get("depth_width")))
    if not a.no_check:
        check(a.ckpt, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
