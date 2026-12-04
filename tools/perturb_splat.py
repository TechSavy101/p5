#!/usr/bin/env python3
"""One random P5 layout, built into the Gaussian splat, then rendered.

    python3 tools/perturb_splat.py --cpu                         # seed 0, default perturbation
    python3 tools/perturb_splat.py --cpu --seed 3 --shift 0.3 --yaw 20
    python3 tools/perturb_splat.py --worker-python ~/.conda/envs/aerial_robotics/bin/python   # GPU
    python3 tools/perturb_splat.py --cpu --view-width 384        # bigger drone views, to look at

WHAT IT DOES
------------
1. LAYOUT. Builds crazyflow_env.P5CourseEnv with one world and draws its layout:
   the same sampler, PerturbConfig and flyability checks training uses, so the
   boards land exactly where the MuJoCo boxes (collisions, scoring) put them.
2. CUT. Each board's Gaussians are selected with a box in that board's own frame
   at its TRAINING pose (scene/gates.json): the board's MuJoCo geometry (plate or
   panel, plus its stand), padded by --pad-through / --pad-side, and kept above
   floor + --floor-clear so the floor is not carried along.
3. MOVE. Those Gaussians get the board's rigid move, train pose -> world pose:
       x' = o + R R0^T (x - o0)       positions, in scene metres
       q' = (R R0^T) q                each Gaussian's orientation
   Scale, colour and opacity are unchanged. Everything else in the room is
   untouched.
4. WRITE. <out>/perturbed.splat (same 32-byte SuperSplat records the worker
   reads), <out>/course.json (this layout's race, course.json format, from
   P5CourseEnv.course_spec) and <out>/layout.json (poses, deltas, counts).
5. RENDER, with the renderer Wrapper.py uses (the GPU worker, or the CPU one):
     view_NN_{orig,pert}.png / _depth.png / _depth.npy
         the drone camera (contract resolution unless --view-width) at the
         start, then 1 m in front of each window facing it: "orig" is the
         original splat at the training openings, "pert" is the new splat at
         this layout's openings. Both are what perception would be handed.
     top_{orig,cut,pert}.png
         straight down, orthographic, ceiling removed: the original, the
         original with the cut Gaussians tinted magenta (check the cut grabbed
         the whole board and nothing else), and the perturbed splat. Green
         crosses: the opening centres of the layout drawn on that image.

KNOWN LIMITS
------------
* Where a board stood, the capture never saw what was behind it: moving the
  board leaves a thin or empty patch on the floor and the far wall.
* Each board's stand feet are cut with a footprint box (--foot), only what
  stands above the floor surface, and slid and turned on the floor with the
  board, not raised or tilted. The floor under them was never captured, so
  their old spot keeps a faint mark.
* Anything of a board outside the cut boxes (blur, a stray clamp) stays put.
  Look at top_cut.png and widen the pads if a piece is left behind.
* The unknown window is moved with ITS REAL HOLE. P5CourseEnv's MuJoCo panel
  uses a random hole variant for collisions; the images here show the real one.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import sys
import time

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PACK, "Code"))

from splat_hitl.bundle import SceneBundle                  # noqa: E402
from splat_hitl.contract import PolicyContract             # noqa: E402
from splat_hitl.renderer import SplatWorkerClient, worker_command   # noqa: E402

from splat_cpu import Camera, Scene, render as cpu_render  # noqa: E402
from fpv import depth_colour, write_png                    # noqa: E402

from splat_worlds import (CUT, FOOT, board_moves, cut_masks, moved_records,   # noqa: E402
                          read_splat, record_positions)

# --------------------------------------------------------------------------- the layout
def sample_layout(seed, perturb):
    """One world of P5CourseEnv: its layout, the boards, the training poses, the race."""
    from crazyflow_env import P5CourseEnv
    env = P5CourseEnv(n_worlds=1, seed=seed, perturb=perturb, pack=PACK, device="cpu")
    env.reset(seed=seed)
    lay = env.layouts[0]
    boards = []                     # (gate name, Board geometry, (o0, R0), (o, R), deltas)
    for leg in env.front:
        if leg.kind == "racing":
            board = env.boards[leg.name]
        else:
            board = env.variants[lay.variant]
        boards.append((leg.name, board, env.train_pose[leg.name], lay.poses[board.name],
                       lay.deltas[leg.name]))
    out = dict(boards=boards, floor_z=env.floor_z, race=lay.race, start=lay.start,
               start_yaw=lay.start_yaw, course=env.course_spec(0), base=env.base)
    env.close()
    return out


# --------------------------------------------------------------------------- the splat
def perturb_splat(splat_path, tf, boards, floor_z, pad_through, pad_side, floor_clear,
                  foot=None):
    """(new records, masks per board): the cut and the move are splat_worlds', the same
    ones RaceVecEnv trains with (--splat)."""
    rec = read_splat(splat_path)
    pos_m = tf.point_to_vicon(record_positions(rec))
    masks = cut_masks(pos_m, [(n, b, o0, R0) for n, b, (o0, R0), _, _ in boards], floor_z,
                      dict(pad_through=pad_through, pad_side=pad_side, floor_clear=floor_clear),
                      foot)
    moves = {n: board_moves(o0, R0, o, R) for n, _, (o0, R0), (o, R), _ in boards}
    return moved_records(rec, tf, masks, moves), {n: mb | mf for n, (mb, mf) in masks.items()}


# --------------------------------------------------------------------------- rendering
def make_renderer(a, sensor, bundle, splat_path):
    """The renderer Wrapper.py would use, pointed at splat_path."""
    if a.worker_python is not None:
        cmd = worker_command(bundle, python=a.worker_python)
        cmd[cmd.index("--splat") + 1] = os.path.abspath(splat_path)
        return SplatWorkerClient(sensor, cmd)
    from cpu_renderer import CpuSplatRenderer, _SceneMetres
    r = CpuSplatRenderer(sensor, bundle)
    if os.path.abspath(splat_path) != os.path.abspath(bundle.path("splat")):
        r.scene = _SceneMetres(splat_path, bundle.transform().metres_per_unit)
    return r


def drone_views(start, start_yaw, legs, before_m=1.0):
    """(name, position, yaw): the start, then before_m in front of each window, facing it."""
    views = [("start", np.asarray(start, float), float(start_yaw))]
    for leg in legs:
        c, n = np.asarray(leg.centre, float), np.asarray(leg.normal, float)
        views.append((leg.name, c - before_m * n, math.atan2(n[1], n[0])))
    return views


def save_view(stem, obs):
    write_png(stem + ".png", (np.clip(obs.rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
    write_png(stem + "_depth.png", depth_colour(obs.depth_m))
    np.save(stem + "_depth.npy", obs.depth_m.astype(np.float32))


TOP = dict(x=(-0.8, 5.6), y=(-1.5, 1.5), px_per_m=100, z_cut=1.95)


def top_view(scene, opening_centres, mark_rgb=(0, 255, 0)):
    """Straight down, orthographic, Gaussians above z_cut dropped (the ceiling)."""
    s = TOP["px_per_m"]
    W = int((TOP["x"][1] - TOP["x"][0]) * s)
    H = int((TOP["y"][1] - TOP["y"][0]) * s)
    C = np.array([np.mean(TOP["x"]), np.mean(TOP["y"]), 4.0])
    R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])   # right, down, forward
    cam = Camera(W, H, C, R, ortho_px_per_m=s)
    rgb, _, _ = cpu_render(scene, cam, keep=scene.mean[:, 2] < TOP["z_cut"])
    img = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    for c in opening_centres:
        u = int(round(cam.cx + s * (c[0] - C[0])))
        v = int(round(cam.cy - s * (c[1] - C[1])))
        for d in range(-6, 7):
            for (uu, vv) in ((u + d, v), (u, v + d)):
                if 0 <= uu < W and 0 <= vv < H:
                    img[vv, uu] = mark_rgb
    return img


# --------------------------------------------------------------------------- main
def main(argv=None):
    from crazyflow_env import PerturbConfig
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=os.path.join(PACK, "scene"))
    ap.add_argument("--contract", default=None,
                    help="default <pack>/p5_contract.json, else scene/policy_contract.json")
    ap.add_argument("--out", default=None, help="default runs/perturbed_splat/seed<N>/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift", type=float, default=PerturbConfig.shift_m, help="window move, m")
    ap.add_argument("--dz", type=float, default=PerturbConfig.dz_m, help="window height change, m")
    ap.add_argument("--yaw", type=float, default=PerturbConfig.yaw_deg, help="window turn, deg")
    ap.add_argument("--tilt", type=float, default=PerturbConfig.tilt_deg, help="window tilt, deg")
    ap.add_argument("--pad-through", type=float, default=CUT["pad_through"],
                    help="cut box padding along the board normal, m")
    ap.add_argument("--pad-side", type=float, default=CUT["pad_side"],
                    help="cut box padding sideways and up, m")
    ap.add_argument("--floor-clear", type=float, default=CUT["floor_clear"],
                    help="leave Gaussians this close to the floor behind, m")
    ap.add_argument("--foot", nargs=3, type=float,
                    default=(FOOT["back"], FOOT["front"], FOOT["side"]),
                    metavar=("BACK", "FRONT", "SIDE"),
                    help="stand-feet footprint per board: behind and in front of it along "
                         "the normal, and past its ends sideways, m")
    ap.add_argument("--view-width", type=int, default=None,
                    help="drone views at this width (same FOV, 3:2) instead of the contract's")
    ap.add_argument("--no-top", action="store_true", help="skip the top-down images (CPU, slow)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--worker-python", default=None,
                   help="a python with torch + gsplat: render on the GPU, as Wrapper.py does")
    g.add_argument("--cpu", action="store_true", help="render with numpy (slow)")
    a = ap.parse_args(argv)

    out = a.out or os.path.join(PACK, "runs", "perturbed_splat", "seed%d" % a.seed)
    os.makedirs(out, exist_ok=True)
    bundle = SceneBundle.load(a.scene)
    tf = bundle.transform()
    contract_path = a.contract or os.path.join(PACK, "p5_contract.json")
    if not os.path.exists(contract_path):
        contract_path = os.path.join(a.scene, "policy_contract.json")
    sensor = PolicyContract.load(contract_path).observation.sensor
    if a.view_width:
        sensor = dataclasses.replace(sensor, width=int(a.view_width),
                                     height=int(round(a.view_width * sensor.height / sensor.width)))
    print("contract : %s (%d x %d, %.1f deg)" % (contract_path, sensor.width, sensor.height,
                                                  sensor.fov_x_deg))

    # 1. the layout
    t0 = time.perf_counter()
    perturb = PerturbConfig(shift_m=a.shift, dz_m=a.dz, yaw_deg=a.yaw, tilt_deg=a.tilt)
    L = sample_layout(a.seed, perturb)
    print("layout   : seed %d, %.1f s" % (a.seed, time.perf_counter() - t0))

    # 2-4. cut, move, write
    t0 = time.perf_counter()
    src = bundle.path("splat")
    rec, masks = perturb_splat(src, tf, L["boards"], L["floor_z"],
                               a.pad_through, a.pad_side, a.floor_clear,
                               dict(back=a.foot[0], front=a.foot[1], side=a.foot[2]))
    pert_path = os.path.join(out, "perturbed.splat")
    rec.tofile(pert_path)
    print("splat    : %s, %d Gaussians, %.1f s" % (pert_path, len(rec), time.perf_counter() - t0))
    info = {"seed": a.seed, "perturb": dataclasses.asdict(perturb),
            "source_splat": os.path.abspath(src), "floor_z": L["floor_z"],
            "cut": {"pad_through": a.pad_through, "pad_side": a.pad_side,
                    "floor_clear": a.floor_clear, "foot": list(a.foot)},
            "boards": {}}
    for name, board, (o0, R0), (o, R), (r, dz, yaw) in L["boards"]:
        n = int(masks[name].sum())
        info["boards"][name] = {"board": board.name, "gaussians_moved": n,
                                "shift_m": r, "dz_m": dz, "yaw_deg": yaw,
                                "train_origin": o0.tolist(), "origin": o.tolist(),
                                "train_R": R0.tolist(), "R": R.tolist()}
        print("  %-8s %6d Gaussians moved   shift %.2f m  dz %+.2f m  yaw %+5.1f deg%s"
              % (name, n, r, dz, yaw, "   <-- nothing selected: check the cut box" if n == 0 else ""))
    info["start"] = L["start"].tolist()
    info["start_yaw_rad"] = L["start_yaw"]
    with open(os.path.join(out, "layout.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    with open(os.path.join(out, "course.json"), "w") as fh:
        json.dump(L["course"], fh, indent=2)

    # 5. drone views, original and perturbed
    front_new = [l for l in L["race"].legs if not l.back and l.kind != "finish"]
    front_old = [l for l in L["base"].legs if not l.back and l.kind != "finish"]
    jobs = [("orig", src, drone_views(L["base"].start, L["base"].start_yaw_rad, front_old)),
            ("pert", pert_path, drone_views(L["start"], L["start_yaw"], front_new))]
    for tag, path, views in jobs:
        r = make_renderer(a, sensor, bundle, path)
        try:
            for i, (name, p, yaw) in enumerate(views):
                o = r.render(p, (0.0, 0.0, yaw))
                save_view(os.path.join(out, "view_%02d_%s" % (i, tag)), o)
                print("  view_%02d_%s  %-8s (%.2f, %.2f, %.2f) yaw %+6.1f deg  %.2f s"
                      % (i, tag, name, *p, math.degrees(yaw), o.render_s))
        finally:
            r.close()

    # top-down checks
    if not a.no_top:
        t0 = time.perf_counter()
        orig = Scene(src, tf)
        cut = copy.copy(orig)
        any_m = np.any(np.stack(list(masks.values())), axis=0)
        cut.rgb = orig.rgb.copy()
        cut.rgb[any_m] = 0.35 * cut.rgb[any_m] + 0.65 * np.array([1.0, 0.0, 1.0])
        pert = Scene(pert_path, tf)
        old_c = [l.centre for l in front_old]
        new_c = [l.centre for l in front_new]
        write_png(os.path.join(out, "top_orig.png"), top_view(orig, old_c))
        write_png(os.path.join(out, "top_cut.png"), top_view(cut, old_c))
        write_png(os.path.join(out, "top_pert.png"), top_view(pert, new_c))
        print("top views: %.1f s" % (time.perf_counter() - t0))
    print("results in %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
