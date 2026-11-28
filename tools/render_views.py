#!/usr/bin/env python3
"""Renders the drone camera's view at poses you pick, to test your perception on
the splat (and, for P5, to make training images if you want them).

    python3 tools/render_views.py --cpu                          # the race: start, then 1 m before each leg
    python3 tools/render_views.py --cpu --pose 1.0 0.2 0.8 -20   # x y z in Vicon metres, yaw in degrees
    python3 tools/render_views.py --worker-port 7790 --out views

The default views are the start, then 1 m in front of each leg of the race in
course.json, facing it: the three racing windows, the unknown window, and on
the run back the same windows from behind. Writes, per view, view_NN.png (RGB),
view_NN_depth.png (red near, blue far) and view_NN_depth.npy (metres), at your
contract's resolution. The camera is level, as on the drone.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

from splat_hitl.bundle import SceneBundle
from splat_hitl.contract import PolicyContract
from splat_hitl.frames import matrix_to_rpy, rpy_to_matrix
from splat_hitl.renderer import SplatWorkerClient, worker_command

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)


def race_views(scene_dir, before_m=1.0):
    """(x, y, z, yaw_deg): the start, then before_m in front of each leg, facing it."""
    b = SceneBundle.load(scene_dir)
    pair = b.task()["pairs"][0]
    views = [tuple(pair["start"]) + (float(pair.get("start_yaw_deg", 0.0)),)]
    with open(os.path.join(scene_dir, "course.json")) as fh:
        legs = json.load(fh)["gates"]
    for g in legs:
        if g["kind"] == "finish":
            continue
        c, n = np.asarray(g["centre"], float), np.asarray(g["normal"], float)
        p = c - before_m * n
        views.append((p[0], p[1], p[2], math.degrees(math.atan2(n[1], n[0]))))
    return views


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=os.path.join(PACK, "scene"))
    ap.add_argument("--contract", default=os.path.join(PACK, "p5_contract.json"))
    ap.add_argument("--pose", nargs=4, type=float, action="append",
                    metavar=("X", "Y", "Z", "YAW_DEG"), help="repeat for more views")
    ap.add_argument("--out", default="views")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--worker-port", type=int, default=None)
    g.add_argument("--worker-python", default=None)
    g.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)

    if not os.path.exists(a.contract):
        sys.exit("no %s: run python3 tools/make_contract.py" % a.contract)
    sensor = PolicyContract.load(a.contract).observation.sensor
    b = SceneBundle.load(a.scene)
    tf = b.transform()
    if a.worker_port is not None:
        r = SplatWorkerClient(sensor, port=a.worker_port)
    elif a.worker_python is not None:
        r = SplatWorkerClient(sensor, worker_command(b, python=a.worker_python))
    elif a.cpu:
        sys.path.insert(0, HERE)
        from cpu_renderer import CpuSplatRenderer
        r = CpuSplatRenderer(sensor, b)
    else:
        sys.exit("pick a renderer: --worker-port 7790, --worker-python PYTHON or --cpu")
    sys.path.insert(0, os.path.join(PACK, "Code"))
    from fpv import depth_colour, write_png

    os.makedirs(a.out, exist_ok=True)
    try:
        for i, (x, y, z, yaw_deg) in enumerate(a.pose or race_views(a.scene)):
            p = tf.point_to_splat(np.array([x, y, z], float)).reshape(3) * tf.metres_per_unit
            rpy = matrix_to_rpy(tf.rotation_to_splat(rpy_to_matrix(0.0, 0.0, math.radians(yaw_deg))))
            o = r.render(p, rpy)
            stem = os.path.join(a.out, "view_%02d" % i)
            write_png(stem + ".png", (np.clip(o.rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
            write_png(stem + "_depth.png", depth_colour(o.depth_m))
            np.save(stem + "_depth.npy", o.depth_m.astype(np.float32))
            print("%s  (%.2f, %.2f, %.2f) m, yaw %.0f deg, %.1f s"
                  % (stem, x, y, z, yaw_deg, o.render_s))
    finally:
        r.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
